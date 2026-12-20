# DeepSeek-V4.1-Flash 4+4（双 TP4）生产落地踩坑与网关实战总结

> 适用范围：8× Blackwell SM120（RTX PRO 5000 72 GB）+ 双路 NUMA EPYC（2.2 TiB DDR5）部署 **4+4（2×TP4 物理隔离，48 并发，1M 上下文）** + 独立前缀粘滞多 Key 网关（`gateway_console/`，`:8000`）+ 零依赖运维控制台（`:8100`）。
> 本文全部条目均来自真实高并发线上压测、连续运行故障抓取与源码级根因定位（已脱敏，不含私网地址或凭据）。

---

## 1. 生产架构总览

- **双路 NUMA 物理切分**：将 8 卡按 Socket 拆分为两套完全独立的 TP4 实例，避免跨 Socket PCIe / UPI 争抢：
  - **实例 A（`:30001`）**：独占 NUMA 0（GPU `0–3`、`1n` `269 GiB` 本地 XFW1 专家池、`188.8 GiB` 本地 Engram、`512 GiB` Host ZKV1，24 并发）。
  - **实例 B（`:30002`）**：独占 NUMA 1（GPU `4–7`、同构配置，24 并发）。
- **集群有效容量（`v0.5.2`，24 槽多模态对齐版）**：
  - 单实例纯显存 KV 约 **`11.5M–12.57M`**（随 `--image-concurrency` 24/2 与 `--gpu-reserve-gib` 微调），双实例合计 **`~23M–25M` 纯显存 KV** + **`1 TiB` Host ZKV1 二级压缩 KV**，整机 **48 并发**。
- **解耦网关与控制台（`gateway_console/`）**：与推理引擎完全解耦，仅通过标准 HTTP（`/v1/*`、`/health`、`/metrics`）通信。
- **线上实测基线（`v0.5.0` 连续 11 小时真实流量）**：累计处理 **`14,426` 次请求（A `6,993` + B `7,433`）、`0` 服务端错误、`0` 死锁**；前 3 小时深度统计显示全局前缀缓存命中率 **`94.5%`**（活跃窗口 **`99.3%–99.7%`**）、均 TTFT **`0.94s`**、均单流 **`201 tok/s`**（P95 `411 tok/s`）、集群峰值 Decode **`1,147 tok/s`** / Prefill **`60.8K tok/s`**。

---

## 2. 推理引擎与多卡运行时踩坑记录

### 坑 1：`prefill32768` 突发 4-Rank 永久死锁（GPU 100% / 73W 假忙碌）

- **现象**：实例在混合负载（长预填 + 并发解码 + 动态换槽）跑过十万级 Stage-DMA Tile 后，4 张 GPU 突然全部卡在 `100% util / ~73W`，请求全部超时，但 `xflare-cpu` 侧 `timeouts=0`、`ranks_done=[]`、`ranks_pending=[0,1,2,3]`。
- **根因**：旧版上游 `flashinfer` (`03328b4a`) 的 `UnifiedPrefillMGKernel`（`prefill_mg.py`）中，空闲 IO warp（`io_lane >= 32`）未加保护地执行 `mbarrier_wait(swa_empty_bar, phase=...)`。当 `section_len > 96`（`swa_sub_tiles >= 4`）时，math warp 可能把 `swa_empty_bar` parity 从 `0 → 1 → 0` 绕回并退出，导致空闲 IO warp 永久死等 `SYNCS.PHASECHK`，4 张卡随后一起锁死在 Layer 0 的 `cr_attn_rs` PCIe 自旋栅栏上。
- **根治**：
  - 升级上游 `flashinfer` 至 **`b0e67f2`**（包含 PR `#540` `4d616af2`，`prefill_mg` v23→v24 修复）；
  - 重导 Core 后通过专门构造的 `120s prefill32768 + pending=2 + dyn-swaps` 并发死锁压测（TP4 `69/69 OK`、TP2 `38/38 OK`）及 11 小时真实线上 `20 万+` Stage-DMA Tiles 零复现验证。

### 坑 2：高频动态换槽下 Stage-DMA `miss_repack` 飙升至 `43–63ms`

- **现象**：开启 `--dyn-swaps 12` 连续运行后，冷预填的 `[xflare-stage-dma chunk]` 日志频繁出现 `miss=11–18`、`miss_repack=43–63ms`，拉低有效 PCIe 吞吐。
- **根因**：
  1. `crates/xflare-cpu/src/swap.rs` 的 slab 缓存淘汰（`invalidate()`）未清理对应层的 `layer_slabs[old_l]` 反向条目，长时间运行后每层 16 槽位列表被失效索引塞满导致缓存退化；
  2. 增量修补（incremental patching）匹配门槛过严且未接入 `execute_tile_v2` / `execute_ring_v9` 主路径，热专家只变化 1–2 个就触发整块 32 专家重打包；
  3. `'prepack_legacy` 存在层号变量误用，且 `v0.5.1` 审计发现 `next_cap` slab 边界与全驻留门禁缺少保护。
- **根治**：
  - 抽出纯 Rust `StageSlabIndex` 维护 `slab_layer` 反向索引，淘汰时同步摘除旧层引用；
  - 接入带 abort 失效保护的增量修补，并增加 spare-tile 防吞噬保护与 `patched=` 遥测字段；
  - 同步合入 `v0.5.1/v0.5.2` 的 `next_cap` slab 边界与全驻留门禁审计修复。
- **实测效果**：线上 216 万+ 次动态换槽下增量修补拦截率达 **`95.2%`**；TP2 20 格 + 死锁压测全程 **`miss=0`**（`patched=38–45` 仅 `3.3–4.2ms`，稳态 `0.0ms`、`56.97 GB/s`）。

### 坑 3：总并发仅 `7–8`（空槽 `17/24`）就开始疯狂排队（`pending` 飙到 `18`）

- **现象**：线上单实例 `max_concurrency=24`、显存 KV 空闲 `8M+`，但实测并发仅 `3–8` 时 `flare_pending_requests` 突然一路飙升至 `18`，同时 `vision` 图执行数和 `prepared_images` 完全停滞几十秒，`decoded_source_bytes` 卡在 `34.4 / 36 MiB`，而纯文本请求却能继续插队进入 `active`。
- **根因（双因子叠加）**：
  1. 导出 Core 时沿用了小值 **`--image-concurrency 2`**，整个 TP4 实例仅有 **2 个** `image_slot`；
  2. 上游 Helios 调度器（`helios/src/scheduler.rs`）在 `set_vision_images()` 申请 `image_slot` 后，**不会在图片 Prefill 完成后释放**，而是死占到**整个请求 Decode 完全结束 `retire()`** 才归还（哪怕 Decode 阶段根本不再读取 `ValueSource::ImageFeatureSlot`）。因此只要同时有 **2 个带图请求**处于几十秒的长文本生成，后续所有带图请求都会全部卡在 `pending_requests` 排队。
  - 注：`decoded_source_bytes`（36 MiB）仅是单次解码软缓存，满后只回退按需解码，不会阻塞准入；真正卡住的是 `free_image_slots` 为空。
- **根治（A + B 双管齐下）**：
  - **方案 A（治本，1:1 对齐）**：导出 TP4 Core 时将 `--image-concurrency` 拉满至 **`24`**（与 `max_concurrency=24` 对齐）。每个图槽仅占 `4096 × 5120 × 2B = 40 MiB/卡`（实测模型显存 `206.8 → 210.3 GiB`，单实例纯显存 KV `11.53M` / 集群 `23.07M` + `1 TiB` ZKV1），彻底杜绝 24 并发内因图槽不足排队。
  - **方案 B（运行时提效，惠及 TP1/TP2 等小图槽 Core）**：在 `patches/helios-xflare-runtime.patch` 中给 `helios/src/scheduler.rs` 增加 `retired_image_slots: Vec<(usize, Fence)>`，当请求的最后一个图像窗口 Prefill 完成（`vision_patches.is_empty() && conditioned_windows.len() <= 1 && consumed_tokens >= prompt_tokens`）且 GPU fence 推进确认后立即提前归还 `image_slot`（不早于 GPU 读取、兼容多窗口、无二次释放风险，并附带 `image_slot_releases_after_prompt_prefill_before_decode_finishes` 单测）。
- **上线实测验收（`v0.5.2` 24 槽 Core + 提前归还补丁）**：
  - 单实例 `:30001` 并发直打 **24 路不同图片**：**`24/24 OK`（`12.40s`），`vision_launches=+24`，`peak_active=24`，`peak_pending=0`**；
  - 经 `:8000` 粘滞网关并发打 **32 路不同图片**：**`32/32 OK`（`10.07s`），A/B 精准均分 `peak_active=16/16`，`peak_pending=0/0`，`upstream_errors=0`**。

### 坑 4：上游大版本升级（`e6ec8eb / 62f7115 / b0e67f2`）导出与编译期陷阱

1. **权重打包布局变更**：`flashinfer #529` 将默认 `weight_pack` 改为 `canonical_presplit`，与 Rust `swap.rs / stage.rs` 布局冲突 → 导出配方必须显式锁定 `weight_pack="standard"`。
2. **TP3Policy 激进开关与混合 MoE 冲突**：`62f7115` 默认对多卡启用 `staged_compile / use_cute_megakernel / prune_wide_p64`，会跨层折叠每层独立的 `PreparedHybridRoutedExperts` 或崩溃于 `LayerMajorPreparedDecoder` → 在 `deepseek41_tp.py` 中显式关闭这几项，同时完整保留其余 20+ 项上游加速。
3. **`Scratch.allocate` 新增参数透传**：`_lm_scratch_allocate` 需转发 `**extra_scratch_kw`（兼容 `split_pools / deferred_pools`）。
4. **Preparation 请求同名冲突**：`hot_prequant` 加入 cache key 后，`xflare.stage0/1.t*` 与 `xflare.miss_gpu.t*` 需在 `uid > 0` 时附加 `.u{uid}` 后缀（`uid == 0` 保持原名兼容 TP1 缓存）。
5. **Ignition AOT worker Unbacked SymInt 崩溃**：`aot_forward` 会把 `.*handle` 标为 unbacked SymInt，导致 `side_streams.Task._require_open` 在编译期查 `_TASKS` 字典报错 → 仅在 `torch.compiler.is_compiling()` 为真时跳过 `_TASKS` 查表，保留运行时校验与全部 side-stream 重叠优化（并由 `tools/check_upstream.py` 守卫）。
6. **`flare_heliopause` PyO3 ABI 漂移**：升级 `hyperflare-inference` 后必须用 `maturin develop --release` 重编 `flare_heliopause`，否则导出落盘阶段报 `unrecognized field name 'replicated'`。
7. **单卡 TP1 显存防回归**：`layer_major.py` 必须保留单卡（`world_size == 1` 且未编译）的 `shared_work_buf` 复用，避免 `prefill65536` 预热 768 MiB OOM。
8. **`B12X_MHC_PDL` 导入顺序导致 `MHC compiler code-generation snapshot differs`**：`v0.5.2` 在 `ops.py` 导入期安装 SM110 `split_lagged` 补丁会提前初始化 `b12x.norm.mhc._kernels` 并锁存 `_MHC_PDL`；若导出脚本在 `import xflare_recipes` 之后才设置 `B12X_MHC_PDL=1`，父进程与子编译 worker 的 `_codegen_snapshot()` 将不一致 → 在 `tools/export_ds41_tp.py` 顶部导入 `xflare_recipes` 之前提前设置 `B12X_*` 环境变量并加单测回归锁死。

### 坑 5：双路 NUMA 4+4 冷启动慢 4 倍与内存配比经验

- **启动前清页缓存**：加载 269 GiB XFW1 专家池并 `mbind` 到单路 NUMA 时，如果 Linux 页缓存已被上一次导出/加载占满，跨 NUMA 页回收会让启动时间从 **`~85s` 退化到 `~340s`**。拉起服务前执行 `sync && echo 3 | sudo tee /proc/sys/vm/drop_caches` 即可稳定提速 4 倍。
- **主机 DDR5 预算核算**：双实例各开 `512 GiB ZKV1` + `269 GiB XFW1` + `188.8 GiB Engram` + `4×128 slabs` 锁页缓存，整机常驻约 `2.0 TiB / 2.2 TiB`，仍保留 `~175–185 GiB available` 安全余量；如机器内存为 1 TiB 级，应将单实例 ZKV1 降至 `128–200 GiB` 或将 Engram 切至 `--engram-storage disk`（双 NVMe 前瞻预取）。
- **版本升级显存与吞吐红利**：`v0.5.0+` 单卡常驻模型显存比旧版再省 `700 MiB/卡`（TP4）至 `2.0 GiB/卡`（TP2），内核数下降 `37%–56.5%`；TP2 同口径下纯显存 KV 从 `10.84M → 12.61M`，`1M × C=12` 墙钟解码直接翻倍（`+91.1%`），`wTTFT` 从 `18.35s` 降至 `2.24s`。

---

## 3. 粘滞路由网关（`:8000`）踩坑与加固记录

对应目录：`gateway_console/`（`standalone_4x2_router.py` + `xflare_dual_proxy.py` + `xflare_proxy_keys.py`）。

| # | 线上/审计踩坑点 | 根因与影响 | 已落地修复（含对应回归单测） |
|---|---|---|---|
| 1 | **多模态 `base64` 图片膨胀 `est_tokens`** | 直接按 JSON 字节估算 prompt 长度时，一张 2 MB 图片会被误算成 ~50 万 tokens，错误触发大请求路由保护（`big_warm`） | 估算 token 时剥离 `image_url` data-URI 载荷，仅按文本计长（`test_6`） |
| 2 | **动态系统提示词导致粘滞命中暴跌** | Agent 客户端每轮在 `system` 里注入时间戳/动态工具列表，导致全前缀 hash 失配、对话在 A/B 间来回漂移掉 KV | 增加 `nosys`（去掉 system 后的消息前缀）二级粘滞键回退，并保护首轮短提示不被误粘（`test_7`） |
| 3 | **网关本地 inflight 无法感知后端真实压力** | 仅靠网关自身计数器选节点时，遇到长预填或外部直连流量会导致单边过载或 KV 失衡 | 定时拉取后端 `/metrics` 真实 `active / pending / reclaimable_kv`，做 KV 余量 tie-break 与成本感知溢出 `cost_aware_spill`（`test_8`） |
| 4 | **Keep-Alive 空闲连接被对端关闭误判故障** | HTTP/1.1 长连接复用遇到上游空闲关闭触发 `RemoteDisconnected`，若当作后端错误会误触发摘流 | 拆分统计 `idle_keepalive_resets` 与 `active_client_disconnects`，空闲断连自动无感重连（`test_9`） |
| 5 | **无损滚动升级与故障转移** | 单节点重启或连接失败时需保证不丢流量、不重复打到已挂端口 | 支持 `/admin/drain` 优雅摘流、重试路径 `exclude_ports` 故障转移与 `stale-while-revalidate` 缓存（`test_9` / `test_14`） |
| 6 | **非 ASCII Query 参数导致 `inflight` 泄漏** | 异常 URL 触发 `ValueError` 未走清理分支，反复触发后把可用并发槽位耗干 | 规范异常捕获返回 `HTTP 400` 且在 `finally` 保证归还并发计数（`test_12`） |
| 7 | **鉴权安全、配额与 HTTP 走私加固** | 缺失 `router.key` 时存在 fail-open 风险；缺少 `Content-Length / Transfer-Encoding` 走私、路径穿越及单 Key 配额拦截 | 强制 fail-closed 鉴权、支持 `max_requests` 配额、拦截 HTTP framing smuggling / chunked EOF / path traversal、主 Key (`0600`) 锁定防删 + 多 Key 零重启热加载（`test_5` / `test_13` / `test_15` / `test_18`） |
| 8 | **外网入口绕过 `:8000` 直连后端端口** | 实测通过 `sshd` 隧道直接把流量打到 `:30001/:30002` 时，`:8000` 统计不到真实流量，且外部粘滞策略可能把一波带图请求全压在单侧实例 | 建议所有外部/上层代理统一经 `:8000` 接入，获得完整的前缀粘滞、KV 感知负载均衡、多 Key 管控与统一遥测 |

---

## 4. WebUI 运维控制台（`:8100`）踩坑与安全加固

对应目录：`gateway_console/`（`xflare_ops_console.py` / `_ui.py` / `_cards.py`）。

1. **KV 统计口子校准**：Helios 的 `flare_snapshot_backing_pages` 单位是 page（128 tokens/page），需乘以 `128` 换算后计入集群 KV 视图（`test_10`）。
2. **默认安全边界收紧（`v0.5.2`）**：默认仅监听 `127.0.0.1:8100`（通过本地 SSH 隧道访问），`start_console.sh` 默认 `XFLARE_CONSOLE_NO_AUTH=0` 强制开启鉴权码（`xfc_*` + `HttpOnly; SameSite=Strict` Cookie + 防爆破）；增加 DNS Rebinding `Host` 白名单校验、CSRF 来源检查与请求体上限（`test_16`）。
3. **前端 XSS 加固**：修复 `esc()` 对单引号 `'` 的转义并彻底移除 HTML 内联 `onclick` 属性（`test_17`）。
4. **零打断运维铁律**：`start_console.sh` 重启控制台只重建 `xflare_console` 会话，**绝不触碰**运行中的 `xf_4x2_a / xf_4x2_b` 与 `xf_router_8000`。

---

## 5. 上线与排障速查清单

- **导出前**：`unset PYTORCH_CUDA_ALLOC_CONF`；多模态业务务必设置 `--image-concurrency 24`（或与 `--max-concurrency` 1:1 对齐）；校验 `python3 tools/check_upstream.py --strict --cargo-check` 全绿。
- **起服前**：`sync && echo 3 | sudo tee /proc/sys/vm/drop_caches`；确认双实例分别绑定 `XFLARE_NUMA_NODE=0/1` 与 `XFLARE_HOST_NUMA_MASK=0x1/0x2`。
- **线上巡检关键指标**：
  - 稳定性：`flare_requests_finished_total{finish_reason="error"} == 0`，`[xflare-stage-dma chunk]` `aborts=0`；
  - 队列与图槽：`flare_pending_requests` 在 `active < 24` 时不应持续大于 0；若出现 `vision` 停滞与 `pending` 堆积，立即核对 Core 的 `feature_slots` 与 `xflare-serve` 是否包含提前归还补丁；
  - 换槽健康：`[xflare-stage-dma chunk]` 关注 `miss=`、`patched=`、`miss_repack=`；
  - 网关健康：`GET http://127.0.0.1:8000/health` 确认 `backend_label` 为 `2/2`、`upstream_errors == 0`。
