# XFlare 工程开发交接（2026-12-06 v2.4.1 终极无限制多模态单卡旗舰交付版）

> **当前状态**：**v2.4 十小时交替调优与 CUPTI 剖析（Rounds 1–6）+ v2.4.1 原生多模态 Vision 视觉升级 + 启动静默热身已全部闭环验收并上线交付**！  
> **交付定位**：XFlare 专注交付唯一终极无限制多模态旗舰档 **`v24-r5-s59-lm64k-vl`**（**`DeepSeek-V4.1-Flash-1017-Uncensored`**，`S=59` + 原生 Vision + 静默热身，WebUI 仅保留单卡 **`XFLARE-DS41-U`**），官方版本继续由 XTier 承载；二者共享 100% 比特一致的 `268.95 GiB` 四盘条带化 `XFW1` 专家池与双傲腾 P5800X `188.8 GiB` Engram 表。  
> **GitHub 公开仓库**：`https://github.com/a775828b-dot/xflare`（本地镜像 `D:\claude_a\xflare`、服务器工作区 `/data/fast/workspaces/xflare`，三端同步一致）。  
> **严格隔离声明**：`/data/fast/workspaces/xtier`（`git status` 100% clean）、`/data/fast/workspaces/xtier-dev/env` 及上游 `hyperflare-inference` / `hyperflare-recipes` **零修改**；4× Samsung 9100 PRO 严格保持 **`49% / 49% / 49% / 49%`** 均衡；`HugePages_Total == 0`。

---

## 零、一页速览：关键路径、默认配置与红线规范

| 项目 | 位置 / 实测值 |
|---|---|
| **服务器代码仓库** | `/data/fast/workspaces/xflare`（与 `origin/main` 同步） |
| **独立工具链与 Core 根目录** | `/data/fast/nvme1/xflare-env`（CUDA 13.2.86 + Rust 1.94 + `uv` venv + `core-cache`；**剩余 `339 GiB`（`64%`）**，仅保留唯一多模态终极 Core） |
| **唯一现役终极 Core** | `/data/fast/nvme1/xflare-env/cores/v24-r5-s59-lm64k-vl`（`S=59` · **原生 DeepSeek-V4.1 Vision** `image_concurrency=2` · 64K LM · `71` 静态图 / `4,947` 核 · `max_active=4` · `512K` 上下文 · **`2,184,448` 显存 KV（`517` 快照槽）+ `8 GiB` Host KV（`~9.3M` 总池）** · `B=4` 无损 Recall · 双傲腾 Engram 只读直挂） |
| **纯 Rust 生产二进制** | `/data/fast/nvme1/xflare-env/target/release/xflare-serve`（含 Helios Native `CUcontext`、**启动静默自热身 `run_boot_warmup()`**、`--no-warmup` 开关、Phase B L1 栈累加 CPU 核、Socket-0 12-slab 57.57 GB/s `StageDmaEngine` 与 `DynamicHotSwapper v2` 滞回稳态参数） |
| **四盘条带化专家池（`XFW1`）** | `/data/fast/cold{1..4}/xflare-pools/DeepSeek-V4.1-Flash-1017/`（`268.95 GiB`，**官方与无限制版 100% 共用**，4×9100 PRO 严格 `49%` 均衡） |
| **双盘傲腾 Engram 表（原位只读）** | `/data/fast/p5800x1/xflare-engram/engram-0-weights.safetensors`（`98.3 GB`，52%）与 `/data/fast/p5800x2/xflare-engram/engram-1-weights.safetensors`（`98.3 GB`，53%）；通过 `scripts/bind-engram-optane.sh` 只读 bind-mount |
| **生产启动封装脚本** | `/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh`（默认 `v24-r5-s59-lm64k-vl`、`HOT_SLOTS=59`、`DYN_SWAPS=8`、`PRESTASH_K=6`、`HOST_KV_GIB=8`、`ENGRAM_WORKERS=0`、默认 `adaptive_alpha=1.0`、自动校验傲腾绑定、`drop_caches=3`、`ulimit -c 0`） |
| **WebUI 启动台私有插件** | `/data/fast/workspaces/qwen-runtime/xflare_console_models.py`（仅注册单卡 **`XFLARE-DS41-U`**，`order=29`，显式隐藏 `xflare_ds41`；端口 `:39504`，对外模型名 `DeepSeek-V4.1-Flash-1017`，接入 `:8000` Usage Proxy 多模态图文直通与 `xtier-dev.scope`；原 `xtier_launcher.py` 备份于 `xtier_launcher.py.bak-before-xflare-20261205`） |
| **内存与故障安全策略** | **严禁设置静态 `nr_hugepages`**（`HugePages_Total == 0`）；统一 `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE`（100% 2 MiB THP），WebUI 停机 **`4.52 s`** 内全清零（`GPU = 2 MiB`、`MemAvailable = 369.6 GiB`） |

### 六条不可突破的工程与运维红线
1. **绝不修改 `/data/fast/workspaces/xtier` 或 `/data/fast/workspaces/xtier-dev/env`**（WebUI 仅通过私有插件接入）。
2. **绝不向无 DRAM 缓存的 HP FX700 写大文件**（`/`、`/data/fast/ds41`、`/data/video`）；**4× Samsung 9100 PRO（`cold1..4`）必须保持均衡（当前全盘 49%）**。
3. **Ignition 离线导出前必须 `unset PYTORCH_CUDA_ALLOC_CONF` 且先执行 `scripts/bind-engram-optane.sh --preseed-cache`**，导出完成后立即执行 `--bind <CORE> && --gc-cache`。
4. **删除任何 Core 目录前，必须先 `sudo -n umount` 其 `weights/engram-{0,1}-weights.safetensors` 只读绑定并 `findmnt` 确认已卸载**。
5. **Helios Host-RAM 二级 KV 严禁在本机超过 `--host-kv-gib 8.0`**（上游 `cuMemCreate(HOST_NUMA=0)` 硬锁 Node 0 `48.01 GiB`，`8.0 GiB` + `MPOL_INTERLEAVE 0xFE` 是精确无抖动上限）。
6. **严禁将内网主机 IP 或凭据写入任何代码、脚本或文档仓库**。

---

## 一、v2.4 十小时交替调优与 CUPTI 剖析完整记录（Rounds 1–6）

| 轮次 | 核心优化与 Bug 修复 | CUPTI 剖析与关键实测结论 |
|---|---|---|
| **Round 1** | 导出 `v24-r1-s60-lm64k-t32`（`S=60` / 64K LM / `tile=32` / 40L 种子），零拷贝 `layer_major` 消除 `norm_all` | 确立单卡 `S=60` 黄金容量（实测每热槽占 `717 MiB`，40 层总计 `43.0 GiB`，`S=60` 为兼顾 `> 2.75M` 显存 KV 的最优导出上限） |
| **Round 2** | **【关键 Bug 修复】Helios Native `CUcontext` 统一绑定**（`ExecutionManifest.context` + 启动期急切初始化） | 彻底根除 Blackwell SM120 双上下文 **`1.036 ms` TSG 切分停顿**与 CUPTI 采集死锁；`Stage-DMA` 带宽由 `28.95 → 57.54 GB/s` 满速拉直；基线达 `64K 9,923–10,014 tok/s`、`256K 9,795.3 tok/s`、`c=4 169.7–176.8 tok/s` |
| **Round 3** | `dispatch_v5` + `uint4` 合并写 + `active_tok_mask (flags=3)`；`DynamicHotSwapper` Socket-0 `MPOL_INTERLEAVE(0x0F)` 重排（`407 → 214 µs`，`-47%`）；`B=4` 独立解码子环 Context Recall；精简冗余 `49152` 图（`68 → 66`）；蛇形均衡 `10×32` GPU 冷槽 | CUPTI 剖析证实：禁用 Engram 预读会引入 `+4.26 s` 傲腾停顿（立即恢复）、单调 Zipf 冷槽会导致 `+290 ms` Jensen 负载不均（改用蛇形均衡）；`Recall c=4` 并发飙至 `204–235.5 tok/s` |
| **Round 4** | **Phase B L1 局部栈累加器**（`crates/xflare-cpu/src/lib.rs`，单测 `0 / 61,440` 比特差异）+ `--cpushare-prefill` Go/No-Go 实测 | 推动同域 `c=4` 升至 `189.88 tok/s`、`c=1` 峰值 `116.83`；实测证明 CPU-Share Prefill 单层 `220.6 ms` 远慢于 57.5 GB/s GPU Stage-DMA（`11.5 ms`），科学放弃并改为惰性初始化（省 `1.28 GiB` 闲置锁页内存） |
| **Round 5** | **【核心突破】`452×` 提速向量化 Engram 信箱核 `hybrid_fast_copy_requests`**（标准 CUDA Graph Kernel 规避 `heliopause` `mapped_host` memcpy 拒绝，`0.261 ms @ 48.15 GB/s` vs Triton `111.66 ms`）+ `hybrid_sparse_add`（`__ldg`, `blk=128`, `25.0 µs`）+ `embedding→routed_flat` 零显存别名；**锁定导出终极 Core `v24-r5-s60-lm64k`** | CUPTI 剖析确认：`hybrid_fast_copy_requests` 20 次总耗时从 `502 ms` 降至 **`3.55 ms`（`-498.5 ms`，占 `0.01%`）**，`hybrid_stage_wait` 达 PCIe 5.0 物理线速 **`93.4%`**，`BUSY_RATIO = 98.3%–98.8%`；**`64K`（`10,041–10,171 tok/s`）与 `256K`（`10,128.0 tok/s`）双双实测破万**，`480K` 压至 **`51.43 s`（`9,332.3 tok/s`）** |
| **Round 6 + 终验收调优** | `DynamicHotSwapper v2`（Tile-10 全部 28 备用槽同层多换槽 + `gpu_timeouts` 显式遥测计数）+ 正交 A/B 定位四域混合提示滞回最优解 | 实测否决 Zen 4 `_mm_prefetch`（饱和 Load-AGU 反慢 `+35–40 µs`）；定位过激换槽（`ds=20`）与 `--engram-workers 1`、`alpha=1.35` 在四域混合提示上的层间 DMA 溢流与接收率回落；固化 **`ds=8` + `ratio=1.35 / bias=1.0 / cooldown=4 / budget=2400 µs` + `engram-workers=auto` + `alpha=1.0`**，实现全套终验收 **`48,656` 次换槽 `0` 中断、`0` 超时** |

| **v2.4.1 多模态 + 静默热身** | **【生产问题根治】**（1）接入原生 DeepSeek-V4.1 Vision（`--vision --image-concurrency 2`）解决图片请求 `HTTP 400`；（2）`xflare-serve` 启动前静默热身 `run_boot_warmup()`（直连 `:39504` 绕过 `:8000`，消除冷启首条短提示 `3.93 s` 尖峰）；（3）**CUPTI 抓出并根治 `--autotune-effort off` + `--mla-compute-mode auto` 触发的 `UnifiedPrefillMGKernel` `3.13×` FP8 慢核陷阱（`2,853 → 8,939 µs`）** | 全调优导出 **`v24-r5-s59-lm64k-vl`**（`S=59`、`--autotune-effort default --mla-compute-mode bf16 --kv-pages 128 --snapshot-budget-mib 48 --headroom-mib 64`）：`S=60 + Vision` 仅差 `15 MiB` 捕获显存，`S=59` 保留 `98.3%` 热槽与 `2.18M` 显存 KV；实测首条短请求 TTFT 降至 **`0.205–0.214 s`**，短图与 `15.5K` 长上下文图文 100% PASS，**`256K` 冷预填 `10,249.6 tok/s`（`24.99 s`）反创新高**，同域 `c=4` 达 **`206.07 tok/s`**，已安全退役旧文本 Core `v24-r5-s60-lm64k` |

### 已证伪 / 科学放弃的优化路径与避坑红线（后续切勿重复踩坑）
- **导出 Core 时绝不可漏传 `--autotune-effort default`**（与 `--mla-compute-mode auto` 组合会退回未调优 `v41_compute_mode=fp8`，令 `UnifiedPrefillMGKernel` 暴慢 `3.13×`；务必使用 `--autotune-effort default --mla-compute-mode bf16`）
- `--cpushare-prefill`（CPU 单层 `220.6 ms` vs GPU Stage-DMA `11.5 ms`）
- 禁用 Engram lookahead 预读（导致 `+4.26 s` 傲腾停顿）
- Zen 4 软件 `_mm_prefetch`（挤占饱和 Load-AGU，反增 `+35–40 µs/层`）
- `XFLARE_HOST_NUMA_MASK=0x0e`（慢于全 7 节点 `0xfe` 约 `1.3%`）
- `hybrid_sparse_add` `blk=320`（`38.8 µs`，`blk=128` 最快仅 `25.0 µs`）
- 通用生产配置中强行覆写 `--adaptive-alpha 1.35` 或 `--engram-workers 1`（降低四域混合提示投机接收率并串行化傲腾随机读）

---

## 二、v2.4.1 最终全量实测验收成绩（`2026-12-06`）

| 验收项 | 实测结果 | 证据文件（`bench/results/`） |
|---|---|---|
| **冷启动 / 静默热身 / 显存与二级 KV** | **`29.28 s`**（含 `0.19 s` 静默自热身，WebUI 热切 `42.65 s`）；冷启首条短请求 TTFT **`0.205–0.214 s`**（较 `3.93 s` 快 `18.4×`）；**`2,184,448`（`2.18M`）显存 KV（`517` 共享快照槽）+ `8 GiB` Host KV（`~9.3M` 总池）**，`ctx=helios-native` | `v24-s59-vl-final-20261206.json`, `v24-webui-proxy-e2e-20261206.json` |
| **原生多模态视觉（短图 + `15.5K` 长上下文）** | 短图红/蓝 PNG：**`HTTP 200`、`0.512–0.527 s` TTFT、`101.5 tok/s`**，准确识别；**`15,506` tok 长上下文绿/黄 PNG（`LayerMajorPreparedDecoder`）**：**`HTTP 200`、`3.69 s` TTFT**，准确识别 | `v24-s59-vl-final-20261206.json`, `v24-webui-proxy-e2e-20261206.json` |
| **三语料 `53,235` tok NLL 门禁** | 全语料 **`NLL = 1.20398`（`PPL = 3.3334`）**，`docs=1.18072 / agent=1.09725 / zh=1.98391`；相对官方 `bf16`（`1.19944`）**`ΔNLL = +0.004545 ≤ 0.005`（PASS）** | `v24-r5-precision-nll-53k.json` |
| **冷预填 + `3/3` NIAH** | `64K` **`10,154.6 tok/s`**（`5.963 s`）；`256K` **`10,249.6 tok/s`**（`24.992 s`，创历史新高）；`480K` **`9,032.2 tok/s`（`52.756 s`）**；**`3/3` NIAH 100% 精确召回** | `v24-s59-vl-final-20261206.json` |
| **`256K` 多轮前缀缓存 TTFT** | 命中 **`256,157 / 256,191`（`99.99%`）**，TTFT **`0.256 s`**（较 XTier `2.24 s` 快 `8.8×`），复核 NIAH PASS | `v24-s59-vl-final-20261206.json` |
| **Decode（多域 CI / 同域 / Recall）** | 四域 `5×1024` CI `c=1` **`94.94 ± 9.76`**（峰 **`107.43`**）、`c=4` **`177.14 ± 5.01`**（峰 `183.65`）；同域 `c=4` **`206.07 tok/s`**（墙钟 `205.94`）；Context Recall `c=1` **`142.21`** / `c=4` 稳态 `199.0`（各路之和 **`246.87 tok/s`**） | `v24-s59-vl-decode-ci-20261206.json`, `v24-s59-vl-final-20261206.json` |
| **长稳健康度** | `47,432` 次换槽 **`0` 中断、`0` 超时**（GPU 命中 `71.8%`）；`Stage-DMA` 跨层预读 **`99.8%`（`4,613/4,620`）**，带宽 `57.57 GB/s` | `v24-s59-vl-final-20261206.json` |
| **WebUI `:8090` + `:8000` 图文 E2E** | 官方 `XFLARE-DS41` 已隐藏、单卡 `XFLARE-DS41-U` 拉起 `42.65 s`、`:8000` 数学（首条 `205.1 ms`）+ 复述 + **真实 PNG 看图（`512.2 ms`）全 `PASS`**、停机 **`4.52 s`** 全清零（`GPU=2 MiB`、`HugePages=0`、`MemAvailable=369.6 GiB`、`xtier` 零改动） | `v24-webui-proxy-e2e-20261206.json` |

---

## 三、全程硬件温度与功耗峰值记录（`v24-thermals-peak-20261206.json`）

| 传感器 | 全程峰值 | 出现时间（`+08:00`） | 空闲回落参考 |
|---|---:|---|---:|
| **GPU 温度 / 风扇 / 功耗** | **`89.0°C` / `73%` / `310.15 W`** | `13:35:42` / `13:36:52` / `13:35:33` | `51.0°C / 30% / 17.7 W` |
| **CPU0 Tctl / BMC** | **`78.6°C` / `78.0°C`** | `14:01:19` / `13:54:20` | `59.5°C` |
| **CPU1 Tctl / BMC** | **`60.4°C` / `60.0°C`** | `14:00:46` / `14:00:48` | `46.1°C` |
| **DDR5 内存（全局 / G0..G3）** | **`65.0°C`**（`64 / 65 / 37 / 41°C`） | `13:54:09` | `54 / 54 / 33 / 37°C` |
| **VRM（P0 / P1 / DIMMG0..3）** | **`70 / 68°C`** · `65 / 60 / 49 / 68°C` | `13:53:58` – `14:02:18` | `60 / 58°C` |
| **NVMe SSD 最高温** | **`73.8°C`**（`--preseed-cache` 183 GiB 连写） | `14:05:32` | `51.9°C` |

---

## 四、日常运维、验收与应急回滚命令速查

### 1. WebUI `:8090` + `:8000` 全链路回归验收
```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
python3 -u /data/fast/workspaces/xflare/tools/p5_webui_verify.py
```

### 2. 纯 Rust 引擎测试与重编
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo test --release -p xflare-cpu --manifest-path /data/fast/workspaces/xflare/Cargo.toml
cargo build --release --manifest-path /data/fast/workspaces/xflare/crates/xflare-runtime/Cargo.toml
```

### 3. 更新 WebUI 单卡配置 / 应急一键回滚隐藏 XFlare
```bash
# 更新卡片
cp /data/fast/workspaces/xflare/deploy/xflare_console_models.py /data/fast/workspaces/qwen-runtime/xflare_console_models.py
systemctl --user restart qwen-webui.service

# 应急一键回滚（彻底隐藏 XFlare 卡片，恢复原始启动台）
cp /data/fast/workspaces/qwen-runtime/xtier_launcher.py.bak-before-xflare-20261205 /data/fast/workspaces/qwen-runtime/xtier_launcher.py
systemctl --user restart qwen-webui.service
```

> **运维副作用说明**：`scripts/run-xflare-ds41.sh` 启动前会执行 `sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` 以保障 `268.95 GiB` `XFW1` 100% 命中 2 MiB THP。该操作会清空宿主机 Linux 页缓存，在单机单模型互斥部署下安全可控。
