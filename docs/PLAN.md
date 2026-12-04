# XFlare 分阶段计划执行表与物理速度门禁（v0.4 · 复审闭环版）

> 目标机型：单卡 Blackwell 推理主机（1× RTX PRO 5000 72 GB SM120 + 2× `AMD Eng Sample 100-000000897-03` 32C Zen 4 NPS4 377 GiB DDR5-4800 + 4× 9100 PRO + 2× 傲腾 P5800X）
> 首发模型：`DeepSeek-V4.1-Flash-1017`（官方版与无限制版共用同一份编译图 Core；KV 唯一锁定 HyperFlare 原生 `890 B/tok`）
> 上游基线：`NVIDIA/hyperflare-inference@f705086+` 与 `local-inference-lab/hyperflare-recipes@d248db6+`。

---

## 一、复审关键闭环说明（v0.4 修订项）

### 1. 【最高优前置 Go/No-Go】`T0.6a`：打通 SM120 单卡（TP1）导出路径
- **源码实况**：上游 `recipes/deepseek41/bootstrap.py:280-285` 当前仅对 `sm103` 开放 `worlds=(1,)`（而 `_prepare_reference_rank` 在 `:601` 强绑算力 `(10, 3)` 及 `sm103_*` 专有算子族，SM120 无法使用）；标准 SM120 `b12x` `prepare_rank`（`:1264`）默认限制 `worlds=(2, 3, 4, 6)`。
- **技术路线（锁定方案 A）**：绝不移植 `sm103_*` 内核；在 `XFlare` 独立 `recipes/deepseek41/` 配方中，直接复用标准 SM120 `b12x` `prepare_rank` 主干（`weights.py` 已有 `shard.world_size > 1` 守卫，`TensorParallelShard(0, 1)` 天然不切分 `I=2304` 与词表），将集合通信置 `None` 并把路由专家层替换为 `XFlare` 的 `HybridRoutedExperts` 占位/混合算子。
- **门禁排期**：单列 **`T0.6a`（3–5 天）作为整个项目的硬性 Go/No-Go 门禁**；`T0.0–T0.5` 与 `T0.8` 不依赖单卡导出可立即并行推进，但 **`T0.6a` 未跑通前严禁进入 `T0.7` 与 Phase 1**。

### 2. 计入固定开销与路由计算开销的 Decode 成本模型
根据同机 XTier 实测方程 $T_{\text{cpu}} = t_{\text{fixed}} + t_{\text{mem}} \cdot E + t_{\text{route}} \cdot R$（现役 $t_{\text{fixed}}=32.7\,\mu\text{s}$，$t_{\text{mem}}=30.06\,\mu\text{s}$，每条路由计算 $t_{\text{route}}=5.88\,\mu\text{s} \approx 70.8\text{ MFLOP @ 12 TFLOPS}$，已贴近双路 BF16 计算峰值）：
- 专家即便命中 L3（访存降至 `~8.8 µs`/专家），仍需支付 `5.88 µs/路由` 的计算开销（必须与访存流水重叠）。
- **物理校准目标**：
  - **Phase 1（平衡分配、无 L3 预装）**：MoE `~288 µs/层` → 整步 **`22.9–24.0 ms`**，`agent_bench` **`199–208 tok/s`**，`speed4` `bs=1` **`145–152 tok/s`**。
  - **Phase 2（L3 预装 `5–6` 专家 + 压低固定开销）**：若固定开销维持 `32.7 µs` 则整步 `21.2–22.2 ms`；若自旋信箱将 CPU/GPU 每层固定开销压至 `≤ 10 / 15 µs`（写入 `T0.3/T0.5` 拆项门禁）则整步 **`20.3–21.3 ms`**。因此将 Phase 2 门禁务实定为 **`20.5–22.0 ms/步`（`agent_bench` `215–232 tok/s`，冲刺 `20.3 ms / 234 tok/s`；`speed4` `bs=1` `158–169 tok/s`）**。
  - **Phase 4 多并发**：`bs=2` 下调至 **`230–250 tok/s`**，`bs=4` 保持 **`300–335 tok/s`**。
- **500K–520K 长文 Decode 双口径区分**：`xtier` `README.md:165` 的 `29.41 ms/步` 为单提示无 Recall 满宽验证，而 `docs/benchmarks.md:28` 的 `19.4–19.5 ms/步` 为 `agent_bench` 384K/500K 含 Recall 与变长缩档稳态。`T0.0` 将分别实测冻结这两种口径，要求 XFlare 在同口径下均严格快于 `v0.1.15`。

### 3. 逐 NUMA 节点内存放置与 Prefill PCIe 带宽账
- **腾空 Node 0，留足 `MemAvailable ≈ 51 GiB`**：
  - Selene DRAM 二级 KV 池定为 **`36.0 GiB`**（承载 `~4,340 万 token`），Engram 热行缓存定为 **`6.0 GiB`**，二者仅绑定在 **Node `1..7`**（每节点 `6.0 GiB`，**Node 0 占 `0 GiB`**）；
  - `128K` 超块的 `5.0 GiB` BF16 `mHC` 锁页残差环均摊在 **同插槽 Socket 0 的 Node `1..3`**（每节点 `1.67 GiB`，直通同一颗 IOD 的 PCIe 5.0 根复合体，不跨双路 UPI，且不挤占 Node 0）；
  - **Node 0（`46.9 GiB` 总量）** 仅放专家分片 `0`（`33.62 GiB`）+ 信箱/中转（`0.60 GiB`）+ 词表/预测器（`0.20 GiB`）= `34.42 GiB`，**常留 `~12.5 GiB` 空闲**给内核与 NVIDIA 驱动页表；整机总预算 `~318 GiB`，扣系统 `~8 GiB` 后 **`MemAvailable ≈ 51 GiB`**（高出 `35 GiB` 安全线 `16 GiB`、高出 `20 GiB` `mem_guard.sh` 强杀线 `31 GiB`）。
- **Prefill PCIe 5.0 全双工带宽预算**：
  - 每个 `128K` 超块经主机→GPU（H2D）方向需传：未常驻专家（`~328 个 × 40 层 × 17.93 MiB ≈ 230 GiB`）+ 40 层残差换入（`40 × 5.0 GiB = 200 GiB`）= **`430 GiB`（`461.7 GB`）**（另 `200 GiB` 残差写回走独立的 GPU→主机 D2H 全双工通道）。
  - 按实测 `57.5 GB/s` H2D 峰值计，PCIe 传输底线约 **`8.0 s`（理论上限 `~16.3K tok/s`）**。目标 `10.8K–12.5K tok/s` 占用 H2D 带宽约 **`66%–77%`**，留有 `23%–34%` 带宽余量供 Engram、KV 与 `40 ms` 粒度 Decode 穿插共享（在 `T3.2/T3.3` 专项实测链路利用率与穿插损耗）。
- **CPU 侧预测器三项防呆（`T0.8 / T2.1 / T2.2`）**：
  1. **输入严格一致**：`T0.8` 离线回放强制使用信箱实际拿到的 **block-32 `MXFP8` 量化后再展开的 MoE 输入 `x`**（非 GPU 侧未量化 BF16 隐藏态）实测 CPU 未命中专家集合召回率；
  2. **满宽计时**：`T2.1` 的 `≤ 20 µs/层` 硬门禁按满验证宽度 **`T = 6..8` token** 计量；
  3. **Zen 4 Victim L3 防冲刷**：对未命中冷专家采用 non-temporal 流式读取（`_mm512_stream_load_si512`）或 `resctrl` L3 CAT 路隔离，防止流式专家冲刷常驻 L3 的预测器共享权重。

---

## 二、执行顺序总览

| 批次 | 任务编号 | 依赖与准则 |
|---|---|---|
| **第一批（可立即并行）** | `T0.0`、`T0.1`、`T0.2`、`T0.3`、`T0.4`、`T0.5`、`T0.8` | 全部为基线冻结、独立环境与微基准回放，不依赖单卡导出 |
| **第二批（硬性 Go/No-Go 门禁）** | **`T0.6a`（SM120 单卡 TP1 导出可行性 Spike，3–5 天）** | **未通过前绝不进入 `T0.7` 与 Phase 1** |
| **第三批（定容与主体开发）** | `T0.6`、`T0.7` → `Phase 1` → `Phase 2` → `Phase 3` → `Phase 4` → `Phase 5` | 由 `T0.7` 实测显存账最终敲定常驻热槽数 |

---

## 三、Phase 0 → Phase 5 完整计划执行表

| 编号 | 阶段与任务名称 | 核心交付内容 | 验收与速度硬门禁（Go / No-Go） | 预计工期 | 状态 |
|---|---|---|---|---|---|
| **T0.0** | **全口径基线复跑与 JSON 冻结** | 用 `low_cpu.sh` 在现役 XTier `v0.1.15`（4×9100 PRO）上实测冻结：`speed4`（1/2/4 路）、`agent_bench`、**520K 双口径 Decode（单提示无 Recall 满宽 vs `agent_bench` 含 Recall 稳态）**、227K/64K 注入最大停顿与冷启动秒数 | 全部对照基线产出 `v0.1.15` 实测 JSON，彻底消除跨版本口径歧义 | 0.5–1 天 | 待启动 |
| **T0.1** | **独立 CUDA 13 + Rust 环境** | 在 `/data/fast/nvme1/xflare-env` 独立安装 CUDA 13.0 Toolkit（支持 `sm_120`）、Rust 1.89+、`protoc`、`liburing-dev` 与 `uv`，拉取最新 `hyperflare-inference` 与 `hyperflare-recipes` 并锁定 SHA | `nvcc -arch=sm_120`、`cargo check` 与 `ignition` 导入全绿；`xtier-dev` 零触碰 | 1 天 | 待启动 |
| **T0.2** | **逐节点内存与强杀回收基准** | 按逐 NUMA 节点预算在满页缓存实况下对比「外部 `systemd` 清零 `nr_hugepages`」与「`MADV_HUGEPAGE + MADV_POPULATE_WRITE`」的分配耗时与 `kill -9` 回收 | **Node 0 剩余 `≥ 4 GiB`**、整机 `MemAvailable ≥ 48 GiB`；`kill -9` 后 `<1 s` 过 `230,000 MiB` 检查 | 1 天 | 待启动 |
| **T0.3** | **Rust 8-CCD 拆项耗时与重叠基准** | 实现 `[32B gate \| 32B up]` 单流交织、`Gate/Up (I/8) → 跨路 110 KiB 栅栏 → Down (H/8)` 两段 AVX-512 核，拆项实测固定开销、访存开销与路由计算重叠度 | ① 每层固定+栅栏开销 **`≤ 10 µs`**；② 冷 DDR5 访存与计算重叠后 **`≥ 650 GB/s`（`≤ 29 µs`/专家）** | 2–3 天 | 待启动 |
| **T0.4** | **Zen4 L3 预装与防冲刷基准** | 模拟 `180 µs` 闲窗流式预读 `5–6` 个专家入 8×CCD L3，结合 non-temporal / L3 隔离防止冲刷预测器权重，按实际路由数测 L3 热态耗时 | `180 µs` 完成 `5–6` 专家预装；L3 热态 `6` 专家 + `12` 路由总耗时 **`≤ 95 µs`**，预测器 L3 常驻不退化 | 2 天 | 待启动 |
| **T0.5** | **Node 0 图内信箱与超时自愈基准** | 静态 CUDA Graph 内 `dispatch → 8-CCD 汇聚 → combine` 往返压测，注入 CPU 挂死验证 `globaltimer` 硬件超时退出与重置 | 空载往返（GPU+CPU 固定开销）**`≤ 8 µs`**；故障注入优雅超时返回，零锁死上下文 | 1.5 天 | 待启动 |
| **T0.8** | **跨层预测器真实量化输入回放** | 用生产路由轨迹与 **信箱同款 block-32 `MXFP8` 量化后展开的 `x`** 离线回放 `deepseek41` `ShadowRecurDepthAttn`，评估扣除热槽后的 **CPU 未命中专家集合召回率** | CPU 未命中集合召回率 **`≥ 75%`** 则进 `T2.1`；否则改用轻量路由外推 | 1 天 | 待启动 |
| **T0.6a** | **【硬门禁】SM120 单卡导出可行性 Spike** | 在 `recipes/deepseek41/` 基于标准 SM120 `b12x` `prepare_rank`（非 SM103 路径）解锁 `world_size=1`：验证单卡无集合通信、`ModelWeights.load(0/1)`、混合路由专家占位与 `DSpark` 图捕获 + `Helios` 加载 | **项目级 Go/No-Go**：成功在 PRO 5000 上导出并由 `Helios` 加载跑通单卡 `b12x` 骨架图 | **3–5 天** | 待启动 |
| **T0.6** | **完善 `deepseek41` TP1 混合配方** | 在 `T0.6a` 骨架上完整接入 `890 B/tok` 1M KV、`host_embed_tokens`、Engram 表绑定与完整投机/预填图目录声明 | 全图目录在 `Ignition` 编译期 0 拒绝通过 | 2 天 | 待启动 |
| **T0.7** | **TP1 精确显存账与热槽定容** | 从 `T0.6` 导出 `memory_report` 读取精确 `kv_bytes / operator_scratch_bytes / graph_bytes`，锁定常驻热槽数（预计 `56–66`）与 Prefill VMM 借槽数 | 峰值显存严控 `≤ 70.2 GiB`（留 `≥ 1 GiB` 驱动余量），产出逐字节显存账单 | 1 天 | 待启动 |
| **T1.1** | **四盘条带化双版本权重打包器** | 为 `cold1..4` 官方版/无限制版生成 `b12x` 原生 `MXFP4` 热槽源与 4×9100 PRO 条带 8-NUMA 单流交织包 + `POSIX_FADV_DONTNEED` + `RLIMIT_CORE=0` | 269 GiB 专家冷读入内存 **`< 8 s`**；官方版与无限制版共享同一份图 Core | 3 天 | 待启动 |
| **T1.2** | **SM120 `hybrid_moe_dispatch` 算子** | 对齐 `b12x` 的 block-32 `MXFP8` 激活量化、热槽查表、**命中专家双向主动溢出**与 Node 0 门铃 | 切分逻辑单测 100% 精确，单层 dispatch `< 6 µs` | 4 天 | 待启动 |
| **T1.3** | **SM120 原地 `b12x` 热槽执行核** | 免 `gather` 搬运，直接按 `slot_table` 原地读取定长 `17.93 MiB` 原生 `b12x` MXFP4 热槽，与共享专家并发重叠 | 与上游 `b12x` 参考核输出逐位一致（`torch.equal`），省去每层 `113 MB/tok` 搬运 | 3–4 天 | 待启动 |
| **T1.4** | **SM120 带超时 `hybrid_moe_combine`** | 带硬件超时自旋验 `done_seq`、零拷贝读取 8 节点互不重叠 `640×8` 列输出并融合 `mHC` | 8 节点无原子锁写回，单层合并核 `< 5 µs` | 2–3 天 | 待启动 |
| **T1.5** | **`Helios` `HostExpertAttachment` 薄接入** | `<300` 行挂载 Node 0 信箱、`DEVICE_POOL` 与常驻自旋线程池；解锁 `temperature ∈ [1e-6, 1.5]` | 零改动 `format.rs::Node` 枚举，编译出单一 `xflare` 二进制 | 3 天 | 待启动 |
| **T1.6** | **Phase 1 单流 DSpark 闭环验收** | 联调 `890 B/tok` 1M KV、`host_embed_tokens`、`nvfp4` 草稿头 + `fp8` Markov 头 + BF16 主词表头 | 照抄 8 段 `0` 错、`\|ΔNLL\| < 0.002`；`bs=1` **`22.9–24.0 ms/步`（`agent_bench 199–208 tok/s`）** | 3–4 天 | 待启动 |
| **T2.1** | **Rust CPU 侧跨层预测器（满宽计时）** | 移植 `T0.8` 验过的预测器（`48 MiB` 共享层驻 L3），注意力闲窗开头基于 `MXFP8` 展开激活预测下一层候选 | **满验证宽度（`T=6..8`）** 下 CPU 耗时 **`≤ 20 µs/层`**，**GPU 占用 = `0.00 ms`** | 4 天 | 待启动 |
| **T2.2** | **注意力闲窗 `5–6` 专家 L3 预装** | 筛除已在 HBM 热槽中的专家，利用剩余 `~180 µs` 窗口把 `5–6` 个预测未命中专家拉入 8×CCD L3（配防冲刷策略） | 实测整步耗时压入 **`20.5–22.0 ms`**（冲刺 `20.3 ms`） | 3–4 天 | 待启动 |
| **T2.3** | **背包热槽分配与后台异步换槽** | 按 `knapsack.layer_weights` 分配 40 层槽数；独立低优 Copy Engine 异步换入 `17.93 MiB` 原生块 | 换槽与主图 100% 重叠，收敛长尾未命中层波动 | 4 天 | 待启动 |
| **T2.4** | **通用无损 `Recall` + `W=1..8` 图目录** | Rust 侧上下文重复片段检索草稿 + `packed_speculative_depth_shapes` 64 图动态宽度调度 | **`agent_bench` `215–232 tok/s`（冲刺 `234`）**，`speed4` `bs=1` **`158–169 tok/s`**；520K 双口径均严优于 `T0.0` | 4–5 天 | 待启动 |
| **T3.1** | **单层 `8K/16K` 静态 Prefill 图导出** | 集成 SM120 融合 MXFP4 DSA 索引器、`mHC` 原地核、跳过中间块 `L20–39` SWA 重放 | 单块算子精度对齐，配合 VMM 借槽显存峰值 `≤ 70.2 GiB` | 5–6 天 | 待启动 |
| **T3.2** | **Layer-Major + Socket 0 残差环驱动** | `128K` 超块 `5.0 GiB` 残差驻 Node `1..3` 锁页内存并按 `16K` 子块双缓冲换入；每层专家仅上传 1 次 + `CPU_SHARE`，同步实测 PCIe 利用率 | 64K **`10,000–11,500 tok/s`**，256K–520K **`10,800–12,500 tok/s`**（记录 H2D 链路占比） | 6–7 天 | 待启动 |
| **T3.3** | **`(layer, 16K 子块)` 粒度毫秒级抢占** | 每跑完一个 `16K` 单层子块（`~40 ms`）检查活跃 Decode 队列并穿插一帧 Decode，同步测量穿插对 Prefill 吞吐的折损率 | 64K–520K 冷提示注入时活跃 Decode 最大停顿 **`≤ 150–200 ms`**，量化记录 Prefill 折损 | 4–5 天 | 待启动 |
| **T4.1** | **傲腾 Engram 原位零拷贝挂载** | 复用 `engram.rs` `EventWait` 旁路流直读 `p5800x1..2` 现成只读分片 + Node `1..7` `6 GiB` W-TinyLFU 缓存 + 跨块预取 | 0 字节额外占盘，128K/520K 精度与吞吐零退化 | 3–4 天 | 待启动 |
| **T4.2** | **Selene `36GiB` DRAM + 4×NVMe KV 池** | Node `1..7` 二级 DDR5 热前缀池（`~4,340 万 token`）+ `cold1..4` 三级环池，严守整机 `MemAvailable >= 48 GiB` | ~120K 挤出后从 DRAM 恢复 **TTFT `0.12–0.25 s`**（较 NVMe `0.58–0.63 s` 快 `2.5×–5×`） | 3–4 天 | 待启动 |
| **T4.3** | **`B ∈ {1,2,4}` 多并发均衡标定** | 标定 2/4 并发下的主动溢出曲线与验证宽度预算 | `speed4` `bs=2` **`230–250 tok/s`**，`bs=4` **`300–335 tok/s`** | 3 天 | 待启动 |
| **T5.1** | **启动台遥测与 OpenAI/Responses 对齐** | 输出 `xtier/console/core.py` 兼容 6 阶段进度与实时 `Decode/Prefill/cache` 日志，对齐 `:8000` `cached_tokens` | 启动台圆盘、折线、`DECODE`、`接受长度`、`运行请求` 全部原生亮起 | 2 天 | 待启动 |
| **T5.2** | **`qwen-runtime` 启动卡片接入** | 私有层注册 `XFlare` 官方/无限制卡片（`:39504`、`xtier-dev.scope`），挂接外部内存回收守卫与省电联动 | 与全部现有 XTier 卡片/生产 profile 往返互切 10 次零残留、零报错 | 1–2 天 | 待启动 |
| **T5.3** | **生产全维度门禁验收** | 经 `:8000` 通关 `/api-benchmark`、真实 `dsh` 编程闭环、视觉 VLM、Tool Calling、JSON 与 64K–520K NIAH | 全项 PASS 后上线常驻 | 2 天 | 待启动 |
