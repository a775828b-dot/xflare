# 混合 MoE 推理优化方法论（XFlare / DeepSeek-V4.1 & Inkling-2-Small 实战总结）

> 本文沉淀在单卡 Blackwell（71 GiB VRAM）+ 双路 EPYC 9334（64 物理核 / 128 线程、24 通道 DDR5、8-NUMA NPS4）+ PCIe 5.0 NVMe/Optane 异构平台上，系统性优化 **DeepSeek-V4.1-Flash-1017**（40 层纯 MXFP4，`384E/K=6`）与 **Inkling-2-Small**（40 层 NVFP4 + 8 层 MXFP8，`128E/K=8`）所验证的通用第一性原理、硬件拐点实测数据与可复用工程方法论。

---

## 一、核心原则总览：混合推理的四大第一性定律

在「GPU 承载注意力 + 常驻热专家 + 投机草稿，CPU/DDR5 承载冷专家，PCIe 5.0 承载预填流式权重与动态热槽替换，NVMe/Optane 承载冷尾与超大嵌入表」的混合 MoE 架构下，所有无损吞吐提升都服从四条定律：

1. **零硬件空转定律（Decode & Prefill 全链路重叠）**：任何时刻都不让 GPU、CPU、DDR5 内存通道、PCIe 5.0 DMA 引擎或 NVMe/Optane 串行干等；Decode 追求 $T_{\text{gpu\_moe}} \approx T_{\text{cpu\_cold}}$，Prefill 追求 PCIe 5.0 DMA 与 Tensor Core 100% 流水重叠。
2. **内存带宽与 CPU 算力取舍定律（物理核 vs SMT 拐点 + 微架构上限）**：低批量（`M = 1..2`）受 DDR5 带宽与硬件预取流竞争制约，**64 物理核独占（`lanes = 8`）带宽最高（`514 GB/s`）**；高批量（`M ≥ 4`）或高算力密度算子（MXFP8 / L3 命中）受 AVX-512 算力管道制约，**超线程 SMT（`lanes = 14..16`）反超提速**；同时必须敬畏微架构寄存器与硬件预取器硬上限。
3. **热专家命中率与 GPU/CPU 双向平衡定律**：优先将回收显存转化为**单核常驻热槽 `S_base`**，在 GPU 有余力时拉高热命中率并严守步间 DSpark 影子窗口（避免换槽溢流）；若硬件闭环遥测显示 CPU 已频繁提前完工（GPU 成为瓶颈），则停止向过载层堆叠热槽，转而削减 GPU 侧开销或把低收益工作交还给 CPU。
4. **100% 无损精度与零抖动底线**：所有加速必须保证目标模型输出零精度损失（长上下文 53K 三语料 `|ΔNLL| ≤ 0.005`、位精确权重叠加层 SHA-256 校验、长短图视觉与 NIAH 100% 通过、冷预填回退 `≤ 2%`、零静态大页 `HugePages_Total == 0`、停机显存全清零）。

---

## 二、定律一：不让硬件空转（Decode 与 Prefill 并行重叠）

### 2.1 Decode 阶段：多硬件并行与 $T_{\text{gpu}} \approx T_{\text{cpu}}$ 闭环

Decode 单步耗时分解为：
$$T_{\text{step}} = \sum_{l=0}^{L-1} \Big( T_{\text{attn+router}}^{(l)} + \max\!\big(T_{\text{gpu\_moe}}^{(l)},\; T_{\text{cpu\_cold}}^{(l)}\big) + T_{\text{sync}}^{(l)} \Big) + T_{\text{inter\_step}}$$

核心工程机制：
- **单核融合分发 + 多硬件并发执行**：每层通过融合分发核一次性完成路由切分、热槽查表与 Node-0 Mapped-Host 邮箱按铃，随即同时并发执行：
  1. `GPU main_stream`：执行常驻热槽 `base_hot`（`b12x`）；
  2. `GPU aux_stream`（Ignition `ConcurrentSharedExpert`）：并发执行 `shared_experts`；
  3. `8-NUMA 64-Core EPYC CPU`：并发计算冷专家，最终由单核 `hybrid_moe_combine` 完成等待与合并累加。
- **核内硬件闭环遥测（`gpu_wait_cpu` 与 `cpu_early%`）**：
  - 在 `hybrid_moe_combine` GPU 核内直接使用 `%globaltimer` 记录每次到达合流点时 CPU 是否已提前完成（`cpu_early_calls`）及 GPU 实际自旋等待时长（`gpu_wait_ns`），零运行时开销写入 64B `AbortLine` 对齐填充槽：
  - **诊断判据**：
    - `cpu_early%` 低、且 `gpu_wait_cpu` 大（例如 DS4.1 `v2.5` 实测 `gpu_wait_cpu = 235–241 µs, cpu_early = 28–31%`）→ **CPU 侧仍主导约 70% 的层关键路径**，最有效收益来自扩容常驻热槽、优化换槽策略与压榨 CPU 单层尾延迟；
    - `cpu_early% > 50%` 且 `gpu_wait_cpu → 0` → **GPU 侧成为关键路径**，此时盲目扩大热槽或加压 GPU 流反而会拖慢整体步耗，应减少 GPU 侧计算负担或把部分冷尾工作留在 CPU。
- **消除隐性跨硬件停顿**：
  - **单 `CUcontext` 统一绑定**：所有异步 DMA 流通过 `cuPointerGetAttribute` 共享主引擎原生 CUDA 上下文，彻底根除 Blackwell SM120 双上下文 `1.036 ms` TSG 切分停顿（PCIe 5.0 带宽 `28.95 → 57.54 GB/s`）。
  - **L3 注意力窗口预取（`prestash-k`）**：趁 GPU 执行 Attention（`~250 µs` 空窗）让 64 核 CPU 预读下一层最高概率冷专家至 256 MiB L3（`~886 GB/s` vs DDR5 `~514 GB/s`）。实测 `prestash-k = 6` 是甜蜜点（`avg_cpu` 降 `-26.5 µs/层`、中断率 `~12%`）；`k = 0` 浪费 CPU 空窗，`k = 10` 中断率飙至 `85%` 反而挤占 DDR5 抬高 `gpu_inter_layer` `+19 µs`。

### 2.2 Prefill 阶段：榨干 PCIe 5.0、DDR5 与 Tensor Core，并守住 `≤ 2%` 回退红线

Prefill 阶段绝不能退化为逐层同步拷贝或 CPU 慢算，必须三线并行且严守块粒度物理底线：
- **PCIe 5.0 硬件 Copy Engine 异步流式 Stage-DMA**：
  - 利用 `Layer-Major Superblock`（`64K` 超级块一次穿越 40 层），每层冷专家打包为 **`32` 专家/Tile**（`~300 MB/Tile`）；
  - CPU 端用 AVX-512 非临时存储（`vmovntdq`）+ **4×4 向量化转置**做零 RFO 重排（单专家 `210 → 174–188 µs`），利用 GPU 计算当前 Tile 及下一层 Attention 的窗口完成 `L+1 Tile 0` 跨层预重排（实测跨层命中率 **`99.8%`**）；
  - 硬件 Copy Engine 通过 `cuMemcpyHtoDAsync` 独立推送显存，与 Tensor Core `b12x` MoE 计算完全重叠，实测 **`55.8–57.57 GB/s`**（PCIe 5.0 ×16 物理线速 `93.4%`，GPU `BUSY_RATIO = 98.3%–98.8%`）。
- **Tile 粒度的显存-预填悬崖（实测教训：`tile=32` 不可降为 `tile=16`）**：
  - 为省显存曾尝试将 `stage_tile` 从 `32 → 16`（同时把 `max_moe_chunk` 从 `16384 → 8192`），结果每次 PCIe DMA 有效载荷腰斩（`300 → 150 MB`），PCIe 有效带宽由 `57.5` 跌至 `54.9 GB/s`，`256K` 冷预填直接掉到 `9,807 tok/s`（`-4.0%`，击穿 `≤ 2%` 门禁）；
  - 保持 **`stage_tile = 32` + `max_moe_chunk = 16384`** 并仅将 `Layer-Major` Attention/mHC 子块从 `4096 → 2048` + `VisionState.inject` 做 `4096-tok` 位精确分块，既回收了可观显存，又因 L2 缓存局部性改善使 **`64K / 256K / 480K` 冷预填达到 `10,268 / 10,214 / 9,348 tok/s`（相对 `v2.4.2` 分别 `+1.52% / -0.02% / +5.13%`）**！
- **单次前置量化 + 向量化 Engram 邮箱拷贝**：
  - Prefill 激活 `BF16 → MXFP8` 每层只量化 1 次（取代 `22×` 重复量化）；
  - 标准 `uint4` 向量化 CUDA 核替代慢速 Triton Engram 拷贝（`111.66 ms → 0.247 ms`，**`452×` 提速**，达 `50.85 GB/s`）。
- **Prefill 阶段 CPU 协同分摊（`--cpushare-prefill`）的定量边界**：
  - 必须对比 $T_{\text{cpu\_tile}}$ 与 $T_{\text{pcie\_dma\_tile}}$：在 DS4.1（PCIe 5.0 `57.5 GB/s` 推 1 个 32E Tile 仅需 `~10 ms`，单层 GPU Stage-DMA 仅 `11.5 ms`）下，64 核 CPU 计算同规模 Prefill Tile 需 `220.6 ms`，反而拉长关键路径，应科学放弃（仅在 PCIe 带宽严重受限如 Gen3/Gen4 或小批量高并发预填时才具备收益）。

---

## 三、定律二：内存带宽与 CPU 算力的精确取舍（物理核 vs SMT 拐点 + Zen 4 微架构上限）

这是混合推理最容易踩坑、却也是收益最确定的硬件物理规律：**同样一颗 64 物理核 / 128 线程 EPYC 9334，既不是线程越多越快，也不是展开越多、向量化越满就越快！**

### 3.1 实测硬件拐点（EPYC 9334，8-NUMA，DS4.1 MXFP4 `H=5120, I=2304`）

通过 8-NUMA 隔离微基准（`bench_mxfp4_8numa_smt_sweep`，全启用 SMT 加权静态分区、零原子锁竞争）测得精确吞吐曲线：

| 线程配置（`lanes`/节点） | `c=1` 冷 DDR5 (`8E, M=1`) | `c=1` L3 命中 (`8E, M=1`) | `c=2` 冷 DDR5 (`10E, M=2`) | `c=4` 冷 DDR5 (`16E, M=2`) | **`c=4` 高复用 (`10E, M=4`)** |
|---|---:|---:|---:|---:|---:|
| **`lanes=8`（64 物理核）** | **292.8 µs (`514 GB/s`)** | **169.7 µs (`886 GB/s`)** | **414.6 µs (`453 GB/s`)** | **647.9 µs (`464 GB/s`)** | 513.2 µs (`366 GB/s`) |
| `lanes=10`（80 线程） | 460.1 µs (`327 GB/s`) | 178.2 µs (`844 GB/s`) | 531.0 µs (`354 GB/s`) | 830.8 µs (`362 GB/s`) | 514.2 µs (`366 GB/s`) |
| `lanes=12`（96 线程） | 443.0 µs (`340 GB/s`) | 178.0 µs (`845 GB/s`) | 537.1 µs (`350 GB/s`) | 800.7 µs (`376 GB/s`) | 515.7 µs (`365 GB/s`) |
| `lanes=14`（112 线程） | 434.5 µs (`346 GB/s`) | 173.2 µs (`868 GB/s`) | 505.8 µs (`372 GB/s`) | 816.1 µs (`369 GB/s`) | **483.1 µs (`389 GB/s`, `-6.0%`)** |
| **`lanes=16`（128 线程）** | 423.7 µs (`355 GB/s`) | **169.0 µs (`890 GB/s`)** | 512.4 µs (`367 GB/s`) | 774.7 µs (`388 GB/s`) | **460.6 µs (`408 GB/s`, `-10.2%`)** |

### 3.2 物理根因与工程选型指南

1. **低 `M` 带宽墙区（`M = 1..2`，冷 DDR5）→ 必用 `lanes = 8`（64 物理核）**：
   - 每个冷专家重 `18.8 MB`，`M = 1` 时算术强度极低，64 物理核已将 24 通道 DDR5-4800 拉满至 **`514 GB/s`**；
   - 开启 SMT 后同核双线程争抢 L1/L2 MSHR 并令硬件预取流翻倍，打碎 DDR5 行缓冲局部性，有效带宽暴跌 **`-31% ~ -36%`**（`514 → 327–355 GB/s`）；
   - 对 **DS4.1**（`384E/K=6` 极高稀疏度），`c=1` 下 `lanes = 8`（64 物理核）严格最优。
2. **高 `M` / 重算力区（`M ≥ 4` 或 `c=2/4` 高路由突发）→ 动态弹性 SMT（`64 ↔ 112`，`v2.6` 核心突破）**：
   - 当同专家命中 `M ≥ 4` token 或 `c=2/c=4` 单层冷路由突发（`routes ≥ 16`）时，Zen 4 的 256-bit 双拍 `vdpbf16ps` 进入算力饱和区；开启 SMT 后双硬件上下文交错发射掩盖 5-cycle `dpbf16` 与 VBMI 延迟，带宽回升至 **`408 GB/s`（`-10.2%` 延迟）**；
   - **静态满配 128 线程会饿死 Helios/CUDA**：实测 `16/node = 128` 线程会导致 `c=4` 掉到 `128.2 tok/s`；而 `v2.6` 落地的 **动态弹性 SMT（`XFLARE_ELASTIC_SMT_LANES=14`，留 2 线程/节点给 OS/Helios，`routes≥16` 时通过独立 `smt_job_seq` + `SeqCst` Dekker futex 零丢唤醒拉起至 112 线程）** 兼得 `c=1` 64 物理核满带宽与 `c=2/4` 112 线程高算力；
   - **泊车超时窗口必须大于 DSpark 步间空隙**：若仅用短自旋（`~0.7 ms`），48 条 SMT 线程会在每个 `4.2 ms` DSpark 步间空隙全部掉入 `FUTEX_WAIT`，造成 `p99 = 1,715 µs` 唤醒尖峰；改为时间泊车 **`XFLARE_SMT_PARK_MS=15`** 后跨越步间空隙，**`p99` 骤降 `-43%` 至 `974 µs`**，且切回 `c=1`/空闲 `15 ms` 后自动休眠零占核；
   - 配合 **宽 `M=1..12` 零 ZMM 溢出微核**（修复 `M=5..6` 时 `R=2` 占满 ZMM 溢出为 `M<=4` + `R=1` 拆分 `wg/wu`，并将 `MAX_GROUP_M` 由 `8 → 12` 消除热冷专家二次读权），仅此两项即把 `speed4 c=4` 从 `184.1` 推至 `199.4 tok/s`（`+8.3%`）。
   - 在 **Inkling-2-Small**（`128E/K=8` + 8 层 MXFP8 9 指令 VBMI + `SiTU`）中，CPU 算力占比远高于 DS4.1，采用 **SMT 加权静态分区**（独享物理核权重 10、SMT 兄弟核权重 6+6=12）可显著拉升并发算力上限。
3. **Zen 4 微架构四大实测禁区（切勿凭直觉“负优化”）**：
   - **禁区 1：在 `run_gate_up_tile<2>` 内部强行内联 SIMD 激活 + 缩小 `STRIPE`**：`run_gate_up_tile<2>` 主循环已占满约 24/32 个 ZMM 寄存器，强行内联 4 路 SIMD `apply_gated_act4_store_bf16` 并把 `STRIPE` 从 `65536 → 16384` 会诱发严重 ZMM 栈溢出，实测令 `p50` 暴慢 **`+58 µs`、`p95 +187 µs`**；恢复标准 `R=4` + 标量尾声 + `STRIPE=65536` 立刻回落至 `p50 = 243.9 µs / p95 = 586.1 µs`！
   - **禁区 2：`run_down_tile<1>` 展开从 `R=4 → R=8`**：`R=8` 令单核并发流由 8 路翻倍至 16 路，直接撑爆 Zen 4 L1D 硬件流预取器表项，微基准实测冷 DDR5 带宽从 `514 → 481 GB/s`、L3 带宽从 `886 → 749 GB/s`（全面倒退）。
   - **禁区 3：两区拆分 Phase A（强行把 L3 预取专家排到独立区）**：破坏连续行分区并对共享 `mid_bf16` 缓冲造成跨核伪共享（false sharing），实测 `p50 +66 µs, p99 +483 µs`。
   - **禁区 4：在 Zen 4 上盲目添加软件 `_mm_prefetch`**：挤占已饱和的 Load-AGU 发射口，实测反慢 `+35–40 µs/层`。
4. **双路 8-NUMA 内存分级与跨片带宽真相**：
   - **专家权重分片**：每节点 `SYS_mbind(MPOL_BIND)` 严格本地绑定 + `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE` 保证 100% 2 MiB THP（严禁 `nr_hugepages`）。
   - **宿主堆 / Host KV / Engram 缓存（`XFLARE_HOST_NUMA_MASK = 0xFE`）**：实测 7 节点交织（`0xFE`，避开 Node 0 留给 CUDA 驱动与 Mapped-Host 邮箱）在 `c=1/c=4` 与长上下文下均优于 3 节点 `0x0E`（`c=1` 均速跃升至 `106.4–107.0 tok/s`，峰值 `116.2 tok/s`）。
   - **动态换槽锁页中转缓冲（`XFLARE_SWAP_NUMA_MASK = 0xEF`）**：8 节点全核并发重排写入 `18.8 MB` 锁页中转区时，若锁在 Socket-0 三节点（`0x0E`），Socket-1 的 32 核全部挤过 xGMI 写入导致单次 `repack = 210 µs`；改为 7 节点交织（`0xEF`）后双路本地写带宽瞬间释放，**`repack` 暴降 `-40%` 至 `127–131 µs`**，且异步 Copy Engine H2D 仅 `10–13 µs`（几乎零代价）！

---

## 四、定律三：热专家命中率、动态替换算法与双向负载均衡

### 4.1 显存-热槽转换经济学：单启动永久热槽 vs 双启动弹性热槽

- **单槽显存成本精确核算**：DS4.1 每层每个 MXFP4 专家仅 `17.93 MiB`，40 层合计 **`717.2 MiB`（`0.700 GiB`）/槽**；压缩稀疏 MLA KV 仅 `890 B/tok`（`1.0M` 显存 KV 仅占 `~0.89 GiB`）。
- **回收 `~1.76 GiB` 显存的关键发现（`use_shared_arena = False`）**：
  - 当不使用弹性热槽（`S_elas == 0`）时，绝不可单独为 `Layer-Major` 分配一块独立常驻的 `4.445 GiB lm_arena_pool`；让 `Layer-Major` 直接复用 Ignition 公共 `graph_pool` 可立省 **`~1.76 GiB` 显存**；
  - 叠加 `--lm-sub-chunk 2048` + `4096-tok` 分块 Vision + **NVFP4 `draft_head / markov_head`**（再省 `1.12 GiB` 且零接收率损失），单卡成功将常驻热槽从 **`S = 59 → S = 61`（净增 `+80` 个永久热专家）**，同时仍保留 **`1,529,088`（`1.529M`）显存 KV**（远超 `1.0M` 底线）+ `8 GiB` DDR5 二级 KV（`~8.6M` 总池）！
- **双启动弹性热槽盈亏平衡判据（DS4.1 vs Inkling-2-Small 核心分水岭）**：
  - 独立启动第二套 `b12x` 弹性热槽核（`elastic_hot`）在 Blackwell 110 SM 满载下存在约 **`+25 µs/层`（`+1.0 ms/步`）** 的固定调度与 SM 竞争开销；
  - 盈亏平衡不等式：$\Delta \text{hit\_rate} \times K \times T_{\text{cpu/expert}} > T_{\text{2nd\_b12x}}$
    - **Inkling-2-Small**（`128E/K=8` + 8 层重型 MXFP8）：每多 1 槽提升 `~+1.5%` 命中率（`+8` 槽收益 `~12%` → 省 CPU `100–150 µs/层` $\gg 25\,\mu\text{s}$），弹性热槽大赚；
    - **DeepSeek-V4.1**（`384E/K=6` 极平缓 Zipf 中尾）：实测 `S = 59 → 59+8` 全满 `320/320` 弹性槽后，命中率仅从 `70.7% → 72.8%`（`+0.262%/槽`），省 CPU `-15.9 µs/层`（`-0.64 ms/步`）< 双启动代价 `+24.7 µs/层`（`+0.96 ms/步`），反而净亏 `+0.32 ms/步`！
  - **结论**：对 DS4.1 等超宽稀疏 MoE，必须将全部回收显存投入**单启动永久常驻槽 `S_base`（`S=61, S_elas=0`）**，零双启动代价、零预填后失效回填抖动。

### 4.2 静态初始化策略：均匀热槽 vs 异构加权

- **同构纯精度模型（DS4.1）**：`v2.6` 在 40 层真实路由种子（`xflare-seed-40l.json`）上精确模拟 `sum max(T_gpu, T_cpu)` 后证明：异构热槽相对均匀 `S=61` 的理论上限收益仅 **`0.21%`（`c=4`）/ `0.8%`（`c=1`）**，且易受 OOD 分布偏移反噬，**维持均匀热槽最优**。
- **混合精度异构模型（Inkling-2-Small：40L NVFP4 + 8L MXFP8）**：MXFP8 层体积与 CPU 耗时均约 NVFP4 层的 `1.9×`，应按格式权重向重层倾斜。

### 4.3 动态热槽替换算法（`DynamicHotSwapper`）三条铁律

1. **铁律 A：步间换槽严守 DSpark 步间影子窗（Zero-Overflow Budget）**：
   - 实测 `gpu_inter_step` 步间断崖：`ds = 0` 为 `3,968 µs`、**`ds = 4` 为 `4,069–4,220 µs`（落入 `~4.0 ms` DSpark 影子窗，几乎零溢流）**、`ds = 6` 涨至 `4,943 µs`（`+0.8 ms`）、`ds = 8` 涨至 `5,348–5,563 µs`（`+1.3–1.6 ms` 溢流）、`ds = 16` 暴涨至 `7,760 µs`（`+3.8 ms` 退化）。
   - 配合 `0xEF` 7-NUMA 锁页中转将 `repack` 由 `218 µs → 127 µs`（`-42%`），`ds = 4` 仅耗时 `~508 µs` CPU 重排，彻底消除步间溢流（实测 `gpu_inter_step` 相对 `v2.4.3` 的 `5,348 µs` 骤降 **`-23.9%`** 至 `4,069 µs`！）。
2. **铁律 B：快收敛 vs 过度滞回的黄金平衡**：
   - 过度高滞回（`bias = 2.0, cooldown = 20, decay = 0.965`）在单域长跑时抖动小，但一旦发生域切换（如刚跑完 480K 预填或 Recall 代码编辑切回通用对话）需 `3–4` 轮（`~1,500` 步）才能换回热点（实测首轮步耗 `28.2 ms` 缓慢降到第 5 轮 `22.1 ms`）；
   - 锁定黄金平衡参数 **`ds = 4, bias = 0.90, ratio = 1.25, cooldown = 6, decay = 0.945, per_layer = 3, budget = 3200 µs`**：既保持域切换快响应与高热命中率（`70.8%–72.7%`），又将步间耗时锁在 `4.07–4.22 ms`，实测 `0` 中断、`0` 超时。
3. **铁律 C：W-TinyLFU 抗噪准入 + 按瓶颈方向加权（`v2.6` 升级）**：
   - **W-TinyLFU 1-bit Doorkeeper + 3-bit 衰减草图（`XFLARE_SWAP_DOORKEEPER=1`）**：一次性噪声专家首次命中仅点亮 Doorkeeper 拒绝换入，需复现并通过 64 步右移减半（上限 7）草图频率门控（叠加 `1.8 + 1.5` 域切换快速逃生通道，避免 4-bit/128 步滞后拖慢冷域切换），同时在稳定长跑与冷切换下均提升有效热命中率；
   - **瓶颈层加权与 GPU 慢腿保护（`XFLARE_SWAP_GPU_GUARD_US=170`）**：跨层竞争 `ds = 4` 配额时以 `cpu_us_ema[l]` 加权，当某层 `cpu_us_ema[l] < 170 µs`（CPU 明显早于 GPU 完工）直接将 `layer_prio` 降至 `0.10`，把宝贵的 PCIe DMA 配额全部让渡给真正的 CPU 瓶颈层。

---

## 五、定律四：无损投机解码、编译导出与测试避坑清单

1. **无损投机与 Context Recall v3**：
   - 保持 Helios 默认变长验证 **`adaptive_alpha = 1.0`** 与 **`draft_tokens = 7`**（配合 `XFLARE_CALIBRATE_PACKED=1` 校准 `packed-speculative*` 物理先验并压制 width-1 零草稿回退；`v2.6` 5 点实测 A/B 证伪强行抬高 `XFLARE_MIN_B1_PACKED=5..8` 会把多样 `c=1` 均速从 `112.1` 拉低至 `104.8–108.2 tok/s`，且**严禁在 `manifest.graphs` 上调用 `retain(...)` 删图**，否则 Helios 内部图下标数组越界段错误；需降权图档时应设大非零 `estimated_duration_ns`）。
   - `draft_head / markov_head` 采用 **NVFP4 量化**白省 `1.12 GiB` 显存，目标模型执行 100% 精确拒绝采样，输出分布严格无损且实测接收率不降反稳（`c=1 accept = 2.98–3.15`、`c=4 accept = 2.30–2.32`）。
   - 零额外显存 GPU **Context Recall v3.5**（`16.01 MiB`：8 路组相联 + `atomicMax` 修复 64K 并行预填 way-7 竞争 + 16-tok LCS + `4×64K` 解码子环 + 链式嫁接 + 低置信度近距 4-gram 冲突回退，通过 `7/7` 显存算子单测），推动 `agent_bench` R2 跃升至 **`111.3 tok/s`（`accept 3.01`，`+4.0%`）**。
2. **Ignition Core 导出与基准测试避坑红线（血泪总结）**：
   - 导出必传 `--autotune-effort default --mla-compute-mode bf16`（漏传会退回未调优 FP8 慢核，致预填暴慢 `3.13×`）；
   - 修改任何自定义 CUDA 算子（`csrc/`）后、导出新 Core 前，**务必清空 `kernel-cache/forwards`**（保留 `~/.cache/b12x`），确保新 cubin 被重新捕获进图；
   - 任何 CUDA Graph 内使用的辅助流（如 `elastic_stream`）**必须在进入图捕获前预先创建并预热**，绝不可在捕获中懒创建；
   - **就绪探测避坑（Boot Warmup 竞争）**：`xflare-serve` 会在 `run_boot_warmup()` 完成前提前暴露 `/v1/models` `HTTP 200`；自动化压测脚本**严禁仅凭 `/v1/models` 立即发压**（会与自热身撞车污染 Helios `ActionCosts` 耗时表并拉爆 `p99`），必须等待日志输出 `READY on http://`（或 WebUI `"The server is fired up and ready to roll!"`）后再发首条请求！

---

## 六、DS4.1 v2.5 → v2.6 实测演进对照（`v2.4.2` / `v2.5` vs `v2.6`）

> 硬件平台：单卡 RTX PRO 5000 Blackwell（71 GiB VRAM）+ 双路 EPYC 9334（64C/128T, 8-NUMA NPS4, 384 GiB DDR5）+ 4×9100 PRO + 2×Optane P5800X；目标模型：`DeepSeek-V4.1-Flash-1017-Uncensored`（`38/38` `wo_b` 权重叠加层 `SHA-256: 1859fb476f05b7c6...` 位精确一致）。

| 维度 / 核心指标 | `v2.4.2` (`S=59`) | `v2.5` (`S=61`) | **`v2.6` (`S=61` 弹性多核，现役默认)** | 变化与结论 |
|---|---:|---:|---:|---|
| **常驻热槽 / 显存 + DDR5 KV** | `59` 槽 · `2.18M+8G` | `61` 槽 · `1.529M+8G` | **`61` 槽 · `1.529M (≥1M) + 8G (~8.6M)`** | 零双启动开销 |
| **CPU 线程策略与微核** | 64 核 `M<=8` | 64 核 `M<=8` | **宽 `M=1..12` 零溢出 + `64↔112` 弹性 SMT** | `c=1` 满带宽、`c=2/4` 满算力 |
| **无限制 38L 精确校验 / 精度** | 53K `ΔNLL=+0.00455` | 38/38 `wo_b` + 全绿 | **38/38 `wo_b` + 9/9 CPU + 7/7 Recall 单测** | **100% 无损** |
| **冷启首条短请求 TTFT** | `0.216 s` | `0.192 s` | **`0.192 s`（WebUI `:8000` 实测）** | 零冷启尖峰 |
| **`agent_bench` R1 (`64K→500K`)** | — | `110.7` (`500K` `8,724`) | **`112.5` (`all 113.4` · `500K` `9,517`, `+9.1%`)** | **长回复 `+1.6%`** |
| **`agent_bench` R2 (`64K→500K`)** | — | `107.0` (`accept 2.82`) | **`111.3` (`all 111.6` · `accept 3.01`, `+6.7%`)** | **长回复 `+4.0%`** |
| **`speed4` 无限制 `c=1 / 2 / 4`** | — | `110.1 / 145.2 / 184.1` | **`112.2 / 151.7 / 199.4 tok/s`** | **`c=2 +4.5% / c=4 +8.3%`** |
| **`speed4` 官方 `c=2 / 4`** | — | `155.3 / 200.3` | **`160.4 / 207.2 tok/s`（`41.6 ms/步`）** | **`c=4` 突破 `207+`** |
| **`decode_speed` 无限制 `c=4`** | — | `136.9 tok/s` | **`148.2 tok/s`** | **`+8.3%`** |
| **原生 Vision（短 / 15.6K 长图文）** | `0.53s / 3.76s` | `0.516s / 3.62s` | **`0.586s`（WebUI `:8000`）+ `15.6K` 全 PASS** | 100% 多模态通过 |
| **硬件闭环 `gpu_wait_cpu` / 步间** | 无闭环 / `~5.3 ms` | `235–241 µs` / `4.07 ms` | **`166.5 µs (-30%)` / `3.68 ms (-10%)`** | 软硬空转大幅压缩 |
| **换槽 `repack` & 长稳健康度** | `214 µs` / 0 超时 | `127 µs` / 0 超时 | **`126 µs` · `201.6 万` 次调用 `20.0 万` 换槽 `0` 超时** | 停机 `GPU=2 MiB / HP=0` |

---

## 七、双引擎能力互补矩阵与架构分层路线（XTier × XFlare，2026-12-09）

> 结合 2026-12-06 两场同权重（Uncensored）真实长上下文多模态 Agent 实战日志与 2026-12-09 同脚本（`agent_bench` / `speed4` / `decode_speed`）双版本实测，**XTier（官方 SGLang 零补丁插件底座）** 与 **XFlare（纯 Rust Helios 静态图引擎）** 形成了清晰的能力互补关系。本节给出跨引擎优势对照，以及两侧各自后续优化应归入**「通用优化（模型无关底座）」**还是**「DS 专属加速（DeepSeek-V4.1 / DSpark 专属包）」**的架构分层清单。

### 7.1 核心实测依据（真实多模态 Agent vs `agent_bench` / `speed4`）

1. **真实多模态 Agent 任务（同权重 Uncensored，单并发 `c=1`）**：
   - **任务 1（`103K–120K` ctx）**：XFlare `v2.4` 纯 decode 均速 `111.9 tok/s`（`accept 3.14`，单步 `27.8 ms`，Prefix 命中 `88.43%`、`0` 次整段重算）vs XTier `110.7 tok/s`（`accept 3.27`、`cap=6.00`，单步均 `32.7 ms` / 中位 `27.2 ms`，Prefix 命中 `75.17%`、`22` 次冷重算）；
   - **任务 2（22 分钟 `165K–193K` 实战）**：XFlare `v2.4.1` 纯 decode `110.1 tok/s`（`accept 3.09`，`99.52%` 命中、`0` 次重算，端到端 **`105.7 tok/s`**）vs XTier 纯 decode `122.4 tok/s`（`accept 3.44`、`cap=6.00`，`69.07%` 命中、`44` 次冷重算多耗 `~220 s` TTFT，端到端 `96.1 tok/s`）；
   - **关键拆分结论**：在真实任务中，XTier 的 `Recall` 仅触发 **`1.94%` / `4.35%`** 的步数（贡献输出 `2.5%–5.6%`，远低于 `agent_bench` 代码改写的 **`51.2%`**）；XTier 在真实任务稳定赚到的是 **不轻易把 `cap` 缩死**（将 `accept < 2.5` 的比例从 XFlare 的 `42%` 压到 `11%`），而 XFlare 凭借 **99.5% Prefix 稳定性 + 低抖动步耗** 赢下端到端。
2. **多并发与同源官方基准（`speed4` `16K×3000` / `agent_bench` `64K→500K`，官方同源权重）**：
   - **冷预填与单步底盘**：XFlare `64K` 冷预填 **`7,390 / 8,891 tok/s`**、单步仅 `27.1 / 27.8 / 41.6 ms`（`c=1/2/4`），显著快于/稳于 XTier（`5,249 / 8,024 tok/s`，单步 `28.8 / 40.7 / 53.1 ms`）；
   - **多并发验证与高草稿吞吐**：`speed4` `c=2/c=4` 下 XFlare 每 token 命中率高达 **`68.6% / 66.8%`**，但因 CPU 冷专家缺乏宽 `M` 权重复用，Helios 代价模型测得加草稿步耗斜率过陡（`41.6 → ~55 ms`），主动把 `cap` 截短到 `2.77–3.01`（`accept 2.22–2.35`，`155.3 / 200.3 tok/s`）；XTier 凭 `SLOT_TOKENS=24` 权重复用 + 图档对齐将 `cap` 维持在 `4.1–5.5`（`accept 3.88 / 3.34`，`190.7 / 251.9 tok/s`）。

### 7.2 架构分层归属判定原则（通用优化 vs DS 专属加速）

| 归属类别 | 判定标准 | XTier 落位模块 | XFlare 落位模块 |
|---|---|---|---|
| **通用优化（模型无关底座）** | 仅依赖 MoE 路由、Paged/Radix KV、CPU SIMD、PCIe/NVMe 搬运、CUDA Graph 调度或通用上下文召回，**零硬编码特定模型层数/维度/算子名** | `csrc/{engine,mailbox,cold,tables,kvstore}/`、`xtier/{backend,cache,engine,kvstore,planner}/`、`xtier/packs/speculative/recall/` | `crates/xflare-{cpu,runtime}/`、`csrc/hybrid_moe/`、`python/xflare_recipes/{hybrid_moe,layer_major,recall,storage,ops}.py` |
| **DS 专属加速（模型/架构特化）** | 依赖 DeepSeek-V4.1 特有架构（Hybrid SWA `window_128`/`c4`/`c128`、DSA/MLA、mHC、Engram、DSpark `block_size`/`wo_a`/`wo_b`、SM120 `V41_NEW` KV 布局） | `xtier/packs/deepseek_v4/`、`xtier/packs/speculative/dspark_*.py`、`configs/ds41/` | `python/xflare_recipes/deepseek41.py`、`scripts/run-xflare-ds41.sh`、`deploy/xflare_console_models.py` |

### 7.3 XTier 借鉴 XFlare 的后续优化分层路线

| 优先级 | 互补短板（源自 XFlare 实测优势） | 归属分层 | 目标模块与具体落地动作 | 预期收益 |
|---|---|---|---|---|
| **P0** | **长上下文多模态 / Hybrid SWA Prefix 频繁归零**（`69.1%` vs `99.5%`，多耗 `~220 s` TTFT） | **通用优化 + DS 专属** | **通用**（`xtier/kvstore/` + SGLang 接入观测）：增加 Radix/HiCache 命中回退诊断日志（区分驱逐、SWA tail 截断、多模态前缀漂移）与前缀热点保护；<br>**DS 专属**（`configs/ds41/` + `xtier/packs/deepseek_v4/`）：调优 `swa_prefix_tails` / `hybrid_cache_checkpoints_level`，跟进上游 FlashInfer SM120 `KVLayout.V41_NEW / V41_FP4_NEW`（`-45.5%` KV 显存） | 消除长会话整段冷重算，真实多模态 Agent 端到端追平甚至反超 |
| **P0** | **64K 冷预填与层间 PCIe 流水线重叠不足**（R1 `5,249` / R2 `8,024` vs XFlare `7,419 / 8,922`） | **通用优化** | 结合 `xtier/backend/prefill.py` 拆模块重构，落地 **层优先异步双缓冲预取（Layer-ahead DMA）** 与子块粒度自适应，让下一层冷专家 H2D 与当前层 Tensor Core 计算满线速重叠 | `64K` 冷预填向 `9,000–10,000 tok/s` 逼近，全 MoE 模型共享 |
| **P1** | **Recall 覆盖面偏窄（仅头匹配整段替换）** | **通用优化** | `xtier/packs/speculative/recall/`：借鉴 XFlare Recall v3 的 **链式后缀嫁接（在 DSpark 草案内部任意位置 `d_start` 续接）** 与更高峰值上限，提升非纯代码编辑场景的 Recall 命中率 | 缓解真实对话里 Recall 仅触发 `2%–4%` 的局限 |
| **P1** | **8-NUMA 内存放置与尾步抖动收敛**（任务 1 均步 `32.7 ms` vs 中位 `27.2 ms`） | **通用优化** | `xtier/engine/memory.py` + `csrc/engine/`：引入 `2 MiB` THP (`MADV_HUGEPAGE`) 与显式 8-NUMA `MPOL_INTERLEAVE` 诊断校验，定位并收敛长稳态下偶发高延迟尾步 | 降低单步 p95/均值抖动，稳态纯 decode 更平滑 |
| **P2** | **显存预算优先静态常驻槽 + Engram 显存减负** | **通用优化 + DS 专属** | **通用**（`xtier/planner/` + `xtier/cache/elastic.py`）：新增「守住 `1M` KV 底线优先换静态永久槽，余量再交 VMM 弹性借还」策略，减少稳态 VMM 扩缩停顿；<br>**DS 专属**（`xtier/packs/deepseek_v4/engram_gather.py` + `configs/ds41/`）：利用高速盘直读进一步压缩 `XTIER_ENGRAM_CACHE_GIB` 显存占用 | 腾出更多永久热专家槽位，减少弹性换槽开销 |

### 7.4 XFlare 借鉴 XTier 的后续优化分层路线

| 优先级 | 互补短板（源自 XTier 实测优势） | 归属分层 | 目标模块与具体落地动作 | 预期收益 |
|---|---|---|---|---|
| **P0** | **CPU 冷专家宽 `M` 权重复用 + 高并发算力墙** | **通用优化（✅ `v2.6` 已落地）** | `crates/xflare-cpu/src/lib.rs`：修复 `M=5..6` ZMM 溢出、扩 `MAX_GROUP_M=12` + 实现 `64↔112` 动态弹性 SMT（`routes≥16, park=15ms`） | `speed4 c=4` 无限制 `184.1 → 199.4 tok/s`（`+8.3%`）、官方 `200.3 → 207.2 tok/s`，`gpu_wait_cpu` `-30%` 至 `166.5 µs` |
| **P0** | **单并发低置信度段 `cap` 最小宽度标定** | **通用优化 + DS 专属（✅ `v2.6` 已实测收口）** | `crates/xflare-runtime/src/main.rs`：新增 `XFLARE_MIN_B{1,2,4}_PACKED` 诊断旋钮并完成 5 点实测 A/B（`0/5/6/7/8`） | 证伪强行拉高 `min_b1`（`104.8–108.2` < 默认 `112.1`），默认留 `0` 交由 Helios 代价模型在 CPU 降速后自然放宽 `cap` |
| **P1** | **代码复用类任务 Recall 触发与 64K 预填竞争修复** | **通用优化（✅ `v2.6` Recall v3.5 已落地）** | `csrc/hybrid_moe/xflare_hybrid_ops.cu`：`16.01 MiB` 零增显存内用 `atomicMax` 修复 64K 预填 way-7 竞争 + 低置信度近距 4-gram 冲突回退（`7/7` 单测 PASS） | 协同推动 `agent_bench` R2 升至 **`111.3 tok/s`（`+4.0%`，`accept 3.01`）** |
| **P1** | **W-TinyLFU 抗噪换槽、GPU 慢腿保护与 40L 异构热槽评估** | **通用优化 + DS 专属（✅ `v2.6` 已落地/收口）** | `crates/xflare-cpu/src/swap.rs`：落地 1-bit Doorkeeper + 3-bit 64 步衰减 + `170 µs` GPU 慢腿降权；基于 `xflare-seed-40l.json` 模拟 40L 异构热槽 | 过滤噪声与低效换槽，持续 `c=4` 与冷切换双赢；证实 DS4.1 均匀 `S=61` 距理论最优仅 `0.21%`，维持均匀抗 OOD |
| **P2** | **超长多会话 NVMe 二级 KV 卸载与高并发 CPU→GPU 反向分担** | **通用优化** | `crates/xflare-cpu/src/cold_tier.rs` + `crates/xflare-runtime/`：复用已有 4×9100 PRO `io_uring` 引擎，按需扩展 **无损压缩 NVMe L2 KV 卸载**（突破 `8 GiB` DDR5 上限）及 `c=2/4` 下当 `T_cpu > T_gpu + margin` 时的 **少量冷专家 PCIe 5.0 借道 GPU 补算** | 多用户超长上下文缓存容量倍增；高并发下彻底消除「CPU 满载、GPU 空等」 |
| **P2** | **SM120 原生低比特 KV（FP4 KV / DSA 融合）跟进** | **DS 专属** | `python/xflare_recipes/deepseek41.py`：每周上游同步追踪 `hyperflare-inference` / `b12x` 的 DS4.1 低比特 KV 与 DSA 融合更新，省出的显存直接转化为永久热槽（`S=61 → S=64+`） | 同步扩大 KV 容量与热槽上限 |

---

## 八、GLM-5.3 `v2.8` 72 GB 极紧内存与异构加速实战定律（2026-12-13 增补）

在 72 GB SM120 单卡 + 384 GiB DDR5 上对 **GLM-5.3（79 层 / 256 专家、`H=6144, I=2048`，原生 ModelOpt `b12x_nvfp4` + NVFP4 KV）** 进行 12 小时深度剖析与循环迭代后，沉淀出 6 条可跨模型复用的通用硬件定律：

1. **Pure-256b YMM NVFP4 混合展开定律（`M=1 R=2 lo-then-hi` + `M=2 R=4`）**：
   - 在 16 线程/NUMA（SMT 满载）下，Zen 4 上 `M=1` 采用 `R=4` 会在每物理核制造 24 条并发加载流，击穿 L1D 硬件预取表项；改为 **`M=1 R=2 lo-then-hi`**（流数减半 `24 → 12`，且先低半后高半打破 FMA 写后读依赖链）并保持 **`M=2 R=4`（16 累加器）**，典型 8-NUMA 负载由 `690.3 → 667.8 µs`（**`-22.5 µs` / `+3.4%`，`508.8 GB/s`**）。
2. **Helios Node-0 `HOST_NUMA` 溢出 + `cold_tail` 水位悬崖定律**：
   - 上游 Helios 分配 Host-RAM KV 会绑定 GPU-0 所在的 NUMA Node 0；通过 **Node-0 Socket-0 (`0x0E`) 优先溢出**为 Host KV + OS 预留专用 Node-0 空间，可将 `12 GiB` DDR5 二级 KV 分配时间从 `45.2 s` 压至 **`2.0 s`**（`0 MiB` Swap），40K 驱逐前缀回载 TTFT 仅 **`0.507 s`**（vs 冷预填 `34.81 s`，**`68.7×` 加速**）。
   - **水位悬崖实测**：在 384 GiB 整机承接 `~340 GiB` 专家 + `12 GiB` KV 时，`cold_tail = 5.0%`（`13E` 冷尾 + `2` 备用槽）保持 `MemAvail = 9.5–10.8 GiB`、`SwapDelta = -1 MiB`、`mean_dec = 30.71 tok/s`；仅降低 `0.5%` 至 `4.5%`（`12E`）就会触发单节点低水位 `kswapd0` 回收（`+874 MiB` Swap、`cold_tier` 等待暴涨 `89.6 → 747.2 µs`、解码跌至 `28.56 tok/s`）。**绝不可为多塞 1 个冷专家而击穿 8–9 GiB 系统内存安全红线！**
3. **`ext4 + O_DIRECT` 并行 `pread` 完胜 `io_uring` 串行陷阱**：
   - 在 Linux `ext4` 文件系统上对同一大文件提交并发 `O_DIRECT` `io_uring` 读会触发内核 inode 读写锁串行化（`avg_sub ≈ 1 ms`）；改用内联 `lane-15` 多线程并行 `O_DIRECT pread` 后，提交耗时暴降至 **`4.9 µs`（`208×` 加速）**、单次等待 **`89.6 µs`**，并配合 `DECODE_TIMEOUT_NS = 500 ms` 实现 18.2 万次调用 `0` 超时。
4. **`--weighted-knapsack (L78_MTP=64)` vs `--cpushare-prefill` 适用边界**：
   - **加权背包对 MTP/多层热点有效**：L78 NextN MTP 每步被调用多达 3–4 次，零额外显存将平均 `S=20` 动态重配为 `L78_MTP=64`（`min=8, max=64`），`gpu_hit` 稳定提升至 `23.4%–25.3%`；
   - **`--cpushare-prefill` 在均匀大专家 BF16 模型上反效**：与 DS4.1 压缩 MXFP8（`9.8 MiB` D2H）不同，GLM-5.3 256E 预填路由平缓且无压缩 BF16 D2H 高达 `768 MiB/层`，直接将 GPU Stage-DMA 带宽从 `53 → 42 GB/s` 拖垮并在 CPU 触发 `>4s` 超时，必须关闭。
5. **Decode Miss-GPU（CPU→GPU 反向分流）硬件屋顶线实证（ABI v10.1）**：
   - 完整实现零额外显存（复用 Decode 空闲 `stage_experts_pair[0]`）、双流重叠（`aux` 流 PCIe 5.0 SM UVA 直读 8-NUMA Scheme-B 分片 `515 µs @ 41.2 GB/s` 与 `main` 流 `hot+shared` 并行）的自适应分流，真实权重 42.47 MB 逐字节校验 `0 diff`；
   - **实机屋顶线**：低阈值（`u1=9`）引发 `32.1%` `cpu_early` 反向拖尾；抬高阈值至 **`u1=17, pin=32`** 后成功将 `gpu_wait_cpu` 从 `679.7 → 451.6 µs`（`cpu_early` 仅 `3.4%`）、单步预估耗时降低 **`-2.5%`（`83.95 → 81.82 ms`）**，`26,784` 次分流 `0` 超时；但在 384 GiB 极紧内存下，`cuMemHostRegister` 页表开销（`~0.7–1.4 GiB`）及 8-NUMA xGMI/DDR5 争用抵消了 `c=1` 净 `tok/s`（`30.60 vs 30.71`）。**结论**：默认关闭、环境变量按需开启，留作 **`≥512 GiB` 内存或 `c≥2` 重负载（`unique_miss ≥ 25, T_cpu > 1,200 µs`）** 场景的现成利器。
6. **NVIDIA 595 Blackwell 驱动与 Ignition 缓存两条新红线**：
   - **严禁在 CUDA Graph 自旋等待邮箱期间惰性调用 `cuMemHostRegister` / `cuStreamCreate`**（NVIDIA 595 驱动上下文锁必死锁；所有锁页注册必须在启动期 `cuda_ready = true` 前急切完成）；
   - **所有外部 Ignition 配方必须用 `source_roots(...)` 绑定自身 Python 与 `csrc/` 源码目录**，否则 Ignition `ForwardCache` 会静默命中旧编译图、导致新 CUDA 算子完全未进图。
