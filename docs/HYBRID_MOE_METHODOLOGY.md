# 混合 MoE 推理优化方法论（XFlare / DeepSeek-V4.1 & Inkling-2-Small 实战总结）

> 本文沉淀在单卡 Blackwell（71 GiB VRAM）+ 双路 EPYC 9554（64 物理核 / 128 线程、24 通道 DDR5、8-NUMA NPS4）+ PCIe 5.0 NVMe/Optane 异构平台上，系统性优化 **DeepSeek-V4.1-Flash-1017**（40 层纯 MXFP4，`384E/K=6`）与 **Inkling-2-Small**（40 层 NVFP4 + 8 层 MXFP8，`128E/K=8`）所验证的通用第一性原理、硬件拐点实测数据与可复用工程方法论。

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

这是混合推理最容易踩坑、却也是收益最确定的硬件物理规律：**同样一颗 64 物理核 / 128 线程 EPYC 9554，既不是线程越多越快，也不是展开越多、向量化越满就越快！**

### 3.1 实测硬件拐点（EPYC 9554，8-NUMA，DS4.1 MXFP4 `H=5120, I=2304`）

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
   - 对 **DS4.1**（`384E/K=6` 极高稀疏度），即便在 `c=4` 并发下实测平均分组复用度仍仅 `avg_M ≈ 1.20`，因此 **`lanes = 8` 严格最优**。
2. **高 `M` / 重算力区（`M ≥ 4` 或混合高精度模型）→ 启用 SMT（`lanes = 12..16`）**：
   - 当同专家命中 `M ≥ 4` token 时，Zen 4 的 256-bit 双拍 `vdpbf16ps` 进入算力饱和区（64 物理核有效带宽掉至 `366 GB/s`）；开启 SMT 后双硬件上下文交错发射掩盖 5-cycle `dpbf16` 与 VBMI 延迟，带宽回升至 **`408 GB/s`（`-10.2%` 延迟）**；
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

- **同构纯精度模型（DS4.1）**：40 层 Zipf 熵分布高度接近，背包加权相对均匀分配仅提 `+0.07%` 命中率（`52.36% → 52.43%`），却会破坏统一对齐，**采用均匀热槽**。
- **混合精度异构模型（Inkling-2-Small：40L NVFP4 + 8L MXFP8）**：MXFP8 层体积与 CPU 耗时均约 NVFP4 层的 `1.9×`，应按格式权重向重层倾斜。

### 4.3 动态热槽替换算法（`DynamicHotSwapper`）三条铁律

1. **铁律 A：步间换槽严守 DSpark 步间影子窗（Zero-Overflow Budget）**：
   - 实测 `gpu_inter_step` 步间断崖：`ds = 0` 为 `3,968 µs`、**`ds = 4` 为 `4,069–4,220 µs`（落入 `~4.0 ms` DSpark 影子窗，几乎零溢流）**、`ds = 6` 涨至 `4,943 µs`（`+0.8 ms`）、`ds = 8` 涨至 `5,348–5,563 µs`（`+1.3–1.6 ms` 溢流）、`ds = 16` 暴涨至 `7,760 µs`（`+3.8 ms` 退化）。
   - 配合 `0xEF` 7-NUMA 锁页中转将 `repack` 由 `218 µs → 127 µs`（`-42%`），`ds = 4` 仅耗时 `~508 µs` CPU 重排，彻底消除步间溢流（实测 `gpu_inter_step` 相对 `v2.4.3` 的 `5,348 µs` 骤降 **`-23.9%`** 至 `4,069 µs`！）。
2. **铁律 B：快收敛 vs 过度滞回的黄金平衡**：
   - 过度高滞回（`bias = 2.0, cooldown = 20, decay = 0.965`）在单域长跑时抖动小，但一旦发生域切换（如刚跑完 480K 预填或 Recall 代码编辑切回通用对话）需 `3–4` 轮（`~1,500` 步）才能换回热点（实测首轮步耗 `28.2 ms` 缓慢降到第 5 轮 `22.1 ms`）；
   - 锁定黄金平衡参数 **`ds = 4, bias = 0.90, ratio = 1.25, cooldown = 6, decay = 0.945, per_layer = 3, budget = 3200 µs`**：既保持域切换快响应与高热命中率（`70.8%–72.7%`），又将步间耗时锁在 `4.07–4.22 ms`，实测 `0` 中断、`0` 超时。
3. **铁律 C：按瓶颈方向加权（GPU/CPU 动态负载均衡）**：
   - 跨层竞争有限的 `ds = 4` 换槽配额时，以每层平滑 CPU 耗时 `cpu_us_ema[l]` 加权：
     $$\text{Priority}(l, e_{\text{cold}}, e_{\text{hot}}) = \big(\text{EMA}(e_{\text{cold}}) - \text{EMA}(e_{\text{hot}})\big) \cdot \text{clamp}\!\left(\frac{\text{cpu\_us\_ema}[l]}{250\,\mu\text{s}},\, 0.5,\, 3.0\right)$$
   - 自动将宝贵的 PCIe DMA 换槽配额优先倾斜给 **`T_cpu > T_gpu` 的 CPU 瓶颈层**；对于 CPU 已提前完工的 GPU 过载层自动降权，避免负优化。

---

## 五、定律四：无损投机解码、编译导出与测试避坑清单

1. **无损投机与 Context Recall v3**：
   - 保持 Helios 默认变长验证 **`adaptive_alpha = 1.0`** 与 **`draft_tokens = 7`**（配合 `XFLARE_CALIBRATE_PACKED=1` 校准 `packed-speculative*` 物理先验并压制 width-1 零草稿回退；降 `alpha < 1.0` 过度验证会致 `c=4` 掉速高达 `-18%`）。
   - `draft_head / markov_head` 采用 **NVFP4 量化**白省 `1.12 GiB` 显存，目标模型执行 100% 精确拒绝采样，输出分布严格无损且实测接收率不降反稳（`c=1 accept = 2.32–3.01`、`c=4 accept = 1.94–2.14`）。
   - 零额外显存 GPU **Context Recall v3**（`16 MiB`：8 路组相联 + 16-tok LCS + `4×64K` 解码子环 + 链式嫁接）在代码改写场景推升至 **`120.74 tok/s`**（`T=0.6 113.84 tok/s`）。
2. **Ignition Core 导出与基准测试避坑红线（血泪总结）**：
   - 导出必传 `--autotune-effort default --mla-compute-mode bf16`（漏传会退回未调优 FP8 慢核，致预填暴慢 `3.13×`）；
   - 修改任何自定义 CUDA 算子（`csrc/`）后、导出新 Core 前，**务必清空 `kernel-cache/forwards`**（保留 `~/.cache/b12x`），确保新 cubin 被重新捕获进图；
   - 任何 CUDA Graph 内使用的辅助流（如 `elastic_stream`）**必须在进入图捕获前预先创建并预热**，绝不可在捕获中懒创建；
   - **就绪探测避坑（Boot Warmup 竞争）**：`xflare-serve` 会在 `run_boot_warmup()` 完成前提前暴露 `/v1/models` `HTTP 200`；自动化压测脚本**严禁仅凭 `/v1/models` 立即发压**（会与自热身撞车污染 Helios `ActionCosts` 耗时表并拉爆 `p99`），必须等待日志输出 `READY on http://`（或 WebUI `"The server is fired up and ready to roll!"`）后再发首条请求！

---

## 六、DS4.1 v2.5 最终实测对照（`v2.4.2` / `v2.4.3` vs `v2.5`）

> 硬件平台：单卡 RTX PRO 5000 Blackwell（71 GiB VRAM）+ 双路 EPYC 9554（64C/128T, 8-NUMA NPS4, 384 GiB DDR5）+ 4×9100 PRO + 2×Optane P5800X；目标模型：`DeepSeek-V4.1-Flash-1017-Uncensored`（`38/38` `wo_b` 权重叠加层 `SHA-256: 1859fb476f05b7c6...` 位精确一致）。

| 维度 / 核心指标 | `v2.4.2` (`S=59`, `up0`) | `v2.4.3` (`S=59`, `up2549`) | **`v2.5` (`S=61`, 生产默认)** | 变化与结论 |
|---|---:|---:|---:|---|
| **常驻热槽 / 单核启动** | `59` 槽/层（单 `b12x`） | `59` 槽/层（单 `b12x`） | **`61` 槽/层（单 `b12x`，`+80` 专家）** | 零双启动开销 |
| **显存 KV + DDR5 二级 KV** | `2.18M` + `8G` (`~9.3M`) | `2.22M` + `8G` (`~9.3M`) | **`1.529M` (`≥ 1.0M`) + `8G` (`~8.6M`)** | 严守 `≥ 1M` 底线 |
| **无限制 38L 精确校验 / 精度** | 53K `ΔNLL=+0.00455` PASS | 53K `ΔNLL ≤ 1e-4` PASS | **38/38 `wo_b` 位精确 + 20 题全对 + 8/8 算子单测 0 误差** | **100% 无损** |
| **冷启首条短请求 TTFT** | `0.216 s` | `0.208 s` | **`0.192 s`** | **`-11%` 更快** |
| **`64K` 冷预填 (`<64K` 单趟)** | `10,114.9 tok/s` (`5.99 s`) | `9,956.2 tok/s` (`5.70 s`) | **`10,268.3 tok/s`（3 趟均，峰 `10,403.7`）** | **`+1.52%` 更快** |
| **`256K` 冷预填** | `10,216.3 tok/s` (`25.07 s`) | `10,089.2 tok/s` (`22.52 s`) | **`10,214.1 tok/s` (`25.06 s`)** | **`-0.02%` 持平** |
| **`256K` 续轮缓存 TTFT** | `0.277 s` (`99.99%`) | `0.23–0.28 s` | **`0.278 s` (`99.99%`)** | 持平 |
| **`480K` 冷预填** | `8,892.0 tok/s` (`53.59 s`) | `9,670.9 tok/s` (`50.83 s`) | **`9,347.8 tok/s` (`50.96 s`)** | **`+5.13%` 快于 v2.4.2** |
| **NIAH 长文大海捞针** | `3/3` (100%) | `2/2` (100%) | **`3/3` + 3 趟 64K 100%** | **全 PASS** |
| **原生多模态 Vision（短 / 16.8K）** | `0.53s (105.7)` / `3.76s` | — | **`0.516s (107.5)` / `3.62s`** | **均更快且全 PASS** |
| **Decode `c=1` 稳态 / 峰值** | `99.2` / `115.8` tok/s | `95.2` / `106.2` (`24.16ms`) | **`96.7–107.0` / 峰 `116.17` (`23.7–23.9ms`)** | **单步更快，破历史峰值** |
| **Decode `c=2` 稳态 / 峰值** | — | `119.0` tok/s | **`132.52` / 峰 `140.76 tok/s`** | **`+11.4%` 跃升** |
| **Decode `c=4` 多域 / 同域** | `179.2` / `211.9` tok/s | `185.5` tok/s (`std 2.56`) | **`175.1–176.9`（峰 `183.9`，`std 2.45`）/ 同域 `189.3`** | 低抖动高稳态 |
| **Recall v3 代码改写 (`T=0 / 0.6`)** | `106.2` / `103.5` tok/s | — | **`120.74` / `113.84 tok/s`** | **`+13.7%` / `+10.0%`** |
| **CPU `p50 / p95` 层延迟** | — | `319.6 / 723.5 µs` | **`243.9–271.4 / 586.1–633.3 µs`** | **`-15% ~ -24%`** |
| **换槽 `repack` / 步间 `inter_step`** | `214 µs` / `~5.3 ms` | `218 µs` / `5,348 µs` | **`127 µs (-42%)` / `4,069 µs (-24%)`** | 彻底落入影子窗 |
| **GPU 热命中 & 硬件闭环遥测** | `72.1%`（无闭环遥测） | `69.3%`（无闭环遥测） | **`70.8%–72.7%` · `gpu_wait_cpu=235–241 µs (cpu_early=28–31%)`** | 首次硬件闭环量化 |
| **长稳健康度 & 停机清零** | `0` 中断 `0` 超时 | `0` 中断 `0` 超时 | **`>60 万次`调用 `0` 中断 `0` 超时 · 停机 `GPU=2 MiB` / `HugePages=0`** | 100% 生产达标 |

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
| **P0** | **CPU 冷专家缺少宽 `M`（`M=4..8`）寄存器级权重复用**（导致 `c=2/4` 步耗斜率陡，Helios 主动把 `cap` 截短到 `2.8–3.0`） | **通用优化** | `crates/xflare-cpu/src/lib.rs`：将 AVX-512 VBMI/BF16 微核拆分为 `M=1` 窄路径与 **`M=2..8` 权重复用微核**（一次读取 MXFP4/MXFP8 权重同时计算多条激活行，参考 XTier `SLOT_TOKENS=24` 思路），压平 `c=2/4` 下增加验证宽度的 CPU 边际步耗 | 解锁 `c=2/4` 下 `cap=4.5–6.0`，多并发 `speed4` 冲击 `185–240+ tok/s`，全 MoE 模型受益 |
| **P0** | **单并发低置信度段 `cap` 过度收缩**（真实任务 `42%` 步数落在 `accept < 2.5`，而 `c=1` 加草稿单步几乎不涨） | **通用优化 + DS 专属** | **通用**（`crates/xflare-runtime/` + Helios 调度参数）：优化单并发最小验证宽度与 **CUDA Graph 档位对齐补草稿**（用满当前已命中图档的零边际算力），避免 `c=1` 过早把 `cap` 压到 `2–3`；<br>**DS 专属**（`python/xflare_recipes/deepseek41.py` + `scripts/run-xflare-ds41.sh`）：实测标定 DS4.1 DSpark `block_size=5` vs `7` 及 `c=1` 最小送审宽度 | 真实任务单并发 `c=1` 纯 decode 预计即得 **`+5%~+12%`**，零精度损失 |
| **P1** | **代码复用类任务 Recall 触发门槛偏保守**（`agent_bench` 中 XTier 触发 `51.2%` 步数） | **通用优化** | `python/xflare_recipes/recall.py` + `csrc/hybrid_moe/xflare_hybrid_ops.cu`：在保持 `16 MiB` 固定显存不变下，增加 **短 n-gram 起跳（4–6 tok）+ 最长 8-tok 完整覆盖提案 + DSpark 低置信度分支自适应替换**，与现有链式后缀嫁接融合 | `agent_bench` / 代码改写等高复用任务显著提速，真实对话零负作用 |
| **P1** | **热专家池替换算法与分层异构槽位规划**（当前 DS4.1 均匀 `S=61` + EMA 换槽） | **通用优化 + DS 专属** | **通用**（`crates/xflare-cpu/src/swap.rs` + `python/xflare_recipes/hybrid_moe.py`）：引入 **W-TinyLFU / Doorkeeper** 过滤一次性噪声专家，并基于实测 `gpu_wait_cpu` 遥测构建轻量自动槽位规划器；<br>**DS 专属**（`python/xflare_recipes/deepseek41.py`）：按 DS4.1 38 层路由偏度与 `T_gpu ≈ T_cpu` 闭环数据验证前/中/后层非均匀热槽配比 | 进一步抬升有效热命中率同时防止单层 GPU 过载反成慢腿 |
| **P2** | **超长多会话 NVMe 二级 KV 卸载与高并发 CPU→GPU 反向分担** | **通用优化** | `crates/xflare-cpu/src/cold_tier.rs` + `crates/xflare-runtime/`：复用已有 4×9100 PRO `io_uring` 引擎，按需扩展 **无损压缩 NVMe L2 KV 卸载**（突破 `8 GiB` DDR5 上限）及 `c=2/4` 下当 `T_cpu > T_gpu + margin` 时的 **少量冷专家 PCIe 5.0 借道 GPU 补算** | 多用户超长上下文缓存容量倍增；高并发下彻底消除「CPU 满载、GPU 空等」 |
| **P2** | **SM120 原生低比特 KV（FP4 KV / DSA 融合）跟进** | **DS 专属** | `python/xflare_recipes/deepseek41.py`：每周上游同步追踪 `hyperflare-inference` / `b12x` 的 DS4.1 低比特 KV 与 DSA 融合更新，省出的显存直接转化为永久热槽（`S=61 → S=64+`） | 同步扩大 KV 容量与热槽上限 |
