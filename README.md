# XFlare

[架构设计](docs/architecture.md) · [计划执行与验收总表（v1.0）](docs/PLAN.md)

**XFlare** 是面向单卡大显存 Blackwell GPU + 多路 NUMA DDR5 CPU + NVMe 的通用混合 MoE 推理引擎，基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) 的「**编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`**」架构构建。

> **状态：v1.1 生产交付（Phase 0 → Phase 5 + Phase 3.5 动态热槽 + Phase 3.6 方案 C 64K Layer-Major 硬件 DMA 全闭环验收通过）**  
> 首发主力模型：**DeepSeek-V4.1-Flash-1017**（官方版 + 无限制版，共享同一份 `268.95 GiB` 四盘条带化 `XFW1` 专家池），已原生接入本机 RTX PRO 5000 WebUI 启动台与 `:8000` Usage Proxy，对 `/data/fast/workspaces/xtier` 与上游仓库**零修改**。

---

## 核心特性

- **100% 零运行期 Python**：离线编译一次即可生成完整 SM120 静态 CUDA Graph Core；线上仅运行单一纯 Rust 二进制 `xflare-serve`，冷启动免除在线重捕获 CUDA Graph，真实冷启 **`24.56 s`**（较 XTier `170.39 s` 快 **`6.94×`**）。
- **原生 890 B/tok 压缩 KV 超大显存池**：`S=50` 配置下显存直驻 **`13,323,008` tokens（`13.32M`，XTier 1M 池的 `12.7×`）**，`S=67` 配置下常驻 **`4.53M` tokens**，64K–492K 多轮上下文缓存命中 `99.99%+`，续轮 TTFT 压至 **`0.40–0.79 s`**（较 XTier `2.24–3.55 s` 快 **`4.5×–7.3×`**）。
- **Phase 3.5 零同步三段流水步间异步 DMA 动态热槽（ABI v5）**：
  - 彻底消除运行期 `cuStreamSynchronize`（规避 Blackwell 静态图 `~2 ms` 屏障停顿），利用单条非阻塞 `CUstream` + 不可变锁页常量在每步 Layer 39 后的 `3.4–3.9 ms` DSpark 闲窗内完成三段异步换槽（`evict 6 µs` / `repack 682 µs` / `dma 10 µs` / `pub 18 µs`，`34,364` 次在线换槽仅 `7` 次中断 = **`99.98%` 零中断**）。
  - 通过尾槽备用位（spare slot）维持任意纳秒下 `hot_slot_map ⊔ tile_maps[0..20]` 的 **384 专家严格无锁双射**：仅用 `50/384`（`13.0%`）显存热槽即实现 **`62.8%` GPU 命中率**，`S=67` 专版更达 **`65.6%` 命中率**并在 `decode_speed c=4` 跑出 **`167.2 tok/s`**（超越 XTier `159.8 tok/s`）。
- **Phase 3.6 方案 C · 真 Layer-Major 64K 超块预填 + ABI v6 硬件 Copy Engine 双缓冲 DMA**：
  - 全新 `LayerMajorPreparedDecoder`（`python/xflare_recipes/layer_major.py`）对 `16K..64K` 超块将 Attention / mHC / Engram / Router / Shared 切分为 `4K` 子块（将构图期峰值激活从 `29.56 GiB` 压至 `~3.7 GiB`），而在 `L0..L19` 的 Routed MoE 上一次性对全部 `64K` tokens 执行 Layer-Major 批处理，并利用 `moe_split` 复用单次 PCIe DMA 瓦片（峰值 `b12x` workspace `0.72 GiB`）。
  - 全新 `StageDmaEngine`（`crates/xflare-cpu/src/swap.rs`）结合零 RFO AVX-512 非临时写重排器（`stage.rs`，单节点满速 `57.8 GB/s`）与 Socket-0 四节点 `MPOL_INTERLEAVE(Node 0..3)` 锁页内存，通过硬件 Copy Engine `cuMemcpyHtoDAsync` 三段流水预读（实测预读命中率 **`95.2%`**，彻底省去 `573.75 MiB` Node-0 Mapped-Host 中转板）直写双缓冲 VRAM `stage_buf[0/1]`。
  - **实测 `64K / 256K / 480K` 冷预填跃升至恒定 `7,035 / 7,090 / 7,133 tok/s`（较 ABI v5 提速 `2.86×`）且 3/3 大海捞针 100% 召回**，零精度损失、零 Helios 魔改。
- **纯 Rust 8-NUMA AVX-512 VBMI CPU 专家引擎 + 闲窗 L3 预取**：直接消费 `b12x` 原生 MXFP4 字节，64 物理核（`8/NUMA`，零 SMT 竞争）实测 **`455.1 GB/s`**（本机真实大池 DDR5 上限 `97%`），配合快速 EMA（`α=0.65`）可中断 L3 预取（`K=6`，GPU 门铃到达 `3 µs` 内抢占）。
- **零静态大页 · `SIGKILL` 3.3 秒零残留回收**：采用 `drop_caches=3` + `MADV_HUGEPAGE + MADV_POPULATE_WRITE`（`100.00%` 2 MiB THP，`HugePages_Total == 0`），`kill -9` 后 **`3.293 s`** 完整释放 GPU（`2 MiB`）与 `370.89 GiB` 宿主内存，对同机其他推理框架零干扰。
- **官方版与无限制版零冗余共享专家池**：实测证明 `DeepSeek-V4.1-Flash-1017-Uncensored` 与官方版仅相差 **38 个 `attn.wo_b.weight` 张量**（40 层全部路由专家与 `188.8 GiB` Engram 逐位一致），共享同一份 `268.95 GiB` 四盘 `XFW1` 池（**0 额外磁盘占用**）。

---

## 同机实测成绩对比（DeepSeek-V4.1-Flash-1017）

> 测试平台：`192.168.3.23` · `1× RTX PRO 5000 72 GB Blackwell (SM120)` · `2× AMD Eng Sample 100-000000897-03 (64C/128T Zen 4, 8-NUMA NPS4, 256 MiB L3)` · `377 GiB DDR5-4800` · `4× Samsung 9100 PRO 1 TB` + `2× Optane P5800X 400 GB`。  
> 所有对照均在同一台机器、同日（`2026-12-05`）、相同 `low_cpu.sh` 压测脚本下冻结产出，原始 JSON 均存档于 `bench/`。

### 1. 综合核心指标（XFlare vs XTier `v0.1.15` 同机冻结基线）

| 指标 / 场景 | XTier `v0.1.15`<br>（`T0.0` 同机冻结基线） | **XFlare Phase 3.6 方案 C 终极全能版**<br>（`S=56` · ABI v6 · 64K Layer-Major · **推荐默认**） | XFlare Phase 3.5 大池版<br>（`S=50` · ABI v5） | XFlare Phase 3.5 极致 Decode<br>（`S=67` · `--dyn-swaps 4`） |
|---|---:|---:|---:|---:|
| **真实停机冷启动**（`drop_caches=3` → `/health`） | `170.39 s` | **`31.58 s`**（**快 `5.4×`**） | **`24.56 s`**（**快 `6.94×`**） | **`25.11 s`** |
| **显存直驻 KV 池容量**（512K 上下文） | `1.05M` tokens | **`3.50M` tokens**（`3.3×` XTier） | **`13.32M` tokens**（`12.7×`） | **`4.53M` tokens** |
| **GPU 热槽数 / 动态换槽中断** | `37`（弹性至 `68`） | `56 / 384` · `7,284` 次 **`0` 中断** | `50 / 384` → `62.8%`（`99.98%` 零中断） | `67 / 384` → **`65.6%`** |
| **`decode_speed c=4`**（512 tok × 2 轮） | `159.8 tok/s`<br>（R0 `152.4` / R1 `167.2`） | **`154.0 tok/s`（R1 `163.4 tok/s` 超越 XTier 均值）** | `149.9 tok/s` | **`167.2 tok/s`**<br>（R0 `165.0` / R1 **`169.3`**） |
| **`decode_speed c=1`**（512 tok × 2 轮） | `121.8 tok/s`（稳态 `95.4`） | **R0 `115.0 tok/s` · 均 `99.3 tok/s`** | `96.4 tok/s`（R0 `106.0`） | `107.6 tok/s`（孤立步 `24.45 ms`） |
| **`64K / 256K / 480K` 真冷 Prefill + NIAH** | `7,708–8,024 / 9,082–9,125 / 9,409–9,476`* | **`7,035 (独测 8,665) / 7,090 / 7,133 tok/s`**<br>（64K 基本持平 · NIAH **3/3 PASS**） | `2,436 / 2,479 / 2,523`（3/3 PASS） | `814–926`（CPU-only） |
| **续轮前缀缓存 TTFT**（`64K / 256K / 480K`） | `2.93 s / 2.24 s / 3.55 s` | **`0.433 s / 0.448 s / 0.800 s`**（**快 `4.4×–6.8×`**） | **`0.401 s / 0.467 s / 0.789 s`** | `0.38–0.47 s`（64K Agent） |
| **`256K / 480K` 长文缓存 Decode** | `86.2 / 89.4 tok/s` | **`97.1 / 84.7 tok/s`**（256K **快 `+12.6%`**） | **`99.4 / 95.2 tok/s`**（480K **快 `+6.5%`**） | — |
| **`SIGKILL` (`kill -9`) 故障自愈** | 需清静态页/守卫 | **`3.3 s` 全清零**（`GPU=2 MiB` / `HugePages=0`） | **`3.293 s` 全清零** | **`3.293 s` 全清零** |

> **Phase 3.6 方案 C 实测说明与基线口径注记**：  
> 通过在编译期 `Ignition` 中构造 `LayerMajorPreparedDecoder`（零修改 `Helios` 运行时、`mtp_only=True` 共 74 张静态 CUDA Graph），单卡 SM120 将冷预填从 `2,436–2,523 tok/s` 跃升至 **`7,035–7,133 tok/s`（62K 独测 `8,665 tok/s`）** 且 3/3 大海捞针全部召回；同时保持 **`3.50M` 显存 KV 池**与 `56` 个动态热槽（`c=1` R0 `115.0` / 均 `99.3`，`c=4` R1 `163.4 tok/s`，`7,284` 次换槽 `0` 中断）。*\*XTier 栏已按其二轮稳态真冷口径校准（剔除首请求 48K 编译开销 `3,946` 及 NVMe KV 缓存命中 `10,921/16,513`）。下一步 v2.1 提速计划见 [docs/PERF-ANALYSIS-AND-PLAN-v2.md](docs/PERF-ANALYSIS-AND-PLAN-v2.md)。*

---

## 系统架构与目录结构

```text
xflare/
├── crates/
│   ├── xflare-cpu/         # 纯 Rust 模型无关 8-NUMA AVX-512 (BF16+VBMI) 专家计算引擎
│   │   └── src/
│   │       ├── lib.rs      # 8-NUMA 自旋池、两段跨路栅栏、L3 闲窗可中断预取、主分发循环
│   │       ├── mailbox.rs  # ABI v4/v5 8 MiB Node-0 Mapped-Host 无锁信箱与 LayerTileDesc
│   │       ├── pack.rs     # 四盘 9100 PRO 条带化 XFW1 权重格式打包与 37.6 GB/s 并行加载器
│   │       ├── stage.rs    # Phase 3 64 核并行 XFW1 → b12x W4A8 实时重排器（51.3 GB/s）
│   │       └── swap.rs     # Phase 3.5 零同步三段流水异步 DMA 动态热槽引擎（纯 libcuda FFI）
│   └── xflare-runtime/     # 单一纯 Rust 服务端二进制 `xflare-serve`（挂载上游 Helios，零 fork）
├── csrc/hybrid_moe/
│   └── xflare_hybrid_ops.cu # SM120 静态图内算子：dispatch_v4/v5、timeout combine、stage_request/wait/copy/remap
├── python/xflare_recipes/  # 编译期离线导出配方（运行期完全不加载）
│   ├── deepseek41.py       # SM120 TP1 DeepSeek-V4.1 配方（b12x 标准路径 + 890 B/tok KV + 隔离缓存键）
│   ├── hybrid_moe.py       # HybridLayerExperts / PreparedHybridRoutedExperts + 双缓冲 16K 预填图
│   └── ops.py              # torch.library 自定义算子注册与 SM120 cubin 捕获
├── deploy/
│   └── xflare_console_models.py # WebUI 启动台私有注册模块（零侵入 xtier 仓库，接入 :39504 与 :8000）
├── scripts/
│   └── run-xflare-ds41.sh  # 生产启动封装（drop_caches=3、NVMe 挂载校验、ulimit -c 0、exec xflare-serve）
├── tools/                  # T0.0 基线冻结、T0.2–T0.8 微基准、T0.6a 导出器、p3_p4_verify 全量验收套件
├── bench/                  # 同机冻结 XTier v0.1.15 基线 JSON 与各阶段实测验收 JSON
└── docs/                   # 架构设计（architecture.md）与计划执行总表（PLAN.md）
```

### Phase 3.5 零同步三段流水步间异步 DMA 动态热槽（ABI v5）

```text
Step T   (Layer 39 结束后 DSpark 闲窗): Stage 1 (~6 µs)
  1. 选出跨 40 层收益最高的 top-K (默认 K=4) (layer, victim_slot, old_eid, new_eid)
  2. 先将 old_eid 写入该层冷表备用槽 (tile 20, spare_pos)  ──► 49 热 + 335 冷 = 384 严格双射
  3. 异步写入 hot_slot_map[old_eid] = -1 (不可变锁页常量，零 cuStreamSynchronize)

Step T+1 (Layer 39 结束后 DSpark 闲窗): Stage 2 (~682 µs/专家 + ~10 µs DMA 入队)
  1. 此时 victim_slot 已在整整一个 40 层步内无人引用（100% 无竞态）
  2. 64 物理核并行重排 new_eid 权重至 Node-0 锁页中转板
  3. 在独立非阻塞 CUstream 入队 4 段 cuMemcpyHtoDAsync (18.80 MB，PCIe 5.0 硬件 Copy Engine 独立传输)

Step T+2 (Layer 39 结束后 DSpark 闲窗): Stage 3 (~18 µs)
  1. 非阻塞 cuStreamQuery(dma_stream) == CUDA_SUCCESS 确认权重已落入 VRAM + L2
  2. 在同一条 FIFO 流上原子将 old_eid 移入 new_eid 原冷槽位、清空备用槽、发布 hot_slot_map[new_eid] = victim_slot
  3. 所有 GPU 核统一使用 __ldcg 旁路 L1 直读 L2，100% L2 一致且零同步停顿
```

---

## 显存、逐 NUMA 内存与存储账单（实机验证）

| 层级 | 实测占用 | 承载内容与关键机制 |
|---|---:|---|
| **GPU 显存（RTX PRO 5000 · 71.12 GiB）** | `70.06 GiB` (`71,744 MiB`) | `S=50` 全能版：模型与 50 槽原生 MXFP4 热专家 `58.67 GiB` + **KV 池 `11.06 GiB`（`104,049` 页 = `13.32M` tokens）** + 预留 `1.0 GiB`；`S=67` 专版：热槽 + 骨干 `66.1 GiB` + KV 池 `3.76 GiB`（`4.53M` tokens） |
| **宿主 DDR5（377 GiB · 8-NUMA NPS4）** | `268.95 GiB` `AnonHugePages` | 40 层 × 384 路由专家单流交织分片均匀分布于 Node `0..7`（每节点 `33.62 GiB`，`100%` 2 MiB THP，`HugePages_Total=0`）+ `4 GiB` Engram 缓存 + `594 MiB` Node-0 Mapped-Host 信箱与中转板；**运行期整机 `MemAvailable ≈ 88.3–90.6 GiB`** |
| **4× Samsung 9100 PRO（`/data/fast/cold1..4`）** | `268.95 GiB` 合计 | 4 盘条带化 `XFW1` 专家池（冷读 `7.685 s / 37.58 GB/s`），**官方版与无限制版共用同一份** |
| **2× Optane P5800X（`/data/fast/p5800x1..2`）** | 待迁回评估（P6.1a） | 当前 Core 内置的 `188.8 GiB` Engram 实际随 `core-cache` 存放在 `/data/fast/nvme1`（990 PRO，各 Core 硬链接共享）；v2.2 P6.1a 将评估迁回双盘傲腾以永久腾出 `~189 GiB` 并获得傲腾低延迟随机读 |
| **1× Samsung 990 PRO（`/data/fast/nvme1`）** | Core 硬链接去重 | 独立工具链（CUDA 13.2 + Rust 1.94）+ `core-cache` SHA-256 硬链接去重存放全部编译 Core |

---

## 快速上手（服务器 `192.168.3.23`）

### 1. WebUI 一键启动与 `:8000` 接入（推荐）
已通过私有插件 `/data/fast/workspaces/qwen-runtime/xflare_console_models.py` 原生集成至 RTX PRO 5000 启动台，提供两张带绿色 `AGENT` 徽章的卡片：
- **`XFLARE-DS41`**（`DeepSeek V4.1 Flash 1017` 官方版，端口 `:39504`，默认 **`phase36-s56-lm64k-dyn` 方案 C 终极全能版**，下拉可一键切换 `phase35-s50-pre16k-dyn` 13.3M 大池版 / `phase35-s67-dyn` 极致并发版）
- **`XFLARE-DS41-U`**（`DeepSeek V4.1 Flash 1017 无限制版`，端口 `:39504`，默认 `phase35-u-s50-pre16k-dyn`）

启动后自动切换 `:8000` Usage Proxy 后端至 `:39504`（对外 Base URL、API Key、模型名 `DeepSeek-V4.1-Flash-1017` 保持不变），支持实时遥测圆盘/折线、与全部 XTier/生产模型互切及省电停机。

### 2. 命令行直接启动纯 Rust 服务
```bash
# 默认启动 Phase 3.5 全能版（S=50 · 16K H2D · 13.32M KV · 零同步动态热槽 4/步）
/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh

# 启动 Phase 3.5 极致并发版（S=67 · c=4 实测 167.2 tok/s）
XFLARE_CORE=/data/fast/nvme1/xflare-env/cores/phase35-ds41-s67-dyn \
XFLARE_HOT_SLOTS=67 XFLARE_DYN_SWAPS=4 \
/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh
```

### 3. 离线导出新的 SM120 TP1 Core（仅编译期需 Python）
```bash
source /data/fast/nvme1/xflare-env/env.sh
unset PYTORCH_CUDA_ALLOC_CONF
python3 -u /data/fast/workspaces/xflare/tools/t06a_sm120_tp1_spike.py \
  --mode full \
  --model /data/fast/cold1/models/DeepSeek-V4.1-Flash-1017 \
  --hot-slots 50 --host-mode mailbox --stage-prefill --dynamic-hot-swap \
  --prefill-chunk 16384 --headroom-mib 768 \
  --draft-head-quant nvfp4 --markov-head-quant nvfp4 --native-dense \
  --hot-profile /data/fast/cold1/models/DeepSeek-V4.1-Flash-1017/xtier-seed.json \
  --export-dir /data/fast/nvme1/xflare-env/cores/phase35-ds41-s50-pre16k-dyn
```

### 4. 编译纯 Rust 服务二进制
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo build --release -p xflare-runtime --manifest-path /data/fast/workspaces/xflare/Cargo.toml
# 产物：/data/fast/nvme1/xflare-env/target/release/xflare-serve
```
