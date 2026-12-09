# XFlare

[架构设计](docs/architecture.md) · [混合推理优化方法论](docs/HYBRID_MOE_METHODOLOGY.md) · [计划与验收总表](docs/PLAN.md) · [工程开发交接](docs/HANDOVER.md)

**XFlare** 是面向单卡大显存 Blackwell GPU + 多路 NUMA DDR5 CPU + 多盘高速 NVMe 的**模型无关通用多精度混合 MoE 推理引擎**。它基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)，采用「**编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`**」双阶段架构：

- **三级混合专家存储（VRAM → 8-NUMA DDR5 → 4×NVMe `io_uring` 冷专家尾）**：热专家驻留显存并随负载步间无锁双向换槽（Scheme A 显存独占不占重复内存），温专家按 8-NUMA 非均匀 32 行对齐分片驻留宿主 DDR5（2 MiB THP，零静态大页），超出整机内存容量的最冷尾专家由**纯 Rust `O_DIRECT + io_uring` 冷专家引擎**驻留多盘条带 NVMe 按需异步双趟直读；超大嵌入表（如 DeepSeek Engram）原位只读直挂 Optane/NVMe。
- **100% 模型无关运行期底座（方便快速接入新模型）**：`crates/` 与 `csrc/` 源码含 **`0` 模型特化字符串**，全链路参数化于 `(hidden, inter, num_experts, top_k, per-layer format, activation)`，原生支持单模型层间混合精度（`MXFP4` / `NVFP4` / `MXFP8`）与 `SwiGLU` / `ClampedSwiGLU` / `SiTU` 激活；新增 MoE 模型无需修改任何 Rust/CUDA 核心，只需在 `python/xflare_recipes/` 新增编译期 Ignition 导出配方即可接入。
- **运行期零 Python & 零侵入上游**：服务进程是单一纯 Rust 二进制 `xflare-serve`，冷启 `~30 s` 就绪，停机 `~4 s` 全清零；不修改上游 `hyperflare-inference`、`hyperflare-recipes` 或同机 `xtier` 源码，内置 `tools/check_upstream.py --strict` 上游契约零漂移守卫。

**当前版本：`v0.2.0` + `main` (`v2.5-ds41`)**。已完成两大异构超大 MoE 模型端到端实机验证：
1. **`DeepSeek-V4.1-Flash-1017`（`v2.5-ds41` 主力旗舰，`S=61` + MXFP4 + Engram + DSpark + Vision）**：单趟 `64K/256K/480K` 冷预填 **`10,268 / 10,214 / 9,348 tok/s`**，`agent_bench`（`64K→500K`）两轮每步 **`26.3 ms`**、`speed4`（`16K×3000`）`c=1/2/4` 达 **`110.1 / 145.2 / 184.1 tok/s`**、`5×1024` CI `c=1` 峰 **`116.17`** / `c=2` **`132.52`** / `c=4` **`175.1–189.3 tok/s`**、Recall v3 代码改写 **`120.74 tok/s`**，`1.529M` 显存 + `8 GiB` DDR5 分级 KV（`~8.6M` 总池），内置硬件 `gpu_wait_cpu / cpu_early%` 闭环遥测与系统性[混合推理优化方法论](docs/HYBRID_MOE_METHODOLOGY.md)。
2. **`Inkling-2-Small`**（`594B` 总参 / `17B` 激活，跨 `384 GiB` 内存边界，混合 `L0–39 NVFP4 + L40–47 MXFP8 + SiTU + 23L ViT + 5L DSpark`）：作为**通用多精度架构与 4×NVMe `io_uring` 冷专家引擎验证标杆**，完整打通多精度 `XFW v2`、Scheme A 显存独占双向换槽、Scheme B 非均匀 NUMA 分片、非对称弹性热槽与 4×9100 PRO 冷专家直读，`64K NIAH` 达 `3,788.1 tok/s`、`500K` 冷预填 `1,615.8 tok/s`、`6×4096 ΔNLL=-0.00342` 无损通过。

---

## 三级存储与通用架构总览

```mermaid
flowchart LR
    subgraph L1["L1 GPU VRAM · RTX PRO 5000 72 GiB"]
        HOT["Base Hot Slots + 非对称只读弹性热槽"]
        STAGE["Stage-DMA 52-57.5 GB/s · Layer-Major 单趟预填"]
    end
    subgraph L2["L2 8-NUMA DDR5 · 384 GiB 2 MiB THP"]
        RAM["Scheme B 非均匀 32 行切分 · AVX-512 VBMI 455-530 GB/s"]
    end
    subgraph L3["L3 4x PCIe 5.0 NVMe · XFW v2 4KiB 条带"]
        NVME["纯 Rust O_DIRECT + io_uring 异步冷专家尾"]
    end
    HOT <-->|Scheme A 零同步双向换槽| RAM
    RAM -->|PCIe 5.0 H2D 预填流| STAGE
    RAM <-->|O_DIRECT io_uring 异步直读| NVME
```

---

## 目录结构

```
xflare/
├── crates/
│   ├── xflare-cpu/       100% 模型无关纯 Rust 8-NUMA AVX-512 (BF16+VBMI) 混合精度专家引擎：
│   │                     - MXFP4 / NVFP4 / MXFP8 (9 指令 VBMI) + SwiGLU / ClampedSwiGLU / SiTU 核
│   │                     - Mailbox ABI v9（4096 扩展路由 + 6/8 平面描述符 + 弹性热槽同步）
│   │                     - StageDmaEngine（52–57.5 GB/s 单上下文 DMA + CUevent 逐块就绪放行）
│   │                     - DynamicHotSwapper v2（Scheme A 显存独占 4 阶段零同步 D2H/H2D 双向换槽）
│   │                     - XFW v1/v2 4 KiB 扇区对齐条带池打包器（xflare_pack）与加载器（Scheme B 非均匀分片）
│   │                     - ColdTierEngine（纯 Rust Linux io_uring + O_DIRECT 多盘 NVMe 冷专家尾引擎）
│   └── xflare-runtime/   纯 Rust 推理服务二进制 `xflare-serve`（挂载上游 Helios + 物理延迟先验 + 启动静默热身）
├── csrc/hybrid_moe/      模型无关 SM120 图内混合算子：dispatch_v5 / v9 / v9_elastic / combine、
│                         单次预量化 MXFP8、452× 向量化信箱拷贝核、行稀疏累加核与无损 GPU Context Recall v3
├── python/xflare_recipes/ 编译期 Ignition 配方层（全部模型差异隔离于此）：
│                         - common.py / hybrid_moe.py / layer_major.py / recall.py / storage.py（通用底座）
│                         - deepseek41.py（DeepSeek-V4.1 MXFP4 + Engram + Vision 配方）
│                         - inkling2.py（Inkling-2-Small NVFP4+MXFP8 + SiTU + ViT + 5L DSpark 配方）
├── scripts/              生产启动脚本（run-xflare-ds41.sh / run-xflare-inkling2.sh）、
│                         双傲腾 Engram 只读直挂脚本与上游一键回滚脚本（upstream-rollback.sh）
├── deploy/               本机 WebUI 启动台私有卡片插件（xflare_console_models.py）
├── tests/                GPU 算子单测（test_recall_v3.py）
├── tools/                SM120 TP1 离线导出器、上游契约守卫（check_upstream.py）、精度与全量 A/B 验收脚本
├── bench/                同机基线与各版本原始实测 JSON 存档（bench/results/）
└── docs/                 架构设计、分阶段验收总表与工程开发交接文档
```

---

## 通用架构与新模型接入指南（零运行期改码）

得益于 `v0.2.0` 的泛化重构，运行期引擎（`xflare-cpu`、`xflare-runtime`、`csrc/hybrid_moe`）对模型架构、层数、专家数、层间精度组合与激活函数完全透明。后续接入新的 HyperFlare / Ignition MoE 模型（如 `Qwen3.8`、`GLM-5` 等）仅需 3 步：

1. **打包多精度条带专家池（`XFW v2`）**：
   使用 `xflare_pack`（或对应转换脚本）将权重按 8-NUMA 32 行对齐与 4 KiB 扇区对齐打包为多盘条带 `XFW v2` 池（`manifest.json` 声明每层精度 `mxfp4` / `nvfp4` / `mxfp8`、激活类型 `swiglu` / `clamped_swiglu` / `situ` 与非均匀分片表）；若总专家体积超出宿主 DDR5，启动时直接传 `--vram-exclusive --cold-tail-pct <P>` 即可自动启用多盘 NVMe `O_DIRECT + io_uring` 冷专家尾。
2. **新增编译期配方（`python/xflare_recipes/<model>.py`）**：
   复用公共组件 `SelectiveExpertLoaderMixin`（选择性仅加载每层 `S` 个热专家入显存）、`HybridMoeRuntime`（统一 ABI v9 信箱、Stage-DMA 环形缓冲与非对称弹性热槽）、`FullStackBlockLayerMajorDecoder`（64K/67K 单趟预填）以及 `wrap_recall_*`（无损 GPU Context Recall v3），零侵入挂接上游 `hyperflare_recipes`。
3. **直接启动未改动的 `xflare-serve`**：
   无需重新编译 Rust/CUDA，直接指向新导出的 Core 与 `XFW v2` 池即可提供 OpenAI 兼容服务、多模态图文推理与全自动混合调度。

---

## 快速上手

### 1. 编译纯 Rust 运行时与单元测试
```bash
# 需准备 CUDA 13.2+ 与 Rust 1.94+ 环境（x86_64 AVX-512F+BW+VL+VBMI+BF16）
cargo test --release -p xflare-cpu
cargo build --release --manifest-path crates/xflare-runtime/Cargo.toml
# 产物：target/release/xflare-serve
```

### 2. 导出与运行 `DeepSeek-V4.1-Flash-1017`（MXFP4 + Engram + Vision 主力旗舰）
导出前请先 `unset PYTORCH_CUDA_ALLOC_CONF`：
```bash
# 编译期导出静态图 Core（v2.5-ds41：S=61 热槽 + lm2k + tile32 + d=7 NVFP4 草稿头 + Vision + Recall v3）
python tools/t06a_sm120_tp1_spike.py \
  --mode full --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --weight-overlay /path/to/wo_b_overlay.safetensors \
  --hot-slots 61 --hot-profile /path/to/seed.json --host-mode mailbox \
  --context 524288 --prefill-chunk 65536 --lm-sub-chunk 2048 --stage-tile-experts 32 \
  --max-moe-chunk 16384 --kv-pages 128 --max-active 4 \
  --dspark --draft-tokens 7 --mtp-only --autotune-effort default --mla-compute-mode bf16 \
  --headroom-mib 64 --draft-head-quant nvfp4 --markov-head-quant nvfp4 \
  --native-dense --stage-prefill --layer-major-prefill \
  --dynamic-hot-swap --context-recall --vision --image-concurrency 2 \
  --snapshot-budget-mib 32 --reserve-mib 256 \
  --export-dir /path/to/cores/v25-ds41-s61-lm2k-t32-d7-nvfp4-vl

# 运行期启动纯 Rust 服务（或直接运行 ./scripts/run-xflare-ds41.sh）
./target/release/xflare-serve \
  --core /path/to/cores/v25-ds41-s61-lm2k-t32-d7-nvfp4-vl \
  --pool /path/to/xfw1-pool/manifest.json \
  --bind 127.0.0.1:39504 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --lanes-per-node 8 --hot-slots 61 --prestash-k 6 --dyn-swaps 4 \
  --engram-cache-gib 16 --host-kv-gib 8 --no-nta
```

### 3. 导出与运行 `Inkling-2-Small`（594B 混合精度 NVFP4+MXFP8 + 4×NVMe `io_uring` 冷专家）
```bash
# 编译期导出静态图 Core（S=32 基础热槽 + 非对称弹性热槽 9 NVFP4 / 23 MXFP8 + 67K LM + 23L ViT + 5L DSpark）
python tools/export_inkling2.py \
  --model /path/to/Inkling-2-Small \
  --hot-slots 32 --elastic-hot-slots 13 --prefill-chunk 67584 \
  --hot-profile /path/to/xtier-seed.json --context 546816 --kv-pages 1024 --max-active 2 \
  --dspark --draft-tokens 7 --mtp-only --draft-head-quant none \
  --markov-head-quant nvfp4 --draft-mlp-quant nvfp4 \
  --vision --image-concurrency 2 --stage-prefill --layer-major-prefill \
  --dynamic-hot-swap --context-recall --autotune-effort default \
  --export-dir /path/to/cores/inkling2-s32-lm67k-vl-dspark \
  --report-out bench/results/stage3.3-core-s32.json

# 运行期启动纯 Rust 服务（开启 Scheme A 显存独占双向换槽 + 4×NVMe io_uring 冷尾 1.04%）
# 或直接运行 ./scripts/run-xflare-inkling2.sh
./target/release/xflare-serve \
  --core /path/to/cores/inkling2-s32-lm67k-vl-dspark \
  --pool /path/to/Inkling-2-Small-xfw2/manifest.json \
  --seed-profile /path/to/xtier-seed.json \
  --bind 127.0.0.1:18087 --served-model-name Inkling-2-Small \
  --lanes-per-node 12 --hot-slots 32 --vram-exclusive --cold-tail-pct 1.04 \
  --prestash-k 4 --dyn-swaps 16 --adaptive-alpha 0.55 --host-kv-gib 6 --no-nta
```

> 本机部署通过 [deploy/xflare_console_models.py](deploy/xflare_console_models.py) 接入 WebUI 启动台单卡 **`XFLARE-DS41-U`**（`:39504`），共享 `xtier-dev.scope` 与 `:8000` Usage Proxy 多模态图文直通（`Inkling-2-Small` 验证结项后已归档并下线启动卡）。

---

## 支持的模型

| 模型 | 配方 | 精度 / 激活 / 多模态 | 上下文 / 并发 | 显存 + 宿主 KV | 定位与实测验证状态 |
|---|---|---|---|---:|---|
| **DeepSeek-V4.1-Flash-1017-Uncensored**<br>（40 层 MoE，384 专家，Engram + DSpark） | `deepseek41` | `MXFP4` · `ClampedSwiGLU`<br>✅ 原生 Vision (`c=2`) | `512K` / `4` | `1.53M` 显存<br>`+ 8 GiB` DDR5<br>（`~8.6M` 总池） | **现役主力旗舰（`v25-ds41-s61-lm2k-t32-d7-nvfp4-vl`）**：`S=61`、38L 无限制 `wo_b` 位精确叠加、Recall v3、静默热身、单趟 `64K/256K/480K` `10,268 / 10,214 / 9,348 tok/s`、`agent_bench` 每步 `26.3 ms`、`speed4` `110.1 / 145.2 / 184.1 tok/s`、53K `ΔNLL=+0.00455` PASS |
| **DeepSeek-V4.1-Flash-1017（官方版）**<br>（40 层 MoE，384 专家） | `deepseek41` | `MXFP4` · `ClampedSwiGLU`<br>✅ 同构支持 | `512K` / `4` | `1.53–3.16M`<br>`+ 8 GiB` DDR5 | **完整验证通过**：三语料 53K `bf16 NLL=1.19944`、`auto ΔNLL=+0.00038` PASS；与无限制版 100% 共享 `268.95 GiB` `XFW1` 专家池与双傲腾 Engram 表 |
| **Inkling-2-Small**<br>（594B 总参 / 17B 激活，48 层 MoE，384 专家，5L DSpark） | `inkling2` | **L0–39 `NVFP4` + L40–47 `MXFP8`**<br>`SiTU` 软截断<br>✅ 原生 23L ViT (`c=2`) | `546K` / `2` | `541K` 显存<br>`+ 6 GiB` DDR5 | **通用多精度 & NVMe 冷专家验证标杆（已归档）**：`S=32` + 非对称弹性热槽（`+9 NVFP4 / +23 MXFP8`）、4×9100 PRO `O_DIRECT + io_uring` 冷尾 `1.04%`、冷启 `30.3–34.1 s`、`6×4096 ΔNLL=-0.00342`、Copy `0/8`、Vision 全过、`64K NIAH 3,788` / `500K 1,616 tok/s` |
| **未来新 MoE 模型**<br>（如 Qwen3.8 / GLM-5 等） | `python/xflare_recipes/` 新增配方 | 随模型自动支持 `MXFP4 / NVFP4 / MXFP8` + `SwiGLU / SiTU` | 按显存定容 | 按显存定容 | 运行期 `crates/` 与 `csrc/` **零模型硬编码**，新模型直接复用三级存储、NVMe `io_uring` 冷专家引擎、Stage-DMA 与 Recall v3 |

---

## 支持的硬件

| 硬件维度 | 要求 / 支持范围 | 实测状态与说明 |
|---|---|---|
| **GPU（显卡架构）** | **NVIDIA Blackwell（SM120 单卡 `TP=1`）** | **RTX PRO 5000 72 GB** 全量开发与生产验收；**RTX PRO 6000 96 GB** 可直接放大 `--hot-slots` 与显存 KV；更小显存 SM120 卡仅适用于调低热槽的中小 MoE 配方。暂不支持 SM90 / SM89 / SM86 / SM80 与多卡 `TP>1` |
| **CPU（指令集与核心）** | **x86_64，必须支持 `AVX-512F + BW + VL + VBMI + BF16`** | **已验证**：AMD EPYC Zen 4（9004 系列）；**架构兼容**：AMD Zen 4 / Zen 5 与 Intel Xeon 4th/5th/6th Gen。暂不支持无 AVX-512 VBMI+BF16 的老一代 CPU 与 ARM64 |
| **宿主内存与 NUMA** | **多通道 DDR5（推荐 ≥ 384 GiB；超容模型由 NVMe 冷尾承接）** | 支持最多 16 个 NUMA 节点；Scheme A `--vram-exclusive` 消除 VRAM/RAM 重复驻留、Scheme B 支持非均匀 32 行对齐切分、L3 `O_DIRECT + io_uring` 冷尾使 **594B 模型（350+ GiB 专家权重）在 384 GiB 整机上安全运行且全 8 节点 `MemFree >= 2.81 GiB`**。严禁配置静态 `nr_hugepages`（自动 100% 命中 2 MiB THP） |
| **PCIe 总线** | **推荐 PCIe 5.0 ×16**（兼容 PCIe 4.0 ×16） | PCIe 5.0 ×16 单上下文硬件 Stage-DMA 实测 **`52.1–57.5 GB/s`**；PCIe 4.0 ×16 可正常运行但冷预填速度受限于总线带宽 |
| **NVMe 存储** | **推荐带独立 DRAM 缓存的 PCIe 4.0/5.0 NVMe（支持多盘条带）** | 四盘 9100 PRO 条带化 `XFW v1/v2` 池冷加载 **`37.6 GB/s`**，并直接承接 `O_DIRECT + io_uring` 冷专家尾随机异步直读；超大嵌入表推荐 Optane P5800X 等低延迟盘。避免使用无 DRAM 缓存的消费级 SSD 承载冷池 |
| **系统与工具链** | **Linux `x86_64`**（内核支持 `io_uring`）· NVIDIA 驱动 595+ · CUDA 13.2+ · Rust 1.94+ | 离线 Core 导出阶段需要 Python 3.12+ / PyTorch / `b12x` / `Ignition`；运行期仅需单二进制 `xflare-serve` 与 `libcuda.so.1` |

---

## 测试机硬件配置

下文所有测速、精度门禁与长稳压测均在以下单机平台实测：

| 部件 | 规格 |
|---|---|
| **GPU** | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，`73,415 MiB` / `71.12 GiB`，PCIe 5.0 ×16） |
| **CPU** | 2× AMD EPYC 9334（共 64 核 128 线程，Zen 4，AVX-512 BF16+VBMI，256 MiB L3，8-NUMA NPS4） |
| **内存** | 384 GiB DDR5-4800（24 通道，系统可用 `377 GiB`，`xflare-cpu` AVX-512 VBMI 核实测持续带宽 `455–530 GB/s`） |
| **存储** | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe，四盘条带 `XFW v1/v2` 专家池与冷尾，21% 严格均衡）· 2× Intel Optane P5800X 400 GB U.2（只读直挂 `188.8 GiB` Engram 表）· 1× Samsung 990 PRO 1 TB（工具链与 Core） |
| **系统与软件** | Ubuntu 24.04.4 LTS（Linux `7.0.0-44-generic`）· NVIDIA `595.112.07` · CUDA `13.2.86` · Rust `1.100.1` · PyTorch `2.14.1+cu132`（仅离线导出用） |

---

## 实测速度与精度

单位 `tok/s`。所有原始测速 JSON 均完整冻结于 `bench/results/`。

### 1. DeepSeek-V4.1-Flash-1017-Uncensored（`v2.5-ds41` 主力旗舰 · `S=61` · 512K / 4 并发）

生产默认 Core：`v25-ds41-s61-lm2k-t32-d7-nvfp4-vl`（`S=61` 单核常驻热槽 · `1.529M` 显存 + `8 GiB` DDR5 二级 KV · `ds=4` · `0xEF` `127 µs` 换槽重排 · Recall v3 + 原生 Vision + 静默热身）。原始存档：[agent-bench-xflare-v25-r1.json](bench/results/v25_ds41_agent_bench_20261209/agent-bench-xflare-v25-r1.json)、[agent-bench-xflare-v25-r2.json](bench/results/v25_ds41_agent_bench_20261209/agent-bench-xflare-v25-r2.json)、[v25-ds41-s61-final-gate-20261209.json](bench/results/v25-ds41-s61-final-gate-20261209.json)、[v25-ds41-s61-warmgraph-64k-20261209.json](bench/results/v25-ds41-s61-warmgraph-64k-20261209.json)、[v24-r5-precision-nll-53k.json](bench/results/v24-r5-precision-nll-53k.json)。

#### 编码代理长上下文实测（`agent_bench`，两轮 `64K → 500K` 工具调用）

| 轮次 | 冷预填 `64K` (`66K`) | 冷预填 `128K` (`132K`) | 冷预填 `256K` (`264K`) | 冷预填 `384K` (`394K`) | 冷预填 `500K` (`489K`) | 全请求 Decode | 长回复 Decode (`≥300 tok`) | 接受长度 | 每步耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 第 1 轮（`29` 请求，`43.7K` 输出） | `7,419` (`8.9s`) | `8,149` (`16.2s`) | `7,776` (`34.1s`) | `9,039` (`43.6s`) | `8,724` (`56.1s`) | **`110.6`** | **`110.7`** | `2.91` | **`26.3 ms`** |
| **第 2 轮（`75` 请求，`65.1K` 输出）** | **`8,922`** (`7.4s`) | **`8,956`** (`14.8s`) | **`8,974`** (`29.4s`) | **`9,118`** (`43.2s`) | **`9,193`** (`53.1s`) | **`107.8`** | **`107.1`** | `2.84` | **`26.4 ms`** |
| **两轮合计（`104` 请求，100% 缓存上报）** | — | — | — | — | — | **`108.9`** | **`108.6`** | `2.87` | **`26.3 ms`** |

> 续轮前缀缓存中位 TTFT 仅 **`0.63–0.68 s`**（覆盖至 `494K` 上下文）；`384K` 会话稳态 Decode **`122.4 tok/s`**（短工具检查触发 Recall v3 峰值 **`382–409 tok/s`**）。全程含 `speed4` 与 `decode_speed` 累计 `174.5 万` 次层调用、`17.4 万` 次动态换槽，`0` 中断、`0` 超时，`gpu_wait_cpu = 161.5 µs`（`cpu_early = 33.2%`）。

#### 并发 Decode、冷热预填、多模态与精度门禁

| 指标 / 场景 | XFlare `v2.5-ds41`（`S=61`）实测结果 | 说明 |
|---|---:|---|
| **冷启动就绪 / 首条短请求 TTFT** | **`~40 s`**（热身 `1.9 s`）/ **`0.192 s`** | WebUI `:8090 → :8000` 首条 `0.203 s`，停机 `5.57 s` 清零 |
| **`speed4`（`16K` 提示 × `3,000` tok，`T=0`）** | **`c=1: 110.1`** / **`c=2: 145.2`** / **`c=4: 184.1`** | 每步 **`25.6 / 29.9 / 50.4 ms`**（`accept = 2.81 / 2.43 / 2.50`） |
| **`decode_speed`（`512` tok × `2` 轮，`T=0`）** | **`c=1: 109.5`** / **`c=2: 118.2`** / **`c=4: 145.8`** | `c=1` 首轮 `126.4 tok/s` |
| **`5×1024` 四域 Decode CI（`c=1 / c=2 / c=4`）** | **`96.7–107.0`（峰 `116.17`）** / **`132.52`（峰 `140.76`）** / **`175.1–176.9`** | 同域 `c=4` **`189.3 tok/s`**，`c=4` 标准差 `2.45` |
| **Recall v3 代码改写 (`T=0 / T=0.6`) / 原样复述** | **`120.74`** / **`113.84`** · 复述 `c=4` **`197.5–230.7`** | 零额外显存（`16.01 MiB`） |
| **单趟冷预填 `64K` / `256K` / `480K` + `3/3` NIAH** | **`10,268.3`** / **`10,214.1`** / **`9,347.8`** · **`3/3` PASS** | `64K` 3 趟均值（峰 `10,403.7`）；`256K` 续轮缓存 **`0.278 s`**（`99.99%`） |
| **原生多模态 Vision（短图 / `16.8K` 长图文）** | **`0.516 s`（`107.5 tok/s`）** / **`3.62 s`** · **全 PASS** | WebUI `:8000` 实图直通 `0.521 s` PASS |
| **无损精度门禁** | **38/38 `wo_b` SHA-256 精确一致 · 53K `ΔNLL = +0.00455 ≤ 0.005`** | 20 题贪婪全对、8/8 Rust CPU 算子单测 `0` 误差 |

### 2. `Inkling-2-Small`（594B 混合精度 + 4×NVMe `io_uring` 冷专家 · 通用架构验证）

原始存档：[stage3.4-inkling2-ab.json](bench/results/stage3.4-inkling2-ab.json)、[stage3.3-core-s32.json](bench/results/stage3.3-core-s32.json)、[stage3.2-s0-ppl.json](bench/results/stage3.2-s0-ppl.json)、[stage3.2-s44-ppl.json](bench/results/stage3.2-s44-ppl.json)。全程开启 `--vision --image-concurrency 2` 与 4×9100 PRO `O_DIRECT + io_uring` 冷专家尾（`1.04%`）。

| 验收维度 / 具体指标 | XFlare `v0.2.0` 初版 (`S=31`) | **XFlare `v0.2.0` 终版 (`S=32` 弹性热槽)** | 说明 |
|---|---:|---:|---|
| **冷启动就绪 (`drop_caches=3`)** | `33.08 s` | **`30.33 – 34.08 s`** | 纯 Rust 静态图加载 |
| **纯显存 KV / 8-NUMA 最低余量** | `561K` / `2.41 GiB` | **`540,672` / `2.81–2.83 GiB`** | 全 8 节点 `>= 2.81 GiB`，`HugePages_Total == 0` |
| **4×9100 PRO `io_uring` 冷尾健康度** | `192` 拉取 / `0` 驱逐 | **`192` `O_DIRECT` 拉取 / `0` 驱逐 / `0` 超时** | 四盘严格均衡 |
| **精度 / 复制 / 多模态 / NIAH** | 全 PASS | **`6×4096 ΔNLL=-0.00342` · Copy `0/8` · Vision `4/4`+`16K`+双图 · `64K/262K NIAH 100%`** | 100% 精度与功能无损 **PASS** |
| **CPU `p50` 层延迟 / GPU 热槽命中** | `1,214.5 µs` / `44.3%` | **`556.3 µs`（`-54.2%`） / `47.9%–50.7%`** | 9 指令 VBMI `MXFP8` 达 **`529.5 GB/s`** |
| **`64K NIAH` / `64K` / `262K` / `500K` 冷预填** | `2,561.9` / `2,561.9` / `1,833.9` / `1,344.3` | **`3,788.1` / `3,647.0` / `2,323.9` / `1,615.8`** | `500K` 全显存 KV 命中 |
| **`64K / 262K / 500K` 续轮缓存 TTFT** | `0.202s / 0.326s / 0.471s` | **`0.183s / 0.335s / 0.517s`** | 亚秒级长上下文续轮 |
| **`decode_speed` (`c=1` / `c=2`)** | `54.1` / `59.4` | **`57.4–62.2`（R2 `61.2–64.4`） / `63.2`（R1 `74.5`）** | 96 线程动态工作窃取 |
| **`16K speed4` (`one` / `pair`)** | `39.8` / `68.0` | **`48.4–58.9` / `69.1–73.9`** | `+21.6~48.0% / +8.7%` |

---

## 核心技术特性

1. **100% 模型无关多精度内核与 ABI v9（`MXFP4 / NVFP4 / MXFP8` + `SwiGLU / SiTU`）**：纯 Rust 8-NUMA AVX-512 VBMI+BF16 双内核覆盖 3 种主流低比特专家格式，其中 9 指令 VBMI `MXFP8` 解包核经 `65,280` 组穷举字节对校验 100% 比特精确，实测 8-NUMA 持续带宽达 **`514–530 GB/s`**；配合核内 `%globaltimer` 硬件 `gpu_wait_cpu / cpu_early%` 闭环遥测、`L3` 预取与 `Phase B` L1 栈累加（`0 / 61,440` 比特差异），CPU 中位层延迟压至 `244–556 µs`。
2. **纯 Rust 4×NVMe `O_DIRECT + io_uring` 冷专家引擎 + Scheme A/B 内存管理**：
   - **`XFW v2` 4 KiB 扇区对齐条带池**：支持异构层精度与非均匀 32 行对齐 NUMA 分片（Scheme B）；
   - **Scheme A `--vram-exclusive` 显存独占**：GPU 热专家不重复占 DDR5，通过 4 阶段零同步 D2H 驱逐回写 + H2D 晋升流水线动态换槽；
   - **L3 NVMe 冷尾直读（`crates/xflare-cpu/src/cold_tier.rs`）**：通过 Linux 原生 `io_uring` + `O_DIRECT` 绕过页缓存直接异步读取最冷尾专家，与 RAM 温专家计算双趟重叠，使超内存模型（594B on 384 GiB）稳态零驱逐、零超时运行。
3. **单上下文硬件 Stage-DMA（`52.1–57.5 GB/s`）+ 影子窗动态热槽**：`StageDmaEngine` 与 `DynamicHotSwapper` 绑定 Helios 原生 `CUcontext`，结合 `4×4` 向量化重排、`CUevent` 逐块提前放行与 `cuBLAS` FP32 路由加速单趟 `64K/67K` Layer-Major 预填；Decode 端支持 `0xEF` 7-NUMA 锁页中转（`127 µs` 重排）、CPU 瓶颈层加权换槽与按需弹性热槽。
4. **无损 GPU Context Recall v3（`16.01 MiB` 零额外显存）**：真 8 路组相联上下文哈希 + `16-token` 精确 LCS + `4×64K` 并发解码子环 + 链式后缀嫁接 + `T>0` 共识概率保留，兼容常规 packed speculative 与词汇并行 DSpark。
5. **原生多模态视觉（`--vision`）+ 静默自热身 + 零侵入上游守卫**：支持 `DeepSeek-V4.1` Vision 与 `Inkling-2` 23L ViT（`image_concurrency=2`）；就绪前静默自热身消除首条冷请求抖动；`tools/check_upstream.py --strict`（40 符号 + 11 Rust 令牌 0 漂移）与 `scripts/upstream-rollback.sh` 保障上游周度同步安全可控。

---

## 更新记录

- **2026-12-09（`main` · `v2.5-ds41` 无损提速）**：DS4.1 默认 Core 升至 `S=61`（38L 无限制叠加、`1.53M` 显存 + `8G` DDR5 KV），落地核内 `gpu_wait_cpu` 遥测、`0xEF` `127 µs` 重排、`ds=4` 影子窗（`4.07 ms`）与 `agent_bench`/`speed4` 实测；沉淀 [混合推理方法论](docs/HYBRID_MOE_METHODOLOGY.md)，具体见 [交接报告](docs/HANDOVER.md)。
- **2026-12-08（`main` · 启动台精简与存储整理）**：DS4.1 无限制版归口单卡 `XFLARE-DS41-U`，`Inkling-2-Small` 验证结项归档并下线启动卡；收紧 WebUI 卡片高度并去底部裁切，具体见 [交接报告](docs/HANDOVER.md)。
- **2026-12-08（`v0.2.0` · 通用多精度与 NVMe 冷专家）**：核心引擎 100% 模型无关重构，升级 ABI v9，新增 AVX-512 VBMI `NVFP4`/`MXFP8` 核与 4×NVMe `io_uring` 冷尾引擎，完成 594B `Inkling-2-Small` 验证与上游守卫，具体见 [架构设计](docs/architecture.md) 与 [总表](docs/PLAN.md)。
- **2026-12-06（`v0.1.0` · 首个公开发布版）**：落地无损 GPU Context Recall v3、原生 DS4.1 Vision、静默自热身、`57.5 GB/s` 单上下文 Stage-DMA、`452×` Engram 核与 `DynamicHotSwapper v2`，具体见 [交接报告](docs/HANDOVER.md)。

---

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
