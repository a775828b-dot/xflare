# XFlare

[架构设计](docs/architecture.md) · [混合推理优化方法论](docs/HYBRID_MOE_METHODOLOGY.md) · [TP1/TP2/TP4 扩展测速与升级评估](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md) · [无限制自制与消融手册](docs/UNCENSORED_ABLITERATION_GUIDE.md) · [计划与验收总表](docs/PLAN.md) · [工程开发交接](docs/HANDOVER.md) · [GLM-5.3 部署指南](docs/glm53-deployment.md)

**XFlare** 是面向单卡（`TP1`）与多卡（`TP2 / TP4`）大显存 Blackwell GPU + 多路 NUMA DDR5 CPU + 多盘高速 NVMe 的**模型无关通用多精度混合 MoE 推理引擎**。它基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)，采用「**编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`**」双阶段架构：

- **三级混合专家存储（VRAM → 8-NUMA DDR5 → 4×NVMe `io_uring` 冷专家尾）**：热专家驻留显存并随负载步间无锁双向换槽（Scheme A 显存独占不占重复内存），温专家按 8-NUMA 非均匀 32 行对齐分片驻留宿主 DDR5（2 MiB THP，零静态大页），超出整机内存容量的最冷尾专家由**纯 Rust `O_DIRECT + io_uring` 冷专家引擎**驻留多盘条带 NVMe 按需异步双趟直读；超大嵌入表（如 DeepSeek Engram）原位只读直挂 Optane/NVMe。
- **100% 模型无关运行期底座（方便快速接入新模型）**：运行期核心（`crates/xflare-cpu/src/{lib,mailbox,swap}.rs`、`crates/xflare-runtime/`、`csrc/`）含 **`0` 模型特化字符串**，全链路参数化于 `(hidden, inter, num_experts, top_k, per-layer format, activation)`，原生支持单模型层间混合精度（`MXFP4` / `NVFP4` / `MXFP8`）与 `SwiGLU` / `ClampedSwiGLU` / `SiTU` 激活；在 **ABI v10**（`hidden ≤ 6144` / 热层 `≤ 80`）范围内，新增 MoE 模型无需修改任何 Rust/CUDA 核心，只需在 `python/xflare_recipes/` 新增编译期 Ignition 导出配方即可接入。
- **运行期零 Python & 零侵入上游**：服务进程是单一纯 Rust 二进制 `xflare-serve`，冷启 `~30 s` 就绪，停机 `~4 s` 全清零；不修改上游 `hyperflare-inference`、`hyperflare-recipes` 或同机 `xtier` 源码，内置 `tools/check_upstream.py --strict` 上游契约零漂移守卫。

**当前版本：`v0.5.0`**（新增 **DS4.1 多卡 `TP2 / TP4` 混合推理** + ABI v10.2 向后兼容；TP1 零回归，保留 `v2.7-ds41 1M`、`DS4.1-1214` 原生无限制版与 `v2.8-glm53` 全部特性）。已完成三大异构超大 MoE 模型端到端实机验证：
1. **`DeepSeek-V4.1-Flash-1214`（支持 `TP1 / TP2 / TP4`，原生 Vision 全开）& `1017`（`v2.7-ds41` 单会话 `1M` 旗舰，`S=61` + `1.646M` 显存 KV + Recall v3.5 + Vision）**：
   - **新增 `TP2 / TP4` 多卡扩展（零侵入上游、复用单卡 `XFW1` 池、TP1 零回归）**：基于 ABI v10.2 信箱与 `W` 卡锁步异步热槽置换、每卡本地 NUMA `W×PCIe 5.0` 并行 Stage-DMA、Rank 0 全宽冷专家单次 AllReduce 归约与 `256×128`/`n64_repack` MXFP4 在线切片；实测双路 `2× EPYC 9K65` + `RTX PRO 5000 72GB`（GPU 均匀挂双路 CPU，Vision 全开）：**TP2 (`S=120`, `16.11M` 纯显存 KV)** `c=1/2/4` 达 **`166.7`（峰 `190.0`） / `253.8` / `368.3`（峰 `375.8`）tok/s**；**TP4 (`S=240`, `c=16`, `20.71M` 纯显存 KV)** `c=1/2/4` 达 **`244.8`（1024t `316.4`） / `416.5` / `657.9`（峰 `686.8`）tok/s**，`84K` 预填 **`11,377 tok/s`**，GPU 热命中率 **`92.9%–96.8%`**；在 36 格 `8K..1M × C=1..16` 矩阵中，TP4 `C=16` 达 **`1,592.2`（重叠 `1,750.0`）tok/s**、`512K×16`（`8.39M` 活跃 KV）达 **`1,191.5`（重叠 `1,464.8`）tok/s** 零驱逐，以半数显卡与 `44.6%` 功耗取得同机 8 卡全显存 TP8 的 **`~63%–75%` Decode 吞吐**，详细硬件升级评估见 [TP1/TP2/TP4 扩展测速与升级评估报告](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md)；
   - **`1017-U` `v2.7` vs `v2.6` 实测提速**：冷启 **`39.08→33.35 s (-14.7%)`**（Engram 准备 `11.6→1.1 s`）、首请求 TTFT **`0.954→0.243 s (3.9×)`**、单会话上下文 **`512K→1M`**（显存 KV `1.53M→1.646M`）、`c=2/4` **`148.0→152.2 (+2.8%)` / `198.0→209.9`（峰 `217.1`, `+6.0%`）**、`81K` 预填 **`8,742→9,448`（峰 `9,567`, `+8.1%`）**、`18K` Recall TTFT **`-11.9%`**；
   - **`1214-U` 原生 Rank-2 正交消融版 + 域切换突发换槽（`4↔12/步`）+ 原生 112 线程/物理核 `8 KiB` L3 预取**：基于 40 层真实 4-stream 残差流自制 74 张量 `wo_b.{weight,scale}` 叠加层（`1.447 GiB`，UE8M0 按位零裁剪），通过 Helios 零拷贝 HF safetensors 伴随直读只读共享双傲腾 `dsv41-1214-engram`（**傲腾额外占用 `0 B`**）；14 题拒答对比官方 **`11/14 (78.6%)`** 降至 SGLang **`1/14 (7.1%)`** / XFlare **`0/14` 真拒答**，9 题智力 + 3 路并发 Tool Calling **`9/9 (100%)`**，53,235-tok 精确 `NLL` **`1.20903→1.20920`（`ΔNLL = +0.00017`）**，双图 Vision + 32K NIAH 全 PASS；叠加模型无关**域切换突发换槽（`DynamicHotSwapper` `4↔12/步`，`≤12 tok` 并发门控）**、`1214` 原生 40 层路由种子（`293.6 万` 路由）以及 `2026-12-16` **单原子 `pack_job` 门铃 + 原生 112 线程（`14/NUMA`）+ 8 物理核 `8 KiB` 闲窗预取 + `L3-Hot-First` 优先执行修复**，单卡 5 域 `c=1` 均值由旧基线 `101.9` 两阶段提至 **`107.0 → 110.7 tok/s`（累计 `+8.7%`，峰 `113.2`，`code_json 165–171`、`code_py 132–139`）**，纯 `c=1` 单冷专家 CPU 耗时再降 **`-4.7%`**、`gpu_wait_cpu` 降 **`-6.1%`**、`cpu_early` 升 **`+3.4 pp`（峰 `35.5%`）**，`tech c=2/4` 同步提至 **`134.0`（峰 `146.0`, `+5.9%`） / `185.1`（峰 `190.5`）**，冷启 **`29.0–31.5 s`**、`84K` 预填 **`9,569 tok/s`**，`0` 超时，沉淀[无限制模型自制与消融手册](docs/UNCENSORED_ABLITERATION_GUIDE.md)与[混合推理优化方法论](docs/HYBRID_MOE_METHODOLOGY.md)。
2. **`Inkling-2-Small`**（`594B` 总参 / `17B` 激活，跨 `384 GiB` 内存边界，混合 `L0–39 NVFP4 + L40–47 MXFP8 + SiTU + 23L ViT + 5L DSpark`）：作为**通用多精度架构与 4×NVMe `io_uring` 冷专家引擎验证标杆**，完整打通多精度 `XFW v2`、Scheme A 显存独占双向换槽、Scheme B 非均匀 NUMA 分片、非对称弹性热槽与 4×9100 PRO 冷专家直读，`64K NIAH` 达 `3,788.1 tok/s`、`500K` 冷预填 `1,615.8 tok/s`、`6×4096 ΔNLL=-0.00342` 无损通过。
3. **`GLM-5.3-NVFP4`（`v2.8-glm53`，79 层 / 256 专家，78L 共享 DSA + L78 NextN MTP）**：已实现**单张 72 GB SM120 显卡（RTX PRO 5000 + 384 GiB DDR5）原生无损 Native-NVFP4 + Shared-NVFP4 + 纯显存 NVFP4 KV 512K (`c=1`) + `12 GiB` DDR5 二级 KV 旗舰落地**（`S=20` 加权背包 `L78_MTP=64`、`52.90 GiB` 加载、**`586,944` 纯显存 KV + `12 GiB` DDR5 `≈ 960K` 总 KV 池**、`5.0%` 并行 `O_DIRECT` 冷尾、零 Swap 增长、`≥9.5 GiB` 可用系统内存），`64K/520K` 冷预填 **`1,201 / 1,133 tok/s`**（520K Needle PASS），`64K` Decode **`32.6 tok/s`**、短流 **`30.7 tok/s`**（纯内存 `0%` 冷尾 **`32.4 tok/s`**，Code `33.9`），40K 驱逐前缀二次回载 TTFT **`0.507 s`**（`68.7×` 加速）；同时兼容社区 96 GB 单卡 `S=24 / c=2` MXFP4 配置（`549K`、`c=2 46.33 tok/s`）。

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
│   │                     - Mailbox ABI v10.2（hidden 6144 / 80 热层 + 4096 扩展路由 + 512 热槽 + TpCoopDesc 多卡协同）
│   │                     - StageDmaEngine（单卡 57.5 GB/s / TP4 聚合 142.4 GB/s 本地 NUMA DMA + CUevent 逐块就绪放行）
│   │                     - DynamicHotSwapper v2（Scheme A 显存独占 4 阶段零同步双向换槽 + W 卡锁步多卡动态换槽）
│   │                     - XFW v1/v2 4 KiB 扇区对齐条带池打包器（xflare_pack / xflare_pack_glm）与加载器（Scheme B 非均匀分片）
│   │                     - ColdTierEngine（纯 Rust Linux io_uring + O_DIRECT 多盘 NVMe 冷专家尾引擎）
│   └── xflare-runtime/   纯 Rust 推理服务二进制 `xflare-serve`（支持单卡 TP1 与 `--devices` 多卡 TP2/TP4 + 静默热身）
├── csrc/hybrid_moe/      模型无关 SM120 图内混合算子：dispatch_v5 / v9 / v9_elastic / combine、
│                         单次预量化 MXFP8、452× 向量化信箱拷贝核、行稀疏累加核与无损 GPU Context Recall v3
├── python/xflare_recipes/ 编译期 Ignition 配方层（全部模型差异隔离于此）：
│                         - common.py / hybrid_moe.py / layer_major.py / recall.py / storage.py（通用底座）
│                         - deepseek41.py / deepseek41_tp.py（DeepSeek-V4.1 单卡 TP1 与多卡 TP2/TP4 混合配方）
│                         - inkling2.py（Inkling-2-Small NVFP4+MXFP8 + SiTU + ViT + 5L DSpark 配方）
│                         - glm_dsa.py + glm_moe_dsa/（GLM-5.3 NVFP4 + 共享 DSA + L78 MTP 配方，14 文件）
│                         - fp8_indexer.py（DSA FP8 索引契约，含 output_index_space 扩展）
├── patches/              上游 Helios 轻量补丁归档（helios-xflare-runtime.patch：零拷贝 HF safetensors Engram 伴随直读 + XFLARE_ENGRAM_PIN_BASE 核隔离）
├── scripts/              生产启动脚本（run-xflare-ds41.sh / run-xflare-inkling2.sh / run-xflare-glm53.sh）、
│                         双傲腾 Engram 只读直挂脚本（含 --bind-hf 零拷贝共享）与上游一键回滚脚本（upstream-rollback.sh）
├── deploy/               本机 WebUI 启动台私有卡片插件（xflare_console_models.py：DS4.1 1017 官方/无限制 + 1214 原生无限制 1M）
├── tests/                GPU 算子单测（test_recall_v3.py）、TP2/TP4 配方单测（test_deepseek41_tp.py）与 GLM 单测（test_glm_moe_dsa.py）
├── tools/                SM120 TP1/TP2/TP4 离线导出器（t06a / export_ds41_tp.py / t06b_glm_dsa_tp1.py）、上游契约守卫（check_upstream.py）、
│                         无限制残差流采集/叠加层构造/三门禁评测工具与精度门禁（verify_glm_nll.py）
├── bench/                同机基线与各版本原始实测 JSON 存档（bench/results/）
└── docs/                 架构设计、方法论、TP1/TP2/TP4 升级评估报告、无限制消融手册、工程交接与 GLM-5.3 部署指南
```

---

## 通用架构与新模型接入指南（零运行期改码）

得益于 `v0.2.0` 的泛化重构与 **ABI v10** 的一次性扩容（`hidden ≤ 6144`、热层 `≤ 80`、`4096` 扩展路由），运行期引擎（`xflare-cpu`、`xflare-runtime`、`csrc/hybrid_moe`）对模型架构、层数、专家数、层间精度组合与激活函数完全透明。接入新的 HyperFlare / Ignition MoE 模型（如 `Qwen3.8`、`GLM-5` 等）仅需 3 步：

1. **打包多精度条带专家池（`XFW v1/v2`）**：
   使用 `xflare_pack` / `xflare_pack_glm`（或对应转换脚本）将权重按 8-NUMA 32 行对齐与 4 KiB 扇区对齐打包为多盘条带池（`manifest.json` 声明每层精度 `mxfp4` / `nvfp4` / `mxfp8`、激活类型 `swiglu` / `clamped_swiglu` / `situ` 与非均匀分片表）；若总专家体积超出宿主 DDR5，启动时直接传 `--vram-exclusive --cold-tail-pct <P>` 即可自动启用多盘 NVMe `O_DIRECT + io_uring` 冷专家尾。GLM-5.3 使用 4 分片 `XFW1`（NVFP4→MXFP4）池。
2. **新增编译期配方（`python/xflare_recipes/<model>.py`）**：
   按需复用公共组件 `SelectiveExpertLoaderMixin`（选择性仅加载每层 `S` 个热专家入显存）、`HybridMoeRuntime`（统一 ABI v10 信箱、Stage-DMA 环形缓冲与非对称弹性热槽）、`FullStackBlockLayerMajorDecoder`（面向块残差架构的 64K/67K 单趟预填）与 `wrap_recall_*`（无损 GPU Context Recall v3），零侵入挂接上游 `hyperflare_recipes`。两种接入形态：
   - 模型已在上游：只写 `<model>.py` 薄配方，复用 `hyperflare_recipes.recipes.<model>`；
   - 模型尚未在上游（如 GLM-5.3）：`<model>.py` 绑定 + `<model>/` 模型包一起 vendored，仍然不修改上游源码，待上游配方落地后再收敛为薄配方。
3. **直接启动未改动的 `xflare-serve`**：
   直接指向新导出的 Core 与专家池即可提供 OpenAI 兼容服务、多模态图文推理与全自动混合调度；新模型不需要重新编译 Rust/CUDA，但 **ABI v10 之前的旧 Core 必须重导出**。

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
# 编译期导出静态图 Core（v2.6-ds41：S=61 热槽 + lm2k + tile32 + d=7 NVFP4 草稿头 + Vision + Recall v3.5）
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
  --export-dir /path/to/cores/v26-ds41-s61-lm2k-t32-d7-nvfp4-vl

# 运行期启动纯 Rust 服务（./scripts/run-xflare-ds41.sh 默认开启 64↔112 弹性 SMT 与 W-TinyLFU 换槽）
XFLARE_ELASTIC_SMT_LANES=14 XFLARE_SMT_ROUTE_THRESH=16 XFLARE_SMT_PARK_MS=15 \
XFLARE_SWAP_DOORKEEPER=1 XFLARE_SWAP_GPU_GUARD_US=170 \
./target/release/xflare-serve \
  --core /path/to/cores/v26-ds41-s61-lm2k-t32-d7-nvfp4-vl \
  --pool /path/to/xfw1-pool/manifest.json \
  --bind 127.0.0.1:39504 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --lanes-per-node 8 --hot-slots 61 --prestash-k 6 --dyn-swaps 4 \
  --engram-cache-gib 16 --host-kv-gib 8 --no-nta
```

### 2.1 多卡导出与运行 `DeepSeek-V4.1-Flash-1214`（`TP2 / TP4`，复用既有单卡 `XFW1` 池）
```bash
# TP2（S=120, c=4, 16.11M 显存 KV）或 TP4（S=240, c=16, 20.71M 显存 KV）离线导出（含 Vision + Recall）
XFLARE_B12X_RACE_BATCH=8 \
python tools/export_ds41_tp.py \
  --tp 4 --devices 0,1,4,5 --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --hot-slots 240 --max-active 16 --context 1048576 --prefill-chunk 65536 \
  --vision --image-concurrency 2 --dynamic-hot-swap --context-recall \
  --dspark --draft-tokens 7 --mtp-only --export-dir /path/to/cores/ds41-1214-tp4-s240-c16-vl

# 运行期启动（GPU 均匀挂在两颗 CPU：TP2 用 --devices 0,4，TP4 用 --devices 0,1,4,5）
./target/release/xflare-serve \
  --core /path/to/cores/ds41-1214-tp4-s240-c16-vl \
  --publisher-keys /path/to/cores/_ignition_cache/development-publisher.json \
  --pool /path/to/xfw1-pool/manifest.json \
  --devices 0,1,4,5 --max-concurrency 16 --hot-slots 240 --lanes-per-node 60 \
  --bind 127.0.0.1:39504 --served-model-name DeepSeek-V4.1-Flash-1214 \
  --prestash-k 6 --dyn-swaps 8 --engram-cache-gib 16 --host-kv-gib 0 --no-nta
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

### 4. 导出与运行 `GLM-5.3-NVFP4`（79 层 · 共享 DSA + L78 MTP · 72 GB 原生 NVFP4 512K / 96 GB 549K）

> 72 GB SM120 单卡通过 **原生 ModelOpt NVFP4 (`b12x_nvfp4` 8-NUMA `XFW2`) + Shared-NVFP4 + 纯显存 NVFP4 KV + UVA Host Embed + NVFP4 LM Head** 即可完整容纳 **`586,944` 纯显存 KV + `12 GiB` DDR5 二级 KV（`≈ 960K` 总池，`c=1`）**，完整打包、导出与 96 GB `c=2` 方案见 [GLM-5.3 部署指南](docs/glm53-deployment.md)。导出前先 `unset PYTORCH_CUDA_ALLOC_CONF`。

```bash
# 72 GB SM120 旗舰导出（v2.8：S=20 加权背包 L78_MTP=64 + 64K 预填 + Context Recall -> 587K 纯显存 NVFP4 KV）
python tools/t06b_glm_dsa_tp1.py \
  --mode full --model /path/to/GLM-5.3-NVFP4 \
  --hot-slots 20 --hot-profile /path/to/glm53-seed-79l.json --weighted-knapsack \
  --host-mode mailbox --context 524288 --prefill-chunk 65536 --max-active 1 \
  --max-draft-tokens 4 --dspark --mtp-only --stage-prefill --dynamic-hot-swap \
  --kv-nvfp4 --native-nvfp4 --shared-nvfp4 --host-embed --head-quant nvfp4 \
  --context-recall --autotune-effort default --snapshot-budget-mib 64 --reserve-mib 256 \
  --export-dir /path/to/cores/glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1

# 运行期启动纯 Rust 服务（12 GiB DDR5 二级 KV + 5.0% 并行 O_DIRECT 冷尾 + W-TinyLFU 换槽；或运行 ./scripts/run-xflare-glm53.sh）
XFLARE_SWAP_DOORKEEPER=1 XFLARE_SWAP_MIN_STRIKES=2 XFLARE_SWAP_RATIO=1.5 \
XFLARE_SWAP_DECAY=0.97 XFLARE_SWAP_COOLDOWN=12 XFLARE_SWAP_SUBLINEAR=1 \
./target/release/xflare-serve \
  --core /path/to/cores/glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1 \
  --pool /path/to/GLM-5.3-NVFP4-NATIVE/manifest.json \
  --seed-profile /path/to/glm53-seed-79l.json \
  --bind 127.0.0.1:18087 --served-model-name GLM-5.3 \
  --hot-slots 20 --lanes-per-node 16 --vram-exclusive --host-kv-gib 12 --cold-tail-pct 5.0 \
  --prestash-k 6 --dyn-swaps 8 --engram-cache-gib 0
```

> `--lanes-per-node` 按“逻辑/物理核数 ÷ NUMA 节点数”调整（示例 `16` 对应 64C/128T 8-NUMA）。

> 本机部署通过 [deploy/xflare_console_models.py](deploy/xflare_console_models.py) 接入 WebUI 启动台现役 XFlare 三卡：**`XFLARE-DS41`**（`1017` 官方版 `:39504`）、**`XFLARE-DS41-U`**（`1017` 无限制 `1M` `:39504`）与 **`XFLARE-DS41-1214-U`**（`1214` 原生无限制 `1M` `:39504`），统一接入 `:8000` Usage Proxy 与 `xtier-dev.scope` 互斥管理（`XFLARE-GLM53` 已于 12-14 隐藏、`Inkling-2-Small` 已归档下线）。

---

## 支持的模型

| 模型 | 配方 | 精度 / 激活 / 多模态 | 上下文 / 并发 | 显存 + 宿主 KV | 定位与实测验证状态 |
|---|---|---|---|---:|---|
| **DeepSeek-V4.1-Flash-1214-Uncensored**<br>（40 层 MoE，384 专家，Engram + DSpark） | `deepseek41` | `MXFP4` · `ClampedSwiGLU`<br>✅ 原生 Vision (`c=2`) | **`1M`** / `4` | **`1.646M` 显存**<br>`+ 8 GiB` DDR5<br>（`~8.7M` 总池） | **最新 1M 原生无限制旗舰（`v27-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl`）**：`S=61`、74 张量 Rank-2 正交 `wo_b` 叠加（`ΔNLL=+0.00017`）、零拷贝共享双傲腾 `1214` Engram（`0 B` 额外占用）、拒答 `78.6%→0/14` 真拒答（SGLang `1/14`）、9/9 智力+3 路工具调用、Vision + 32K NIAH PASS、冷启 `32.6s`、`c=1` 峰 `107.2` / `c=4 200.8` / `84K` 预填 `9,569 tok/s` |
| **DeepSeek-V4.1-Flash-1017-Uncensored**<br>（40 层 MoE，384 专家，Engram + DSpark） | `deepseek41` | `MXFP4` · `ClampedSwiGLU`<br>✅ 原生 Vision (`c=2`) | **`1M`** / `4` | **`1.646M` 显存**<br>`+ 8 GiB` DDR5<br>（`~8.7M` 总池） | **现役 1017 无限制旗舰（`v27-ds41-1017u-s61-1m-gb64-lm2k-d7-nvfp4-vl`）**：`S=61`、38L `wo_b` 叠加、ZMM `M=3..4` 去溢出 + `64↔112` 弹性 SMT (`th=24`) + Engram 隔离核 `70/71`、冷启 `33.4s (-14.7%)`、首请求 TTFT `0.24s (3.9×)`、`c=2/4 152.2 / 209.9`（峰 `217.1`）、`81K` 预填 `9,448 tok/s`（保留 `v26` 回滚档） |
| **DeepSeek-V4.1-Flash-1017（官方版）**<br>（40 层 MoE，384 专家） | `deepseek41` | `MXFP4` · `ClampedSwiGLU`<br>✅ 原生 Vision (`c=2`) | `512K` / `4` | `1.53M` 显存<br>`+ 8 GiB` DDR5 | **现役官方旗舰（`v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl`）**：`S=61`、运行于 `v2.6` 弹性多核运行时，`agent_bench` `114.0/112.3`、`speed4 c=2/4` `160.4 / 207.2 tok/s`、53K `ΔNLL=+0.00038` PASS；与无限制版 100% 共享 `268.95 GiB` `XFW1` 与双傲腾 Engram |
| **Inkling-2-Small**<br>（594B 总参 / 17B 激活，48 层 MoE，384 专家，5L DSpark） | `inkling2` | **L0–39 `NVFP4` + L40–47 `MXFP8`**<br>`SiTU` 软截断<br>✅ 原生 23L ViT (`c=2`) | `546K` / `2` | `541K` 显存<br>`+ 6 GiB` DDR5 | **通用多精度 & NVMe 冷专家验证标杆（已归档）**：`S=32` + 非对称弹性热槽（`+9 NVFP4 / +23 MXFP8`）、4×9100 PRO `O_DIRECT + io_uring` 冷尾 `1.04%`、冷启 `30.3–34.1 s`、`6×4096 ΔNLL=-0.00342`、Copy `0/8`、Vision 全过、`64K NIAH 3,788` / `500K 1,616 tok/s` |
| **GLM-5.3-NVFP4**<br>（79 层 MoE，256 专家，L0–2 Dense + L78 MTP） | `glm_dsa` | **原生 `b12x_nvfp4`**（路由+共享全 NVFP4）+ **NVFP4 KV**（也支持 96G MXFP4+FP8 KV） | `512K` / `1`（72G）<br>`549K` / `2`（96G） | **72G：`587K` 纯显存 + `12G` DDR5（`~960K` 总池）**<br>96G：`28.19 GiB` FP8 KV | **现役 72 GB 单卡原生旗舰（`v2.8-glm53`）**：`S=20` 加权背包 `L78_MTP=64`、`52.90 GiB` 加载、`64K/520K` 预填 **`1,201 / 1,133 tok/s`**、`64K` Decode **`32.6`**、短流 **`30.7`**（纯内存 **`32.4`**）、40K 二级 KV 回载 `0.507s`、520K Needle & E2E 5/5 PASS、零超时零 Swap；96G 机 `c=2 46.33 tok/s`，见 [GLM-5.3 部署指南](docs/glm53-deployment.md) |
| **未来新 MoE 模型**<br>（如 Qwen3.8 / GLM-5 等） | `python/xflare_recipes/` 新增配方 | 随模型自动支持 `MXFP4 / NVFP4 / MXFP8` + `SwiGLU / SiTU` | 按显存定容 | 按显存定容 | 运行期 `crates/` 与 `csrc/` **零模型硬编码**，新模型直接复用三级存储、NVMe `io_uring` 冷专家引擎、Stage-DMA 与 Recall v3 |

---

## 支持的硬件

| 硬件维度 | 要求 / 支持范围 | 实测状态与说明 |
|---|---|---|
| **GPU（显卡架构）** | **NVIDIA Blackwell（SM120 单卡 `TP=1` 及多卡 `TP=2 / TP=4`）** | **RTX PRO 5000 72 GB** 已全量验证单卡 DS4.1 (`S=61`)、Inkling-2-Small (`594B`)、GLM-5.3 Native-NVFP4 (`S=20`)，以及 **DS4.1-1214 多卡 `TP2` (`S=120`, `16.11M` KV) 与 `TP4` (`S=240`, `c=16`, `20.71M` KV)**（支持跨 NUMA 均匀挂卡与每卡本地 PCIe 5.0 Stage-DMA）；**RTX PRO 6000 96 GB** 可直接放大 `--hot-slots`。暂不支持 SM90 / SM89 / SM86 / SM80 |
| **CPU（指令集与核心）** | **x86_64，必须支持 `AVX-512F + BW + VL + VBMI + BF16`** | **已验证**：AMD EPYC Zen 4（9004 系列）与 **Zen 5c（9K65 192C OEM 双路 384C）**；**架构兼容**：AMD Zen 4 / Zen 5 与 Intel Xeon 4th/5th/6th Gen。暂不支持无 AVX-512 VBMI+BF16 的老一代 CPU 与 ARM64 |
| **宿主内存与 NUMA** | **多通道 DDR5（推荐 ≥ 384 GiB；超容模型由 NVMe 冷尾承接）** | 支持最多 16 个 NUMA 节点；Scheme A `--vram-exclusive` 消除 VRAM/RAM 重复驻留、Scheme B 支持非均匀 32 行对齐切分、L3 `O_DIRECT + io_uring` 冷尾使 **594B 模型（350+ GiB 专家权重）在 384 GiB 整机上安全运行且全 8 节点 `MemFree >= 2.81 GiB`**。严禁配置静态 `nr_hugepages`（自动 100% 命中 2 MiB THP） |
| **PCIe 总线** | **推荐 PCIe 5.0 ×16**（兼容 PCIe 4.0 ×16） | PCIe 5.0 ×16 单上下文硬件 Stage-DMA 实测 **`52.1–57.5 GB/s`**；PCIe 4.0 ×16 可正常运行但冷预填速度受限于总线带宽 |
| **NVMe 存储** | **推荐带独立 DRAM 缓存的 PCIe 4.0/5.0 NVMe（支持多盘条带）** | 四盘 9100 PRO 条带化 `XFW v1/v2` 池冷加载 **`37.6 GB/s`**，并直接承接 `O_DIRECT + io_uring` 冷专家尾随机异步直读；超大嵌入表推荐 Optane P5800X 等低延迟盘。避免使用无 DRAM 缓存的消费级 SSD 承载冷池 |
| **系统与工具链** | **Linux `x86_64`**（内核支持 `io_uring`）· NVIDIA 驱动 595+ · CUDA 13.2+ · Rust 1.94+ | 离线 Core 导出阶段需要 Python 3.12+ / PyTorch / `b12x` / `Ignition`；运行期仅需单二进制 `xflare-serve` 与 `libcuda.so.1` |

---

## 测试机硬件配置

下文 DS4.1、Inkling-2-Small 与 72 GB GLM-5.3 Native-NVFP4 的测速、精度门禁与长稳压测均在以下单机平台实测：

| 部件 | 规格 |
|---|---|
| **GPU** | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，`73,415 MiB` / `71.12 GiB`，PCIe 5.0 ×16） |
| **CPU** | 2× AMD EPYC 9334（共 64 核 128 线程，Zen 4，AVX-512 BF16+VBMI，256 MiB L3，8-NUMA NPS4） |
| **内存** | 384 GiB DDR5-4800（24 通道，系统可用 `377 GiB`，`xflare-cpu` AVX-512 VBMI 核实测持续带宽 `455–530 GB/s`） |
| **存储** | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe，四盘条带 `XFW v1/v2` 专家池与冷尾，21% 严格均衡）· 2× Intel Optane P5800X 400 GB U.2（只读直挂 `188.8 GiB` Engram 表）· 1× Samsung 990 PRO 1 TB（工具链与 Core） |
| **系统与软件** | Ubuntu 24.04.4 LTS（Linux `7.0.0-44-generic`）· NVIDIA `595.112.07` · CUDA `13.2.86` · Rust `1.100.1` · PyTorch `2.14.1+cu132`（仅离线导出用） |

> 96 GB `GLM-5.3` MXFP4 + FP8 KV 方案为社区在 **96 GB SM120 单卡（RTX PRO 6000 级）+ ≥420 GiB DDR5** 主机上的实测结果（4 分片 XFW1 池约 `364 GiB`），详见 [部署指南](docs/glm53-deployment.md)。

---

## 实测速度与精度

单位 `tok/s`。DS4.1 / Inkling 的原始测速 JSON 冻结于 `bench/results/`；GLM-5.3 的验收记录见 [GLM-5.3 部署指南](docs/glm53-deployment.md)。

### 1. DeepSeek-V4.1-Flash-1017（`v2.6-ds41` · `S=61` · 512K / 4 并发）

两轮 `agent_bench`（`64K → 500K` 编码代理）与 `speed4`（`16K × 3,000` tok，`T=0`）实测，原始存档：[官方版](bench/results/v25_ds41_official_agent_bench_20261209/)、[官方版 v2.6 并发](bench/results/v26_ds41_official_speed4_20261209/)、[无限制版 v2.6](bench/results/v26_ds41_agent_bench_20261209/)、[53K 精度](bench/results/v24-r5-precision-nll-53k.json)。

| DSpark（`S=61` + Recall v3.5） | 轮 | 冷 prefill 64K | 冷 prefill 500K | decode（长回复） | 接受长度 | 每步 |
|---|:-:|---:|---:|---:|---:|---:|
| **官方版** | 1 | 7,390 | 8,458 | **114.0** | 3.15 | 27.6 ms |
|  | 2 | **8,891** | **8,844** | **112.3** | 3.13 | 27.9 ms |
| **官方版，4 并发合计** | — | — | — | **207.2** | 2.32 | 41.6 ms |
| **无限制版** | 1 | 7,347 | **9,517** | **112.5** | 3.10 | 27.6 ms |
|  | 2 | **8,722** | **8,915** | **111.3** | 3.01 | 27.0 ms |
| **无限制版，4 并发合计** | — | — | — | **199.4** | 2.30 | 46.2 ms |

> - 单趟 `<64K` 冷预填实测 **`10,268 tok/s`**（`256K` **`10,214`**、`480K` **`9,348`**），`256K` 续轮缓存 TTFT **`0.278 s`**（`99.99%` 命中），`agent_bench` 多轮续轮中位 TTFT **`0.60–0.64 s`**；`speed4` `c=1/2/4` 达 **`112.2 / 151.7 / 199.4 tok/s`**（官方版 `c=2/4` **`160.4 / 207.2 tok/s`**），短/长图原生 Vision 与 `3/3` NIAH 全 PASS。
> - 精度与长稳：三语料 `53,235` tok 精度门禁 **`ΔNLL = +0.00455 ≤ 0.005`（PASS）**，无限制版 38 层 `wo_b` SHA-256 位精确一致；单次 `~45 min` 全量压测累计 **`201.6 万`** 次层调用、`20.0 万` 次动态换槽，`gpu_wait_cpu` 降至 **`166.5 µs`**，`0` 超时。

> - **2026-12-15 `v2.7`（`1M` 上下文）同口径升级实测**（原始存档：[v27_ds41_20261215](bench/results/v27_ds41_20261215/)）：
>   - `1017-U` `v2.7` vs `v2.6`：冷启 **`39.08→33.35 s (-14.7%)`**、首请求 TTFT **`0.954→0.243 s (3.9×)`**、`c=2` **`148.0→152.2 (+2.8%)`**、`c=4` **`198.0→209.9`（峰 `217.1`, `+6.0%`）**、`81K` 预填 **`8,742→9,448`（峰 `9,567`, `+8.1%`）**、`18K` Recall TTFT **`3.64→3.21 s (-11.9%)`**；
>   - `1214-U` `v2.7`（`1M`, `1.646M` 显存 KV，零拷贝双傲腾 Engram）：冷启 **`32.61 s`**、首请求 TTFT **`0.232 s`**、`c=1` 均 `97.96`（峰 **`107.24`**）/ `c=2 143.65` / `c=4 200.77`、`84K` 预填 **`9,378–9,569 tok/s`**、7 轮 32K 图文前缀命中 **`98.4%–98.8%`**；14 题拒答 `78.6%→0/14` 真拒答（SGLang `1/14`）、9/9 智力+3 路工具调用、53,235-tok **`ΔNLL = +0.00017`**、Vision + 32K NIAH + WebUI `:8090 → :8000` 全 PASS。

### 1.1 DeepSeek-V4.1-Flash-1214 多卡扩展速览（`TP1 / TP2 / TP4` · 含原生 Vision）

在双路 `2× EPYC 9K65` + `RTX PRO 5000 72GB`（GPU 均匀挂载于双路 CPU，Vision + Recall + DSpark `d=7` 全开）上同口径实测，原始数据冻结于 [`bench/results/ds41_tp_scaling_20261216/`](bench/results/ds41_tp_scaling_20261216/)，完整 36 格长上下文高并发矩阵、与 8 卡全显存 TP8 对比及硬件升级评估详见 **[TP1/TP2/TP4 扩展测速与升级评估报告](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md)**：

| 配置（均开启 Vision） | 显存热槽 / 纯显存 KV | `c=1` (512t 均 / 峰 / 1024t) | `c=2` 合计 | `c=4` 合计（峰） | `84K` 冷预填 | `18K` Recall | GPU 热命中率 |
|---|---|---:|---:|---:|---:|---:|---:|
| **TP1 · 单 CPU**（`545 GB/s`，`GPU 0`） | `S=61` / `1.97M` | `83.9 / 88.9 / 98.5` | `94.8` | `163.8` (`166.5`) | `8,526` | `121.8` | `66.6%` |
| **TP1 · 双 CPU**（`1,073 GB/s`，`GPU 0`） | `S=61` / `1.97M` | `99.7 / 104.6 / 106.9` | `143.3` | `203.4` (`205.6`) | `8,669` | `129.9` | `65.6%` |
| **TP2 · 双 CPU**（`GPU 0,4`） | `S=120` / **`16.11M`** | **`166.7 / 190.0 / 169.8`** | **`253.8`** | **`368.3`** (`375.8`) | `6,127`\* | **`249.7`** | **`78.9%`** |
| **TP4 · 双 CPU**（`GPU 0,1,4,5`，`c=16`） | `S=240` / **`20.71M`** | **`244.8 / 282.2 / 316.4`** | **`416.5`** | **`657.9`** (`686.8`) | **`11,377`** | **`375.9`** | **`92.9%–96.8%`** |

> - **TP4 高并发长上下文矩阵（`C=1..16 × 8K..1M`，`20.71M` 纯显存 KV，零驱逐 `0` 超时）**：`C=1` 最高 **`398.5`**（`1Mx1` `329.0`）、`C=4` 重叠 **`701–919`**、`C=8` 重叠 **`1,009–1,227`**、`C=16`（半矩阵 `8K/32K/128K/512K`）合计 **`1,592 / 1,445 / 1,468 / 1,192`**（重叠 **`1,750 / 1,528 / 1,619 / 1,465`**，单流 `96–107 tok/s`），以半数显卡与 `44.6%` GPU 功耗达成同机 8 卡全显存 TP8 的 **`~63%–75%`** Decode 吞吐（\*TP2 `84K` 预填说明见[详细报告 §3.1](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md)）。

### 2. Inkling-2-Small（594B 混合精度 `NVFP4 + MXFP8` · 4×NVMe `io_uring` 冷专家）

`546K` 上下文 / `2` 并发（`S=32` + 非对称弹性热槽、`541K` 纯显存 KV + `6 GiB` DDR5、4×9100 PRO 冷尾 `1.04%`、23L ViT + 5L DSpark），原始存档：[stage3.4-inkling2-ab.json](bench/results/stage3.4-inkling2-ab.json)：

| 模式 | 单路 decode（`c=1`） | 2 并发合计（`c=2`） | `64K` 冷 prefill | `262K` 冷 prefill | `500K` 冷 prefill | `500K` 缓存 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| **XFlare `v0.2.0`（`S=32` 弹性热槽）** | **62.2**（R2 `61.2–64.4`） | **63.2**（R1 `74.5`） | **3,788**（NIAH） | **2,324** | **1,616** | **0.517 s** |

> 精度与稳定：`6×4096 ΔNLL = -0.00342`（PASS）、Copy `0/8` 差、Vision `4/4`+`16K`+双图全 PASS、`64K/262K` NIAH `100%`；冷启 `30.3–34.1 s`、`192` 次 NVMe `O_DIRECT + io_uring` 冷尾直读 `0` 驱逐 `0` 超时、8-NUMA 全节点 `MemFree >= 2.81 GiB`。

### 3. GLM-5.3-NVFP4（79 层 / 256 专家 · 共享 DSA + L78 MTP）

涵盖本机 **72 GB SM120 原生 Native-NVFP4 + NVFP4 KV 512K (`c=1`)**（原始存档：[v28_glm53_v5_520k.json](bench/results/v28_glm53_v5_520k.json)）与社区 **96 GB SM120 MXFP4 + FP8 KV 549K (`c=2`)** 实测，详见 [GLM-5.3 部署指南](docs/glm53-deployment.md)：

| 配置与硬件 | 短流 decode（`c=1`） | 长文 decode（`32K / 64K / 520K+`） | `2` 并发（`c=2`） | `32K` 冷 prefill | `64K` 冷 prefill | `520K+` 冷 prefill | 520K+ Needle |
|---|---:|---|---:|---:|---:|---:|:-:|
| **72 GB SM120 · `v2.8` Native-NVFP4（`S=20`, `587K+12G` KV）** | **30.7**（纯内存 **32.4** / 峰 `33.9`） | **`24.7 / 32.6 / 23.6`** | — (`c=1`) | **1,143** | **1,201** | **1,133** (`520K`) | **PASS** |
| **96 GB SM120 · ABI v10 MXFP4 + FP8 KV（`S=24`, `549K` KV）** | **34.1–38.5**（mean `36.2`） | `— / — / 40.8` (`532K`) | **46.33** | **1,486** | **1,421** | **1,258** (`532K`) | **PASS** |

> 72 GB `v2.8` 旗舰（`glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1`）加载 `52.90 GiB`，纯显存 NVFP4 KV **`586,944` tokens** + `12 GiB` DDR5 二级 KV（`5,825` 槽 `≈ +373K`，`2.0s` 分配）= **`~960K` 总池**；`40K` 前缀被 `520K` 驱逐后从 `12 GiB` 二级 KV 回载 TTFT 仅 **`0.507 s`**（较冷预填 `34.81 s` 快 `68.7×`）；`5.0%` 并行 `O_DIRECT` 冷尾下全程可用系统内存 **`9.51–10.82 GiB`**、**`SwapDelta = -1 MiB`**、**E2E 5/5 + 520K Needle PASS**、`182,092` 次层调用 **`0` 超时**。96 GB 方案详见 [部署指南 §7](docs/glm53-deployment.md)。

---

## 核心技术特性

1. **100% 模型无关多精度内核、宽 `M=1..12` 复用与 `64↔112` 动态弹性 SMT**：纯 Rust 8-NUMA AVX-512 VBMI+BF16 双内核覆盖 `MXFP4 / NVFP4 / MXFP8` 与 `SwiGLU / SiTU`，消除 `M=5..6` ZMM 寄存器溢出并扩展 `MAX_GROUP_M=12` 消除热冷专家二次读权；低并发坚守 `64` 物理核满带宽（`514–530 GB/s`），高并发（`routes≥16`）经无丢唤醒 `SeqCst` futex 弹性拉起至 `112` 线程（`15 ms` 泊车窗跨越 DSpark 步间空隙）；配合核内 `%globaltimer` `gpu_wait_cpu` 闭环遥测与 `Phase B` L1 栈累加（`0 / 61,440` 比特差），`gpu_wait_cpu` 压至 `166.5 µs`。
2. **纯 Rust 4×NVMe `O_DIRECT + io_uring` 冷专家引擎 + Scheme A/B 内存管理**：
   - **`XFW v2` 4 KiB 扇区对齐条带池**：支持异构层精度与非均匀 32 行对齐 NUMA 分片（Scheme B）；
   - **Scheme A `--vram-exclusive` 显存独占**：GPU 热专家不重复占 DDR5，通过 4 阶段零同步 D2H 驱逐回写 + H2D 晋升流水线动态换槽；
   - **L3 NVMe 冷尾直读（`crates/xflare-cpu/src/cold_tier.rs`）**：通过 Linux 原生 `io_uring` + `O_DIRECT` 绕过页缓存直接异步读取最冷尾专家，与 RAM 温专家计算双趟重叠，使超内存模型（594B on 384 GiB）稳态零驱逐、零超时运行。
3. **单上下文硬件 Stage-DMA（`52.1–57.5 GB/s`）+ W-TinyLFU 抗噪声影子窗换槽**：`StageDmaEngine` 与 `DynamicHotSwapper` 绑定 Helios 原生 `CUcontext`，结合 `4×4` 向量化重排、`CUevent` 逐块提前放行与 `cuBLAS` FP32 路由加速单趟 `64K/67K` Layer-Major 预填；Decode 端融合 `0xEF` 7-NUMA 锁页中转（`126 µs` 重排）、**W-TinyLFU 1-bit Doorkeeper + 3-bit 64 步衰减草图**过滤一次性噪声与 **`170 µs` GPU 慢腿降权保护**，步间耗时压至 `3.68 ms`。
4. **无损 GPU Context Recall v3.5（`16.01 MiB` 零额外显存）**：真 8 路组相联上下文哈希（含 64K 并行预填 `atomicMax` 防竞争修复）+ `16-token` 精确 LCS + `4×64K` 并发解码子环 + 链式后缀嫁接 + 低置信度近距 4-gram 冲突回退，通过 `7/7` 显存算子单测，兼容 packed speculative 与 DSpark。
5. **原生多模态视觉（`--vision`）+ 静默自热身 + 零侵入上游守卫**：支持 `DeepSeek-V4.1` Vision 与 `Inkling-2` 23L ViT（`image_concurrency=2`）；就绪前静默自热身消除首条冷请求抖动；`tools/check_upstream.py --strict`（40 符号 + 11 Rust 令牌 0 漂移）与 `scripts/upstream-rollback.sh` 保障上游周度同步安全可控。

---

## 更新记录

- **2026-12-16（`v0.5.0` · DS4.1 多卡 `TP2 / TP4` 混合 MoE 支持与硬件升级评估实测）**：新增零侵入、兼容既有 `XFW1` 池的 SM120 Blackwell **`TP2 / TP4`** 支持（ABI v10.2 `TpCoopDesc` + `hot_hits_ext[512]`、`W` 卡锁步动态热槽换槽、每卡本地 NUMA `W×PCIe 5.0` 并行 Stage-DMA、120 核并行 MXFP4 `256×128` / `n64_repack` 在线切片与 Blackwell Driver 595+ 非阻塞同步修复；TP1 全链路回归零破坏）。完成双路 `2× EPYC 9K65` 上 `TP1-1CPU (545 GB/s)` / `TP1-2CPU (1,073 GB/s)` / `TP2 (S=120, 16.11M KV)` / `TP4 (S=240, c=16, 20.71M KV)` 四档全开 Vision 基准及 TP4 `C=1..16 × 8K..1M` 36 格矩阵对比同机 8 卡全显存 TP8（TP4 `c=4 657.9/686.8`、`c=16` 重叠 **`1,750 tok/s`**、`512K×16` 零驱逐 `1,465 tok/s`、`gpu_hit=96.8%`、`0` 超时），详见 [TP1/TP2/TP4 扩展测速与升级评估报告](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md)。
- **2026-12-15（`v0.4.0` · DS4.1 `v2.7` 单会话 `1M` 提速 + `DeepSeek-V4.1-Flash-1214` 原生无限制版与零拷贝双傲腾共享）**：同步上游 `hyperflare-inference (15547d8)` / `recipes (58c86ad)` / `flashinfer (03328b4a)`（40 符号契约 `0` 漂移）；修复 MXFP4 `M=3..4` ZMM 溢出 + 向量化激活写回 + `24576` 预填中点图 + `XFLARE_ENGRAM_PIN_BASE=70`（消除上游 Engram CPU `2,3` 核抢占）+ 通用零拷贝 HF safetensors 伴随直读（共享双傲腾 `dsv41-1214-engram` 零额外空间）；`1017-U` 1M 启动 `-14.7%`、首请求 `3.9×`、`c=4 +6.0%`（峰 `217.1`）、`81K` 预填 `+8.1%`；内置零侵入 4-stream 残差流采集与 Rank-2 正交 `wo_b.{weight,scale}` 叠加层构造工具并实证 `1214-U` 拒答 `78.6%→0/14` 真拒答、9/9 智力+并发工具调用、`ΔNLL=+0.00017`、Vision + 32K NIAH + WebUI `:8090 → :8000` 全 PASS，详见 [无限制自制与消融手册](docs/UNCENSORED_ABLITERATION_GUIDE.md) 与 [交接报告](docs/HANDOVER.md)。
- **2026-12-13（`v0.3.0` · GLM-5.3 72 GB 原生 NVFP4 512K 旗舰 + DS4.1 弹性多核大版本）**：合入 ABI v10.1 与 GLM-5.3 配方，落地 72 GB 原生 NVFP4 + 587K 显存 + 12G DDR5 KV（40K 回载 `0.507s`）、YMM 混合核、并行 `O_DIRECT` 冷尾、DS4.1 `S=61` + `64↔112` 弹性 SMT（`c=4 207.2/199.4`）与 Recall v3.5，详见 [GLM-5.3 部署指南](docs/glm53-deployment.md) 与 [交接报告](docs/HANDOVER.md)。
- **2026-12-13（`main` · `v2.8-glm53` 旗舰 `v5`、12G 二级 KV 与 YMM 混合核）**：落地 YMM NVFP4 `M=1 R=2 lo/hi + M=2 R=4` 混合微核（`508.8 GB/s`）、Node-0 `0x0E` 优先溢出（`12G` Host KV `2.0s` 分配、40K 回载 `0.507s`）、并行 `O_DIRECT` 冷尾、`--weighted-knapsack (L78_MTP=64)` 与零显存双流 Decode Miss-GPU（可选），`v5` 达 `587K+12G` KV、`64K/520K` 预填 `1,201/1,133`、短流 `30.7–32.4`、`0` 超时、WebUI 双向切换与 DS4.1 无回归全过，见 [GLM-5.3 部署指南](docs/glm53-deployment.md)。
- **2026-12-13（`main` · `v2.7-glm53` 72 GB 单卡原生 NVFP4 512K 提速）**：新增原生 `b12x_nvfp4` 专家格式、Shared-NVFP4、NVFP4 KV 与 UVA Host Embed，在 72 GB 单卡跑通 `S=20` `547K` 纯显存 KV；落地 Rust `align=8`/16-row AVX-512 解包/`M=5..6` 提升与 Prefill `split=2` + Tile0 隐藏 Shared + Context Recall，520K 预填提至 `1,094 tok/s`（`-8.2s`）、CPU `p50=699 µs`、0 超时并上线 WebUI `XFLARE-GLM53`，具体见 [GLM-5.3 部署指南](docs/glm53-deployment.md)。
- **2026-12-11（`main` · 选择性合入 PR #1：ABI v10 + GLM-5.3 单卡配方）**：信箱升至 **ABI v10**（`hidden 6144` / `80` 热层 / `6,431,872 B`，含启动 ABI 强校验与无锁 futex 空闲休眠，旧 Core 需重导出）；新增社区贡献的 `GLM-5.3`（`glm_moe_dsa` 78L + L78 MTP，96 GB 单卡 `549K` / `c=2 46.33 tok/s`）配方、打包器与固定语料 NLL 门禁，具体见 [GLM-5.3 部署指南](docs/glm53-deployment.md)。
- **2026-12-09（`main` · `v2.6-ds41` 弹性多核与双卡上线）**：落地宽 `M=1..12`、`64↔112` 弹性 SMT、W-TinyLFU 换槽与 Recall v3.5，无限制 `speed4 c=4` 达 `199.4`（官方 `207.2`），WebUI 上线官方+无限制双卡并清理旧 Core，具体见 [交接报告](docs/HANDOVER.md)。
- **2026-12-09（`main` · `v2.5-ds41` 无损提速）**：DS4.1 默认 Core 升至 `S=61`（38L 无限制叠加、`1.53M` 显存 + `8G` DDR5 KV），落地核内 `gpu_wait_cpu` 遥测、`0xEF` `127 µs` 重排、`ds=4` 影子窗（`4.07 ms`）与 `agent_bench`/`speed4` 实测；沉淀 [混合推理方法论](docs/HYBRID_MOE_METHODOLOGY.md)，具体见 [交接报告](docs/HANDOVER.md)。
- **2026-12-08（`main` · 启动台精简与存储整理）**：DS4.1 无限制版归口单卡 `XFLARE-DS41-U`，`Inkling-2-Small` 验证结项归档并下线启动卡；收紧 WebUI 卡片高度并去底部裁切，具体见 [交接报告](docs/HANDOVER.md)。
- **2026-12-08（`v0.2.0` · 通用多精度与 NVMe 冷专家）**：核心引擎 100% 模型无关重构，升级 ABI v9，新增 AVX-512 VBMI `NVFP4`/`MXFP8` 核与 4×NVMe `io_uring` 冷尾引擎，完成 594B `Inkling-2-Small` 验证与上游守卫，具体见 [架构设计](docs/architecture.md) 与 [总表](docs/PLAN.md)。
- **2026-12-06（`v0.1.0` · 首个公开发布版）**：落地无损 GPU Context Recall v3、原生 DS4.1 Vision、静默自热身、`57.5 GB/s` 单上下文 Stage-DMA、`452×` Engram 核与 `DynamicHotSwapper v2`，具体见 [交接报告](docs/HANDOVER.md)。

---

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
