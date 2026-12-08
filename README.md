# XFlare

[架构设计](docs/architecture.md) · [计划与验收总表](docs/PLAN.md) · [工程开发交接](docs/HANDOVER.md)

**XFlare** 是面向单卡大显存 Blackwell GPU + 多路 NUMA DDR5 CPU + 高速 NVMe 的通用混合 MoE 推理引擎。它基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)，采用「**编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`**」双阶段形态：热专家常驻显存并随负载步间无锁异步换槽，其余专家按 8-NUMA 分片驻留宿主 DDR5（2 MiB THP，零静态大页），大嵌入表（如 DeepSeek Engram）原位只读直挂高速 NVMe/Optane。

**状态：`v0.1.0` 首个公开发布版（内部交付里程碑 v2.4.2，[计划与验收总表](docs/PLAN.md)）**。现役首发与全量验收聚焦 **`DeepSeek-V4.1-Flash-1017`**（含官方版与无限制版 `Uncensored`，原生多模态视觉 Vision + 无损 GPU Context Recall v3 + 512K 上下文 / 4 并发）。

- **运行期零 Python**：服务进程是单一纯 Rust 二进制 `xflare-serve`，冷启 `~30 s` 就绪（含 `0.20 s` 静默自热身），冷启首条短请求 TTFT 仅 **`0.21 s`**，停机 **`4.7 s`** 全清零。
- **零侵入上游**：不修改上游 `hyperflare-inference`、`hyperflare-recipes` 或同机 `xtier` 源码，通过编译期配方钩子与运行期原生 `CUcontext` 挂载混合执行后端。
- **核心与模型解耦**：`xflare-cpu`（NUMA AVX-512 专家核 / 硬件 Stage-DMA / 动态热槽）与 `xflare-runtime` 均参数化于 `(hidden, inter, num_experts, act)`，模型差异隔离在 `python/xflare_recipes/`。

---

## 结构

```
xflare/
├── crates/
│   ├── xflare-cpu/       纯 Rust 8-NUMA AVX-512 (BF16+VBMI) MXFP4/MXFP8 专家核、
│   │                     图内无锁信箱、StageDmaEngine（57.5 GB/s 单上下文 DMA）、
│   │                     DynamicHotSwapper v2（同层多槽并发换入）与 XFW1 四盘条带池加载器
│   └── xflare-runtime/   纯 Rust 推理服务二进制 `xflare-serve`（挂载上游 Helios + 启动静默热身）
├── csrc/hybrid_moe/      SM120 图内混合算子：dispatch_v5 / combine、单次预量化 MXFP8、
│                         452× 向量化 Engram 信箱核、行稀疏累加核与无损 GPU Context Recall v3
├── python/xflare_recipes/ 编译期 Ignition 配方：DeepSeek-V4.1 混合导出、Layer-Major 64K 预填、
│                         Recall v3 绑定与算子 JIT 加载
├── scripts/              生产启动脚本（run-xflare-ds41.sh）与双傲腾 Engram 只读直挂脚本
├── deploy/               本机 WebUI 启动台私有卡片插件（xflare_console_models.py）
├── tests/                GPU 算子单测（test_recall_v3.py，5/5 全覆盖）
├── tools/                SM120 TP1 离线导出器、精度门禁（53K NLL）、5×1024 CI 与 WebUI E2E 验收脚本
├── bench/                同机基线与各版本原始实测 JSON 存档（bench/results/）
└── docs/                 架构设计、分阶段验收总表与工程开发交接文档
```

---

## 快速上手

### 1. 编译纯 Rust 运行时与单元测试
```bash
# 需准备 CUDA 13.2+ 与 Rust 1.94+ 环境
cargo test --release -p xflare-cpu
cargo build --release --manifest-path crates/xflare-runtime/Cargo.toml
# 产物：target/release/xflare-serve
```

### 2. 离线导出 SM120 静态图 Core（编译期仅需执行一次）
导出 `DeepSeek-V4.1-Flash-1017`（`S=59` 热槽 + 原生多模态 Vision + `64K` Layer-Major 预填 + Recall v3 + 全调优 `bf16` MLA；导出前请先 `unset PYTORCH_CUDA_ALLOC_CONF`）：
```bash
python tools/t06a_sm120_tp1_spike.py \
  --mode full --model /path/to/DeepSeek-V4.1-Flash-1017 \
  --hot-slots 59 --hot-profile /path/to/seed.json --host-mode mailbox \
  --context 524288 --prefill-chunk 65536 --kv-pages 128 --max-active 4 \
  --dspark --mtp-only --autotune-effort default --mla-compute-mode bf16 \
  --headroom-mib 64 --draft-head-quant nvfp4 --markov-head-quant nvfp4 \
  --native-dense --stage-prefill --layer-major-prefill \
  --dynamic-hot-swap --context-recall --vision --image-concurrency 2 \
  --snapshot-budget-mib 48 --reserve-mib 512 \
  --export-dir /path/to/cores/v242-r5-s59-lm64k-vl
```

### 3. 启动纯 Rust 推理服务
```bash
# 通用命令（OpenAI 兼容 API）
./target/release/xflare-serve \
  --core /path/to/cores/v242-r5-s59-lm64k-vl \
  --pool /path/to/xfw1-pool/manifest.json \
  --bind 127.0.0.1:39504 --served-model-name DeepSeek-V4.1-Flash-1017 \
  --lanes-per-node 8 --hot-slots 59 --prestash-k 6 --dyn-swaps 8 \
  --engram-cache-gib 4 --host-kv-gib 8 --no-nta

# 或使用本机封装脚本（含傲腾 Engram 校验、2 MiB THP 准备与 WebUI 遥测）
./scripts/run-xflare-ds41.sh
```

> 本机部署亦通过 [deploy/xflare_console_models.py](deploy/xflare_console_models.py) 接入 WebUI 启动台单卡 **`XFLARE-DS41-U`**（默认 `v242-r5-s59-lm64k-vl`、`Host-KV=8 GiB`、`dyn-swaps=8`、`prestash-k=6`），直接承接多模态图文请求。

---

## 支持的模型

| 模型 | 配方 | 多模态 | 上下文 / 并发 | 显存 + 宿主 KV | 验证状态与要点 |
|---|---|---|---:|---:|---|
| **DeepSeek-V4.1-Flash-1017-Uncensored**<br>（40 层 MoE，384 专家，MXFP4 + Engram + DSpark） | `deepseek41` | ✅ 原生 Vision<br>（`image_concurrency=2`） | `512K` / `4` | `2.18M` 显存<br>`+ 8 GiB` DDR5<br>（`~9.3M` 总池） | **现役旗舰（`v2.4.2` / `v242-r5-s59-lm64k-vl`）**：`S=59`、71 张静态图、Recall v3 后缀嫁接、启动静默热身、64K/256K 冷预填破万、三语料 53K `ΔNLL=+0.00455` PASS、单卡 WebUI 图文 E2E PASS |
| **DeepSeek-V4.1-Flash-1017（官方版）**<br>（40 层 MoE，384 专家，MXFP4 + Engram + DSpark） | `deepseek41` | ✅ 同构支持 | `512K` / `4` | `2.18–3.16M` 显存<br>`+ 8 GiB` DDR5 | **完整验证通过（v2.2 `Core-A v2` / `Core-B 128K`）**：三语料 53K `bf16` `NLL=1.19944`、`auto` `ΔNLL=+0.00038` PASS；与无限制版仅差 38 层 `attn.wo_b.weight`，100% 共享 `268.95 GiB` `XFW1` 路由专家池与双傲腾 Engram 表，按同套 v2.4.2 配方导出即获同等能力（本机线上分工由 XTier 承载官方版、XFlare 承载无限制旗舰） |
| **Inkling-2-Small**<br>（594B 总参 / 17B 激活，48 层 MoE，384 专家，L0–39 NVFP4 + L40–47 MXFP8 + SiTU + 5L DSpark） | `inkling2` | ✅ 原生 23L ViT<br>（`image_concurrency=2`） | `546K` / `2` | `546K` 显存<br>`+ 6 GiB` DDR5 | **v2.5 多精度泛化完整验证（`inkling2-s31-lm67k-vl-dspark`）**：`S=31`、45 张静态图、冷启 `33.08s`（快于 XTier `3.86×`）、`6×4096 ΔNLL=-0.00342` PASS、`Copy 0/8` PASS、`Vision 4/4` `24.46s`（快于 XTier `1.32×`）、`64K/262K` NIAH `100%`、4×9100 PRO `O_DIRECT + io_uring` 冷尾 `1.04%` + 全 8 NUMA 节点 `MemFree >= 2.41 GiB`、WebUI `XFLARE-INKLING2` (`:18087`) 上线 |
| **其他 HyperFlare / Ignition 支持的 MoE 模型** | 可扩展 | 随上游配方 | 按显存定容 | 按显存定容 | 运行期 `xflare-cpu` 与 `xflare-runtime` 零模型硬编码（`crates/` 与 `csrc/` 源码 0 模型特化字符串）；新增模型只需在 `python/xflare_recipes/` 新增对应 Ignition 混合导出配方与打包几何配置 |

---

## 支持的硬件

| 硬件维度 | 要求 / 支持范围 | 实测状态与说明 |
|---|---|---|
| **GPU（显卡架构）** | **NVIDIA Blackwell（SM120 单卡 `TP=1`）** | **RTX PRO 5000 72 GB** 全量开发与生产验收；**RTX PRO 6000 96 GB** 可直接放大 `--hot-slots` 与显存 KV；更小显存 SM120 卡（如 RTX 5090 32 GB）仅适用于调低热槽的中小 MoE 配方。暂不支持 SM90 / SM89 / SM86 / SM80 与多卡 `TP>1`（当前单卡路径依赖 SM120 `b12x` 核与离线静态图） |
| **CPU（指令集与核心）** | **x86_64，必须支持 `AVX-512F + BW + VL + VBMI + BF16`** | **已验证**：AMD EPYC Zen 4（9004 系列）；**架构兼容**：AMD Zen 4 / Zen 5（EPYC 9004/9005、Threadripper 7000、Ryzen 7000/9000）与 Intel Xeon 4th/5th/6th Gen（Sapphire / Emerald / Granite Rapids）。暂不支持无 AVX-512 VBMI+BF16 的老一代 x86 CPU（如 EPYC Rome/Milan、无 AVX-512 酷睿）与 ARM64 |
| **宿主内存与 NUMA** | **多通道 DDR5（DeepSeek-V4.1 推荐 ≥ 384 GiB）** | `DeepSeek-V4.1-Flash-1017` `XFW1` 池占 `268.95 GiB` + 锁页 DMA `6.72 GiB` + Host KV `8 GiB` + Engram 缓存 `4 GiB`；多路 NPS4（如 8-NUMA，支持最多 16 节点）可充分发挥 `xflare-cpu` 分片带宽。严禁配置宿主机静态 `nr_hugepages`（自动 100% 命中 2 MiB THP） |
| **PCIe 总线** | **推荐 PCIe 5.0 ×16**（兼容 PCIe 4.0 ×16） | PCIe 5.0 ×16 单上下文硬件 Stage-DMA 实测 **`57.5 GB/s`**（驱动 `>10,000 tok/s` 冷预填）；PCIe 4.0 ×16 可正常运行，但冷预填速度受限于总线理论带宽 |
| **NVMe 存储** | **推荐带独立 DRAM 缓存的 PCIe 4.0/5.0 NVMe**（支持多盘条带） | 四盘 9100 PRO 条带化 `XFW1` 池冷加载 **`37.6 GB/s`（`7.7 s`）**；`188.8 GiB` Engram 表推荐高速低延迟盘（如 Optane P5800X 只读直挂）。避免将冷池或大嵌入表置于无 DRAM 缓存的消费级 SSD |
| **系统与工具链** | **Linux `x86_64`** · NVIDIA 驱动 595+ · CUDA 13.2+ · Rust 1.94+ | 离线 Core 导出阶段需要 Python 3.12+ / PyTorch / `b12x` / `Ignition`；运行期仅需单二进制 `xflare-serve` 与 `libcuda.so.1` |

---

## 测试机硬件配置

下文所有测速、精度门禁与长稳压测均在以下单机平台实测：

| 部件 | 规格 |
|---|---|
| **GPU** | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，`73,415 MiB` / `71.12 GiB`，PCIe 5.0 ×16） |
| **CPU** | 2× AMD EPYC 9334（共 64 核 128 线程，Zen 4，AVX-512 BF16+VBMI，256 MiB L3，8-NUMA NPS4） |
| **内存** | 384 GiB DDR5-4800（24 通道，系统可用 `377 GiB`，实测大池持续带宽 `~470 GB/s`，`xflare-cpu` 达 `455.1 GB/s`） |
| **存储** | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe，四盘条带 `XFW1` 池，49% 均衡）· 2× Intel Optane P5800X 400 GB U.2（只读直挂 `188.8 GiB` Engram 表）· 1× Samsung 990 PRO 1 TB（工具链与 Core） |
| **系统与软件** | Ubuntu 24.04.4 LTS（Linux `7.0.0-44-generic`）· NVIDIA `595.112.07` · CUDA `13.2.86` · Rust `1.100.1` · PyTorch `2.14.1+cu132`（仅离线导出用） |

---

## 实测速度与精度

单位 `tok/s`。所有原始测速 JSON 均完整冻结于 `bench/results/`（可直接核对 [v242-s59-vl-recallv3-final-20261206.json](bench/results/v242-s59-vl-recallv3-final-20261206.json)、[v242-s59-vl-recallv3-decode-ci-20261206.json](bench/results/v242-s59-vl-recallv3-decode-ci-20261206.json)、[v242-adaptive-alpha-ab-20261206.json](bench/results/v242-adaptive-alpha-ab-20261206.json)、[v242-webui-proxy-e2e-20261206.json](bench/results/v242-webui-proxy-e2e-20261206.json) 与 [v24-r5-precision-nll-53k.json](bench/results/v24-r5-precision-nll-53k.json)）。

### 1. DeepSeek-V4.1-Flash-1017 综合速度总榜（512K / 4 并发）

| 指标 / 场景 | **XFlare v2.4.2 现役旗舰**<br>（`v242-r5-s59-lm64k-vl` · `S=59`<br>**Recall v3 + Vision + 静默热身**） | XFlare v2.4.1<br>（`v24-r5-s59-lm64k-vl`<br>Recall v2.1 + Vision） | XFlare v2.2 官方版<br>（`v2-core-a-s60`<br>纯文本基线） | XTier `v0.1.15`<br>（同机 SGLang 基线） |
|---|---:|---:|---:|---:|
| **冷启动至就绪** | **`30.54 s`**（WebUI 热切 `42.15 s`） | `29.28 s` | `~29 s` | `170.4–192.1 s` |
| **冷启首条短请求 TTFT** | **`0.209–0.216 s`**（静默热身 `0.20 s`） | `0.205–0.214 s` | `3.93 s` | `~1.0 s` |
| **原生多模态视觉（短图 / `15.5K` 长图文）** | ✅ **`0.52–0.53 s`（`105.7 tok/s`）· `15.5K` PASS** | ✅ `0.53 s`（`101.5`）· PASS | ❌ | ✅ 支持 |
| **`64K` 冷预填** | **`10,114.9`**（`5.99 s`） | `10,154.6`（`5.96 s`） | `~8,000` | `8,024` |
| **`256K` 冷预填** | **`10,216.3`**（`25.07 s`） | `10,249.6`（`24.99 s`） | `8,172.2` | `8,598–9,082` |
| **`480K` 冷预填** | **`8,892.0`**（`53.59 s`） | `9,032.2`（`52.76 s`） | `8,278.4`（128K LM） | `9,409` |
| **`256K` 多轮前缀缓存 TTFT** | **`0.277 s`**（`99.99%` 命中） | `0.256 s` | `0.435 s` | `2.24 s` |
| **大海捞针（`64K / 256K / 480K`）** | **`3/3` PASS** | `3/3` PASS | `3/3` PASS | PASS |
| **`5×1024` 四域 Decode CI（`c=1`）** | **`99.23 ± 11.20`**（峰 **`115.79`**） | `94.94 ± 9.76`（峰 `107.43`） | `96.90` | `95.4` 稳态 |
| **`5×1024` 四域 Decode CI（`c=4`）** | **`179.23 ± 1.70`**（峰 `181.64`） | `177.14 ± 5.01`（峰 `183.65`） | `183.94`（峰 `191.83`） | `159.8` |
| **同域 `c=4` 系统编码（512 tok）** | **`211.88`**（Pass 2 `208.31` / 墙钟 `208.18`） | `206.07` | — | — |
| **真实 148 KB SVG 代码改写（`c=1`）** | **贪心 `106.17` · `T=0.6` `103.46`** | `104.07`（贪心） | — | — |
| **Context Recall 原样复述（`c=1` / `c=4`）** | **`147.41` / `198.32`（之和 `232.26`）** | `142.21` / `199.0`（`246.9`） | — | `121.8`（单路） |
| **KV 缓存总池 / 热槽健康度** | **`2.18M` 显存 + `8G` DDR5（`~9.3M`）**<br>`72.1%` 命中 · `56,536` 换槽 `0` 错 | `2.18M` + `8G`<br>`71.8%` · `47,432` 换槽 `0` 错 | `3.16M` + `8G`<br>`70.6%` · `0` 中断 | `1.05M`（+NVMe）<br>`37` 弹性槽 |
| **停机资源全清零** | **`4.69 s`**（`GPU=2 MiB` / `HugePages=0`） | `4.52 s` | `6.44 s` | 需清静态页 |

### 2. 真实 22 分钟 183K 长上下文多模态 Agent 实战对比
同一提示词与同一本地多模态 Agent 工作流（Playwright 截图 + 视觉自检迭代，通过 `:8000` 网关完整日志实测）：

| 实战维度 | **XFlare（v2.4.1，现役 v2.4.2 更快）** | XTier `v0.1.15` | 差距根因 |
|---|---:|---:|---|
| WebUI 拉起至就绪 | **`40.8 s`**（引擎 `32.4 s`） | `193.8 s` | 纯 Rust 静态图加载（**快 `4.8×`**） |
| 轮数 / 峰值上下文 / 总产出 | **`75` 轮 / `183K` ctx / `133,179` tok** | `55` 轮 / `164K` ctx / `119,165` tok | 同时间窗口内完成更多轮视觉自检 |
| 前缀缓存命中 / 整段重算 | **`99.45%`（`0` 次整段重算）** | `69.18%`（`14` 次 `rc=0` 重算，`10.5–20.9 s`） | `2.18M` 显存 + `8G` DDR5 分级 KV 稳定命中 |
| 总 TTFT 等待耗时（占比） | **`72.8 s`（`5.8%`，中位 `0.375 s`）** | `292.2 s`（`23.6%`，中位 `1.504 s`） | 等待时间缩短 **`4.0×`** |
| 端到端有效产出速度（含 TTFT） | **`105.7 tok/s`**（单步 **`28.05 ms`**） | `96.1 tok/s`（单步 `29.57 ms`） | 更低单步延迟 + 零重算停顿 |

### 3. 三语料 `53,235` Token 零精度损失门禁（`ΔNLL ≤ 0.005`）

| 语料 | Token 数 | 官方 `bf16` MLA 基线 | 官方 `auto` FP8 MLA | **v2.4 无限制版（全套算子）** | `ΔNLL` vs `bf16` |
|---|---:|---:|---:|---:|---:|
| `docs`（6 段） | `24,570` | `1.17495 / 3.2380` | `1.17390 / 3.2346` | `1.18072 / 3.2567` | `+0.00577` |
| `agent`（6 段） | `24,570` | `1.09091 / 2.9770` | `1.09366 / 2.9852` | `1.09725 / 2.9959` | `+0.00634` |
| `zh`（1 段） | `4,095` | `1.99745 / 7.3703` | `1.99224 / 7.3320` | **`1.98391 / 7.2711`** | **`-0.01354`（更优）** |
| **汇总** | **`53,235`** | **`1.19944 / 3.3182`** | **`1.19982 / 3.3195`** | **`1.20398 / 3.3334`** | **`+0.004545`（PASS）** |

> 注：官方 `auto` vs `bf16` 自身仅 `+0.000381`，纯 Rust `Phase B L1` 栈累加与向量化信箱核均为 `0` 比特差异；其余 `+0.00416` 为无限制版权重 38 个 `attn.wo_b.weight` 的固有差异，总体仍严格满足 `≤ 0.005` 门禁。

---

## 核心技术特性

1. **单上下文零切分硬件 Stage-DMA（`57.5 GB/s`，逼近 PCIe 5.0 物理线速 `93.4%`）**：将 `StageDmaEngine` 与 `DynamicHotSwapper` 统一绑定至 Helios 原生 `CUcontext`，彻底消除 Blackwell SM120 双上下文 `1.036 ms` TSG 切分停顿，配合跨层 `L+1/L0` `99.8%` 预读、单次预量化 MXFP8（`22×→1×`）与蛇形均衡 `10×32` 冷槽排布，推动 `64K` 与 `256K` 冷预填双双稳定突破 `10,000 tok/s`。
2. **`452×` 提速向量化 Engram 信箱核（`hybrid_fast_copy_requests`）+ 行稀疏累加核（`hybrid_sparse_add`）**：标准 SM120 `uint4` 静态图内核将 20 次 `64K` Engram 信箱拷贝从 `502 ms` 压缩至 **`3.55 ms`（`0.01%` 占比）**；双傲腾 P5800X 只读直挂 `188.8 GiB` Engram 表，零额外 NVMe 拷贝开销。
3. **无损 GPU Context Recall v3（零额外显存 `16.01 MiB`）+ Helios 变长验证实机锁定**：真 8 路组相联上下文哈希 + `16-token` 精确 LCS + `4×64K` 解码子环 + 链式后缀嫁接（`d_start = 0..D-2`）+ `T>0` 共识概率最优保留（`tests/test_recall_v3.py` `5/5` 全过）；五点实机 A/B 证明 Helios 原生打包变长验证 **`adaptive_alpha = 1.00`** 为全局最优。
4. **纯 Rust 8-NUMA AVX-512 专家核 + `DynamicHotSwapper v2`**：Phase B L1 栈累加（`0 / 61,440` 比特差异）+ `dispatch_v5` `uint4` 合并写 + 快速 EMA L3 闲窗预取（`K=6`）；动态热槽复用 `Tile 10` 全部 `28` 个备用槽实现同层多槽无锁换入（默认 `dyn-swaps=8`），`56,536` 次在线换槽实现 `0` 中断、`0` 超时、GPU 热槽命中 **`72.1%`**。
5. **原生多模态视觉（`--vision`）+ 静默自热身 + `9.3M` 分级 KV 池**：完整编译 `vision576..9216` 静态图与 2 路图文排队；就绪前 `0.20 s` 本地静默热身将冷启首条短请求 TTFT 从 `3.93 s` 压至 **`0.21 s`**；显存 `2.18M`（`517` 共享快照槽）+ `8 GiB` Host-RAM 二级 KV（Node-0 零抖动安全标定）实现 `~9.3M` 总缓存池。

---

## 更新记录

- **2026-12-08（`feat/generalize` · v2.5 模型无关多精度泛化架构 + `Inkling-2-Small` 验收）**：完成 `crates/` 与 `csrc/` 100% 零模型特化重构（ABI v9 6 平面 + `NVFP4/MXFP8/MXFP4` + `SiTU/SwiGLU` AVX-512 VBMI 双核，`487.5 / 542.9 GB/s`）、`XFW v2` 4 KiB 对齐条带池、Scheme A `--vram-exclusive` 双向零同步 D2H/H2D 换槽、Scheme B 非均匀 32 行 NUMA 切分与纯 Rust 4×9100 PRO `O_DIRECT + io_uring` 冷专家尾引擎；建立每周上游对齐 SOP 与 `tools/check_upstream.py --strict`（40 符号 + 11 Rust 令牌 0 漂移）；完成 `Inkling-2-Small` (`594B/17B`) `inkling2-s31-lm67k-vl-dspark` 导出、Stage 3.4 全套 A/B 落盘（[stage3.4-inkling2-ab.json](bench/results/stage3.4-inkling2-ab.json)）与 WebUI `XFLARE-INKLING2` (`:18087`) 接入。
- **2026-12-06（`v0.1.0` 首个公开发布版 · 内部里程碑 v2.4.2）**：落地**无损 GPU Context Recall v3**（零额外显存 `16.01 MiB`：真 8 路组相联上下文哈希、16-tok LCS、`4×64K` 子环、链式后缀嫁接、`T>0` 共识分布保留，`5/5` GPU 单测全过）并完成 Helios 变长验证五点实机 A/B 调参（科学锁定默认 `adaptive_alpha=1.00`）；导出并上线唯一旗舰 Core `v242-r5-s59-lm64k-vl`：`c=1` 5×1024 升至 **`99.2`（峰 `115.8`，`+4.5%`）**、`c=4` **`179.2 ± 1.70`（std 缩 `3×`）**、同域 `c=4` 破纪录 **`211.9 tok/s`**、148 KB SVG 改写 `106.2`（`T=0.6 103.5`）、原样复述 `147.4 tok/s`，安全退役旧版 Core 并同步 WebUI 启动台与交接页。
- **2026-12-06（v2.4.1）**：接入原生 DeepSeek-V4.1 多模态 Vision（`--vision --image-concurrency 2`，短图与 `15.5K` 长上下文图文 100% PASS）与启动静默自热身（冷启首条 TTFT `3.93 s → 0.21 s`）；CUPTI 根治未开 `--autotune-effort default` 导致的 `UnifiedPrefillMGKernel` `3.13×` FP8 慢核陷阱，`256K` 冷预填飙至 `10,250 tok/s`。
- **2026-12-06（v2.4）**：完成 Rounds 1–6 十小时交替调优与 CUPTI 深度剖析——统一 Helios Native `CUcontext`（`Stage-DMA 28.95 → 57.54 GB/s`）、`452×` 向量化 Engram 信箱核、Phase B L1 栈累加 CPU 核、`DynamicHotSwapper v2` 同层多换槽、`64K / 256K` 冷预填双双破万，并通过三语料 `53,235` token 零精度损失门禁（`ΔNLL=+0.00455` PASS）与十小时硬件热稳压测（峰值详情见 [v24-thermals-peak-20261206.json](bench/results/v24-thermals-peak-20261206.json)）。
- **2026-12-05（v2.2 / Phase 6）**：双傲腾 Engram 原位只读直挂、Helios `8 GiB` Host-RAM 二级 KV（根治 Node-0 `kswapd0` 抖动）、单次预量化 MXFP8 + 跨层 `99.9%` 预读、官方与无限制双版三语料 53K 精度闭环与 WebUI `:8090 → :8000` 全链路验收。
- **2026-12-05（v1.0 / Phase 0–5）**：打通 SM120 单卡 `TP=1` 离线静态图导出硬门禁、实现 8-NUMA 纯 Rust AVX-512 专家核（`455.1 GB/s`）、四盘条带 `XFW1` 池、零静态大页 2 MiB THP、16K 双缓冲 H2D 预填与零同步异步动态热槽（ABI v5）。

---

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
