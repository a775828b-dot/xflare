# XFlare

[架构设计](docs/architecture.md) · [混合推理方法论](docs/HYBRID_MOE_METHODOLOGY.md) · [DS4.1 多卡测速报告](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md) · [4+4 线上踩坑与网关总结](docs/DS41_4X2_PRODUCTION_LESSONS.md) · [GLM-5.3 部署指南](docs/glm53-deployment.md) · [计划总表](docs/PLAN.md) · [更新日志](CHANGELOG.md) · [开发交接](docs/HANDOVER.md)

**XFlare** 是面向单卡（`TP1`）与多卡（`TP2 / TP4`）Blackwell GPU + 多路 NUMA DDR5 + NVMe 的**模型无关通用多精度混合 MoE 推理引擎**，基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)，采用「编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`」双阶段架构。

- **三级混合专家存储（VRAM → 多路 NUMA DDR5 → 可选 NVMe）**：热专家驻留显存并步间无锁动态换槽；温专家按 NUMA 分片驻留 DDR5；超大嵌入表（DeepSeek Engram）支持驻留内存或只读直挂 Optane/NVMe；超内存冷尾可选纯 Rust `O_DIRECT + io_uring` 直读。
- **100% 模型无关运行期**：纯 Rust/CUDA 底座零模型特化分支，原生支持 `MXFP4` / `NVFP4` / `MXFP8` 与 `SwiGLU` / `SiTU`，在 ABI v10 范围内新模型只需在 `python/xflare_recipes/` 增加编译期配方。
- **运行期零 Python & 最小上游边界**：单一二进制 `xflare-serve` 服务；上游 `hyperflare-recipes` 与 `flashinfer` 零修改，`Helios` 运行时仅含可选轻量补丁 `patches/helios-xflare-runtime.patch`（用于 `XFLARE_ENGRAM_PIN_BASE` 核隔离、HF safetensors 零拷贝 Engram 伴随直读，以及多模态 Prefill 完成后随 GPU fence 提前归还 `image_slot`），内置 `tools/check_upstream.py --strict` 契约守卫。

## 结构

```
crates/
├── xflare-cpu/       纯 Rust 多精度 AVX-512 MoE 引擎、拓扑自适应 19:10 线程池、MPOL_INTERLEAVE、Stage-DMA、零 CE0 阻塞换槽与 0-VmLck REST
├── xflare-runtime/   纯 Rust Helios 静态图服务进程（xflare-serve），支持 Recall v3/v4 双档自动调度与 ZKV1 内存 KV 卸载
└── xflare-gateway/   纯 Rust 进程外 HTTP/SSE 网关（OpenAI Chat/Responses + Anthropic Messages 真流式 + CanonicalImageLru 100% KV 命中）
csrc/                 CUDA 信箱、步间 Op-2A/2B/2C 融合采样核、动态热槽与无损 GPU Context Recall v3.6 / v4 (81.01 MiB Full-1M SAM) 核
python/xflare_recipes/ 编译期 Ignition 混合导出配方（DeepSeek-V4.1 TP1/TP2/TP4、GLM-5.4-NVFP4 VL 512K + DFlash2、Op-2 运行期钩子、adaptive_topk 并发混合分流、GLM-5.3、Inkling-2）
tools/ scripts/       离线导出器（export_ds41_tp.py 等）、上游守卫（check_upstream.py）与一键启动脚本
gateway_console/      独立于引擎的 OpenAI 前缀粘滞多 Key 网关（:8000）与零依赖 WebUI 运维启动台（:8100）
bench/ tests/ docs/   验收与矩阵测速脚本、原始 JSON 结果、单测与专题报告
```

## 快速上手

### 1. 编译纯 Rust 运行时
```bash
# 需准备 CUDA 13.2+ 与 Rust 1.94+（x86_64 AVX-512F+BW+VL+VBMI+BF16）
cargo test --release -p xflare-cpu
CARGO_TARGET_DIR=target cargo build --release --manifest-path crates/xflare-runtime/Cargo.toml
CARGO_TARGET_DIR=target cargo build --release --manifest-path crates/xflare-gateway/Cargo.toml
# 产物：target/release/xflare-serve 与 target/release/xflare-gateway
```

### 2. DeepSeek-V4.1-Flash（`TP1` / `TP2` / `TP4`，复用单份 `XFW1` 专家池）
导出前请先 `unset PYTORCH_CUDA_ALLOC_CONF`：
```bash
# TP1（单卡 72 GB，DeepSeek-V4.1-Flash-1214 v0.11.0：S=61 + stage_min_tokens=8192 + SM120 Selective Top-K (64,28) + G0 抗割线平衡调度 + 150-Slab 2 MiB THP 防 Bélády 整层钉住 + P2-1 Pre-Gate + P2-2 Combine L2 Prefetch + 60 MiB Persisting L2 + Op-2A/2B/2C + Recall v3/v4 双档 + Vision）
python tools/t06a_sm120_tp1_spike.py \
  --mode full --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --weight-overlay /path/to/wo_b_overlay.safetensors \
  --hot-slots 61 --hot-profile /path/to/xflare-seed-1214-40l.json --host-mode mailbox \
  --context 1048576 --graph-budget 32 --prefill-chunk 65536 --lm-sub-chunk 2048 --stage-tile-experts 32 \
  --stage-min-tokens 8192 --extra-mid-buckets 1536 --stage-ring-bufs 2 \
  --max-moe-chunk 16384 --kv-pages 128 --max-active 4 \
  --dspark --draft-tokens 7 --mtp-only --autotune-effort default --mla-compute-mode bf16 \
  --headroom-mib 512 --draft-head-quant nvfp4 --markov-head-quant nvfp4 \
  --native-dense --stage-prefill --layer-major-prefill \
  --dynamic-hot-swap --context-recall --recall-tier auto --vision --image-concurrency 2 \
  --snapshot-budget-mib 256 --reserve-mib 512 \
  --export-dir /path/to/cores/v0110-ds41-1214u-s61-1m-gb32-lm2k-bp8k-1536-d7-nvfp4-vl

# TP2（2 卡 72 GB，S=114 + 64K Layer-Major ring2 + 10.84M 显存 KV + c=12 + Vision）
python tools/export_ds41_tp.py \
  --world-size 2 --devices 0,4 --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --hot-slots 114 --max-concurrency 12 --prefill-chunk 65536 \
  --layer-major-prefill --lm-sub-chunk 4096 --stage-ring-bufs 2 \
  --image-concurrency 2 --draft-tokens 7 \
  --output /path/to/cores/ds41-1214-tp2-s114-c12-64k-lm4k-ring2-vl

# TP4（4 卡 72 GB，64K Layer-Major + c=24 + Vision；20M KV 档用 --hot-slots 186）
python tools/export_ds41_tp.py \
  --world-size 4 --devices 0,1,2,3 --model /path/to/DeepSeek-V4.1-Flash-1214 \
  --hot-slots 186 --max-concurrency 24 --graph-budget 80 --token-capacity 192 \
  --prefill-chunk 65536 --layer-major-prefill --lm-sub-chunk 4096 --stage-ring-bufs 2 \
  --image-concurrency 2 --draft-tokens 7 \
  --output /path/to/cores/ds41-1214-tp4-s186-c24-64k-lm4k-ring2-vl

# 运行期启动示例（TP2/TP4 均通过 --engram-storage ram|disk 切换内存或双 NVMe Engram）
XFLARE_STAGE_SLABS=128 ./target/release/xflare-serve \
  --core /path/to/core-dir \
  --publisher-keys /path/to/development-publisher.json \
  --pool /path/to/xfw1-pool/manifest.json \
  --devices 0,1,2,3 --max-concurrency 24 --hot-slots 186 --lanes-per-node 96 \
  --bind 127.0.0.1:8000 --served-model-name DeepSeek-V4.1-Flash-1214 \
  --engram-storage ram --host-kv-gib 400 --kv-compression cpu \
  --prestash-k 2 --dyn-swaps 12 --gpu-reserve-gib 1.0 --no-nta
```

### 3. GLM-5.4-NVFP4（`TP1` 72 GB · 24L Vision + 512K 368B NVFP4 KV + DFlash2 `d=7` + Recall v4）
```bash
# 1) 将原生 NVFP4 权重打包为四盘均衡 XFW2 专家池（自动识别 language_model.layers / text_config）
./target/release/xflare_pack_glm \
  --model-dir /path/to/GLM-5.4-NVFP4 \
  --out-dirs /path/to/pool-disk1,/path/to/pool-disk2,/path/to/pool-disk3,/path/to/pool-disk4 \
  --native-nvfp4 --xfw-v2 --include-mtp --num-nodes 8

# 2) 四盘分流离线导出 512K c=4 旗舰 Core（368B NVFP4 KV + stage_min_tokens=8192 + Selective Top-K 16/48/80/112/160 + DFlash2 d=7 + Recall v3）
unset PYTORCH_CUDA_ALLOC_CONF
python tools/export_glm54_tp1.py \
  --model /path/to/GLM-5.4-NVFP4 \
  --hot-slots 16 --hot-profile /path/to/glm54_hot_profile.json \
  --context 524288 --prefill-chunk 32768 --lm-sub-chunk 4096 --max-active 4 \
  --stage-prefill --stage-min-tokens 8192 --stage-ring-bufs 2 \
  --nvfp4-kv --dflash2 --draft-tokens 7 --context-recall --recall-tier auto \
  --vision --image-concurrency 2 --host-embedding \
  --export-dir /path/to/cores/v0110-glm54-nvfp4-vl-512k-kv368-dflash2-c4-bp8k-r2

# 3) 一键启动（384 GiB 主机默认 COLD_TAIL_PCT=8.5 + HOST_KV_GIB=12，保留 >=20 GiB MemAvailable、0 Swap）
./scripts/run-xflare-glm54.sh
```

### 4. 社区独立 `xflare-gateway` 网关（开箱兼容第三方 Agent / MCP 客户端）
若宿主机未部署独立代理，可直接启动纯 Rust `xflare-gateway`（默认 `:8000 -> 127.0.0.1:39504`），自动提供 OpenAI `/v1/chat/completions`、Anthropic `/v1/messages`（缓存去重 `input_tokens`、`thinking` 保留）与 OpenAI `/v1/responses`（`reasoning` 折叠、并行 `function_call` / `custom_tool_call` 聚合）、MCP 工具名无歧义归一、`developer->system` / `[512k]` 后缀清洗与多模态 `CanonicalImageLru` `100%` KV 命中：
```bash
# 方式 A：独立启动网关（默认监听 0.0.0.0:8000，转发至 127.0.0.1:39504）
./scripts/run-xflare-gateway.sh

# 方式 B：随模型脚本一键伴随拉起（默认留空不启用，与已有 :8000 代理零冲突）
XFLARE_GATEWAY_PORT=8000 ./scripts/run-xflare-glm54.sh
# 或：XFLARE_GATEWAY_PORT=8000 ./scripts/run-xflare-ds41.sh
```

### 5. Inkling-2-Small & GLM-5.3-NVFP4（单卡 `TP1`）
- **Inkling-2-Small（594B `NVFP4+MXFP8` + 4×NVMe `io_uring` 冷尾）**：使用 `tools/export_inkling2.py` 导出并运行 `./scripts/run-xflare-inkling2.sh`。
- **GLM-5.3-NVFP4（79L + L78 MTP，72 GB 原生 NVFP4 512K / 96 GB 549K）**：使用 `tools/t06b_glm_dsa_tp1.py` 导出并运行 `./scripts/run-xflare-glm53.sh`，完整步骤见 [GLM-5.3 部署指南](docs/glm53-deployment.md)。

## 支持的模型与硬件

| 模型 | 架构 / 精度 | 已验证形态 |
|---|---|---|
| **DeepSeek-V4.1-Flash**（`1214 / 1017`） | 40L / 384E MXFP4 + Engram + Vision + DSpark `d=7` | `TP1`（1M 单会话）、`TP2`（12 并发 / 10.84M+200G KV）、`TP4`（24 并发 / 12M–20.5M+400G KV） |
| **GLM-5.4-NVFP4** | 78L（106 逻辑层双循环）256E Native-NVFP4 + 24L Vision + 368B NVFP4 KV + 5L MXFP8 DFlash2 `d=7` + Recall v4 | `TP1`（72 GB 单卡 `581K` 纯显存 + `12G` Host-KV · `512K` NIAH · `256..2048` GPU+CPU 并发混合预填 · `8.5%` O_DIRECT 冷尾） |
| **Inkling-2-Small**（594B） | 48L 混合 `NVFP4+MXFP8` + `SiTU` + 23L ViT + 5L DSpark | `TP1`（546K / 2 并发，Scheme A 显存独占 + 4×NVMe `io_uring` 冷尾） |
| **GLM-5.3-NVFP4** | 79L / 256E Native-NVFP4 + 共享 DSA + L78 MTP | `TP1`（72 GB 原生 NVFP4 `587K+12G` KV / 96 GB `549K` `c=2`） |

- **GPU**：NVIDIA Blackwell SM120（RTX PRO 5000 72 GB / RTX PRO 6000 96 GB，PCIe 5.0）。
- **CPU**：x86_64 AVX-512（F+BW+VL+VBMI+BF16），支持单路 / 双路 2-NUMA / 8-NUMA（NPS4）。
- **测试平台**：
  - 单卡 `TP1` 平台：1× RTX PRO 5000 72 GB + 2× EPYC 9334（64C/128T，384 GiB DDR5）+ 4× Samsung 9100 PRO + 2× Optane P5800X。
  - 多卡 `TP2 / TP4` 平台：RTX PRO 5000 72 GB ×2/×4 + 2× EPYC 9K65（384C/768T，2-NUMA，DDR5）+ 2× Samsung PM9A3 NVMe。

## 实测速度与精度

单位 `tok/s`（均开启原生 Vision + DSpark `d=7` + Context Recall v3.5）。完整 20 格明细与双 NVMe Engram 对比见 **[DS4.1 多卡测速报告](docs/DS41_TP1_TP2_TP4_BENCHMARK_REPORT.md)**。

### 1. DeepSeek-V4.1-Flash（`TP1` / `TP2` / `TP4`）

| 形态 | 配置（热槽 / 纯显存 KV + ZKV1） | `64K` 冷预填 | `128K` 冷预填 | `512K` 冷预填 | `1M` 冷预填 | 单流 `c=1` | 中高并发聚合（重叠 `D_ov`） | 精度 / 稳定性 |
|---|---|---:|---:|---:|---:|---:|---|---|
| **`TP1`**（1 卡双 CPU **`v0.11.0`**） | `S=61` · **`2.67M`** + `16G` DDR5 · **`stage_min_tokens=8192` + SM120 `Selective Top-K (64,28)` + `G0` 抗割线平衡调度 + `150`-Slab `2 MiB` THP 防 Bélády 13/20 层钉住 + `Pre-Gate` & `60 MiB` Persisting L2** | **`11,581`**（峰 `11,675`, `57.08 GB/s`） | **`11,799`** (`v0.10.0`) | **`11,223`** (NIAH) | **`11,018`** (`933K`) | **`114.6`**（`Exp-5` 19 轮 `+90%`） | `c=4` 纯解 **`186.9`**（`Burst p95=75ms`）· `3D+1P` `+128/+256` **`512/697ms` (`23.6×/18.2×`)** · `4K/8K/16K` **`2.32/3.25/3.58s` (`9.5×/13.5×/30.4×`)** | **`53K NLL 1.20831`**（优于 v0.10.0 `-0.00154`）· 照抄 `0/28` · 10m 含双图 Agent `64/64` · 16G Host-KV `99.999%` · **98 分钟真实 `dsh` 全维度 E2E（盲测 OCR `12/12` + 热力异常 `2/2` + `c=4` 4/4 `113/113` 单测 + `0` 服务端报错 / `VmSwap=0`）PASS** |
| **`TP1`**（1 卡双 CPU `v0.10.0`） | `S=61` · **`2.71M`** + `16G` DDR5 · **`P2-1 Pre-Gate` + `P2-2 L2 Prefetch (60 MiB)` + 零 RFO Stage-DMA** + `Recall v3/v4` | **`11,398`** (`+29.9%` vs v0.8) | **`11,799`** (`+14.5%` vs v0.8) | **`11,223`** (NIAH) | **`11,018`** (`933K`) | **`113.0`**（`code_py 133.5`, `Recall v4 SAM 154.2 [+33.4%]`） | `c=2` **`147.1 / 153.6`** (`+7.6%`) · `c=4` **`183.5 / 198.6`** (`+7.3%`) | `53K NLL 1.20985 (|ΔNLL| 0.00059)` · 照抄 `0/28` · 6/6 视觉 · 3/3 NIAH · `VmSwap=0 / VmLck=0` |
| **`TP1`**（1 卡双 CPU `v0.8.0` / `v0.9.0`） | `S=61` · **`2.67M`** + `16G` DDR5 · `Op-2A/2B/2C` + `Recall v3/v4` + `split_256` | **`11,245`** (NIAH) | **`11,748`** (`256K`) | **`11,314`** (NIAH) | **`11,018`** (`933K`) | **`113.4`**（SAM **`115.6`**, `v0.9.0` 回归 `99.1` prose） | `c=2` **`136.8`** · `c=4` **`171.6–189.4`** | `53K |ΔNLL| 0.00077` · 照抄 `0/28` · 9/9 · 6/6 · 3/3 NIAH · 10min Agent `62/62` PASS |
| **`TP1`**（1 卡双 CPU `v0.7.0` / `v2.10`） | `S=61` · **`2.71M`** (`2.75M` 纯显存) + `16G` DDR5 · `512–2K` 批预填 (`946–1,233`) | **`11,705`** (`v0.6.0` `11.2–11.9K`) | **`11,732`** (`v0.6.0` `11.9–12.0K`) | **`11,294`** (NIAH) | **`10,717–10,942`** | **`97.9–124.9`**（SAM **`177.1`**） | `c=2` **`159.7`** · `c=4` **`207.9–218.9`** | `53K NLL 1.20967` · 照抄 `0/28` · 9/9 智力+工具 · 6/6 多模态 · 3/3 NIAH · 10 分钟 Agent Gate `63/63` PASS · `0` 超时 |
| **`TP2`**（2 卡 Row-Shard `v0.5.0`） | `S=114` · **`12.61M`** + `200G` ZKV1 | **`21,188–21,430`**（NIAH **`21,931`**） | **`20,022–20,361`** | **`20,709–20,890`** | **`19,027–19,103`** | **`178.5–197.8`**（1024t `184.3`） | `c=4` **`340–397`** · `c=6` **`409–551`** · `c=12` **`697–766`**（`1M×12 D_wall 558.6`, `+91%`） | 20/20 格 PASS · `120s` 并发压测 `0` 错 · `miss=0` |
| **`TP4` 20M 档**（4 卡 `64K LM`） | `S=186` · `20.53M` + `400G` ZKV1 | **`21,391–23,622`** | **`22,316–23,527`** | **`21,132–21,393`** | **`18,742–19,108`** | **`288.6–327.5`** | `c=6` **`833–937`** · `c=12` **`1,066–1,253`** · `c=24` **`1,549–1,641`**（`1M×24 2,711.1`） | 20/20 格 PASS · `hit=100%` · `0` 错 |
| **`TP4` 12M 高预填档**（4 卡单路 Row-Shard `v0.8.0`） | `Enc256/Dec216` · **`11.94M`** (`1.0G`预留) + `200G` ZKV1 · `XFW2 s2b` | **`29,757–30,254`** | **`26,946–28,323`** | **`28,123–28,287`** | **`25,062–25,290`** | **`280.5–318.1`**（1024t `326.7`） | `c=8` **`988–1,137`** · `c=16` **`1,426–1,791`** · `c=24` **`1,774–1,957`**（`1M×24 1,957.0`, `hit=100%`） | 20/20 格 PASS · `hit=100%` · `0` 错 · `0` 超时 |

### 2. GLM-5.4-NVFP4（`v0.11.0` · 106 逻辑层双循环 · 真 `c=4` + `Selective Top-K 16/48/80/112/160` + 24L Vision + 512K 368B KV + DFlash2 `d=7`）

72 GB SM120 单卡 + 384 GiB DDR5（`v0110-glm54-nvfp4-vl-512k-kv368-dflash2-c4-bp8k-r2`：`c=4` 65 图含 `prefill128`、`stage_min_tokens=8192`、`S=16` 加权 `L26..53 S=29.4`、`569K` 纯显存 368B NVFP4 KV + `12 GiB` Host-KV、`8.5%` O_DIRECT 冷尾、动态 `Stage-Ring` 除泡），完整实测见 [c4_pd_track3_results.json](bench/results/c4_pd_track3_results.json) 与 [v0100_empirical_results.json](bench/v0100_empirical_results.json)：

| 评测维度 | `v0.11.0` 实测 | 对比 `v0.10.0` / 门禁阈值 | 状态 |
|---|---|---|---|
| **精度与多模态** | `12.3K` `NLL = 2.155167`（`Δ = +0.001170`）· Quality **`9/9`** · Vision **`6/6`** · Agent **`5/5`** · PNG `lvl1→9` **`100%`** KV 命中 | 优于 `v0.10.0`（`2.155951 / +0.001954`），`<= 0.015` | **PASS** |
| **真 `c=4` 并发 & 预填提速** | 真 `c=4` Decode **`27.39 tok/s`** · `c=1 T=64/128/256` **`888 / 1,401 / 2,852 ms`** · `T=4096` **`13.58s`** · `Stage-Ring` 除泡带宽大幅抬升 | `c=4` **`+116.0%`** · `T=64..256` 最高 **`2.39×`** · `T=4096` **`-23.0%`** · `MemAvail >= 20.3 GiB, 0 Swap` | **PASS** |
| **对称 `TP2` 双卡预置** | `scripts/run-xflare-glm54-tp2.sh`：`COLD_TAIL_PCT=auto`（`<460 GiB` 自动 `15.0%` 防 OOM / `>=460 GiB` `0%` 全内存）+ `Selective Top-K` `TP2` `24/72/120/168/240` (`min_me=6/8/8/9/9`) + `NCCL_P2P_LEVEL=SYS` | 384 GiB 宿主零 OOM、`__ldcg` L2 一致防分叉 | **READY** |

### 3. Inkling-2-Small（594B 混合精度 `NVFP4 + MXFP8` · 4×NVMe `io_uring`）

`546K` 上下文 / `2` 并发（`S=32` + 弹性热槽、`541K` 纯显存 KV + `6 GiB` DDR5、冷尾 `1.04%`、23L ViT + 5L DSpark），存档 [stage3.4-inkling2-ab.json](bench/results/stage3.4-inkling2-ab.json)：

| 配置 | 单流（`c=1`） | `2` 并发（`c=2`） | `64K` 冷预填 | `262K` 冷预填 | `500K` 冷预填 | `500K` 缓存 TTFT |
|---|---:|---:|---:|---:|---:|---:|
| **XFlare `S=32` 弹性热槽** | **62.2**（R2 `61.2–64.4`） | **63.2**（R1 `74.5`） | **3,788**（NIAH） | **2,324** | **1,616** | **0.517 s** |

> `ΔNLL = -0.00342`（PASS）、Copy `0/8` 差、Vision `4/4`+双图 PASS、`64K/262K` NIAH `100%`，`192` 次 NVMe 冷尾直读 `0` 超时。

### 4. GLM-5.3-NVFP4（79 层 / 256 专家 · 共享 DSA + L78 MTP）

存档 [v28_glm53_v5_520k.json](bench/results/v28_glm53_v5_520k.json)，详见 [GLM-5.3 部署指南](docs/glm53-deployment.md)：

| 配置与硬件 | 短流 `c=1` | 长文 `32K / 64K / 520K+` | `c=2` | `32K` 冷预填 | `64K` 冷预填 | `520K+` 冷预填 | 520K+ Needle |
|---|---:|---|---:|---:|---:|---:|:-:|
| **72 GB SM120 · Native-NVFP4（`S=20`, `587K+12G` KV）** | **30.7**（纯内存 **32.4**） | **`24.7 / 32.6 / 23.6`** | — (`c=1`) | **1,143** | **1,201** | **1,133** (`520K`) | **PASS** |
| **96 GB SM120 · MXFP4 + FP8 KV（`S=24`, `549K` KV）** | **36.2**（`34.1–38.5`） | `— / — / 40.8` (`532K`) | **46.33** | **1,486** | **1,421** | **1,258** (`532K`) | **PASS** |

> 72 GB 版本加载 `52.90 GiB`、`587K` 纯显存 NVFP4 KV + `12 GiB` DDR5 二级 KV（`40K` 回载 `0.507 s`）、`182,092` 次层调用 `0` 超时。

## 贡献者（Contributors）

感谢以下社区贡献者对 XFlare 的高质量工程贡献：

- [@AllocatorXy](https://github.com/AllocatorXy)（PR #3 / #4）：多 NUMA 通用主机适配（2-NUMA 与单路隔离掩码、`--engram-storage`、`--api-key-file`、`XFLARE_ENV_ROOT`）、PCIe GPU→NUMA 只读自动探测（`gpu_numa.rs`）、Stage 3 `sp_t == ct` 换槽防覆写与 pinned `read_hot_slot_map` 保护、以及多卡 Context Recall 并行预填索引确定性修复。
- [@alin899992](https://github.com/alin899992)（PR #1 / #2）：GLM-5.3 单卡配方、打包器与固定语料 NLL 门禁贡献。
- PR #6 / #7（`v0.9.0` 合入）：多卡 `TP2/TP4` Stage-DMA 同步与换槽扩展修复、`xflare-gateway` `/v1/responses` `reasoning` 折叠与并行工具聚合、Anthropic `/v1/messages` `input_tokens` 缓存去重及 MCP 工具名无歧义归一。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
