# GLM-5.3（完整版 NVFP4 + NextN MTP）从零部署指南

本文档面向 **全新机器**，说明如何基于原版 **GLM-5.3 NVFP4** 权重（`GlmMoeDsaForCausalLM`，78 层目标模型 + Layer 78 BF16 NextN/MTP），在单张 **96 GB SM120/Blackwell GPU + 多核 AVX-512 (DDR5) 主机** 上，从零完成 XFlare 编译、4 分片 XFW1 混合专家池打包、静态 CUDA Graph Core 导出、纯 Rust 服务拉起与 512K+ 长上下文验收。

---

## 1. 硬件与系统前提

### 1.1 最低/推荐硬件配置
- **GPU**：单卡 96 GB Blackwell（如 `NVIDIA RTX PRO 6000 Blackwell`，SM120）。实测占用 ~93.86 GiB 显存（`65.67 GiB` 模型权重/工作区 + `28.19 GiB` FP8 KV/Indexer/Draft Cache），**可用上下文达 `549,760` tokens（>512K）**。
- **CPU 与内存**：支持 `AVX-512F / AVX-512BW / AVX-512VNNI / AVX-512_BF16 / AVX-512_VBMI` 的服务器 CPU（建议 64–160+ 物理核心），宿主可用内存 **≥ 420 GiB**（4 分片 XFW1 混合专家池约 `364 GiB`，2 MiB THP 动态匿名页，无需预先配置 `/proc/sys/vm/nr_hugepages`）。
- **磁盘空间**：
  - 原版 `GLM-5.3-NVFP4` checkpoint：~433 GiB
  - 79 层 XFW1 专家池（含 Layer 78 MTP）：~364 GiB
  - 导出后 Core + staging + kernel/core cache：~150 GiB 空余

### 1.2 系统性能建议（强烈推荐）
```bash
# 锁定 CPU 性能模式（显著降低 CPU 冷专家计算尾延迟）
sudo cpupower frequency-set -g performance || true

# 确认 Transparent Huge Pages 启用 madvise/always
cat /sys/kernel/mm/transparent_hugepage/enabled

# 查看 NUMA 节点与每个节点物理核心数（确定后续 --lanes-per-node）
numactl --hardware
```

---

## 2. 软件环境与源码准备

> 说明：GLM-5.3 的原生 DSA 稀疏注意力、Triton 融合算子及 Layer 78 NextN/MTP 编译期配方随 XFlare 仓库提供：`python/xflare_recipes/glm_moe_dsa/`（14 个文件）与 `python/xflare_recipes/fp8_indexer.py`（`output_index_space` 扩展）。`$HFR_DIR` 仍用于上游 `hyperflare_recipes.components`（`vocabulary`、`indexer` 等），无需再对 recipes 仓库打补丁。上游 `hyperflare-inference`（`ignition`）**无需打本地补丁**：若 Core 导出为未命名 `host-0`，`xflare-serve` 会自动回退绑定。

### 2.1 基础工具链版本（已验证）
- CUDA Toolkit：`13.2+`（确保 `nvcc` 与 `/usr/local/cuda` 可用）
- Rust：`1.94+`（`cargo`、`rustc`）
- Python 环境（编译期 `Ignition` 导出必需，运行期不需要 Python）：
  - `torch==2.14.1+cu132`
  - `triton==3.8.0`
  - `transformers 5.19.0–5.23.0`（已验证 `5.19.0` 与 `5.23.0`）、`safetensors==0.8.0`
  - `flashinfer-python` / `b12x`（`1.5.1`）
  - `hyperflare-inference`（`ignition`）与 `hyperflare-recipes`

### 2.2 拉取源码并准备配方
假设工作目录为 `/opt/llm`（请按实际路径替换；后文统一以 `/opt/llm` 为例）：

```bash
export XFLARE_DIR=/opt/llm/xflare
export HFR_DIR=/opt/llm/hyperflare-recipes
export HFI_DIR=/opt/llm/hyperflare-inference
export FL_INF_DIR=/opt/llm/flashinfer

# GLM-5.3 配方已在 $XFLARE_DIR/python/xflare_recipes/glm_moe_dsa/ 内，无需额外补丁。

# 注：当前 crates/xflare-runtime/Cargo.toml 通过 /data/fast/nvme1/xflare-env/src/hyperflare-inference
# 引用 Helios 依赖；全新机器若使用其它路径，可建软链或改 Cargo.toml 中 flare-helios path
sudo mkdir -p /data/fast/nvme1/xflare-env/src
sudo ln -sfn "$HFI_DIR" /data/fast/nvme1/xflare-env/src/hyperflare-inference
```

### 2.3 验证原版模型权重
下载完整原版 [`GLM-5.3-NVFP4`](https://huggingface.co/nv-community/GLM-5.3-NVFP4)（例如到 `/models/GLM-5.3-NVFP4`），确认包含 `config.json`、`tokenizer.json`、`model.safetensors.index.json` 及全部 safetensors 分片（共 78 层 + Layer 78 NextN BF16 权重）。

---

## 3. 编译 Rust 引擎、工具与清理 CUDA 扩展缓存

```bash
cd "$XFLARE_DIR"

# 1. 编译纯 Rust 推理服务二进制 xflare-serve
cargo build --release --manifest-path crates/xflare-runtime/Cargo.toml
# 产物位置：crates/xflare-runtime/target/release/xflare-serve（或拷贝到 $XFLARE_DIR/target/release/xflare-serve）
mkdir -p target/release
cp crates/xflare-runtime/target/release/xflare-serve target/release/xflare-serve

# 2. 编译 XFW1 打包与 MTP 追加工具
cargo build --release -p xflare-cpu \
  --bin xflare_pack_glm \
  --bin xflare_append_glm_mtp

# 3. 运行期混合 CUDA 算子会在首次导出时自动 JIT 编译；
#    若曾编译过旧版 xflare_hybrid_ops.cu（MAILBOX_ABI_VERSION < 10 或 MAX_HOT_LAYERS < 80），务必清缓存重建：
export XFLARE_ENV_ROOT=/opt/llm/xflare-env
mkdir -p "$XFLARE_ENV_ROOT"
rm -rf "${XFLARE_EXT_BUILD_DIR:-$XFLARE_ENV_ROOT/ext/hybrid_moe}" ~/.cache/torch_extensions/

# 4. 从旧版本 xflare 升级（配方类名已变更，如 6fc9253 的内部清理提交）时，一并清空导出 kernel 缓存，
#    避免陈旧 pickle 触发 `AttributeError: Can't get attribute ...`：
rm -rf "$XFLARE_ENV_ROOT/kernel-cache"
```

---

## 4. 打包 79 层 XFW1 混合专家池（NVFP4 + Layer 78 MTP）

原版 checkpoint 中的 0..2 层为稠密 MLP，3..77 层（共 75 层 × 256 专家）为 ModelOpt **NVFP4**，Layer 78（MTP）为 **BF16**。XFlare 运行时通过两步转码生成 4 分片 **MXFP4** XFW1 池（NVFP4→MXFP4 为重量化、误差有界；总计约 `364 GiB`，`79` 层）：

```bash
export POOL_DIR=/opt/llm/xflare-pools/GLM-5.3-NVFP4
export MODEL_DIR=/models/GLM-5.3-NVFP4
mkdir -p "$POOL_DIR"

# 第 1 步：将第 3..77 层 NVFP4 专家打包为 4 分片 MXFP4 XFW1 池
# 注意：xflare_append_glm_mtp 固定面向 4 分片架构，务必指定 --num-nodes 4
"$XFLARE_DIR/target/release/xflare_pack_glm" \
  --model-dir "$MODEL_DIR" \
  --out-dir "$POOL_DIR" \
  --num-nodes 4 \
  --workers 32

# 第 2 步：原地量化并追加 Layer 78（NextN / MTP）BF16 专家（+4.78 GiB，约 6~15 秒，不复制原有 359 GiB）
"$XFLARE_DIR/target/release/xflare_append_glm_mtp" \
  --model-dir "$MODEL_DIR" \
  --pool-dir "$POOL_DIR"

# 第 3 步：校验 XFW1 头部、清单与 Layer 78 追加结果
"$XFLARE_DIR/target/release/xflare_append_glm_mtp" \
  --model-dir "$MODEL_DIR" \
  --pool-dir "$POOL_DIR" \
  --verify-only
```

确认输出包含 `APPEND_MTP_OK`（Layer 78 量化余弦相似度 `>= 0.99`）且 `--verify-only` 校验以退出码 `0` 完成。

---

## 5. 导出静态 CUDA Graph Core

> **关键注意事项**：
> 1. 导出前必须执行 `unset PYTORCH_CUDA_ALLOC_CONF`，避免PyTorch分段分配器干扰 `CoreStorage` 显存精确测量。
> 2. **不要对 GLM-5.3 开启 `--cpushare-prefill`**：GLM-5.3 每层有 256 个专家，末尾 2 个冷 tile 共 64 个专家（占比 25%）；实测 CPU 计算这部分开销（~865 ms/层）远高于 PCIe Gen4 GPU Stage-DMA（~44 ms/层），不开启 `--cpushare-prefill` 才能稳定跑出 `~1,486 tok/s` 的 32K prefill 吞吐。

### 5.1 标准导出命令（直接可用，无 profile 也可完成）

```bash
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONPATH="$FL_INF_DIR:$HFR_DIR:$XFLARE_DIR/python"
export XFLARE_ENV_ROOT=/opt/llm/xflare-env
export CORE_DIR=/opt/llm/xflare-cores/glm-dsa-mtp

/path/to/venv/bin/python "$XFLARE_DIR/tools/t06b_glm_dsa_tp1.py" \
  --mode full \
  --model "$MODEL_DIR" \
  --hot-slots 24 \
  --weighted-knapsack \
  --hot-profile "$MODEL_DIR/xtier-seed.json" \
  --context 655360 \
  --prefill-chunk 32768 \
  --max-active 2 \
  --host-mode mailbox \
  --dspark \
  --mtp-only \
  --max-draft-tokens 3 \
  --stage-prefill \
  --dynamic-hot-swap \
  --autotune-effort default \
  --headroom-mib 4096 \
  --reserve-mib 512 \
  --snapshot-budget-mib 256 \
  --staging-dir "$XFLARE_ENV_ROOT/export-staging" \
  --export-dir "$CORE_DIR" \
  --report-out "$CORE_DIR-report.json"
```

- 首次导出需要做算子调优和 `torch.compile`（约 15–20 分钟），后续复用 cache 仅需 ~6–7 分钟；成功标志为 `EXPORT_OK`。
- 若 `$MODEL_DIR/xtier-seed.json` 尚不存在，导出器会自动回退至默认热槽 `[0..23]`。
- **（可选进阶）采集真实工作负载热专家分布图**：先用上述导出拉起一次服务并加上 `--dump-profile "$MODEL_DIR/xtier-seed.json"`，运行 `$XFLARE_DIR/tools/collect_glm_profile.py` 跑 12 类多样化请求后 `SIGTERM` 优雅停服即可落盘；随后再重新导出一次 Core，`--weighted-knapsack` 会自动按边际收益在 `12..33` 槽间动态分配各层热槽，进一步提高首 token 命中率。

---

## 6. 启动纯 Rust 推理服务（OpenAI 兼容 API）

根据宿主机 `numactl --hardware` 计算最佳工作线程参数：
`--lanes-per-node ≈ 可用物理总核数 / NUMA 节点数`（本文示例主机为 4 NUMA）。例如双路 80 核 EPYC（共 160 物理核 / 4 NUMA）设为 `--lanes-per-node 40`；64 物理核 / 4 NUMA 主机设为 `--lanes-per-node 16`。

```bash
nohup "$XFLARE_DIR/target/release/xflare-serve" \
  --core /opt/llm/xflare-cores/glm-dsa-mtp \
  --pool /opt/llm/xflare-pools/GLM-5.3-NVFP4/manifest.json \
  --served-model-name GLM-5.3 \
  --bind 127.0.0.1:30000 \
  --hot-slots 24 \
  --lanes-per-node 40 \
  --engram-cache-gib 0 \
  --prestash-k 0 \
  --dyn-swaps 2 \
  --mtp-draft-tokens 3 \
  --no-warmup \
  > /var/log/xflare-glm53.log 2>&1 < /dev/null &
```

### 启动成功标志
查看 `/var/log/xflare-glm53.log` 出现类似日志即就绪（注：首次全冷盘加载约需 **3–6 分钟** 从 NVMe 读取 `364 GiB` XFW1 池；OS 页缓存热身后仅需 **~65–130 秒**）：

> 也可直接运行 `scripts/run-xflare-glm53.sh`：脚本默认按 `${XFLARE_ENV_ROOT}` 布局（`target/release/`、`cores/`、`pools/`）与 72 GB 档位查找二进制、Core 与 pool manifest，检查三者存在后再 `exec xflare-serve`。按本文 96 GB 方案部署时覆盖对应环境变量即可：
>
> ```bash
> XFLARE_BIN="$XFLARE_DIR/target/release/xflare-serve" \
> XFLARE_CORE="/opt/llm/xflare-cores/glm-dsa-mtp" \
> XFLARE_POOL="/opt/llm/xflare-pools/GLM-5.3-NVFP4/manifest.json" \
> XFLARE_HOT_SLOTS=24 \
> XFLARE_LANES_PER_NODE=40 \
> XFLARE_VRAM_EXCLUSIVE=0 \
> XFLARE_HOST_KV_GIB=0 \
> XFLARE_COLD_TAIL_PCT=0 \
> XFLARE_PRESTASH_K=0 \
> XFLARE_DYN_SWAPS=2 \
> XFLARE_MTP_DRAFT_TOKENS=3 \
> XFLARE_NO_WARMUP=1 \
> ./scripts/run-xflare-glm53.sh
> ```
```text
[xflare-serve] Mapped `xflare_mailbox` (`xflare_mailbox`) at UVA=0x... (8388608 B, ABI v10, struct=6431872 B) · 25 graphs loaded ...
[xflare-serve] Loaded 8-NUMA XFW1 pool 'GLM-5.3-NVFP4' (79L x 256E, lanes=40/node, nta=true, prestash_k=0) ...
[    OK    ] Allocate cache.  28.1 GiB · 549824 KV tokens · 7992 shared snapshot slots ...
[xflare-serve] READY on http://127.0.0.1:30000 (max_ctx=549760 tok, ...)
```

> 停服请务必使用 `pkill -TERM -x xflare-serve`（优雅停止并清空资源；若带 `--dump-profile` 则在退出时写入画像文件）。

---

## 7. 验收测试

```bash
# 1. API 就绪与最大上下文检查
curl -sf http://127.0.0.1:30000/v1/models | python3 -m json.tool

# 2. 快速 E2E（5 项能力检查 + 3 项短上下文流式 decode 基准）
python3 "$XFLARE_DIR/tools/bench_glm_stage4_mtp.py" \
  --base-url http://127.0.0.1:30000 \
  --model GLM-5.3 \
  --quick \
  --out-json /tmp/glm53-quick.json

# 3. 完整 32K / 64K / 512K+ 吞吐与大海捞针（Needle Recall）压测
python3 "$XFLARE_DIR/tools/bench_glm_stage4_mtp.py" \
  --base-url http://127.0.0.1:30000 \
  --model GLM-5.3 \
  --max-long-ctx 532000 \
  --out-json /tmp/glm53-full.json

# 4. 2 并发（非对称/对称流）MTP 验收与聚合吞吐检查
python3 "$XFLARE_DIR/tools/verify_glm_c2_mtp.py" \
  --base-url http://127.0.0.1:30000 \
  --model GLM-5.3 \
  --max-tokens 256
```

实测验收参考值（ABI v10 / `--max-draft-tokens 3` / `c=2`）：
- E2E 准确性 5/5 PASS，`--quick` 短流 decode `~34.1–38.5 tok/s`（mean `36.2`），2 并发对称聚合 **`46.33 tok/s`**；
- 长上下文 `32K / 64K / 532K`（`544,452` tok）冷预填充分别为 **`1,485.8 / 1,420.6 / 1,257.6 tok/s`**，532K Needle 召回 PASS（decode `40.8 tok/s`）。

### 7.5 固定语料 `ΔNLL` 门禁

`tools/verify_glm_nll.py` 在固定 6×2048 token 语料（`tools/data/glm53_nll_corpus.txt`）上与参考引擎逐段比较 prompt-NLL，跨引擎阈值 `0.20`（XTier NVFP4 + FP8 KV vs XFlare MXFP4）。该门禁需要带 `--prompt-logprobs` 的 Core：在 §5.1 命令基础上改为 `--context 8192 --prefill-chunk 8192 --max-active 1 --prompt-logprobs`，并去掉 `--dspark / --mtp-only / --context 655360`，即可复用一个 8K 小 Core（与主 Core 共享同一 XFW1 池）。

```bash
python tools/verify_glm_nll.py \
  --tokenizer "$MODEL_DIR" \
  --baseline tools/glm53_nll_baseline.json \
  --max-dnll 0.20 \
  --repeats 3
```

参考基线已由 XTier / SGLang（`GLM-5.3-NVFP4`，FP8 KV，8K 上下文）在同一语料上固化到 `tools/glm53_nll_baseline.json`，门禁输出逐段 NLL 与加权 `ΔNLL`，超过阈值返回非零退出码。

实测（ABI v10，`--repeats 3`）：XFlare NLL `3.0151`（PPL `20.39`）vs 基线 `2.8439`（PPL `17.18`），**`ΔNLL = +0.1712`（PASS，阈值 `0.20`）**。该差异来自跨引擎/跨量化格式（XTier NVFP4 + FP8 KV vs XFlare MXFP4），不是同权重 0.005 门禁；`glm_moe_dsa` 的 `scored_prefill` 图已由 `--prompt-logprobs` 生成。

---

## 8. 常见问题排查

1. **新机器导出时出现 `xflare_recipes.glm_moe_dsa` 找不到**
   - 确认 `PYTHONPATH` 包含 `$XFLARE_DIR/python`（配方在 `python/xflare_recipes/glm_moe_dsa/`），并确认 `$HFR_DIR` 仍指向 `hyperflare-recipes`（上游 `components` 仍从这里加载）。
2. **启动报 `Incompatible Core mailbox ABI`、`xflare_mailbox too small` 或 CUDA 扩展结构不一致**
   - `crates/xflare-cpu/src/mailbox.rs` 与 `csrc/hybrid_moe/xflare_hybrid_ops.cu` 必须同为 `MAILBOX_ABI_VERSION = 10`（`struct = 6431872 B`、`MAX_HOT_LAYERS = 80`）。清理 `$XFLARE_EXT_BUILD_DIR` 与 `~/.cache/torch_extensions/` 后重新导出 Core（会更新 `<core_dir>/xflare_hot_init.json` 的 ABI v10 元数据）并重新编译 `xflare-serve`。
3. **显存不足 512K 上下文（`max_ctx < 524288`）**
   - 检查导出参数是否遗漏 `--mtp-only`、`--max-draft-tokens 3`（验证配置为 3；更宽的 draft 会加大 draft snapshot 显存占用，且未在 549K 配置下验证过）或 `--snapshot-budget-mib 256`；确保没有其它进程占用 GPU 显存。如果物理总显存略低于 96 GiB（或想留更多余量），可将 `--hot-slots` 从 `24` 调整为 `20` 导出，同时启动时保持 `--hot-slots 20`。
4. **32K/64K Prefill 突然很慢（~300 tok/s）**
   - 确认导出命令中**没有**传入 `--cpushare-prefill`。

---

## 9. 72 GB SM120 单卡原生 Native-NVFP4 + NVFP4 KV 512K 旗舰方案（`v2.7`，`c=1`）

除上述 96 GB 单卡 `MXFP4 + FP8 KV` 方案外，XFlare `v2.7` 新增 **`EXPERT_FMT_B12X_NVFP4` (`b12x_nvfp4`) 原生无损量化全栈**，使 79 层 / 256 专家的完整版 GLM-5.3 可在 **单张 72 GB SM120 显卡（如 RTX PRO 5000 72 GB）+ 384 GiB 8-NUMA DDR5 + 4×NVMe** 上稳定承载 **`547,072`–`564,160` 纯显存 KV（>512K，`c=1`，`0%` 冷尾，零 Swap 增长）**。

### 9.1 关键无损省显存与提速栈
- **权重与 KV 显存优化（零精度损失）**：
  - 路由专家（`L3..77` + `L78 MTP`）采用原生 ModelOpt **`b12x_nvfp4`**（`--native-nvfp4`，消除 NVFP4→MXFP4 二次重量化误差），8-NUMA `XFW2` 4 盘条带池直读；
  - 共享专家（`L3..77` `shared_experts`）量化为 NVFP4-W4A16（`--shared-nvfp4`，省 `1.18 GiB`）；
  - `embed_tokens` 零拷贝卸载至 UVA 宿主内存（`--host-embed`，省 `1.77 GiB`），`lm_head` 量化为 NVFP4（`--head-quant nvfp4`）；
  - MLA KV Cache 采用原生 SM120 **NVFP4 KV**（`--kv-nvfp4`，`368 B/tok`，单页 `2,046,464 B`）；`S=20` 整模型加载仅 `54.13 GiB`，为 512K 纯显存 KV 留出 `16.34 GiB`（`8,548` 页 = `547,072` tokens）。
- **Stage 2 Rust + Python 协同提速**：
  - **Rust `xflare-cpu`**：`Phase A` 改用 `align=8` + NVFP4 实测代价模型（A/B 净降 `-32.5 µs/层`）；`RepackSingleExpert` / `UnpackSingleExpert` 切为 16-row 粒度打满 128 线程 + AVX-512 向量化解包（单次换槽重排 `1,045 → 943 µs`）；`run_down_tile_nvfp4` `M=5..6` `mv[M]` 寄存器提升；`PrestashL3` 条带收窄至 `16 KiB`；Decode 超时门槛 `150 ms`（彻底 `0` 超时）。
  - **Python `glm_moe_dsa` + `hybrid_moe`**：`max_moe_chunk_tokens: 8192 → 16384`（`split: 4 → 2`，单 tile `b12x` 计算 `11.59 → 10.25 ms < 11.55 ms` PCIe DMA 线速，实现算力全隐藏）；`PreparedSharedExpert.run_into` 将 `shared_experts` 隐藏在 Tile 0 DMA 窗口并直写 `scratch.down`；`attention.py` 就地 `masked_fill_`；集成 100% 无损 `--context-recall` 并复用冻结 `ScratchArena`（`898 MiB`）承担 MoE workspace 与 `stage_tmp`。

### 9.2 打包 8-NUMA 原生 `b12x_nvfp4` XFW2 池、导出与启动

```bash
# 1. 打包 79 层 8-NUMA 原生 b12x_nvfp4 XFW2 四盘条带池（无需 NVFP4→MXFP4 重编码）
"$XFLARE_DIR/target/release/xflare_pack_glm" \
  --model-dir "$MODEL_DIR" \
  --out-dir /data/fast/cold1/xflare-pools/GLM-5.3-UNCENSORED-NVFP4-NATIVE \
  --shard-dirs /data/fast/cold1/xflare-pools/GLM-5.3-UNCENSORED-NVFP4-NATIVE,/data/fast/cold2/xflare-pools/GLM-5.3-UNCENSORED-NVFP4-NATIVE,/data/fast/cold3/xflare-pools/GLM-5.3-UNCENSORED-NVFP4-NATIVE,/data/fast/cold4/xflare-pools/GLM-5.3-UNCENSORED-NVFP4-NATIVE \
  --format b12x_nvfp4 --num-nodes 8 --include-mtp --workers 32

# 2. 导出 72 GB 旗舰 Core（S=20 · 547,072 纯显存 NVFP4 KV · 含 Context Recall 与 Prefill v2）
unset PYTORCH_CUDA_ALLOC_CONF
python "$XFLARE_DIR/tools/t06b_glm_dsa_tp1.py" \
  --mode full --model "$MODEL_DIR" \
  --hot-slots 20 --hot-profile "$XFLARE_ENV_ROOT/glm53-seed-79l.json" \
  --host-mode mailbox --context 524288 --prefill-chunk 32768 --max-active 1 \
  --max-draft-tokens 4 --dspark --mtp-only --stage-prefill --dynamic-hot-swap \
  --kv-nvfp4 --native-nvfp4 --shared-nvfp4 --host-embed --head-quant nvfp4 \
  --context-recall --snapshot-budget-mib 64 --reserve-mib 256 \
  --staging-dir /data/fast/nvme1/xflare-env/export-staging \
  --export-dir "$XFLARE_ENV_ROOT/cores/glm53-uncensored-512k-native-nvfp4-s20-v2-c1"

# 3. 启动纯 Rust 服务（带 W-TinyLFU 抗抖动换槽参数，或通过 scripts/run-xflare-glm53.sh）
XFLARE_SWAP_DOORKEEPER=1 XFLARE_SWAP_MIN_STRIKES=2 XFLARE_SWAP_RATIO=1.5 \
XFLARE_SWAP_DECAY=0.97 XFLARE_SWAP_COOLDOWN=12 XFLARE_SWAP_SUBLINEAR=1 \
"$XFLARE_ENV_ROOT/target/release/xflare-serve" \
  --core "$XFLARE_ENV_ROOT/cores/glm53-uncensored-512k-native-nvfp4-s20-v2-c1" \
  --pool /data/fast/cold1/xflare-pools/GLM-5.3-UNCENSORED-NVFP4-NATIVE/manifest.json \
  --seed-profile "$XFLARE_ENV_ROOT/glm53-seed-79l.json" \
  --bind 127.0.0.1:18087 --served-model-name GLM-5.3 \
  --lanes-per-node 16 --hot-slots 20 --vram-exclusive --cold-tail-pct 0 \
  --prestash-k 6 --dyn-swaps 8 --engram-cache-gib 0
```

### 9.3 72 GB 单卡 520K 全套实测验收（RTX PRO 5000 72 GB + 2×EPYC 9334 8-NUMA）

| 指标 | Baseline (`s20-c1` 旧引擎) | `s20-c1` + 新 Rust + 抗抖动 | 旗舰 v2 (`s20-v2-c1` 全套 520K) |
|---|---:|---:|---:|
| 加载显存 / 纯显存 NVFP4 KV | `53.35 GiB` / `564,160` tok | `53.35 GiB` / `564,160` tok | **`54.13 GiB` / `547,072` tok** |
| **32K Prefill (`32,941` tok)** | `1,290.23 tok/s` (`25.53s`) | — | **`1,313.39 tok/s`** (`25.08s`, `+1.80%`) |
| **64K Prefill (`66,223` tok)** | `1,165.49 tok/s` (`56.82s`) | — | **`1,187.44 tok/s`** (`55.77s`, `+1.88%`) |
| **520K Prefill (`520,449` tok)** | `1,075.47 tok/s` (`483.93s`) | — | **`1,093.94 tok/s`** (`475.76s`, **`-8.17s`**) |
| **32K / 64K / 520K Decode** | `27.77 / 28.50 / 28.71` | — | **`28.64 / 29.13 / 27.39`** |
| **Short Decode mean / peak** | `30.44 / 32.88` | **`30.54`** (`Math 34.57` / `Code 33.30`) | `29.62 / 29.84` (`Chinese 31.94` / `Code 31.34`) |
| **CPU `avg` / `p50` / `repack`** | `733.5 µs` / — / `~1050 µs` | **`715.8 µs`** / `760.8 µs` / `1030 µs` | `764.2 µs` / **`699.2 µs`** / **`943 µs`** |
| **`gpu_hit` / Timeouts / Swap 增长** | `23.0%` / `>0` / `0` | **`24.4%`** / **`0`** / `0` | `23.2%` / **`0`** / `+1 MiB` |
| **520K Needle (`ORBIT-9472-DELTA`)** | PASS | — | **PASS** |

> 避坑结论：GLM-5.3 上**切勿**启用 `--adaptive-alpha 0.25`（反增 `avg_cpu → 1004 µs`）、`--prestash-k 10/12`（`96%+` abort 拖慢层间延迟）、`--cpushare-prefill`（GLM-5.3 无压缩 BF16 `768 MiB` D2H 挤爆 Stage-DMA `53→42 GB/s` 且 256E 均匀路由触发单层 `>4s` 超时）或强推 `S=21`（KV 掉破 512K 底线）。

---

## 10. `v2.8` 旗舰迭代：`v5` Core、12 GiB DDR5 二级 KV 与 YMM 混合核（2026-12-13）

在 `v2.7` 基础上，`v2.8` 围绕 **72 GB SM120 + 384 GiB 8-NUMA DDR5** 完成了整轮无损加速与 12 GiB 二级 KV 工程化：

### 10.1 核心升级清单
1. **CPU YMM NVFP4 混合微核（`crates/xflare-cpu/src/lib.rs`）**：`M=1` 采用 `R=2 lo-then-hi`（把同核 SMT 并发硬件流由 24 压至 12 并打断 FMA 写后读链）、`M=2` 采用 `R=4`（16 累加器）；8-NUMA 隔离微基准典型负载由 `690.3 → 667.8 µs`（**`-22.5 µs` / `+3.4%`，`508.8 GB/s`**）。
2. **Node-0 Socket-0 (`0x0E`) 优先溢出 + `12 GiB` DDR5 二级 KV（`xfw.rs` / `lib.rs` / `main.rs`）**：为 GPU-0 `HOST_NUMA` 预留 Node-0 空间并将超量分片优先溢出至 Socket-0 同片节点（`0x0E`），使 `--host-kv-gib 12` 分配耗时由 `45.2 s → 2.0 s`，全程 **`SwapDelta = -1 MiB`**、`MemAvailable = 9.51–10.82 GiB`（稳超 `8 GiB` 底线）。
3. **`cold_tier` W-TinyLFU 修复 + `ext4` 并行 `O_DIRECT pread` 引擎（`cold_tier.rs`）**：绕开 `ext4 + O_DIRECT` 下 `io_uring` `~1 ms` 串行阻塞，使用内联 `lane-15` 并行 `pread` 将提交耗时压至 **`4.9 µs`（`208×` 加速）**、单次等待 **`89.6 µs`**，并提升 `DECODE_TIMEOUT_NS = 500 ms` 消除长程偶发抖动超时。
4. **`--weighted-knapsack` (`L78_MTP = 64` 槽) + `64K` 预填块 + `source_roots` 缓存防漂移（`glm_dsa.py`）**：`S=20` 均摊下零额外显存将 NextN MTP 热槽扩至 `64`（理论命中 `44.8%`），同时通过 `source_roots(xflare_recipes + xflare_csrc)` 根治 Ignition `ForwardCache` 忽略外部配方变更的隐患。
5. **ABI v10.1 零显存双流 Scheme-B Decode Miss-GPU（`mailbox.rs` / `xflare_hybrid_ops.cu` / `hybrid_moe.py`，默认关闭、环境变量按需开启）**：复用 Decode 空闲 `stage_experts_pair[0]` 槽位（`0 B` 额外显存）、通过辅助 CUDA 流与 `hot + shared` 重叠读取 8-NUMA Scheme-B 非均匀分片，真实权重 42.47 MB 校验 **`0 byte diff`**；`T1 (k=1, U1=17, PIN=32)` 实测将 `gpu_wait_cpu` 由 `679.7 → 451.6 µs`、`est_step` 压低 `-2.5%`（`83.95 → 81.82 ms`），但受限于 384 GiB 机锁页表 `+106 MiB` Swap 与 8-NUMA PCIe/xGMI 争用，单路 `c=1` 净 `tok/s` 持平（`30.60 vs 30.71`），因此默认关闭（`XFLARE_DECODE_MISS_GPU=0`），留作 `≥512 GiB` 或 `c≥2` 场景按需开启。

### 10.2 `v2.8` 旗舰 `v5` 全量实测验收（`glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1`）

原始存档：`bench/results/v28_glm53_v5_520k.json`、`bench/results/v28_webui_switch_and_ds41_gate.json`、`bench/results/v28_ds41_nonregression_e2e.json`。

| 指标 | `v2.7` (`s20-v2-c1`, 0G KV) | **`v2.8` 主力默认 (`v5`, 12G KV + 5.0% 冷尾)** | **`v2.8` 纯内存极速 (`v5`, 0G KV + 0% 冷尾)** |
|---|---:|---:|---:|
| 加载显存 / 纯显存 NVFP4 KV | `54.13 GiB` / `547,072` | **`52.90 GiB` / `586,944` (+12G ≈ `960K`)** | **`52.90 GiB` / `586,944`** |
| **冷启就绪 / Host KV 分配** | `~35 s` / — | **`34 s` / `2.0 s`（5,825 槽）** | `43 s` / — |
| **短流 Decode（5 题 E2E）** | `29.62` | **`30.71 tok/s`**（Math `33.81` / Code `31.49`） | **`32.39 tok/s`**（Code `33.94`） |
| **`64K` 冷预填 / Decode** | `1,187.4` / `29.13` | **`1,200.6 tok/s` / `32.61 tok/s`** | — |
| **`520K` 冷预填（`520,449` tok）** | `1,093.9` (`475.8s`) | **`1,133.2 tok/s` (`459.3s`, `-16.5s`)** | — |
| **40K 二级 KV 驱逐回载 TTFT** | — | **`0.507 s`**（vs 冷预填 `34.81 s`，**`68.7×`**） | — |
| **E2E 5/5 & 520K Needle** | PASS | **双套 E2E 5/5 + 520K Needle PASS** | **E2E 5/5 PASS** |
| **可用系统内存 / Swap 增量 / 超时** | `~6 GiB` / `+1 MiB` / `0` | **`9.51–10.82 GiB` / `-1 MiB` / `0`（18.2 万次调用）** | `3.82–4.84 GiB` / `+14 MiB` / `0` |
| **WebUI 双向热切 & DS4.1 无回归** | — | **GLM 启动 `72.1s` → 热切 DS4.1 `54.1s`（`c=4 211.2 / c=1 104.7` + Vision 全 PASS）→ 切回 GLM `82.1s` → 停机 `4.1s` (`GPU 2 MiB`)** | — |
