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
  - `transformers==5.19.0`、`safetensors==0.8.0`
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

> 也可直接运行 `scripts/run-xflare-glm53.sh`：脚本默认按 `${XFLARE_ENV_ROOT}` 布局（`target/release/`、`cores/`、`pools/`）查找二进制、Core 与 pool manifest，检查三者存在后再 `exec xflare-serve`。按本文路径部署时覆盖对应变量即可：
>
> ```bash
> XFLARE_BIN="$XFLARE_DIR/target/release/xflare-serve" \
> XFLARE_CORE="/opt/llm/xflare-cores/glm-dsa-mtp" \
> XFLARE_POOL="/opt/llm/xflare-pools/GLM-5.3-NVFP4/manifest.json" \
> XFLARE_LANES_PER_NODE=40 \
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
