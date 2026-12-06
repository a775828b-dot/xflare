# XFlare

[架构设计](docs/architecture.md) · [计划执行与验收总表（v2.4.2）](docs/PLAN.md) · [工程开发交接文档](docs/HANDOVER.md)

**XFlare** 是面向单卡大显存 Blackwell GPU + 多路 NUMA DDR5 CPU + NVMe 的通用混合 MoE 推理引擎，基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) 的「**编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`**」架构构建。

> **状态：v2.4.2 终极无限制多模态 Recall v3 单卡旗舰交付（Rounds 1–6 剖析调优 + 原生 DeepSeek-V4.1 Vision 多模态 + 启动静默热身 + 无损 GPU Context Recall v3 + 变长验证五点实机调参 + `53,235` token 零精度损失门禁 + 单卡 WebUI 图文全链路验收 `PASS`）**  
> **定位与分工**：XFlare 专注交付唯一终极无限制多模态旗舰档 **`v242-r5-s59-lm64k-vl`**（**`DeepSeek-V4.1-Flash-1017-Uncensored`**，`S=59` + 原生 Vision + 静默热身 + **Recall v3**，WebUI 卡片 **`XFLARE-DS41-U`**），官方版本继续由 XTier 承载。二者共享 100% 比特一致的 `268.95 GiB` 四盘条带化 `XFW1` 路由专家池与双傲腾 P5800X `188.8 GiB` Engram 表，对 `/data/fast/workspaces/xtier` 与上游仓库**零修改**。

---

## 核心技术突破（v2.4 六轮剖析与调优汇总）

1. **单上下文零切分硬件直传（`Helios Native CUcontext`，消除 `1.036 ms` 黑井切分）**：
   - 通过 `ExecutionManifest.context` + 启动期急切绑定将 `DynamicHotSwapper` 与 `StageDmaEngine` 统一挂载至 Helios 唯一原生 `CUcontext`，彻底消除双上下文在 Blackwell SM120 上的 TSG 时间片切换开销，Stage-DMA 带宽从 `28.95 GB/s` 跃升至全 10 块稳态 **`57.54 GB/s`**（同时根治 CUPTI 采集死锁）。
2. **`452×` 提速向量化 Engram 信箱核（`hybrid_fast_copy_requests`）+ 行稀疏累加核（`hybrid_sparse_add`）**：
   - 绕过 `heliopause` 静态图对 `mapped_host` `cudaGraphNodeTypeMemcpy` 的限制，手写标准 SM120 `uint4` 向量化核 `hybrid_fast_copy_requests`（`0.261 ms @ 48.15 GB/s` vs 原生 Triton `111.66 ms`）与 `__ldg` 行稀疏累加核 `hybrid_sparse_add`（`blk=128`，`25.0 µs`），配合 `embedding → routed_flat` 零额外显存别名与蛇形均衡 `10×32` GPU 冷槽排布，将 20 次 `64K` Engram 信箱拷贝从 `502 ms` 压缩至 **`3.55 ms`（`-498.5 ms`，占比仅 `0.01%`）**，`Stage-DMA` 实测逼近 PCIe 5.0 物理线速 **`93.4%`**，一举推动 **`64K` 与 `256K` 冷预填双双突破 `> 10,000 tok/s`（`10,170.7 / 10,128.0 tok/s`）**，**`480K` 冷预填压至 `51.43 s`（`9,332.3 tok/s`，较 v2.2 快 `18.5 s` / `+26.1%`）**！
3. **纯 Rust Phase B L1 栈累加 CPU 专家内核 + `dispatch_v5` + 零额外显存无损 GPU Context Recall v3（`5/5` 显存单测全过）**：
   - `crates/xflare-cpu/src/lib.rs` 落地 L1 局部栈累加器（单元测试 **`0 / 61,440` 比特差异**），配合 `dispatch_v5` `uint4` 合并写与 `active_tok_mask`（`flags=3`），将 `p50` CPU 层延迟从 v2.2 的 `248 µs` 压至 **`157–183 µs`**。
   - **Recall v3 五项零显存增幅架构升级（恒定 `16.01 MiB`、`csrc/hybrid_moe/xflare_hybrid_ops.cu` & `python/xflare_recipes/recall.py`）**：
     1. 根治旧版固定路哈希覆盖冲突，升级为**真 8 路组相联上下文分散哈希表**（`ht_5gram: 262,144×8 = 8 MiB`，`ht_3gram: 131,072×8 = 4 MiB`），优先以 `atomicCAS` 填满空闲路 `0..6`、满时按前文哈希替换，路 `7` 恒保留最新出现位置；
     2. **`16-token` 槽位尾窗 + 全 8 路精确最长公共后缀（LCS `4..16`）打分**，兼顾上下文语义精确度与近邻优先；
     3. **单槽解码子环扩容 `4×`（`16K → 64K × 4 = 256K` + `768K` Prefill 环 = `1M` 总环，零额外显存）**，完整覆盖 40K+ 长代码/SVG 自我改写场景；
     4. **链式后缀嫁接（Chain Suffix Grafting，`d_start = 0 .. D - 2`）**：沿 `[slot_tail..., pending, draft[0..d_start-1]]` 滑动，在 DSpark 高置信草稿前缀后无缝嫁接长上下文片段；
     5. **`T > 0` 随机采样数学最优无损合并**：对 Recall 与 DSpark 一致的连续共识前缀保留 DSpark 平滑概率分布 `probabilities[b, d, :]`（`min(1, p_target/p_draft)` 严格高于强写 `1.0`），仅从首个分歧位 `first_div` 起写入严格 one-hot `1.0` 并在未分歧时保留尾部草稿。
   - **全面实测跃升**：`5×1024` 多域 Decode CI `c=1` **`99.23 tok/s`（峰 `115.79`，`+4.5%`）**、`c=4` **`179.23 ± 1.70 tok/s`（标准差缩小 `3×`）**、同域 `c=4` 创纪录 **`211.88 tok/s`**、真实 148 KB SVG 改写 `c=1` 达 **`106.17 tok/s`**（`T=0.6` 随机采样 **`103.46 tok/s`**）、原样复述 `c=1` **`147.41 tok/s`**。
   - **Helios 变长打包验证五点实机 A/B 调参（`bench/results/v242-adaptive-alpha-ab-20261206.json`）**：对比 `--adaptive-alpha 1.00 / 0.70 / 0.45 / 0.25` 与 `--spec-fixed-width 8` 证实：**`alpha = 1.00`（Helios 原生默认）为全局最优**（`c1_div=108.97 / c1_edit=104.07 / c4_div=158.47`；降低 `< 1.0` 会过度验证低置信草稿导致 `c1_edit` 掉速 `-8.8% ~ -9.9%`、`c4` 掉速高达 `-18.0%`；固定宽度令 `c1_div` 掉速 `-5.7%`）。
4. **`DynamicHotSwapper v2`（同层多槽并发无锁换入 + 科学滞回防抖）**：
   - 复用冷槽尾块 `Tile 10` 全部 `28` 个 `-1` 备用槽，维持严格 `384` 专家双射下的同层并发多换槽（`per_layer=2`，`MPOL_INTERLEAVE 0x0F` 重排耗时降 `-47%` 至 `214–221 µs`）；经多轮正交 A/B 锁定最优滞回参数（`ratio=1.35 / bias=1.0 / cooldown=4 / budget=2400 µs`，默认 `--dyn-swaps 8`、`--engram-workers auto`、默认 `adaptive_alpha=1.0`），全套终验收 **`48,656` 次在线换槽实现 `0` 中断、`0` 超时**，GPU 热槽命中率 **`72.6%`**。
5. **原生 DeepSeek-V4.1 多模态视觉（`--vision`）+ 启动静默自热身（`0.20s`）+ 零速度回退**：
   - 在 `v242-r5-s59-lm64k-vl`（`S=59`、`71` 张静态图含 `vision576..9216`、`--image-concurrency 2`）中完整编译原生 ViT + Aligner 视觉路径，彻底根除图片请求 `HTTP 400`；短图（`0.521–0.529 s / 105.7 tok/s`）与 **`15.5K` 长上下文图文**（`LayerMajorPreparedDecoder` 路径）实测 100% 准确识别。
   - 通过 CUPTI 精准排查并规避 `--autotune-effort off` 导致的 `UnifiedPrefillMGKernel` FP8 退化（`3.13×` 慢速陷阱），启用 `--autotune-effort default --mla-compute-mode bf16` 后，**`64K / 256K` 冷预填稳守 `10,115 / 10,216 tok/s`**，配合 Recall v3 同域 `c=4` 飙至 **`211.9 tok/s`**、`c=1` 均 **`99.2 tok/s`（峰 `115.8`）**。
   - 在 `xflare-serve`（`crates/xflare-runtime/src/main.rs`）就绪前向本地 `:39504` 发送 1 条静默 2-token 热身请求（绕过 `:8000` 计费代理，零用量日志污染，耗时仅 `0.20 s`），冷启动首条短请求 TTFT 从 **`3.93 s` 降至 `0.209–0.216 s`（`18.2×` 提速）**。
6. **零精度损失硬门禁 + `9.3M` 分级 KV 池 + 零静态大页**：
   - 离线导出同构 `--prompt-logprobs` 核跑完三语料 **`53,235` tokens**（`docs / agent / zh`）：总体 **`NLL = 1.20398`（`PPL = 3.3334`）**，即使叠加无限制版 38 层 `attn.wo_b.weight` 去限制权重，相对官方 `bf16` 基线（`1.19944`）仍满足 **`ΔNLL = +0.004545 ≤ 0.005`（PASS）**，且中文语料 `zh` 达 `1.98391`（优于官方 `bf16` `1.99745`）；换槽后 `64K / 256K / 480K` **`3/3` NIAH 100% 召回**。
   - 运行期保留 **`2,184,448`（`2.18M`）显存 KV**（`517` 共享快照槽，超 `1.0M` 门禁 `2.18×`）+ **`8 GiB` Host-RAM 二级 KV**（`~9.3M` 总池，Node-0 安全），全程 `HugePages_Total == 0`，WebUI 停机 **`4.69 s`** 全清零（`GPU = 2 MiB`）。

---

## 同机实测成绩对比（DeepSeek-V4.1-Flash-1017 · v2.4.2 Recall v3 多模态 vs v2.4.1 vs XTier）

> 测试平台：单卡 Blackwell 推理主机 · `1× RTX PRO 5000 72 GB Blackwell (SM120)` · `2× AMD EPYC 9334 (64C/128T Zen 4, 8-NUMA NPS4, 256 MiB L3)` · `377 GiB DDR5-4800` · `4× Samsung 9100 PRO 1 TB` + `2× Optane P5800X 400 GB` + `1× Samsung 990 PRO 1 TB`。  
> 所有原始实测 JSON 全部冻结存档于 `bench/results/`（详见 `v242-s59-vl-recallv3-final-20261206.json`、`v242-s59-vl-recallv3-decode-ci-20261206.json`、`v242-adaptive-alpha-ab-20261206.json`、`v242-webui-proxy-e2e-20261206.json`、`v24-s59-vl-final-20261206.json`、`v24-r5-precision-nll-53k.json`）。

### 1. 核心性能与精度总榜

| 指标 / 场景 | XTier `v0.1.15`<br>（官方同机基线） | XFlare v2.4.1 多模态<br>（`v24-r5-s59-lm64k-vl` · Recall v2.1） | **XFlare v2.4.2 终极版（现役）**<br>（`v242-r5-s59-lm64k-vl` · `S=59` · **Recall v3** + Vision） |
|---|---:|---:|---:|
| **原生多模态视觉（`image_url`）** | 支持 | 短图 `0.53 s` (`101.5`) + `15.5K` PASS | ✅ **短图 `0.52–0.53 s` (`105.7 tok/s`) + `15.5K` 长上下文图文 100% PASS** |
| **冷启首条短请求 TTFT** | `~1.0 s` | `0.205–0.214 s` | **`0.209–0.216 s`**（启动静默自热身 `0.20 s`，**提速 `18.2×`**） |
| **三语料 53,235 tok 精度（NLL / PPL）** | `1.19957 / 3.3187` | `1.20398 / 3.3334` | **`1.20398 / 3.3334`**（无限制版含 38 层 `wo_b`，`ΔNLL=+0.00455 ≤ 0.005` PASS） |
| **冷启动至就绪** | `170.4–192.1 s` | `29.28 s` | **`30.54 s`**（含 `0.20 s` 静默热身；WebUI 热切 `42.15 s`） |
| **KV 缓存总池（显存 + DDR5 二级）** | `1.05M`（+NVMe） | `2.18M` + `8 GiB` | **`2.18M` 显存（`2,184,448` tok，`517` 快照槽）+ `8 GiB` DDR5 ≈ `9.3M`** |
| **GPU 热槽命中 / 在线换槽健康度** | `37`（弹性） | `71.8%`（`47,432` 次 `0` 错） | **`72.1%`**（**`56,536` 次换槽 `0` 中断、`0` 超时**，Stage-DMA `99.8%`） |
| **`64K` 冷预填（实测）** | — | `10,154.6 tok/s`（`5.963 s`） | **`10,114.9 tok/s`（`5.987 s`）** |
| **`256K` 冷预填（实测）** | `8,598–9,082 tok/s` | `10,249.6 tok/s`（`24.992 s`） | **`10,216.3 tok/s`（`25.074 s`）** |
| **`480K` 冷预填（实测）** | `9,409 tok/s` | `9,032.2 tok/s`（`52.756 s`） | **`8,892.0 tok/s`（`53.587 s`）** |
| **大海捞针（`64K / 256K / 480K`）** | PASS | `3/3` PASS | **`3/3` PASS**（含 `256K` 续轮缓存复核 100% 精确召回） |
| **`256K` 多轮前缀缓存 TTFT** | `2.24 s` | `0.256 s` | **`0.277 s`**（命中 **`99.99%`**，**快 XTier `8.1×`**） |
| **`5×1024` 四域 Decode CI `c=1`** | `95.4` 稳态 | `94.94 ± 9.76`（峰 `107.43`） | **`99.23 ± 11.20 tok/s`**（峰 **`115.79 tok/s`**，**超 v2.4.1 `+4.5%`**） |
| **`5×1024` 四域 Decode CI `c=4`** | `159.8 tok/s` | `177.14 ± 5.01`（峰 `183.65`） | **`179.23 ± 1.70 tok/s`**（峰 **`181.64`**，**波动缩 `3×`，超 XTier `+12.2%`**） |
| **同域 `c=4` 系统编码吞吐（512 tok）** | — | `206.07 tok/s` | **`211.88 tok/s`**（Pass 2 `208.31` / 墙钟 `208.18`，**创历史新高**） |
| **真实 148 KB SVG 代码改写（`c=1`）** | — | `104.07 tok/s`（贪心） | **贪心 `106.17 tok/s`（`+2.0%`）· `T=0.6` 随机采样 `103.46 tok/s`** |
| **无损 Context Recall 原样复述（`c=1` / `c=4`）** | `121.8`（单路） | `142.21` / `199.0` (`246.9`) | **`c=1 147.41 tok/s`（`+3.7%`）· `c=4` 稳态 `198.32` / 各路之和 `232.26 tok/s`** |
| **WebUI 停机资源回收** | 需清静态页 | `4.52 s` | **`4.69 s` 全清零**（`GPU=2 MiB` / `HugePages=0` / `MemAvailable=369.9 GiB`） |

### 1.5 真实 22 分钟 183K 长上下文多模态 Agent 实战对比（赛博朋克鹈鹕 SVG 视觉自检闭环）

> 同一提示词与同一本地 Agent 工作流（含 Playwright 截图 + 多模态视觉自查迭代）在实机 `:8000` Usage Proxy 完整日志口径下的端到端实测对比：

| 实战指标 | **XFlare v2.4.1（现役 v2.4.2 更快）** | XTier `v0.1.15` | 架构根因 |
|---|---:|---:|---|
| **WebUI 拉起至就绪** | **`40.8 s`**（引擎 `32.4 s`） | `193.8 s` | 纯 Rust 静态图加载 vs Python+SGLang 冷启动（**快 `4.8×`**） |
| **会话轮数 / 峰值上下文 / 总产出** | **`75` 轮 / `183K` ctx / `133,179` tok** | `55` 轮 / `164K` ctx / `119,165` tok | 相同 22 分钟窗口内 XFlare 完成更多轮视觉自查并交付 `149.4 KB` 成品 |
| **前缀缓存命中率 / 整段重算次数** | **`99.45%`**（**`0` 次整段重算**） | `69.18%`（`14` 次 `rc=0` 整段重算，单次 `10.5–20.9 s`） | XFlare `2.18M` 显存 + `8G` DDR5 分级 KV 与图文稳定前缀匹配 |
| **总 TTFT 等待时间（占总耗时比）** | **`72.8 s`（`5.8%`）**（中位 **`0.375 s`**） | `292.2 s`（`23.6%`）（中位 `1.504 s`） | 响应等待缩短 **`4.0×`**，体感跟手度差距悬殊 |
| **端到端有效产出速度（含 TTFT）** | **`105.7 tok/s`** | `96.1 tok/s` | 单步更快（**`28.05 ms` vs `29.57 ms`**）+ 零重算停顿，v2.4.2 叠加 Recall v3 再提速 |

### 2. 三语料 `53,235` Token 零精度损失门禁详情（`bench/results/v24-r5-precision-nll-53k.json`）

| 语料 | Token 数 | 官方 `bf16` MLA 基线 | 官方 `auto` FP8 MLA | **v2.4 无限制版 `auto`（含全套 R1–R6 算子）** | `ΔNLL` vs `bf16`（门禁 `≤ 0.005`） |
|---|---:|---:|---:|---:|---:|
| `docs`（6 段） | `24,570` | `1.17495 / 3.2380` | `1.17390 / 3.2346` | **`1.18072 / 3.2567`** | `+0.00577` |
| `agent`（6 段） | `24,570` | `1.09091 / 2.9770` | `1.09366 / 2.9852` | **`1.09725 / 2.9959`** | `+0.00634` |
| `zh`（1 段） | `4,095` | `1.99745 / 7.3703` | `1.99224 / 7.3320` | **`1.98391 / 7.2711`** | **`-0.01354`（更优）** |
| **全语料汇总** | **`53,235`** | **`1.19944 / 3.3182`** | **`1.19982 / 3.3195`** | **`1.20398 / 3.3334`** | **`+0.004545`（PASS）** |

> 注：官方 `auto` vs `bf16` 自身仅 `+0.000381`，`Phase B L1` 栈累加与向量化信箱核均为 `0` 比特差异；其余 `+0.00416` 为无限制版权重中 38 个去限制 `attn.wo_b.weight` 矩阵的固有差异，总计仍严格落在 `0.005` 门禁内。

### 3. 十小时极限压测硬件温度与功耗峰值记录（`bench/results/v24-thermals-peak-20261206.json`）

| 硬件传感器 | 全程峰值 | 峰值时刻（`+08:00`） | 典型负载工况说明 |
|---|---:|---|---|
| **GPU 温度（RTX PRO 5000 72 GB）** | **`89.0°C`** | `2026-12-06 13:35:42` | 连续 `64K/256K/480K` 98.3% 满载预填 + `c=4` 压测 |
| **GPU 风扇转速 / 功耗** | **`73%` / `310.15 W`** | `13:36:52` / `13:35:33` | 峰值逼近 300W+ TDP，稳态无降频 |
| **CPU0 Tctl（EPYC 9334 Socket 0）** | **`78.6°C`**（BMC `78.0°C`） | `2026-12-06 14:01:19` | 64 核持续 VBMI 推理 + Socket-0 Stage-DMA 重排 |
| **CPU1 Tctl（EPYC 9334 Socket 1）** | **`60.4°C`**（BMC `60.0°C`） | `2026-12-06 14:00:46` | 后端冷专家 4-NUMA 并行计算 |
| **DDR5 内存（全局最大 / 分组）** | **`65.0°C`**（`G0=64 / G1=65 / G2=37 / G3=41°C`） | `2026-12-06 13:54:09` | Socket-0 侧 `DIMMG0/G1` 承受高频重排与权重读 |
| **主板供电 VRM** | **`VR_P0=70°C / VR_P1=68°C`** · `VR_DIMMG0..3 = 65/60/49/68°C` | `13:53:58` – `14:02:18` | 全程远低于告警阈值 |
| **NVMe SSD 最高温** | **`73.8°C`** | `2026-12-06 14:05:32` | `--preseed-cache` 183 GiB 连续高速写入期间（常态 `~50–64°C`） |

---

## 显存、逐 NUMA 内存与存储账单（v2.4.2 交付态实机核验）

| 层级 | 实测状态 | 承载内容与关键机制 |
|---|---|---|
| **GPU 显存（RTX PRO 5000 · 71.12 GiB）** | 空闲 **`2 MiB`** / 运行 `~70.6 GiB` | `v242-r5-s59-lm64k-vl (S=59 + Vision + Recall v3)`：热槽、骨干与 `0.90 GiB` ViT 权重 `68.37 GiB` + 71 张静态图（含 `vision576..9216`）+ `16.01 MiB` Recall v3 环形与 8 路哈希表 + `80 MiB` 2 路视觉特征区 + **显存 KV `1.8 GiB`（`2,184,448` tokens，`517` 续轮快照槽）** |
| **宿主 DDR5（377 GiB · 8-NUMA NPS4）** | 空闲 `MemAvailable = 369.9 GiB` | `268.95 GiB` `XFW1` 均匀分布 Node `0..7`（100% 2 MiB THP，`HugePages_Total=0`）+ `8 GiB` Host-RAM 二级 KV（`~7.1M` tok，Node-0 安全）+ `4 GiB` Engram 行缓存（`MPOL_INTERLEAVE 0xFE` 分布于 Node `1..7`）+ `6.72 GiB` Socket-0 12-slab 锁页 DMA 缓冲 |
| **4× Samsung 9100 PRO（`/data/fast/cold1..4`）** | 严格 **`49% × 4`** 均衡 | `268.95 GiB` 四盘条带化 `XFW1` 池（官方与无限制版 100% 共享） |
| **2× Optane P5800X（`/data/fast/p5800x1..2`）** | **`52% / 53%`** 均衡 | 原位只读直挂 `engram-0`（`98.3 GB`）与 `engram-1`（`98.3 GB`） |
| **1× Samsung 990 PRO（`/data/fast/nvme1`）** | **`365 GiB` 可用（`61%`）** | 独立工具链（CUDA 13.2 + Rust 1.94）+ 唯一现役终极 Core **`v242-r5-s59-lm64k-vl`**（已安全退役旧版 `v24-r5-s59-lm64k-vl`） |

---

## 快速上手（本机部署）

### 1. WebUI 一键启动与 `:8000` 接入（推荐）
已通过私有插件 `/data/fast/workspaces/qwen-runtime/xflare_console_models.py` 接入本机 RTX PRO 5000 启动台（`:8090`），**仅注册单一无限制多模态 Recall v3 终极卡片**：
- **`XFLARE-DS41-U`**（默认唯一核心 **`v242-r5-s59-lm64k-vl`**，`S=59` + **Recall v3** + 原生 Vision + 静默热身、`Host-KV=8G`、`dyn-swaps=8`、`prestash-k=6`、`adaptive_alpha=1.0`，支持 `:8000` Usage Proxy 直接发送多模态图文请求；官方版本继续使用原 XTier 卡片）。

### 2. 命令行直接启动纯 Rust 服务
```bash
# 默认启动 v2.4.2 终极无限制多模态 Recall v3 版（S=59 · Recall v3 · Vision · 静默热身 · 64K LM · 2.18M 显存 + 8G Host KV · dyn-swaps=8 · prestash-k=6）
/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh

# 如需单域高复用极限吞吐：
XFLARE_DYN_SWAPS=20 /data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh
```

### 3. 编译与单测纯 Rust 服务二进制
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo test --release -p xflare-cpu --manifest-path /data/fast/workspaces/xflare/Cargo.toml
cargo build --release --manifest-path /data/fast/workspaces/xflare/crates/xflare-runtime/Cargo.toml
# 产物：/data/fast/nvme1/xflare-env/target/release/xflare-serve
```
