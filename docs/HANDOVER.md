# XFlare 工程开发交接（2026-12-05 v1.1 · 12 小时全记录 + v2.0 深度剖析与提速计划）

> **当前状态**：**首个 12 小时开发（`2026-12-05 01:24 → 14:54 +08:00`）已全闭环交付上线（`origin/main @ 3a6e2f4`）**，涵盖 Phase 0 → Phase 5、Phase 3.5 零同步异步 DMA 动态热槽（ABI v5）、Phase 3.6 方案 C 真 Layer-Major `64K` 超块预填与硬件 Copy Engine DMA（ABI v6），以及 WebUI（`:8090`）+ `:8000` Usage Proxy 双卡上线。  
> **v2.2 状态**：**已完整闭环第三、四次独立审计全部 P0/P1 意见与 4×9100 PRO 均衡要求（见本文第四节及 `docs/PERF-ANALYSIS-AND-PLAN-v2.md`）：P6.0 第 0 步先安全退役 4 个过时旧 Core + `core-cache` GC + 同步改 WebUI（立释 `48.87 GiB`）并补导出轻量 `prompt_logprobs` 精度参考核；已更正 Engram 当前实驻 `/data/fast/nvme1`（非傲腾）并将迁回双盘傲腾（可永久腾出 `~189 GiB`）列为 P6.1a 重点评估；等待用户说「开始」即刻启动 P6.0。**  
> **GitHub 公开仓库**：`https://github.com/a775828b-dot/xflare`（本地镜像 `D:\claude_a\xflare`、服务器工作区 `/data/fast/workspaces/xflare`）。  
> **严格隔离声明**：`/data/fast/workspaces/xtier`（`git status` 100% clean）、`/data/fast/workspaces/xtier-dev/env` 及上游 `hyperflare-inference` / `hyperflare-recipes` **零修改**。

---

## 零、一页速览：关键路径、默认配置与红线规范

| 项目 | 位置 / 实测值 |
|---|---|
| **代码仓库（`.23`）** | `/data/fast/workspaces/xflare`（`HEAD = 3a6e2f4`） |
| **独立工具链与 Core 根目录** | `/data/fast/nvme1/xflare-env`（CUDA 13.2.86 + Rust 1.94 + `uv` venv + `core-cache` 硬链接去重；当前剩余 `26 GiB`） |
| **纯 Rust 生产二进制** | `/data/fast/nvme1/xflare-env/target/release/xflare-serve`（零运行期 Python、零 fork 上游 Helios） |
| **四盘条带化专家池（`XFW1`）** | `/data/fast/cold{1..4}/xflare-pools/DeepSeek-V4.1-Flash-1017/`（`268.95 GiB`，**官方与无限制版 100% 共用**） |
| **Engram 大嵌入表（现状如实说明）** | **当前实际随 Core 存放在 `/data/fast/nvme1/xflare-env/core-cache`（`engram-0/1-weights` 共 `188.8 GiB`，7 个 Core 硬链接共用，读盘走 990 PRO，未走傲腾 `p5800x1..2`）**；P6.1a 优先评估通过原生机制迁回双盘傲腾 `p5800x1..2`（可永久腾出 `nvme1` `~189 GiB` + 恢复傲腾低延迟随机读）。 |
| **生产启动封装脚本** | `/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh`（默认指向 `phase36-ds41-s56-lm64k-dyn`，自动 `drop_caches=3`、`ulimit -c 0`、挂载校验；⚠️ 注意：`drop_caches=3` 会通过 `sudo -n` 清空整机 Linux 页缓存，影响同机其他服务的冷热文件缓存，详见第四节红线） |
| **WebUI 启动台私有插件** | `/data/fast/workspaces/qwen-runtime/xflare_console_models.py`（两行 fail-safe 接入 `xtier_launcher.py`，原文件备份于 `xtier_launcher.py.bak-before-xflare-20261205`） |
| **WebUI 卡片与端口** | `XFLARE-DS41`（`order=28`，默认方案 C `phase36-s56-lm64k-dyn`）与 `XFLARE-DS41-U`（`order=29`，默认 `phase35-u-s50-pre16k-dyn`），端口 `:39504`，对外模型名 `DeepSeek-V4.1-Flash-1017`，接入 `:8000` Usage Proxy、`xtier-dev.scope` |
| **内存与故障安全策略** | **严禁设置静态 `nr_hugepages`**；统一使用 `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE`（100% 2 MiB THP，`HugePages_Total=0`，`SIGKILL` 后 `3.3–3.9 s` 零残留回收） |

### 四条不可突破的工程红线
1. **绝不修改 `/data/fast/workspaces/xtier` 或 `/data/fast/workspaces/xtier-dev/env`**：WebUI 接入完全通过独立插件 `qwen-runtime/xflare_console_models.py` 完成，随时可删两行还原。
2. **绝不向无 DRAM 缓存的 HP FX700 写大文件**（`/`、`/data/fast/ds41`、`/data/video`）：工具链与 Core 放 `/data/fast/nvme1`（990 PRO），大权重池放 `/data/fast/cold1..4`（9100 PRO）。
3. **Ignition 离线导出前必须 `unset PYTORCH_CUDA_ALLOC_CONF`**：否则 `expandable_segments:True` 会导致静态 CUDA Graph 导出失败。
4. **任何修改图内算子 / ABI 时必须更新 `deepseek41.py` 的 `identity_payload`**：`ForwardCache` 按 `identity_payload` 哈希复用已编译 forward；已内置 `dynamic_hot_swap`、`stage_dma`、`layer_major_prefill` 与 `xflare_dispatch_abi` 字段防止跨 ABI 缓存污染。

---

## 一、12 小时完整开发编年史（2026-12-05 01:24 → 14:54 +08:00）

| 时间（北京时间） | Git Commit | 阶段 / 里程碑 | 关键工程动作、实测数据与攻克难题 |
|---|---|---|---|
| `01:24 – 02:23` | `f8d8f88`<br>`6f16a29`<br>`77fb148` | **立项、两轮架构审计与计划闭环（v0.4）** | 创建公开仓库 `XFlare` 与 WebUI 交接文档；吸纳两轮独立审计意见，修正带宽物理下限、显存账本与大页崩溃回收策略，增设 **T0.6a（SM120 TP1 单卡导出 Go/No-Go）** 前置门槛。 |
| `02:31 – 03:07` | `6132df9` | **Phase 0 基础设施与物理上限摸底（T0.0–T0.5）** | 冻结同机 XTier `v0.1.15` 基线（冷启 `170.39 s`、`c=1 121.8`、`c=4 159.8`、`228K 真冷 8,544`；注：T0.0 中 `64K 3,946` 含首轮 48K 编译开销，二轮稳态真冷为 `7,708–8,024`，且 `agent_bench_r1` 当时 `rc=2` 未跑通）；于 `/data/fast/nvme1/xflare-env` 独立构建 CUDA 13.2 + Rust 1.94 + uv 环境；实测 `T0.3` 8-NUMA CPU 访存边际带宽 **`728.6–734.0 GB/s`**（每层固定开销 `41.5–44.6 µs`、每路由计算 `4.1–4.9 µs`；整池有效 `455.1 GB/s`），`T0.4` L3 执行 `190 µs`（未达 ≤95 µs 目标，留待 P6.1 优化）；Node-0 Mapped-Host 无锁信箱往返实测 **`2.8–3.5 µs`**（带 `%globaltimer` 超时门禁）。 |
| `03:07 – 05:10` | `f3498e0` | **T0.6a Go/No-Go 突破 + Phase 1 端到端首通** | **解锁 SM120 单卡 TP1 导出**：编写 `python/xflare_recipes/deepseek41.py` 与 `hybrid_moe.py`，通过 `PreparedRoutedExperts.__new__` 钩子无侵入挂载混合 MoE，在标准 `b12x` 路径上首次单卡导出 `DeepSeek-V4.1-Flash-1017`；完成 4×9100 PRO 条带化 `XFW1` 权重池打包（`268.95 GiB`，冷读 `7.685 s / 37.58 GB/s`）；完成纯 Rust `xflare-serve`（零 fork 上游 Helios）与 SM120 `xflare_hybrid_ops.cu`（ABI v3），**贪婪 E2E 首次全绿通过**，冷启仅 **`24 s`**。 |
| `05:10 – 07:20` | `3ba808e` | **Phase 2 / 2.5 Decode 极致调优** | 启用 `nvfp4` 草稿/Markov 词表头 + SM120 原生 FP8 稠密激活，将热槽推至 `S=67`；在 `xflare-cpu` 中实现 GPU 注意力闲窗快速 EMA（`α=0.65`）可中断 L3 预取（`K=6`，`3 µs` 门铃抢占）+ 64 物理核（`8/NUMA` 零 SMT 竞争）；实测单步低至 **`24.45 ms`**，`c=1` R0 达 `133.5 tok/s`，`64K agent_bench` 8/8 工具调用全通。 |
| `07:20 – 08:43` | `fa8ee11` | **Phase 3 双缓冲 PCIe 5.0 16K GPU H2D 预填 + Phase 4 压测** | 实现 `stage.rs` 64 核 `XFW1 → b12x W4A8` 实时重排器（`51.3 GB/s`）与 SM120 向量化 `hybrid_stage_copy_kernel`（`53.50 GB/s`，99% PCIe 5.0 上限），在 `S=50` + **`13.32M` 常驻显存 KV 池**下将冷预填从 `925 tok/s` 拉至 **`2,436–2,573 tok/s`**，492K 大海捞针 100% 召回；完成 `SIGKILL` 崩溃自愈验收（**`3.293 s` 全清零**、`GPU=2 MiB`、`HugePages=0`）。 |
| `08:43 – 12:46` | `039b85d` | **Phase 3.5 零同步异步 DMA 动态热槽（ABI v5）+ 无限制版 + Phase 5 WebUI 上线** | **攻克 Blackwell 静态图同步停顿**：实测发现跨流 `cuStreamSynchronize` 会阻塞静态图 `~2 ms`，改为仅在 Layer 39 后 `3.5 ms` DSpark 闲窗内用单条非阻塞 `CUstream` + 不可变锁页常量执行三段流水换槽（`evict 6 µs / repack 682 µs / dma 10 µs / pub 18 µs`），配合尾槽备用位严格保持 384 专家无锁双射 + `__ldcg` L2 一致读取；修复 `ForwardCache` 跨 ABI 缓存键 bug。实测 `34,364` 次换槽 **`99.98%` 零中断**，`S=50` 达 `62.8%` 命中（`c=4 149.9`、`492K` 缓存 Decode **`95.2 tok/s`** 超越 XTier `89.4`），`S=67` 达 **`167.2 tok/s c=4`**（双轮全面超越 XTier `159.8`）；证明无限制版与官方版仅差 38 个 `attn.wo_b`，共享同一 `XFW1` 池；WebUI 双卡接入 `:8090` 与 `:8000` 全绿通过。 |
| `12:46 – 14:54` | `3a6e2f4` | **Phase 3.6 方案 C · 真 Layer-Major `64K` 超块 + ABI v6 硬件 Copy Engine DMA** | 响应用户「方案 C 最快预填 + 保留 1M KV 兼顾 c=1/c=4」指令：① 重写 `stage.rs` 为零 RFO AVX-512 非临时写（单节点满速 `57.8 GB/s`）；② 新增 `StageDmaEngine`（`swap.rs`），采用 Socket-0 四节点交织锁页内存 + 硬件 Copy Engine `cuMemcpyHtoDAsync` 三段流水预读（**`95.2%` 预读命中率**，彻底砍掉 `573.75 MiB` Node-0 Mapped-Host 中转板）；③ 新增 `layer_major.py`（`LayerMajorPreparedDecoder`），将 `16K..64K` 注意力/mHC/Engram/Router/Shared 切分为 `4K` 子块（构图显存从 `29.56 GiB` 压至 `3.7 GiB`），`L0..L19` Routed MoE 按 `64K` 整块 Layer-Major 执行（`moe_split <= 16K` 压缩 `b12x` workspace 至 `0.72 GiB`），并开启 `mtp_only=True`（共 `74` 图，跳过预填 Inductor 编译）。**实测 `64K / 256K / 480K` 真冷预填跃升至 `7,035–7,133 tok/s`（62K 独测达 `8,665 tok/s`，与 XTier 二轮稳态真冷 `7,708–8,024` 基本持平）、3/3 NIAH 全过、`3.50M` KV 池、`c=1` R0 `115.0` / 均 `99.3 tok/s`、`c=4` R1 `163.4 tok/s`、`7,284` 次换槽 `0` 中断**；已设为 WebUI 首选默认并通过 `:8090` + `:8000` 联调验收。 |

---

## 二、已部署生产 Core 清单与磁盘空间状态

位置：`/data/fast/nvme1/xflare-env/cores/`（通过 `core-cache` SHA-256 硬链接去重，`/data/fast/nvme1` 当前剩余 **`26 GiB`**）：

| Core 目录 | WebUI 选项键 | 定位与规格 | 核心实测数据 |
|---|---|---|---|
| **`phase36-ds41-s56-lm64k-dyn`** | `phase36-s56-lm64k-dyn`（**官方首选默认**） | **Phase 3.6 方案 C 终极全能版（ABI v6）**：`S=56` + **`64K` Layer-Major + 硬件 DMA** + `3.50M KV` + 零同步动态热槽（`mtp_only=True`, 74 图） | 冷启 `31.58 s` · **64K/256K/480K 预填 `7,035 / 7,090 / 7,133 tok/s`（62K 独测 `8,665`，NIAH 3/3 PASS，DMA 预读命中 95.2%）** · **`c=1` R0 `115.0` / 均 `99.3`** · **`c=4` R1 `163.4 tok/s`** · `7,284` 次换槽 **`0` 中断** |
| **`phase35-ds41-s50-pre16k-dyn`** | `phase35-s50-pre16k-dyn`（官方超大池） | **Phase 3.5 大池全能版（ABI v5）**：`S=50` + `16K H2D` + `13.32M KV` + 零同步动态热槽 | 冷启 `24.56 s` · 命中 `62.8%` · `c=4 149.9 tok/s` · 预填 `2,436–2,523 tok/s` · **492K 缓存 Decode `95.2 tok/s`** · NIAH 3/3 PASS |
| **`phase35-ds41-s67-dyn`** | `phase35-s67-dyn`（官方极致并发） | **Phase 3.5 极致 Decode**：`S=67` + `4.53M KV` + 零同步动态热槽 | 冷启 `25.11 s` · 命中 `65.6%` · **`c=4 167.2 tok/s`（超越 XTier `159.8`）** · 64K Agent 缓存 TTFT `0.38–0.47 s` |
| **`phase35-ds41-uncensored-s50-pre16k-dyn`** | `phase35-u-s50-pre16k-dyn`（无限制默认） | **无限制版全能超级核（ABI v5）**：`S=50` + `16K H2D` + `13.32M KV` + 零同步动态热槽 | 冷启 `24.82 s` · `c=4` R1 `148.5 tok/s` · 64K 预填 `2,417 tok/s` · NIAH PASS · 与官方共享 `XFW1` 池（0 额外磁盘） |
| `phase3-ds41-s50-pre16k` | `phase3-s50-pre16k`（待清理历史基线） | Phase 3 静态热槽基线（`S=50`） | 预填峰值 `2,573 tok/s` · `SIGKILL 3.293 s` · 492K NIAH PASS |
| `phase3-ds41-uncensored-s50-pre16k` | `phase3-u-s50-pre16k`（待清理历史基线） | Phase 3 无限制版静态基线（`S=50`） | 64K 预填 `2,415 tok/s` · NIAH PASS |
| `phase2b-ds41-s67-fp4` | `phase2b-s67-fp4`（待清理历史基线） | Phase 2.5 静态低延迟基线（`S=67`） | 孤立单步 **`24.45 ms`** · `c=1` R0 `133.5 tok/s` |

---

## 三、同机实测对照总表（2026-12-05，全部可追溯至 `bench/` JSON）

| 指标 | XTier `v0.1.15`（真实冻结基线） | **XFlare Phase 3.6 方案 C（`S=56` ABI v6）** | XFlare Phase 3.5（`S=50` / `S=67`） | 证据文件 |
|---|---:|---:|---:|---|
| 真实冷启（`drop_caches=3`） | `170.39 s` | **`31.58 s`**（快 `5.4×`） | **`24.56 / 25.11 s`**（快 `6.94×`） | `p36-s56-lm64k-verify-20261205.json` |
| WebUI 热切至 `:8000` 就绪 | `~185–201 s` | **`43.67 s`**（无限制 `46.14 s`） | `37.12 / 45.65 s` | `p5-webui-proxy-v6-e2e-20261205.json` |
| 显存直驻 KV 池 | `1.05M` tokens | **`3.50M` tokens** | **`13.32M` / `4.53M` tokens** | `p36-s56-lm64k-verify-20261205.json` |
| `decode_speed c=1`（2 轮） | `121.8`（`146.9 / 96.7`） | **`99.3`（R0 `115.0` / R1 `83.6`）** | `96.4` / **`107.6`**（`119.1 / 96.1`） | `p36-s56-lm64k-verify-20261205.json` |
| `decode_speed c=4`（2 轮） | `159.8`（`152.4 / 167.2`） | **`154.0`（R0 `144.5` / R1 `163.4`）** | `149.9` / **`167.2`**（**`165.0 / 169.3`**） | `p35v4-dyn4-decode-c4-20261205.json` |
| **真冷 Prefill（64K / 256K / 480K）** | `7,708–8,024* / 9,082–9,125* / 9,409–9,476*` | **`7,035 (独测 8,665) / 7,090 / 7,133`**（3/3 NIAH PASS） | `2,436 / 2,479 / 2,523`（3/3 PASS） | `p36-s56-lm64k-verify-20261205.json` |
| 续轮缓存 TTFT（64K/256K/480K） | `2.93 / 2.24 / 3.55 s` | **`0.433 / 0.448 / 0.800 s`**（快 `4.4–6.8×`） | **`0.401 / 0.467 / 0.789 s`** | `p36-s56-lm64k-verify-20261205.json` |
| `256K / 480K` 缓存 Decode | `86.2 / 89.4 tok/s` | **`97.1 / 84.7 tok/s`**（256K `+12.6%`） | **`99.4 / 95.2 tok/s`**（480K `+6.5%`） | `p35v5-s50-pre16k-dyn-full-20261205.json` |
| `SIGKILL` / WebUI 停机清理 | 需外部清页 | **`3.90 s`**（`GPU=2 MiB` / `HugePages=0`） | **`3.293 s`** | `p5-webui-proxy-v6-e2e-20261205.json` |

*\*注：XTier 二轮稳态真冷基线为 `64K: 7,708–8,024`、`256K: 9,082–9,125`、`520K: 9,409–9,476 tok/s`（`T0.0` 中 `64K 3,946` 含首轮 48K 编译开销，`256K 10,921 / 512K 16,513` 命中了 100 GiB NVMe 二级 KV 缓存；`interleave_probe alone` 228K 真冷为 `8,544 tok/s`）；精度口径为 `NLL 1.200`（PPL ≈ `3.32`）。*

---

## 四、深度性能剖析与 v2.1 提速计划（第三次审计闭环版 · 待审批启动）

> 完整推导、逐项审计清零表与门禁详见仓库文档 [`docs/PERF-ANALYSIS-AND-PLAN-v2.md`](https://github.com/a775828b-dot/xflare/blob/main/docs/PERF-ANALYSIS-AND-PLAN-v2.md)。以下为核心摘要：

### 1. 审计修订后的 5 处核心瓶颈与存储方案
1. **4×9100 PRO 均衡 + `/data/fast/nvme1` 精确清理方案（解决 P0-1）**：经逐 inode Venn 集合核查，`/data/fast/nvme1/xflare-env/core-cache` 中 7 个 Core 共用 `199.03 GiB` Engram+misc 底座；留在 `nvme1` 可让所有新 Core 硬链接 0 空间复用该 `199 GiB` 且**保持 4×9100 PRO 严格均衡（`49%/49%/49%/49%`，绝不单塞 `cold4`）**。开工前连带 `core-cache` GC + 同步移除 WebUI 死选项，退役已过时的 4 个旧 Core（官方 `S=50` 整对 `44.30 GiB` + 无限制旧静态 `4.39 GiB` + `phase2b` `0.18 GiB`），净释 **`48.87 GiB`**（`nvme1` 升至 `75 GiB` 可用，保留 `phase36-s56` / `phase35-s67` / `phase35-u-s50` 三个现役主力）；待 `Core-A` 验收替代 `phase35-s67` 后再 GC 释 **`+54.20 GiB`** 供 `Core-B` 使用。未来 `XFW2` 继续严格 4 盘 9100 PRO 25% 条带均分。
2. **`6.3 GiB` 显存收回 + 先启 Helios 二级 Host KV**：收回 `snapshot_budget_bytes`（`4.09 GiB → 256 MiB`，加 `≥ 8` 会话交替命中门禁）、`reserve`（`1.0 → 0.5 GiB`）与 VRAM KV（`3.50M → 1.05M`），但**缩 VRAM KV 前先接入 Helios 原生 `PrefixCacheOffload`（16 GiB Host RAM ≈ 18M KV + 9100 PRO Disk KV）**，杜绝多会话超 1M 退回 69 s 冷重填。
3. **Decode 真实拆解（基于 `T0.3/T0.4` 实测纠偏）**：
   - `c=1` 步时约 `24–25 ms`（非混测 `32.87 ms`）：`T0.3` 实测 CPU 边际带宽实为 **`728.6–734.0 GB/s`**，真实瓶点包含**每层 `41.5–44.6 µs` 固定开销（`1.7–1.8 ms/步`）**与 L3 预装低效（`190 µs`）；
   - `S=65` 动态热槽命中保守按 **`64%–67%`** 计（省 `2.4–3.0 ms/步`）；DSpark 置信度截断已生效（均 `2.6` 步），改上限仅省 `≤ 0.5 ms`；GPU 侧靠 SM120 `--autotune-effort default` 与经 P6.0 精度基线门控的 `FP8 MLA` 提速 `0.5–2.4 ms/步`。
4. **Prefill 缩放方程 `T(N) = 2.97 s + 67.0 µs × N`（`R² = 0.997`）**：
   - 全 8 NUMA 交织（`0xFF`）PCIe 5.0 DMA 实测 **`57.33 GB/s`（`5.25 ms/瓦片`）**；通过逐位一致的 **`XFW2` 零重排布局** 将 `A_fixed` 压至 `~2.1 s`，通过单次预量化 MXFP8 + `8K` 子块 + Autotune（及过门禁后的 `FP8 MLA`）把 `B_per_tok` 压至 `55–60 µs`（`bf16`）/ `48–52 µs`（`FP8`）。
5. **配置严格分离（拒绝显存冲突混写）**：明确分为 **`Core-A`（`S=65 + 64K`，主打极致 Decode）** 与 **`Core-B`（`S=60–62 + 128K`，主打极致长文 Prefill）** 两套配置分别报数。

### 2. v2.2 审计校准后分阶段性能目标（严格区分阶段、`bf16 MLA` 与 `FP8 MLA`）

| 指标 | 当前 `v1.1`（`p36 S=56` / `p35 S=67`） | XTier 真冷稳态 | **v2.2 `Core-A`（`S=65 + 64K`）** | **v2.2 `Core-B`（`S=60–62 + 128K`）** |
|---|---:|---:|---:|---:|
| **`c=1` 单流 Decode**（无 Recall，≥5 轮） | `99.3` / `107.6` | `121.8`（含 Recall） | **`110–135 tok/s`**（`18–21 ms`） | `105–128 tok/s` |
| **`c=4` 4 并发 Decode**（无 Recall，≥5 轮） | `154.0` / `167.2` | `159.8` | **`175–200 tok/s`** | `165–190 tok/s` |
| **`64K` 真冷 Prefill**（P6.1a `XFW1` → P6.2 `XFW2` `bf16` / `FP8`） | `7,035`（独测 `8,665`） | `7,708–8,024` | **P6.1a `9.5–9.9K` → P6.2 `10.5–11.5K` / `11.5–12.5K`** | `10.2–11.2K` / `11.2–12.2K` |
| **`256K` 真冷 Prefill**（不含 CPU 分担 · `bf16` / `FP8`） | `7,090 tok/s` | `9,082–9,125` | `10.0–11.0K` / `11.0–12.0K` | **`12.1–12.9K` / `13.0–14.2K`** |
| **`480K` 真冷 Prefill**（不含 CPU 分担 · `bf16` / `FP8`） | `7,133 tok/s` | `9,409–9,476` | `9.5–10.5K` / `10.5–11.5K` | **`11.3–12.0K` / `12.2–13.6K`** |

### 3. 六阶段施工顺序（闭环第四次审计 P0-A + P1）
- **P6.0（2.0 h · 必做前置）**：**第 0 步**先退役 4 个过时旧 Core + `core-cache` GC + 同一步更新 WebUI 与回退脚本（立释 `48.87 GiB`；注：退役 `phase35-s50` 将移除 13.32M 超大 KV 选项与 480K `95.2 tok/s` 旧项，契合 ~1M KV 原则）→ 导出 `S=56` 轻量 `prompt_logprobs` 精度参考核（硬链接共享权重净增仅 `~1 GiB`）建三语料 NLL/logprob 基线（对齐 XTier `NLL 1.200`）→ 补测 `p36` `interleave_probe`、≥5 轮长时 Decode 与 XTier 二轮稳态 64K/256K & `agent_bench`。
- **P6.1a（2.5 h · 低风险确定项）**：高优评估 Engram 迁回双盘傲腾（若可行永久释 `nvme1` `~189 GiB` + 恢复傲腾低延迟）→ 先启 Helios 原生 `PrefixCacheOffload`（16G Host RAM KV，不占 9100 PRO）→ 收回显存（`snapshot=256 MiB` + ≥8 会话含 `>1M` Host 恢复联合门禁）导出 `Core-A`（`S=65 + 64K + bf16 MLA`，64K 预填 `9.5–9.9K`）+ CPU `44 µs` 固定开销/L3 整治 + `--autotune-effort default` + `max_swaps=8`。
- **P6.1b（1.0 h · 精度门控项）**：以 P6.0 精度基线做 `FP8 MLA`（`mla="auto"`）门禁验收（`ΔNLL ≤ 0.005` 才保留，否则锁定 `bf16`）。
- **P6.2（3.0 h）**：`XFW2` 零重排布局（**逐位一致 / `≤ 1e-6` 门禁**，4 盘 9100 PRO 严格均分）+ 全 8-NUMA `57.3 GB/s` 直连 DMA（`Core-A` 64K 跃升至 `10.5–12.5K`）。
- **P6.3（2.5 h）**：每层单次预量化 MXFP8 + `8K` 子块 + `128K` 超块 `Core-B`（`S=60–62`，256K `12.1–14.2K` / 480K `11.3–13.6K`）。
- **P6.4（2.5 h · 可选）**：P6.4a 纯 Rust 无损上下文 Recall（逐 token 目标验证，以 `agent_bench` 验收）+ P6.4b Prefill CPU-Share（最后评估）。
- **P6.5（1.5 h）**：精简现役 Core 双版上线（官方 + 无限制版）、WebUI/`:8000` 全链路验收与三端同步。

> **运维副作用特别说明（P1-6）**：`scripts/run-xflare-ds41.sh` 启动时通过 `sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` 清理 Linux 页缓存，以确保 268.95 GiB `XFW1` 100% 命中 2 MiB THP（避免冷启退化至 ~117 s）。该操作会同步清空同机其他常驻服务的 Linux 页缓存，属于预期权衡（在单机单模型互斥部署下安全可控；若需与大文件 IO 服务并跑可关闭该行）。

---

## 五、运维操作、日常验收与应急回滚命令速查

### 1. WebUI 启动与热切换验收脚本
```bash
python3 -u /data/fast/workspaces/xflare/tools/p5_webui_verify.py
```

### 2. 纯 Rust 引擎重编与部署
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo build --release -p xflare-runtime --manifest-path /data/fast/workspaces/xflare/Cargo.toml
```

### 3. 更新 WebUI 卡片定义 / 一键回滚
```bash
# 更新卡片
cp /data/fast/workspaces/xflare/deploy/xflare_console_models.py /data/fast/workspaces/qwen-runtime/xflare_console_models.py
systemctl --user restart qwen-webui.service

# 应急一键回滚隐藏 XFlare 卡片
cp /data/fast/workspaces/qwen-runtime/xtier_launcher.py.bak-before-xflare-20261205 /data/fast/workspaces/qwen-runtime/xtier_launcher.py
systemctl --user restart qwen-webui.service
```
