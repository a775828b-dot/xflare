# XFlare 工程开发交接（2026-12-20 v0.5.0 · 上游同步 v2.8 2.14M KV + TP2/TP4 64K Layer-Major Row-Shard + GLM-5.3）

> **当前状态**：**XFlare `v0.5.0`（`v2.8-ds41` + `TP2/TP4 64K Layer-Major Row-Shard`）**现已完成上游三仓库同步与单卡/多卡全量 Tier 0–3 验收上线：
> - **【2026-12-20 `v0.5.0` / `v2.8-ds41` · 上游主线同步（`e6ec8eb` + `62f7115` + `b0e67f2`）+ Tier 0–3 全量验收】**：零依赖漂移升级 `hyperflare-inference (15547d8→e6ec8eb)`、`hyperflare-recipes (58c86ad→62f7115)`、`flashinfer/b12x (03328b4→b0e67f2)`（`torch 2.14.1+cu132` / `nvidia-cu13` / `transformers 5.23.0` 不变），Rebase `patches/helios-xflare-runtime.patch`（`shared.worker_count()`）并刷新 `tools/upstream_contracts.json`（`check_upstream --strict --cargo-check` `PASS: symbols=40 rust_tokens=11 breaking=0 ast_drifts=0`）；适配 4 项上游变更与 1 项 TP1 显存修复：① 显式锁定 `weight_pack="standard"` 规避上游 `#529` 默认 `canonical_presplit` 与 Rust `swap.rs/stage.rs` 布局冲突（`b12x` W4A8 vs FP32 `cos=0.99899`）；② 适配 `PreparedRoutedExperts(..., prequant_mxfp8=...)`、`retain_scale_rows=_retain_wo_scale_rows()`、`set_graph_instantiation_flags(graph, 9)`、`_lm_forward_factories(**extra_kwargs)`、`publish_single_token_grammar_proposals`；③ 修复 `826e452` 在未编译单卡 TP1 上误停 `shared_work_buf` 复用导致的 `prefill65536` 768 MiB OOM。导出并切换新主力 Core **`v28-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl-up62f7115`**（常驻显存 **`68.43 GiB` [-400 MiB]**，纯显存 KV **`1.646M → 2.141M (+30.1%)`** + `8 GiB` DDR5 二级 KV），参考 XTier 标准通过全部 **Tier 0–3** 门禁：Rust `32/32` + Python `28/28` + 旧 Core 兼容 `2/2`；53,235-tok `p60` 三语料 `NLL=1.21076`（`docs 1.1990 / agent 1.0917 / zh 1.9956`）、`v27` vs `v28` 首 token Top-1 `16/16`、智力+3 路工具调用 `9/9`、照抄 `c=1/2/4 & T=0.01` `0/28` 错；同运行时 A/B `c=1` `103.25`（峰 `125.94`, `+1.5%`）、`c=2` `150.48` (`+0.6%`)、`c=4` `197.11`（wall `180.45`, `+4.8%`）、`84K` 预填 **`9,815–10,052 tok/s (+2.2%)`**、`256K/512K` 预填 **`10,884 / 10,918 tok/s`**（NIAH `3/3`）、`18K Recall` `accept=7.338` 三位小数一致、`10×240K` Host-KV `host_hits=10`、`6/6` 多模态 Recall PASS、Abuse 战后照抄 `0/4` 错、`0` 超时、`HugePages_Total=0`。
> - **【2026-12-16 · TP1 原生 112 线程 + 物理核 `8 KiB` L3 预取 + `L3-Hot-First` 激活（基于 `58fda23` TP2/TP4 主线）】**：对照 XTier `v0.2.1` 完成三项单因子消融与 3 轮配对复核：① 将单卡 DS4.1 默认线程从 `64↔112 (th=24)` 切为**原生 112 线程（`--lanes-per-node 14`, `XFLARE_ELASTIC_SMT_LANES=0`）**，消除弹性 futex/唤醒开销并吃满 8-NUMA NPS4 内存并发（每节点保留 2 逻辑核给 Helios/Engram 70-71/OS）；② 在 `crates/xflare-cpu/src/lib.rs` 实现单原子 `pack_job(seq, job_lanes, kind)` 门铃，将 `PrestashL3` 轮询步长由 `64K/16K` 收紧至 **`8 KiB`** 并在 `lanes > phys` 时自动限定仅由 8 物理核执行预取、主控线程 20 ns 级紧轮询 `doorbell_seq`（预取中断较朴素 112 线程降 **`-54% ~ -66%`**、L3 命中回升 **`+24% ~ +35%`**）；③ 补齐信箱拷贝循环 `r.flags |= 1` 激活原本闲置的 `L3-Hot-First` 排序，令 32 MiB CCD L3 预热专家先于 DDR5 冷专家执行；④ 单因子消融证实 `BURST_RESET_LFU=1` 与 `M1_PHYS_ONLY=1` 在 XFlare 现有 burst 旁路架构下无净增益，按纪律均默认关闭（仅留可选开关与单测）。3 轮配对实测（`16/16 + 6/6` 单测全绿、TP2/TP4 零回归）：**纯 `c=1` 单冷专家 CPU 耗时 `43.65 → 41.59 µs/E (-4.7%，最佳 -6.4%)`、全程 `43.09 → 41.67 µs/E (-3.3%)`、`gpu_wait_cpu` `191.2 → 179.5 µs (-6.1%)`、`cpu_early` `30.1% → 33.5% (+3.4 pp，峰 35.5%)`、5 域 `c=1` 均值 `107.03 → 110.73 tok/s (+3.5%，峰 112.1)`、`mix c=2` `112.8 → 116.3 (+3.1%)`、`tech c=2/4` `126.5/182.8 → 134.0/185.1 (+5.9% / +1.3%，峰 146.0 / 190.5)`**，`0` 超时。
> - **【2026-12-15 晚 · `c=1` 域切换突发换槽 + `1214` 原生 40L 路由种子无损提速】**：通过 5 域对照剖析定位 `1214` 与 `1017` Top-61 专家重合仅 `50.5%`（原导出 Core `L20–L23` 甚至落入 `[0..60]` 哑槽，`1214` 原生 Top-61 静态命中高 `+14.74 pp`），且 `1214` 局部上下文专家切换频率远高于 `1017`；① 采集 16 组多域 `293.6 万` 条真实路由生成 `/data/fast/nvme1/xflare-env/xflare-seed-1214-40l.json`；② 在 `crates/xflare-cpu/src/swap.rs` 实现 100% 模型无关的**域切换突发换槽（Domain-Shift Burst Swap：`4↔12 专家/步`，`6 步 EMA + 5.5 pp` 滞回触发 + `32 步` 安全阀 + `2.6 ms` 步间预算 + `≤12 tok` 单发门控护航 `c≥2`，零额外内存/显存、`vram_exclusive` 默认保持关）**，单测 `13/13 + 6/6` 全绿；配对双次实测 `c=1` 5 域均值 **`101.88 → 105.32 / 108.67 tok/s (+5.0%，峰 113.16)`**（`code_json` **`133.1 → 160.6 [+20.5%]`**、`code_py` **`120.6 → 129.9 [+5.8%]`**），`gpu_hit` 升 `+2.6–3.0 pp`（峰值 `67.4%`），混合/技术 `c=4` 同步提至 **`157.3 / 179.1 (+2.7%)`** 零并发回退、`0` 中断、`0` 超时；同时证伪并排除 4s `estimate_ttl_ms` 重置 `Ring9`（拖慢 `c=4`）与启动强制全量覆写热槽（过拟合通用域冻结首域适配）。
> - **【2026-12-15 升级 `v2.7-ds41` + 上线 `XFLARE-DS41-1214-U` (`:39504`)】**：参考 XTier `v0.2.0` 升级上游 `hyperflare-inference (15547d8)` / `hyperflare-recipes (58c86ad)` / `flashinfer (03328b4a)`（回滚锚点 `/data/fast/nvme1/xflare-env/rollback/20261215-pre-upgrade/`）；修复 MXFP4 `M=3..4` ZMM 溢出 + 向量化激活写回 + `24576` 预填中点图 + `XFLARE_SMT_ROUTE_THRESH=24` + Helios 补丁 `patches/helios-xflare-runtime.patch`（`XFLARE_ENGRAM_PIN_BASE=70` 隔离上游 CPU 2/3 Engram 线程冲突 + 通用零拷贝 HF safetensors 伴随直读共享双傲腾 `dsv41-1214-engram`，**傲腾额外占用 `0 B`**）；`1017-U` `v2.7`（`v27-ds41-1017u-s61-1m-gb64-lm2k-d7-nvfp4-vl`）较 `v2.6` 冷启 **`39.08→33.35s (-14.7%)`**、首请求 TTFT **`0.954→0.243s (3.9×)`**、`c=2/4` **`148.0→152.2 / 198.0→209.9`（峰 `217.1`, `+6.0%`）**、`81K` 预填 **`8,742→9,448`（峰 `9,567`, `+8.1%`）**；通过 `--weight-overlay` 加载外部 `1214` 权重叠加层（`ΔNLL=+0.00017`）并导出 `1M` 旗舰 Core **`v27-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl`**（`S=61`、`1.646M` 显存 + `8G` DDR5 KV，路由专家条带存 4×9100 PRO `47%×4`），9 题智力 + 3 路工具调用 **`9/9`**、Vision + 32K NIAH 全 PASS、`c=1` 峰 `107.2` / `c=4 200.8` / `84K` 预填 `9,569 tok/s`、`37.2 万` 次层调用 `0` 超时；WebUI `:8090 → :8000` 热切 `46.1s`、Keep-Alive 复用连接（`/v1/models 1.9–3.4ms`、数学 TTFT `38.8ms`、历史问答 TTFT `216.6ms`）、停机 `5.98s`（`GPU=2 MiB`、`HugePages=0`）。
> - **【2026-12-13 升级 `v2.8-glm53`】GLM-5.3 Uncensored 72 GB 单卡 `v5` 旗舰 Core + `12 GiB` DDR5 二级 KV + YMM 混合微核全量验收上线（`XFLARE-GLM53`, `:18087`）**：在 `v2.7` 基础上完成 12 小时深度迭代，导出全新主力 Core **`glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1`**（`52.90 GiB` 加载、**`586,944` 纯显存 NVFP4 KV + `12 GiB` DDR5 二级 KV [5,825 槽 `≈ +373K`，`2.0s` 分配] = `~960K` 总 KV 池**、`S=20` 加权背包 `L78_MTP=64`、`64K` 预填块、Context Recall）：落地 **YMM NVFP4 `M=1 R=2 lo/hi + M=2 R=4` 混合微核**（`690.3→667.8 µs`，`508.8 GB/s`）、**Node-0 `0x0E` 优先溢出**（消除 `12G` KV 分配卡顿与 Swap）、**并行 `O_DIRECT pread` 冷尾引擎**（`avg_sub=4.9 µs` 较 `io_uring` 快 `208×`、`5.0%` 冷尾下 `MemAvail=9.51–10.82 GiB`、`SwapDelta=-1 MiB`）、`DECODE_TIMEOUT_NS=500 ms`、Ignition `source_roots` 缓存防漂移及 **ABI v10.1 零显存双流 Scheme-B Decode Miss-GPU**（42.47 MB 逐字节 `0 diff`，`T1` 降步耗 `-2.5%`，因 384 GiB 锁页/xGMI 争用按需开启、默认关）；实测 **`64K/520K` 冷预填 `1,200.6 / 1,133.2 tok/s`**（520K 较 `v2` 快 `16.5s`）、**`64K` Decode `32.61`、短流 `30.71`（纯内存 `0%` 冷尾 `32.39` / Code `33.94`）**、**`40K` 前缀驱逐后二级 KV 回载 TTFT `0.507 s`（`68.7×` 加速）**、**双套 E2E 5/5 + 520K Needle (`ORBIT-9472-DELTA`) 全 PASS**、`182,092` 次层调用 **`0` 超时**；已实机通过 WebUI `:8090` + `:8000` 代理完整闭环（`GLM-5.3` 启动 `72.1s` → 热切 `DS4.1-U` `54.1s` → 切回 `GLM-5.3` `82.1s` → 停机 `4.1s` `GPU=2 MiB`）与 **DS4.1 (`dsh`) 无回归全量 E2E**（`t15 PASS`、`c=4 211.17 tok/s`、`c=1 1024-tok 104.68 tok/s`、红蓝 Vision PASS、`0` 超时）；清理 4 个过期 GLM-5.3 实验 Core，仅留 `v5-64k-c1` 主力 + `v2-c1` 回滚；原始权重暂留 9100 PRO 待后续指令再迁 FX700。
> - **【2026-12-09 `v2.6-ds41`】DeepSeek-V4.1-Flash-1017 双卡旗舰稳定在线（`XFLARE-DS41` / `XFLARE-DS41-U`, `:39504`）**：`v26-ds41-s61-lm2k-t32-d7-nvfp4-vl`（`S=61`、`1.529M` 显存 KV + `8 GiB` DDR5 二级 KV、`38/38` 位精确无限制叠加层、宽 `M=1..12`、`64↔112` 动态弹性 SMT、W-TinyLFU、Recall v3.5）：`agent_bench`（`64K→500K`）两轮长回复 **`112.5 / 111.3 tok/s`**（`500K` 冷预填 **`9,517 tok/s`**）、`speed4` 无限制版 `c=1/2/4` 达 **`112.2 / 151.7 / 199.4 tok/s`**（官方版 `c=4` **`207.2 tok/s`**），`gpu_wait_cpu` 降至 **`166.5 µs`**，同步沉淀独立方法论文档 **[混合推理优化方法论](HYBRID_MOE_METHODOLOGY.md)**。
> **线上分工与存储变更（2026-12-08/09）**：
> 1. **`DeepSeek-V4.1-Flash-1017` 官方版与无限制版双卡接入 XFlare WebUI**：无限制版由 XFlare 独占承载（已清理 4×9100 PRO 上原始 `cold{1..4}/models/DeepSeek-V4.1-Flash-1017-Uncensored{,-draft}` 释放 `299 GiB`，并从 XTier 下线 `DSV4.1-1017-U`）；XFlare 启动台现同时保留官方版 **`XFLARE-DS41`**（`order=28`，Core `v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl`）与无限制版 **`XFLARE-DS41-U`**（`order=29`，Core `v26-ds41-s61-lm2k-t32-d7-nvfp4-vl`），两者 100% 共享 4×9100 PRO `xflare-pools/DeepSeek-V4.1-Flash-1017`（`268.95 GiB`）及双傲腾只读 Engram；旧版 `v242` 与 `v25` 无限制 Core 已按红线 4 安全卸载并清理（`--gc-cache` 释放 `54.68 GiB`，`nvme1` 降至 `66%` / 剩 `318 GiB`）。
> 2. **`Inkling-2-Small` 验证结项并全量归档至 FX700（后续 XTier 与 XFlare 均不再使用）**：原始权重（解引用整合为单目录 `367G`）、XTier `xtier-cold`（`351G`）、XFlare `XFW v2` 池（`351G`）及 `nvme1` 上的 `inkling2-s{31,32}-lm67k-vl-dspark` Core（`88G`）共 **`1,157G`** 已全部迁移归档至 FX700 模型存储盘 `/data/fast/ds41/models/Inkling-2-Small` 与 `/data/fast/ds41/models/Inkling-2-Small-archive/`（并回收 `nvme1` `core-cache` 中 `102G` Inkling 独占构建缓存），并从 XTier 与 XFlare WebUI 启动台同步下线；4×9100 PRO 降至 **`21%`** 严格均衡（每盘 `192G / 916G`，合计剩余 `2.9 TB`），990 PRO（`nvme1`）回落至 **`61%`**（剩余 `363G`），FX700（`/data/fast/ds41`）占用 **`60%`**（剩余 `1.6T`）。
> **GitHub 公开仓库**：`https://github.com/a775828b-dot/xflare`（本地、服务器工作区与 `origin/main` 三端对齐）。  
> **严格隔离声明**：`/data/fast/workspaces/xtier`（`git status` 100% clean）、`/data/fast/workspaces/xtier-dev/env` 及上游 `hyperflare-inference` / `hyperflare-recipes` **零修改**；`HugePages_Total == 0`。

---

## 零、一页速览：关键路径、默认配置与红线规范

| 项目 | 位置 / 实测值 |
|---|---|
| **服务器代码仓库** | `/data/fast/workspaces/xflare`（与 `origin/main` 同步） |
| **独立工具链与 Core 根目录** | `/data/fast/nvme1/xflare-env`（CUDA 13.2.86 + Rust 1.94 + `uv` venv + `core-cache`；**990 PRO 已用 `762G` / 剩余 `154G`（`84%`）**，2026-12-15 含 `v27` `1214-U` 与 `1017-U` Core、`ds41-1214-uncensored-wo-b-overlay.safetensors`（`1.447 GiB`）及回滚锚点 `rollback/20261215-pre-upgrade/`） |
| **现役主力 Core（DS4.1 双卡 + GLM-5.3）** | ① **DS4.1 无限制（`XFLARE-DS41-U`）**：`/data/fast/nvme1/xflare-env/cores/v26-ds41-s61-lm2k-t32-d7-nvfp4-vl`（`S=61` · `1.57M` 显存 + `8G` DDR5 KV · Vision `c=2`）；<br>② **DS4.1 官方（`XFLARE-DS41`）**：`/data/fast/nvme1/xflare-env/cores/v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl`（`S=61` · `1.53M` 显存 + `8G` DDR5 KV · Vision `c=2`）；<br>③ **GLM-5.3 72G 原生 NVFP4 旗舰（`XFLARE-GLM53`）**：`/data/fast/nvme1/xflare-env/cores/glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1`（`v2.8` · `S=20` 加权背包 `L78_MTP=64` · `52.90 GiB` 加载 · **`586,944` 纯显存 + `12G` DDR5 `≈ 960K` KV** · `64K` 预填 + Context Recall，`64K/520K` 预填 `1,201 / 1,133 tok/s`，`64K` Decode `32.6` / 短流 `30.7–32.4`，520K Needle PASS）；回滚档 `glm53-uncensored-512k-native-nvfp4-s20-v2-c1`（`547K` 纯显存 KV） |
| **纯 Rust 生产二进制** | `/data/fast/nvme1/xflare-env/target/release/xflare-serve`（含 Helios Native `CUcontext`、启动静默自热身 `run_boot_warmup()`、**宽 `M=1..12` 零 ZMM 溢出 AVX-512 VBMI CPU 核 + `64↔112` 零唤醒丢失动态弹性 SMT [`th=16, park=15ms`]**、硬件 `gpu_wait_cpu` 闭环统计、7-NUMA `0xEF` `126 µs` 换槽重排、`0xFE` 宿主内存交织、**W-TinyLFU 1-bit Doorkeeper + 3-bit 64 步衰减 + `170 µs` GPU 慢腿保护 `DynamicHotSwapper v2`** 与 `55.8–57.5 GB/s` `StageDmaEngine`） |
| **四盘条带化专家池（`XFW1`）** | `/data/fast/cold{1..4}/xflare-pools/DeepSeek-V4.1-Flash-1214/`（`268.95 GiB`，每盘 `67.24 GiB`；`1017` 已于 12-15 全量归档至 FX700 并清理）；4×9100 PRO 严格 **`31%–32%`** 均衡（每盘剩余 `631–632G`，合计 `~2.53 TB`） |
| **双盘傲腾 Engram 表（原位只读）** | `1214` 零拷贝共用 HF 原片：`/data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors` 与 `/data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors`（Helios `open_hf_payload_by_size` 伴随直读，`bind-engram-optane.sh --bind-hf`，**傲腾额外占用 `0 B`**；`1017` 归档清理后 `p5800x1/2` 降至 **`27% / 27%`**，各剩 `268G`） |
| **生产启动封装脚本** | `/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh`（默认 `v27-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl`、`XFLARE_SEED_PROFILE=xflare-seed-1214-40l.json`、`HOT_SLOTS=61`、**`LANES=14` 原生 112 线程 (`ELASTIC_SMT_LANES=0`) + 8 物理核 `8 KiB` L3 预取 + `L3-Hot-First`**、`DYN_SWAPS=4` + **`BURST_MAX=12/MAX_TOKENS=12`** + `DOORKEEPER=1/GPU_GUARD=170us`、`PRESTASH_K=6`、`ENGRAM_GIB=16`、`HOST_KV_GIB=8`、`ENGRAM_WORKERS=0`、默认 `adaptive_alpha=1.0`、自动校验傲腾绑定、`drop_caches=3`、`ulimit -c 0`） |
| **混合推理方法论文档** | [docs/HYBRID_MOE_METHODOLOGY.md](HYBRID_MOE_METHODOLOGY.md) · WebUI 交接目录同步镜像 `/data/fast/workspaces/handover/20260930/混合推理优化方法论.md`（沉淀 DS4.1 & Inkling-2-Small 零硬件空转、内存带宽与 CPU/SMT 拐点、热槽命中与双向平衡四大定律） |
| **WebUI 启动台私有插件与 UI 覆盖** | `/data/fast/workspaces/qwen-runtime/xflare_console_models.py`（注册 XFlare 三卡：**`XFLARE-DS41`** 官方版 `order=28` `:39504`、**`XFLARE-DS41-U`** 无限制版 `order=29` `:39504`、**`XFLARE-GLM53`** 72G 原生 NVFP4 512K `order=30` `:18087`，均接入 `:8000` Usage Proxy 与 `xtier-dev.scope` 互斥管理；原 `xtier_launcher.py` 备份于 `xtier_launcher.py.bak-before-xflare-20261205`）；启动台现役 7 卡（`qwen38`、`glm53`、`xflare_ds41`、`xflare_ds41_uncensored`、`xflare_glm53`、`ds41`、`hy4flash`）；`/data/fast/workspaces/qwen-runtime/xtier_console.py` 注入 `LOCAL_CSS` 紧凑卡片并移除底部裁切（零修改 `/data/fast/workspaces/xtier`） |
| **内存与故障安全策略** | **严禁设置静态 `nr_hugepages`**（`HugePages_Total == 0`）；统一 `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE`（100% 2 MiB THP），WebUI 停机 **`4.69 s`** 内全清零（`GPU = 2 MiB`、`MemAvailable = 369.9 GiB`） |

### 六条不可突破的工程与运维红线
1. **绝不修改 `/data/fast/workspaces/xtier` 或 `/data/fast/workspaces/xtier-dev/env`**（WebUI 仅通过私有插件接入）。
2. **日常运行严禁向无 DRAM 缓存的 HP FX700 写高频热数据**（`/`、`/data/fast/ds41`、`/data/video` 仅作只读或冷归档盘）；**4× Samsung 9100 PRO（`cold1..4`）必须保持均衡（当前全盘 `21%`）**。
3. **Ignition 离线导出前必须 `unset PYTORCH_CUDA_ALLOC_CONF` 且先执行 `scripts/bind-engram-optane.sh --preseed-cache`**，导出完成后立即执行 `--bind <CORE> && --gc-cache`。
4. **删除任何 Core 目录前，必须先 `sudo -n umount` 其 `weights/engram-{0,1}-weights.safetensors` 只读绑定并 `findmnt` 确认已卸载**。
5. **Helios Host-RAM 二级 KV 水位与 Node-0 预留红线**：DS4.1 保持 `--host-kv-gib 8.0`；GLM-5.3 借助 `v2.8` **Node-0 Socket-0 (`0x0E`) 优先溢出**可安全运行 `--host-kv-gib 12 --cold-tail-pct 5.0`（`2.0s` 分配、`0` Swap、`MemAvail ≥ 9.5 GiB`），但严禁在开启 `12 GiB` KV 时把 `--cold-tail-pct` 压至 `≤ 4.5%`（会击穿单节点低水位诱发 `kswapd0 +874 MiB` Swap 抖动）。
6. **严禁将内网主机 IP 或凭据写入任何代码、脚本或文档仓库**。

---

## 一、v2.4 十小时交替调优与 CUPTI 剖析完整记录（Rounds 1–6）

| 轮次 | 核心优化与 Bug 修复 | CUPTI 剖析与关键实测结论 |
|---|---|---|
| **Round 1** | 导出 `v24-r1-s60-lm64k-t32`（`S=60` / 64K LM / `tile=32` / 40L 种子），零拷贝 `layer_major` 消除 `norm_all` | 确立单卡 `S=60` 黄金容量（实测每热槽占 `717 MiB`，40 层总计 `43.0 GiB`，`S=60` 为兼顾 `> 2.75M` 显存 KV 的最优导出上限） |
| **Round 2** | **【关键 Bug 修复】Helios Native `CUcontext` 统一绑定**（`ExecutionManifest.context` + 启动期急切初始化） | 彻底根除 Blackwell SM120 双上下文 **`1.036 ms` TSG 切分停顿**与 CUPTI 采集死锁；`Stage-DMA` 带宽由 `28.95 → 57.54 GB/s` 满速拉直；基线达 `64K 9,923–10,014 tok/s`、`256K 9,795.3 tok/s`、`c=4 169.7–176.8 tok/s` |
| **Round 3** | `dispatch_v5` + `uint4` 合并写 + `active_tok_mask (flags=3)`；`DynamicHotSwapper` Socket-0 `MPOL_INTERLEAVE(0x0F)` 重排（`407 → 214 µs`，`-47%`）；`B=4` 独立解码子环 Context Recall；精简冗余 `49152` 图（`68 → 66`）；蛇形均衡 `10×32` GPU 冷槽 | CUPTI 剖析证实：禁用 Engram 预读会引入 `+4.26 s` 傲腾停顿（立即恢复）、单调 Zipf 冷槽会导致 `+290 ms` Jensen 负载不均（改用蛇形均衡）；`Recall c=4` 并发飙至 `204–235.5 tok/s` |
| **Round 4** | **Phase B L1 局部栈累加器**（`crates/xflare-cpu/src/lib.rs`，单测 `0 / 61,440` 比特差异）+ `--cpushare-prefill` Go/No-Go 实测 | 推动同域 `c=4` 升至 `189.88 tok/s`、`c=1` 峰值 `116.83`；实测证明 CPU-Share Prefill 单层 `220.6 ms` 远慢于 57.5 GB/s GPU Stage-DMA（`11.5 ms`），科学放弃并改为惰性初始化（省 `1.28 GiB` 闲置锁页内存） |
| **Round 5** | **【核心突破】`452×` 提速向量化 Engram 信箱核 `hybrid_fast_copy_requests`**（标准 CUDA Graph Kernel 规避 `heliopause` `mapped_host` memcpy 拒绝，`0.261 ms @ 48.15 GB/s` vs Triton `111.66 ms`）+ `hybrid_sparse_add`（`__ldg`, `blk=128`, `25.0 µs`）+ `embedding→routed_flat` 零显存别名；**锁定导出终极 Core `v24-r5-s60-lm64k`** | CUPTI 剖析确认：`hybrid_fast_copy_requests` 20 次总耗时从 `502 ms` 降至 **`3.55 ms`（`-498.5 ms`，占 `0.01%`）**，`hybrid_stage_wait` 达 PCIe 5.0 物理线速 **`93.4%`**，`BUSY_RATIO = 98.3%–98.8%`；**`64K`（`10,041–10,171 tok/s`）与 `256K`（`10,128.0 tok/s`）双双实测破万**，`480K` 压至 **`51.43 s`（`9,332.3 tok/s`）** |
| **Round 6 + 终验收调优** | `DynamicHotSwapper v2`（Tile-10 全部 28 备用槽同层多换槽 + `gpu_timeouts` 显式遥测计数）+ 正交 A/B 定位四域混合提示滞回最优解 | 实测否决 Zen 4 `_mm_prefetch`（饱和 Load-AGU 反慢 `+35–40 µs`）；定位过激换槽（`ds=20`）与 `--engram-workers 1`、`alpha=1.35` 在四域混合提示上的层间 DMA 溢流与接收率回落；固化 **`ds=8` + `ratio=1.35 / bias=1.0 / cooldown=4 / budget=2400 µs` + `engram-workers=auto` + `alpha=1.0`**，实现全套终验收 **`48,656` 次换槽 `0` 中断、`0` 超时** |

| **v2.4.1 多模态 + 静默热身** | **【生产问题根治】**（1）接入原生 DeepSeek-V4.1 Vision（`--vision --image-concurrency 2`）解决图片请求 `HTTP 400`；（2）`xflare-serve` 启动前静默热身 `run_boot_warmup()`（直连 `:39504` 绕过 `:8000`，消除冷启首条短提示 `3.93 s` 尖峰）；（3）**CUPTI 抓出并根治 `--autotune-effort off` + `--mla-compute-mode auto` 触发的 `UnifiedPrefillMGKernel` `3.13×` FP8 慢核陷阱（`2,853 → 8,939 µs`）** | 全调优导出 `v24-r5-s59-lm64k-vl`（`S=59`、`--autotune-effort default --mla-compute-mode bf16 --kv-pages 128 --snapshot-budget-mib 48 --headroom-mib 64`）：`S=60 + Vision` 仅差 `15 MiB` 捕获显存，`S=59` 保留 `98.3%` 热槽与 `2.18M` 显存 KV；实测首条短请求 TTFT 降至 `0.205–0.214 s`，短图与 `15.5K` 长上下文图文 100% PASS，`256K` 冷预填 `10,249.6 tok/s`（`24.99 s`）反创新高，同域 `c=4` 达 `206.07 tok/s` |
| **v2.4.2 Recall v3 + 变长验证调参** | **【无损投机召回大升级】**（1）五点实机 A/B 调参 Helios 变长验证（`--adaptive-alpha 1.00 / 0.70 / 0.45 / 0.25` 与 `--spec-fixed-width 8`）；（2）落地**零额外显存无损 GPU Context Recall v3**（`16.01 MiB` 不变：真 8 路组相联上下文哈希解决旧版同 5-gram 单路覆盖、`16-token` `slot_tail` + 全 8 路精确 LCS 打分、`4×64K` 解码子环扩容 4×、链式后缀嫁接 `d_start=0..D-2`、`T>0` 共识前缀保留平滑 DSpark 概率），通过 `tests/test_recall_v3.py` `5/5` 显存单测；（3）重导 **`v242-r5-s59-lm64k-vl`** 并安全退役 `v24-r5-s59-lm64k-vl` | 实机 A/B 证明 **`adaptive_alpha=1.00` 默认最优**（降 `<1.0` 过度验证致 `c1_edit` `-8.8%~-9.9%`、`c4` `-18.0%`）；Recall v3 推动全面提速：**`5×1024` CI `c=1` `99.23`（峰 `115.79`，`+4.5%`）、`c=4` `179.23 ± 1.70`（std 缩 `3×`）、同域 `c=4` 破纪录 `211.88 tok/s`、SVG 代码改写 `106.17`（`T=0.6` `103.46`）、原样复述 `c=1` `147.41 tok/s`（`+3.7%`）**；`64K/256K` 预填 `10,115 / 10,216 tok/s`、`3/3` NIAH、长短图 100% PASS、`56,536` 次换槽 `0` 中断 `0` 超时 |

| **v2.5-ds41 无损 8 小时极限提速（2026-12-09）** | **【单核 `S=61` + 硬件闭环 + 步间影子窗收紧】**（1）38 层无限制 `wo_b` 精确权重叠加层（`--weight-overlay`，`SHA-256: 1859fb476f05b7c6...`）；（2）单启动 `S_base=61, S_elas=0`（消除孤立 `lm_arena_pool` 省 `~1.76 GiB` + `lm_sub_chunk=2048` + 4096 分块 Vision + NVFP4 草稿头省 `1.12 GiB`），保留 `1.529M` 显存 KV（`≥ 1M` 底线）；（3）核内 `%globaltimer` 硬件 `gpu_wait_cpu / cpu_early%` 闭环统计 + `cpu_us_ema` 瓶颈层加权换槽 + `0xEF` 7-NUMA 锁页中转（`repack` `218 → 127 µs`，`-42%`）+ `ds=4` 落入步间影子窗（`gpu_inter_step` `5.35 → 4.07 ms`，`-24%`）+ 向量化 `4×4` 预填重排（`210 → 174–188 µs`）；（4）实测证伪并排除 5 项负优化（双启动弹性槽 `+0.32 ms`、`tile=16` 预填 `-4%`、`R=8` 预取器溢出、内联 SIMD 激活 ZMM 溢出、两区 L3 伪共享），沉淀 [混合推理优化方法论](HYBRID_MOE_METHODOLOGY.md) | 导出生产旗舰 **`v25-ds41-s61-lm2k-t32-d7-nvfp4-vl`**（`70` 图 / `4,709` 核）：冷启首条短请求 TTFT **`0.192 s`**；单趟 `64K` 均值 **`10,268.3 tok/s`**（`+1.52%`）、`256K` **`10,214.1`**（`-0.02%`）、`480K` **`9,347.8`**（`+5.13%`）、`3/3` NIAH、长短图（`0.516 s` / `3.62 s`）全 PASS；`c=1` 稳态 `96.7–107.0`（峰 **`116.17`**，单步 `23.7–23.9 ms`）、`c=2` **`132.52`**（峰 **`140.76`**，`+11.4%`）、`c=4` `175.1–176.9`（峰 `183.9`，同域 `189.3`）、Recall v3 代码改写 **`120.74`**（`+13.7%`，`T=0.6` `113.84`）；CPU `p50/p95` 压至 `244–271 / 586–633 µs`（`-15%~-24%`）、`gpu_wait_cpu = 235–241 µs (cpu_early = 28–31%)`、WebUI `:8090 → :8000` 全链路 `PASS`（停机 `5.57 s`，`GPU=2 MiB`，`HugePages=0`） |
| **v2.6-ds41 弹性多核无损提速（2026-12-09）** | **【宽 `M=1..12` + `64↔112` 动态弹性 SMT + W-TinyLFU + Recall v3.5】**（1）**Phase 1B（`xflare-cpu/src/lib.rs`）**：根治 `M=5..6` ZMM 寄存器溢出（`M<=6 → M<=4` + `R=1` 拆分 `wg/wu`，全 3 种精度），扩展 `MAX_GROUP_M` 从 `8→12` 与 `dispatch_{gate_up,down}` `1..=12` 消除热冷专家二次读权（`9/9` 单测 `rel_l2=1.9e-7`）；（2）**Phase 1C（`xflare-cpu/src/lib.rs`）**：实现零唤醒丢失 `SeqCst` Dekker futex **动态弹性 SMT（`64↔112` 线程，`routes≥16` 唤醒，`15 ms` 泊车窗跨越 `4.2 ms` DSpark 步间空隙，留 2 线程/节点给 OS/Helios）**，`p99` 降 `-43%`（`1,715 → 974 µs`）；（3）**Phase 2A（`xflare-cpu/src/swap.rs`）**：落地 **W-TinyLFU 1-bit Doorkeeper + 3-bit 64 步衰减草图（`1.8+1.5` 域切换逃生）** 与 **`170 µs` GPU 慢腿降权保护**；（4）**Phase 3A（`xflare_hybrid_ops.cu`）**：**Recall v3.5**（`0` 额外显存 `16.01 MiB`）用 `atomicMax` 修复 64K 并行预填 way-7 竞争，增加低置信度近距 4-gram 冲突回退（`7/7` GPU 算子单测 PASS）；（5）**实测证伪排除**：强行拉高 `XFLARE_MIN_B1_PACKED`（反降 `c=1` `112.1 → 104.8–108.2`）、`128` 满线程 SMT（饿死 Helios 致 `c=4` 跌至 `128.2`）、DS4.1 38L 异构热槽（模拟上限仅 `+0.21%`） | 导出并上线新旗舰 **`v26-ds41-s61-lm2k-t32-d7-nvfp4-vl`**（`70` 图 / `4,654` 核、`1.529M` 显存 KV、`38/38` `wo_b` 位精确）：**无限制版 `agent_bench`（`64K→500K`）** R1 `all 113.4 / long 112.5 tok/s`（`500K` 冷预填 **`9,517 tok/s`** `+9.1%`），R2 `all 111.6 / long 111.3 tok/s`（`accept 3.01`，**`+4.0%`**，冷预填均值 `-1.3% ≤ 2%`）；**`speed4`（`16K×3000`）** 无限制版 `c=1/2/4` 跃升至 **`112.2 / 151.7 / 199.4 tok/s`**（`c=2 +4.5% / c=4 +8.3%`），**官方版 `c=2/4` 跃升至 `160.4 / 207.2 tok/s`**；`decode_speed c=4` **`148.2 tok/s`（`+8.3%`）**；`201.6 万` 次层调用 `gpu_wait_cpu` 降至 **`166.5 µs`（`-30%`）**、`gpu_inter_step = 3.68 ms`、`200,144` 次换槽 `0` 超时；质量+短/15.6K 图文与 WebUI `:8090 → :8000` E2E 全 **PASS**（冷切 `48.19 s`、首条 TTFT **`192.1 ms`**、停机 `5.82 s`、`GPU=2 MiB`、`HugePages=0`） |
| **v2.7-ds41 1M 提速 + 1214 旗舰上线（2026-12-15）** | **【上游同步 + ZMM M=3..4 修复 + Engram 核隔离 + 零拷贝 HF 傲腾直读 + 位精确 `UE8M0` 叠加】**（1）升级 `hyperflare-inference (15547d8)` / `recipes (58c86ad)` / `flashinfer (03328b4a)` 并冻结 40 符号契约；（2）`crates/xflare-cpu/src/lib.rs` 消除 MXFP4 `M=3..4` ZMM 溢出 + 向量化 `apply_gated_act4_store_bf16`，`xflare-runtime` 加入 Zipf+overlap 静态先验 `v2` 与 `c=4` 启动热身；（3）`patches/helios-xflare-runtime.patch` 修复上游 `2467a50` 把 Engram 绑至 CPU `2,3` 抢占 Node-0 物理核的隐藏回退（`XFLARE_ENGRAM_PIN_BASE=70`），并实现通用零拷贝 HF safetensors 伴随直读（`open_hf_payload_by_size`，0 B 额外傲腾空间）；（4）新增 `24576` 预填中点图 + `XFLARE_SMT_ROUTE_THRESH=24` + 位精确 `UE8M0` scale 叠加（修 `.to()` 强转 bug）；（5）条带打包 `1214` 4×9100 PRO 专家池并导出 `1M` Core（`--graph-budget 32`） | **`1017-U` `v2.7` vs `v2.6`**：冷启 **`39.08→33.35 s (-14.7%)`**、首请求 TTFT **`0.954→0.243 s (3.9×)`**、单会话 **`512K→1M`**（显存 KV `1.53M→1.646M`）、`c=2` **`148.0→152.2 (+2.8%)`**、`c=4` **`198.0→209.9`（峰 `217.1`, `+6.0%`）**、`81K` 预填 **`8,742→9,448`（峰 `9,567`, `+8.1%`）**、`18K` Recall TTFT **`-11.9%`**；**`1214` `v2.7`（`v27-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl`）**：冷启 **`32.61 s`**、9 题智力 + 3 路工具调用 **`9/9`**、53K `ΔNLL=+0.00017`、Vision + 32K NIAH 全 PASS、`c=1` 峰 **`107.2`** / `c=4 200.8` / `84K` 预填 **`9,569`**、`37.2 万` 层调用 `0` 超时；WebUI `:8090 → :8000` 热切 `46.1 s`、Keep-Alive 复用连接（`/v1/models 1.9–3.4 ms`、数学 `38.8 ms`）、停机 `5.98 s`（`GPU=2 MiB`、`HugePages=0`） |

### 已证伪 / 科学放弃的优化路径与避坑红线（后续切勿重复踩坑）
- **导出 Core 时绝不可漏传 `--autotune-effort default`**（与 `--mla-compute-mode auto` 组合会退回未调优 `v41_compute_mode=fp8`，令 `UnifiedPrefillMGKernel` 暴慢 `3.13×`；务必使用 `--autotune-effort default --mla-compute-mode bf16`；导出改动自定义 CUDA 算子的新 Core 前务必清空 `/data/fast/nvme1/xflare-env/kernel-cache/forwards` 以强制重捕新 cubin，但保留 `~/.cache/b12x` 调优缓存）
- **切勿强行降低或抬高 `--adaptive-alpha` 或启用 `--spec-fixed-width 8`**：五点实机 A/B（`v242-adaptive-alpha-ab-20261206.json`）证实 `alpha=0.70/0.45/0.25` 令 SVG 代码改写掉速 `-8.8%~-9.9%`、`c=4` 掉速高达 `-18.0%`，`alpha=1.35` 降低多域接收率，`fixed_w8` 令 `c=1` 掉速 `-5.7%`；务必保留 Helios 默认 `adaptive_alpha=1.0`
- `--cpushare-prefill`（CPU 单层 `220.6 ms` vs GPU Stage-DMA `11.5 ms`）
- 禁用 Engram lookahead 预读（导致 `+4.26 s` 傲腾停顿）
- Zen 4 软件 `_mm_prefetch`（挤占饱和 Load-AGU，反增 `+35–40 µs/层`）
- `XFLARE_HOST_NUMA_MASK=0x0e`（慢于全 7 节点 `0xfe` 约 `1.3%`）
- `hybrid_sparse_add` `blk=320`（`38.8 µs`，`blk=128` 最快仅 `25.0 µs`）
- 通用生产配置中强行覆写 `--engram-workers 1`（串行化双盘傲腾随机读）

---

## 二、v2.4.2 最终全量实测验收成绩（`2026-12-06`）

| 验收项 | 实测结果 | 证据文件（`bench/results/`） |
|---|---|---|
| **冷启动 / 静默热身 / 显存与二级 KV** | **`30.54 s`**（含 `0.20 s` 静默自热身，WebUI 热切 `42.15 s`）；冷启首条短请求 TTFT **`0.209–0.216 s`**（较 `3.93 s` 快 `18.2×`）；**`2,184,448`（`2.18M`）显存 KV（`517` 共享快照槽）+ `8 GiB` Host KV（`~9.3M` 总池）**，`ctx=helios-native` | `v242-s59-vl-recallv3-final-20261206.json`, `v242-webui-proxy-e2e-20261206.json` |
| **原生多模态视觉（短图 + `15.5K` 长上下文）** | 短图红/蓝 PNG：**`HTTP 200`、`0.521–0.529 s` TTFT、`105.6–105.7 tok/s`**（`accept=3.17`），准确识别；**`15,501` tok 长上下文绿/黄 PNG（`LayerMajorPreparedDecoder`）**：**`HTTP 200`、`3.759 s` TTFT**，准确识别 | `v242-s59-vl-recallv3-final-20261206.json`, `v242-webui-proxy-e2e-20261206.json` |
| **三语料 `53,235` tok NLL 门禁** | 全语料 **`NLL = 1.20398`（`PPL = 3.3334`）**，`docs=1.18072 / agent=1.09725 / zh=1.98391`；相对官方 `bf16`（`1.19944`）**`ΔNLL = +0.004545 ≤ 0.005`（PASS）** | `v24-r5-precision-nll-53k.json` |
| **冷预填 + `3/3` NIAH** | `64K` **`10,114.9 tok/s`**（`5.987 s`）；`256K` **`10,216.3 tok/s`**（`25.074 s`）；`480K` **`8,892.0 tok/s`（`53.587 s`）**；**`3/3` NIAH 100% 精确召回** | `v242-s59-vl-recallv3-final-20261206.json` |
| **`256K` 多轮前缀缓存 TTFT** | 命中 **`256,157 / 256,191`（`99.99%`）**，TTFT **`0.277 s`**（较 XTier `2.24 s` 快 `8.1×`），复核 NIAH PASS | `v242-s59-vl-recallv3-final-20261206.json` |
| **Decode（多域 CI / 同域 / Recall v3）** | 四域 `5×1024` CI `c=1` **`99.23 ± 11.20`**（峰 **`115.79`**，**`+4.5%`**）、`c=4` **`179.23 ± 1.70`**（峰 `181.64`，**std 缩 `3×`**）；同域 `c=4` **`211.88 tok/s`**（Pass 2 `208.31` / 墙钟 `208.18`，**历史新高**）；148 KB SVG 代码改写 `c=1` **`106.17`（`T=0.6 103.46`）**；原样复述 `c=1` **`147.41`**（`+3.7%`） / `c=4` 稳态 `198.32`（各路之和 `232.26 tok/s`） | `v242-s59-vl-recallv3-decode-ci-20261206.json`, `v242-s59-vl-recallv3-final-20261206.json`, `v242-adaptive-alpha-ab-20261206.json` |
| **真实 22 分钟 183K 多模态 Agent 实战** | XFlare `75` 轮 / `183K` ctx / `133,179` tok：**`99.45%` 缓存命中（`0` 整段重算）**、总 TTFT 仅 `72.8 s`（`5.8%`，中位 `0.375 s`）、端到端 **`105.7 tok/s`**（单步 `28.05 ms`）；对比 XTier `55` 轮 / `164K` ctx：`69.18%` 命中（`14` 次重算）、总 TTFT `292.2 s`（`23.6%`，中位 `1.504 s`）、端到端 `96.1 tok/s`（单步 `29.57 ms`） | `:8000` Usage Proxy 实机日志 |
| **长稳健康度** | `56,536` 次换槽 **`0` 中断、`0` 超时**（GPU 命中 `72.1%`）；`Stage-DMA` 跨层预读 **`99.8%`（`5,052/5,060`）**，带宽 `57.57 GB/s` | `v242-s59-vl-recallv3-final-20261206.json` |
| **WebUI `:8090` + `:8000` 图文 E2E** | 官方 `XFLARE-DS41` 已隐藏、单卡 `XFLARE-DS41-U` 拉起 `42.15 s`、`:8000` 数学（首条 `208.8 ms`）+ 复述 + **真实 PNG 看图（`520.9 ms` / `105.6 tok/s` / `accept=3.17`）全 `PASS`**、停机 **`4.69 s`** 全清零（`GPU=2 MiB`、`HugePages=0`、`MemAvailable=369.87 GiB`、`xtier` 零改动） | `v242-webui-proxy-e2e-20261206.json` |

---

## 三、全程硬件温度与功耗峰值记录（`v24-thermals-peak-20261206.json`）

| 传感器 | 全程峰值 | 出现时间（`+08:00`） | 空闲回落参考 |
|---|---:|---|---:|
| **GPU 温度 / 风扇 / 功耗** | **`89.0°C` / `73%` / `310.15 W`** | `13:35:42` / `13:36:52` / `13:35:33` | `51.0°C / 30% / 17.7 W` |
| **CPU0 Tctl / BMC** | **`78.6°C` / `78.0°C`** | `14:01:19` / `13:54:20` | `59.5°C` |
| **CPU1 Tctl / BMC** | **`60.4°C` / `60.0°C`** | `14:00:46` / `14:00:48` | `46.1°C` |
| **DDR5 内存（全局 / G0..G3）** | **`65.0°C`**（`64 / 65 / 37 / 41°C`） | `13:54:09` | `54 / 54 / 33 / 37°C` |
| **VRM（P0 / P1 / DIMMG0..3）** | **`70 / 68°C`** · `65 / 60 / 49 / 68°C` | `13:53:58` – `14:02:18` | `60 / 58°C` |
| **NVMe SSD 最高温** | **`73.8°C`**（`--preseed-cache` 183 GiB 连写） | `14:05:32` | `51.9°C` |

---

## 四、日常运维、验收与应急回滚命令速查

### 1. WebUI `:8090` + `:8000` 全链路回归验收
```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
python3 -u /data/fast/workspaces/xflare/tools/p5_webui_verify.py
```

### 2. 纯 Rust 引擎与 Recall v3 GPU 算子单测/重编
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo test --release -p xflare-cpu --manifest-path /data/fast/workspaces/xflare/Cargo.toml
cargo build --release --manifest-path /data/fast/workspaces/xflare/crates/xflare-runtime/Cargo.toml
/data/fast/nvme1/xflare-env/venv/bin/python /data/fast/workspaces/xflare/tests/test_recall_v3.py
```

### 3. 更新 WebUI 单卡配置 / 应急一键回滚隐藏 XFlare
```bash
# 更新卡片
cp /data/fast/workspaces/xflare/deploy/xflare_console_models.py /data/fast/workspaces/qwen-runtime/xflare_console_models.py
systemctl --user restart qwen-webui.service

# 应急一键回滚（彻底隐藏 XFlare 卡片，恢复原始启动台）
cp /data/fast/workspaces/qwen-runtime/xtier_launcher.py.bak-before-xflare-20261205 /data/fast/workspaces/qwen-runtime/xtier_launcher.py
systemctl --user restart qwen-webui.service
```

> **运维副作用说明**：`scripts/run-xflare-ds41.sh` 启动前会执行 `sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` 以保障 `268.95 GiB` `XFW1` 100% 命中 2 MiB THP。该操作会清空宿主机 Linux 页缓存，在单机单模型互斥部署下安全可控。

---

## 五、每周上游同步升级标准流程（Weekly Upstream Sync SOP）

参照 XTier 对齐官方 SGLang 的周度升级制度，XFlare 每周同步上游 `NVIDIA/hyperflare-inference`（`ignition` / `heliopause` / `helios`）、`local-inference-lab/hyperflare-recipes` 与 `flashinfer-python[b12x]` 时，固定按以下 **5 步闭环流程**执行（零上游源码补丁）：

| 步骤 | 执行动作与命令要点 | 硬性门禁 / 回滚动作 |
|---|---|---|
| **1. 冻结基线与打回滚锚点** | 停服确认 `GPU <= 10 MiB`、`HugePages_Total == 0`；在 `src/hyperflare-inference` 与 `src/hyperflare-recipes` 打 `xflare-tested-<short_sha>` 分支；备份 `env.sh`、`target/release/xflare-serve`、`pip-freeze.before.txt` 与 `flashinfer` site-packages 到 `rollback/<YYYYMMDD>-pre-upgrade/`，运行 `scripts/upstream-rollback.sh --dry-run`。 | `--dry-run` 必须输出 `DRY-RUN VERIFIED`；现役旧 Core 目录保留不动作为即时回滚备份。 |
| **2. 锁定配套 SHA 与契约扫描** | 先读取 `hyperflare-recipes` 目标提交 `uv.lock` 中锁定的 `hyperflare-inference` 与 `flashinfer-python` 精确 SHA（严禁跨 `uv.lock` 混升未配对的新提交）；`git checkout` 对应 SHA，用 `uv pip install --no-deps --reinstall` 更新 `flashinfer-python` 与 `src/hyperflare-inference/heliopause`；`diff pip-freeze.{before,after}.txt` 确认 `torch` 与 `nvidia-cu13` 零变动；运行 `python tools/check_upstream.py --allow-ast-drift --cargo-check` 逐条审阅 `[AST DRIFT]`，适配或确认兼容后执行 `--freeze` 与 `--strict --cargo-check`。 | `check_upstream.py --strict --cargo-check` 必须 `status=PASS breaking=0 ast_drifts=0`。 |
| **3. 纯 Rust 运行时重编与旧 Core 校验** | 执行 `cargo test --release -p xflare-cpu` 与 `cargo build --release --manifest-path crates/xflare-runtime/Cargo.toml`；用新编出的 `xflare-serve --core <OLD_CORE> --inspect-only` 校验旧 Core 图表与信箱契约向后兼容。 | 单测全绿，旧 Core 输出 `INSPECT_OK`。 |
| **4. 重导主力 Core（严守傲腾与调优红线）** | 若 `csrc/` 自定义 CUDA 算子有改动则先清空 `kernel-cache/forwards`（保留 `~/.cache/b12x`）；`unset PYTORCH_CUDA_ALLOC_CONF`，对含傲腾 Engram 表的模型先跑 `scripts/bind-engram-optane.sh --preseed-cache`，带 `--autotune-effort default`（DS4.1 加 `--mla-compute-mode bf16`）导出至新目录 `<CORE>-up<short_sha>`，导出后立即 `--bind <NEW_CORE> && --gc-cache`。 | `PREPARE_OK` & `EXPORT_OK`，静态图数量与显存 KV 页数不退化。 |
| **5. 同口径回归门禁、切换与旧 Core 退役** | 全程经 `low_cpu.sh` 跑同口径回归（53K NLL `ΔNLL ≤ +0.001`、贪婪/Vision 100% PASS、预填与解码均 `≥ 98%` 升级前基线、`timeouts == 0`）；达标后更新 `deploy/xflare_console_models.py` 与交接记录；退役旧 Core 前**必须先 `sudo -n umount` 卸载 `weights/engram-{0,1}-weights.safetensors` 并用 `findmnt` 确认**，再删除目录并 `--gc-cache`。 | 任一门禁未达标则立即执行 `scripts/upstream-rollback.sh --apply`（10 秒离线回滚至升级前状态）。 |

---

## 六、v0.2.0（v2.5）100% 模型无关多精度泛化架构与 4×NVMe `io_uring` 冷专家引擎交付记录

- **零模型特化核心引擎**：`crates/xflare-cpu`、`crates/xflare-runtime` 与 `csrc/hybrid_moe` 源码已通过递归审计（`0` 模型特化字符串），统一升级至 **Mailbox ABI v9（6/8 平面 + 4096 扩展路由）**，原生支持单模型层间混合精度（如 L0–39 `NVFP4` + L40–47 `MXFP8`）、9 指令 VBMI `MXFP8` 解包核（`65,280` 组全量字节对单测 100% 比特精确，`529.5 GB/s` 实测带宽）与 `SiTU` 软截断 / `SwiGLU` 激活。
- **三级专家存储与 8-NUMA 内存安全**：
  1. **L1 GPU 热槽（Scheme A `--vram-exclusive` + 非对称弹性热槽）**：4 阶段零同步 D2H 驱逐回写 + H2D 晋升流水线，DDR5 池不重复保留 GPU 热专家；Decode 零额外显存复用 `11.93 GiB` 预填竞技场扩展只读弹性热槽（`L0–39 NVFP4` `32+9=41` 槽 / `L40–47 MXFP8` `32+23=55` 槽，`gpu_hit` 达 `47.9%–50.7%`）；
  2. **L2 8-NUMA `2 MiB` THP 池（Scheme B）**：支持非 256 整除维度的非均匀 32 行对齐切分，全程 `MPOL_INTERLEAVE` 保障满载下全 8 个 NUMA 节点 `MemFree >= 2.81 GiB`，`HugePages_Total == 0`；
  3. **L3 4×9100 PRO `O_DIRECT + io_uring` 冷尾（Stage 1.5）**：`XFW v2` 4 KiB 扇区对齐四盘条带池（验证期位于 `/data/fast/cold{1..4}/xflare-pools/Inkling-2-Small/`、四盘 `59%` 均衡；2026-12-08 结项后已全量归档至 FX700），最冷 `1.04%`（`4` 专家/层）驻留 NVMe 按需异步双趟直读（`192` 次拉取 `0` 驱逐 `0` 超时）。
- **`Inkling-2-Small` 通用架构验证结论与 FX700 归档记录（2026-12-08 停用下线）**：
  - **归档去向（后续 XTier 与 XFlare 均不再使用）**：`Inkling-2-Small` 全部内容已迁出 4×9100 PRO 与 `nvme1`，归档于 FX700 模型存储盘（`/dev/nvme2n1p1` → `/data/fast/ds41`，归档后占用 `2.2T / 3.7T = 60%`，剩余 `1.6T`）：
    - 完整自包含 HF 原始权重（已用 `rsync -aL` 解引用四盘软链并校验 0 断链）：`/data/fast/ds41/models/Inkling-2-Small/`（`367G`，含 24 个 safetensors 分片与 `mtp.safetensors`）
    - XTier 冷专家池归档：`/data/fast/ds41/models/Inkling-2-Small-archive/xtier-cold/cold{1..4}/`（`351G`）
    - XFlare `XFW v2` 池归档：`/data/fast/ds41/models/Inkling-2-Small-archive/xflare-pools/cold{1..4}/`（`351G`）
    - XFlare 编译 Core 归档：`/data/fast/ds41/models/Inkling-2-Small-archive/xflare-cores/inkling2-s{31,32}-lm67k-vl-dspark/`（`88G`；并同步清理 `nvme1` `core-cache` 中 `102G` Inkling 独占构建缓存，990 PRO 回落至 `61%` / 剩余 `363G`）
  - **WebUI 下线与 UI 紧凑化**：`deploy/xflare_console_models.py` 已移除 `XFLARE-INKLING2` 卡片注册（XFlare WebUI 保持唯一单卡 `XFLARE-DS41-U`），`qwen-runtime/xtier_launcher.py` 已同步移除 XTier `inkling2` 卡片，`qwen-runtime/xtier_ds1017_storage.py` 已移除 XTier `ds41uncensored`（无限制版统一由 XFlare 承载，启动台精简为 5 卡）；同期在 `qwen-runtime/xtier_console.py` 通过 `LOCAL_CSS` 覆盖将左侧模型卡片压矮约一半（`84.7px → 44.0px`）并取消 `.xt-models` `max-height:404px` 底部裁切（不修改 `/data/fast/workspaces/xtier`，备份 `xtier_console.py.bak-20261208-compact-cards`）；
  - **实测结项成绩**：`64K NIAH 3,788.1 tok/s` 与 `500K` 冷预填 `1,615.8 tok/s` 均反超 XTier `v0.1.16`，`64K/262K` `context_speed` 提速 `+42.4%/+26.7%` 至 `3,647.0 / 2,323.9 tok/s`，CPU `p50` 层延迟 `-54.2%` 至 `556.3 µs`，Decode `c=1` 稳态 `61.23–64.39` / `c=2` 满载 `74.14–74.55 tok/s`，`DS4.1` 零回退；
  - 原始验收存档保留于仓库：`bench/results/stage3.3-core-s32.json`、`bench/results/stage3.4-inkling2-ab.json`、`bench/results/stage3.4-webui-inkling2-e2e.json`。

---

## 七、XTier × XFlare 能力互补与 XFlare 后续优化分层路线（2026-12-09）

> 完整双引擎互补矩阵、12-06 真实多模态 Agent 日志拆分与 12-09 官方/无限制同脚本三方实测见 [HYBRID_MOE_METHODOLOGY.md](HYBRID_MOE_METHODOLOGY.md) §七。以下聚焦 **XFlare 侧可直接借鉴 XTier 强项的后续路线**，并明确界定**通用优化（模型无关底座）**与**DS 专属加速**边界，严守「零模型特化核心引擎」红线。

### 1. XFlare 相对 XTier 的既有优势（须持续守住）
- **冷预填与单步低抖动**：`LayerMajor` 异步 PCIe 5.0 流水线（`64K` 冷预填 `8,891–10,268 tok/s`）+ 纯 Rust Helios 零 GIL 调度（`c=1/2/4` 单步 `25.6–41.6 ms`，`0.19s` 冷启首条 TTFT）；
- **真实多轮多模态 Agent Prefix 稳定性**：`99.45%–99.52%` 命中、`0` 次整段冷重算（对比 XTier 同实战 `69.07%` 命中 / `44` 次冷重算）；
- **8-NUMA 内存确定性与硬件闭环遥测**：`2 MiB` THP + `MPOL_INTERLEAVE`（`HugePages_Total == 0`）、核内 `%globaltimer` `gpu_wait_cpu / cpu_early%` 实时闭环、单启动 `S=61` 静态永久热槽 + 双傲腾 Engram 零显存挤占。

### 2. XFlare 后续借鉴 XTier 的分层优化清单（通用优化 vs DS 专属加速）

| 优先级 | 归属分层 | 目标模块 | 优化内容（对应 XTier 优势） | 实测根因与预期收益 |
|---|---|---|---|---|
| **P0** | **通用优化** | `crates/xflare-cpu/src/lib.rs` | **✅ 已落地（`v2.6`）**：宽 `M=1..12` 零 ZMM 溢出权重复用微核 + `64↔112` 动态弹性 SMT（`routes≥16, park=15ms`） | `speed4 c=4` 无限制 `184.1 → 199.4 tok/s`（`+8.3%`）、官方 `200.3 → 207.2 tok/s`，`decode_speed c=4` `+8.3%`，`gpu_wait_cpu` 降 `-30%` 至 `166.5 µs` |
| **P0** | **通用优化 / DS 专属** | `crates/xflare-runtime/src/main.rs` | **✅ 已标定（`v2.6`）**：新增 `XFLARE_MIN_B{1,2,4}_PACKED` 诊断旋钮并完成 5 点实测 A/B（`0/5/6/7/8`） | 证伪强行拉高 `min_b1`（`104.8–108.2` < 默认 `112.1 tok/s`，且不可 `retain` 删图以免 Helios 下标越界），保持默认 `0` 并靠降 CPU 延迟自然解锁宽图 |
| **P1** | **通用优化** | `csrc/hybrid_moe/xflare_hybrid_ops.cu`、`tests/test_recall_v3.py` | **✅ 已落地（`v2.6` Recall v3.5）**：`0` 额外显存（`16.01 MiB`）内用 `atomicMax` 修复 64K 预填 way-7 竞争 + 低置信度近距 4-gram 冲突回退（`7/7` 单测 PASS） | 协同推动 `agent_bench` R2 升至 **`111.3 tok/s`（`+4.0%`、`accept 3.01`）**，R1 升至 **`112.5 tok/s`** |
| **P1** | **通用优化 / DS 专属** | `crates/xflare-cpu/src/swap.rs` | **✅ 已落地（`v2.6`）**：W-TinyLFU 1-bit Doorkeeper + 3-bit 64 步衰减防噪换槽 + `170 µs` GPU 慢腿保护；40L 异构热槽精确模拟 | 过滤一次性噪声与低效换槽，持续 `c=4` 与冷切换双赢；40L 模拟证明均匀 `S=61` 距理论最优仅 `0.21%`，维持均匀 `S=61` 抗 OOD |
| **P2** | **通用优化** | `crates/xflare-cpu/src/cold_tier.rs`、`crates/xflare-runtime/` | **待开展**：4×9100 PRO `io_uring` 无损压缩 NVMe L2 KV 卸载 + 高并发 CPU→GPU 反向分担（`T_cpu > T_gpu + margin` 时少量冷专家经 PCIe 5.0 借道 GPU 补算） | 突破 `8 GiB` DDR5 Host KV 上限；多并发下进一步落实「不让硬件空转」 |
| **P2** | **DS 专属加速** | `python/xflare_recipes/deepseek41.py` | **待开展**：追踪上游 `hyperflare-inference` / `b12x` 的 DS4.1 低比特 KV（FP4 KV）与 DSA 融合更新 | 省出的显存按 `1M` KV 底线规则直接转化为 `S=61 → S=64+` 永久热槽 |
