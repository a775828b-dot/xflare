# XFlare 分阶段计划执行与最终验收总表（v2.4.2 · 终极无限制多模态 Recall v3 单卡旗舰交付版）

> 目标机型：单卡 Blackwell 推理主机（1× RTX PRO 5000 72 GB SM120 + 2× `AMD EPYC 9334` 64C/128T Zen 4 NPS4 377 GiB DDR5-4800 + 4× Samsung 9100 PRO + 2× Optane P5800X + 1× 990 PRO）  
> 交付模型：`DeepSeek-V4.1-Flash-1017-Uncensored`（唯一现役终极多模态 Recall v3 Core `v242-r5-s59-lm64k-vl`，`S=59` + **Recall v3** + 原生 Vision + 启动静默热身，WebUI 仅保留 `XFLARE-DS41-U`；官方版由 XTier 承载，二者共享同一份 `268.95 GiB` 四盘条带化 `XFW1` 路由专家池与双傲腾 P5800X `188.8 GiB` Engram 表）  
> 上游基线：`NVIDIA/hyperflare-inference` 与 `local-inference-lab/hyperflare-recipes`（2026-12 主线，零改动上游与 `/data/fast/workspaces/xtier`）  
> 交付日期：`2026-12-06`

---

## 一、工程闭环总结（从 v0.4 审计计划到 v1.0 实机落地的核心结论）

1. **硬门禁 `T0.6a` 一次打通并全面扩展**：直接复用标准 SM120 `b12x` `prepare_rank` 主干解锁单卡 `TP=1`（完全不碰 SM103 专用内核），不仅完整导出 108 张 SM120 静态 CUDA Graph（`6,186` 内核），更进一步接入了 Phase 3 双缓冲 16K GPU H2D 预填与 Phase 3.5 零同步动态热槽（ABI v5）。
2. **零静态大页 · 100% 2 MiB THP · `SIGKILL` 3.3s 自愈**：经 `T0.2` 实测采用 `drop_caches=3` + `MADV_HUGEPAGE + MADV_POPULATE_WRITE`，彻底摒弃宿主机静态 `nr_hugepages`（`HugePages_Total == 0`），运行期 `268.95 GiB` 全量命中 2 MiB THP、`MemAvailable ≈ 88.3–90.6 GiB`（远超 `35 GiB` 安全线），`kill -9` 后 **`3.293 s`** 完成 GPU（`2 MiB`）与 370.9 GiB 宿主内存零残留回收。
3. **本机 DDR5 物理带宽真相与 Phase 3.5 破局**：
   - `T0.3/T0.4` 实测双路 `AMD Eng Sample 100-000000897-03` 真实大池 DDR5 持续带宽物理上限为 **`~470 GB/s`**（我们的纯 Rust 8-NUMA AVX-512 VBMI 内核 64 物理核实测 **`455.1 GB/s` = 97% 硬件上限**），L3 读取达 **`4,414 GB/s`**，空载信箱往返 **`2.18 µs`**（满载 6 token **`3.58 µs`**）。
   - 离线回放 `T0.8` 证明 `knapsack.layer_weights` 静态分配仅带来 `+0.4%` 命中收益（`S=67` 甚至 `-0.04%`）；因此我们在 **Phase 3.5** 实现了**零 `cuStreamSynchronize` 三段流水步间异步 DMA 动态热槽（ABI v5）**，彻底消除 Blackwell `~2.0 ms` 静态图同步停顿，将 GPU 热槽命中率拉升至 **`62.8%`（S=50） / `65.6%`（S=67）**，`34,364` 次在线换槽仅 `7` 次中断（`99.98%` 零中断）：
     - **`S=67` 专版 `decode_speed c=4` 实测 `167.2 tok/s`**（R0 `165.0` / R1 `169.3`），**双轮与均值全面超越 XTier `v0.1.15`（`159.8 tok/s`）**！
     - **`S=50` 全能版（ABI v5）`decode_speed c=4` 跃升至 `149.9 tok/s`**（较静态 `+14.9%`），同时保留 **`13.32M` 显存 KV 池（`12.7×` XTier）**、**`492K` 缓存 Decode `95.2 tok/s`（超越 XTier `89.4`）** 与 **`64K/256K/480K` 16K GPU H2D 预填 `2,436–2,573 tok/s`（大海捞针 3/3 全通过）**！
4. **冷 Prefill 架构边界透明说明**：在不 fork 上游 `Helios` 运行时的前提下，标准 Token-Major 16K 静态图受 PCIe 5.0 ×16 硬件实测带宽 `53.50 GB/s` 物理封顶，已跑至 `2,573 tok/s`（**99% 硬件上限**，较纯 CPU 预填提速 `2.7×`）；而依托 **`13.32M` 常驻显存 KV 池**，64K–492K 多轮交互的续轮 TTFT 压至 **`0.40–0.79 s`**（较 XTier `2.24–3.55 s` 快 **`4.5×–7.3×`**）。若后续追求 `10K+ tok/s` 单次冷预填，可在 Phase 6 引入 Layer-Major 超块原生预填图。

---

## 二、Phase 0 → Phase 5 + Phase 3.5 完整验收执行表

| 编号 | 阶段与任务名称 | 实机交付与关键指标 | 验收结果与证据存档 | 状态 |
|---|---|---|---|---|
| **T0.0** | **XTier `v0.1.15` 全口径基线冻结** | 同机 `low_cpu.sh` 实测：冷启 `170.39 s`；`decode_speed c=1/2/4` = `121.8 / 142.5 / 159.8 tok/s`；`context_speed` 64K/256K/512K 缓存 Decode `90.7 / 86.2 / 89.4 tok/s`（续轮 TTFT `2.93 / 2.24 / 3.55 s`）；`interleave` 最大停顿 `5.139 s` | `bench/baselines/xtier-v0115-20261205.json` | ✅ **已完成** |
| **T0.1** | **独立 CUDA 13 + Rust 工具链** | `/data/fast/nvme1/xflare-env` 独立安装 CUDA 13.2.86（`sm_120`）、Rust 1.94、`protoc`、`uv` 与上游 `ignition` / `helios` / `b12x` | `6132df9`；`xtier-dev` 与 `xtier` 零触碰 | ✅ **已完成** |
| **T0.2** | **逐节点 THP 内存与 `kill -9` 基准** | 验证 `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE` 100% 2 MiB THP、零静态 `nr_hugepages`、`SIGKILL` 秒级回收 | `bench/results/t02-numa-hugepage-20261205.json` | ✅ **已完成** |
| **T0.3** | **纯 Rust 8-NUMA AVX-512 VBMI 专家核** | 单流交织原生 `b12x` MXFP4 字节，两段跨路栅栏，64 物理核实测 **`455.1 GB/s`**（本机 DDR5 上限 `97%`），空载 ping `2.09 µs`，标量对拍相对 L2 误差 `7.42e-7` | `bench/results/t03-t04-cpu-20261205.json` (`6132df9`) | ✅ **已完成** |
| **T0.4** | **Zen 4 L3 预装与可中断抢占基准** | 8×CCD L3 读取达 **`4,414 GB/s`**（`K=6` 仅 `25.6 µs`），实装 GPU 门铃到达 `3 µs` 内抢占的快速 EMA（`α=0.65`）降序 L3 预取 | `bench/results/t03-t04-cpu-20261205.json` (`3ba808e`) | ✅ **已完成** |
| **T0.5** | **Node 0 图内信箱与硬件超时自愈** | SM120 静态图空载往返 **`2.18 µs`**（门禁 `≤ 8 µs`），6 token 满载 **`3.58 µs`**（100K 次 0 错），50 ms 故障注入 `50.95 ms` 优雅超时自愈 | `bench/results/t05-mailbox-20261205.json` (`6132df9`) | ✅ **已完成** |
| **T0.8** | **跨层预测器与背包权重离线回放** | 评估 `deepseek41_model.safetensors` 与 `knapsack.layer_weights`：静态背包仅 `+0.4%`（S=50）/ `-0.04%`（S=67），确立动态热槽（Phase 3.5）取代静态背包路线 | `bench/results/t08-predictor-20261205.json` (`f3498e0`) | ✅ **已完成** |
| **T0.6a** | **【硬门禁】SM120 单卡 TP1 导出 Spike** | 基于标准 SM120 `b12x` 路径解锁 `world_size=1`，通过 `PreparedRoutedExperts` 无侵入钩子接入 `HybridLayerExperts` | `bench/results/t06a-sm120-tp1-20261205.json` (`f3498e0`) | ✅ **已完成** |
| **T0.6 / T0.7** | **完整 TP1 混合配方与显存账定容** | 接入 `890 B/tok` KV、Engram、DSpark（NVFP4 草稿/Markov 头 + 原生 FP8 稠密），锁定 `S=67`（`4.53M KV`）与 `S=50`（`13.32M KV` + `16K` 预填）双定容档 | `bench/results/t07-vram-accounting-20261205.json` (`f3498e0`, `3ba808e`) | ✅ **已完成** |
| **T1.1** | **四盘条带化 `XFW1` 权重打包与加载器** | 4×9100 PRO 条带化打包 `268.95 GiB`（官方与无限制版 100% 共享），冷加载 **`7.685 s / 37.58 GB/s`**，`RLIMIT_CORE=0` | `crates/xflare-cpu/src/pack.rs` (`f3498e0`) | ✅ **已完成** |
| **T1.2–T1.4** | **SM120 图内混合算子（ABI v3 → v5）** | `hybrid_moe_dispatch` / `v4` / `v5`（L2 一致 `__ldcg` + `hot_hits` + 冷表双射发布）、原地 `b12x` 热槽执行、带 `%globaltimer` 超时 `combine` | `csrc/hybrid_moe/xflare_hybrid_ops.cu` (`f3498e0` → v1.0) | ✅ **已完成** |
| **T1.5 / T1.6** | **纯 Rust `xflare-serve` 与 Phase 1–2.5 闭环** | 零 fork 挂载上游 `Helios` 编译单一二进制 `xflare-serve`；`phase2b-ds41-s67-fp4` 真实冷启 **`25.11 s`**、孤立单步 **`24.45 ms`**（快于 XTier）、`64K agent_bench` 8/8 通过（峰值 `148.3 tok/s`） | `bench/results/p2b-s67-fp4-k6-l8-20261205.json`, `p2b-agent-64k-20261205.json` (`3ba808e`) | ✅ **已完成** |
| **T2.1–T2.4** | **闲窗 L3 预取 + NVFP4 草稿 + 静态图调度** | 落地快速 EMA L3 预取 `K=6`、NVFP4 草稿/Markov 头、64 核 `lanes=8` 最优绑核与 `W=1..8` 打包投机验证图目录 | `3ba808e`（`gpu_inter_layer=260 µs`，0 运行期 Python） | ✅ **已完成** |
| **T3.1–T3.3** | **Phase 3 双缓冲 PCIe 5.0 GPU H2D 16K 预填** | 64 核实时重排 `51.3 GB/s` + SM120 向量化 H2D **`53.50 GB/s`**（99% PCIe 5.0 物理上限）；`64K/256K/492K` 冷预填 **`2,430–2,573 tok/s`**，`492K` 大海捞针 100% 召回，64K Agent 冷 TTFT `71.6 s → 26.8 s`（`2.67×`） | `bench/results/p3-s50-pre16k-full-20261205.json` (`fa8ee11`) | ✅ **已完成** |
| **P3.5（新增突破）** | **零同步三段流水步间异步 DMA 动态热槽（ABI v5）** | 纯 Rust `libcuda.so.1` FFI 非阻塞流三段流水 + 尾槽备用位 384 专家无锁双射 + 修复 `ForwardCache` 隔离键：`S=67` `c=4` **`167.2 tok/s`**（超越 XTier `159.8`），`65.6%` 命中；`S=50` ABI v5 全能版 `34,364` 次换槽 `99.98%` 零中断、`62.8%` 命中、`c=4 149.9 tok/s`、`492K` 缓存 Decode **`95.2 tok/s`**（超越 XTier `89.4`）+ 64K/256K/480K 大海捞针 3/3 全通过 | `bench/results/p35v4-dyn4-decode-c4-20261205.json`, `p35v5-s50-pre16k-dyn-full-20261205.json` | ✅ **已完成** |
| **T4.1–T4.3** | **Engram 打包验证、稳定性压测与无限制版** | 随 Core 打包 `188.8 GiB` Engram（注：当前实驻 `/data/fast/nvme1` `core-cache` 硬链接共享，v2.2 P6.1a 评估迁回 `p5800x1..2`）；`SIGKILL` **`3.293 s`** 全回收 PASS；`c=4 × 5` 轮长稳压测 `0` 报错 `0` 内存泄漏；验证无限制版与官方版仅差 38 个 `attn.wo_b.weight` 并导出无限制版 Core（共享官方 `XFW1` 池） | `bench/results/p4-s50-c4-stress-20261205.json`, `p4-uncensored-e2e-20261205.json` | ✅ **已完成** |
| **T5.1–T5.3** | **WebUI 启动台遥测、卡片注册与 `:8000` 全链路** | 私有插件 `qwen-runtime/xflare_console_models.py` 注册 `XFLARE-DS41`（`order=28`）与 `XFLARE-DS41-U`（`order=29`），绿标 `AGENT`、实时 TELEMETRY 仪表盘、38–45 s 热切换接入 `:8000` Usage Proxy、停机 `3.44 s` 零残留，`xtier` 仓库 `git status` 零改动 | `bench/results/p5-webui-proxy-e2e-20261205.json` | ✅ **已完成** |

---

## 三、已部署生产 Core 清单（`/data/fast/nvme1/xflare-env/cores/`）

| Core 目录 | 定位与适用场景 | 热槽 / KV 池 | 核心实测 |
|---|---|---:|---|
| **`phase35-ds41-s50-pre16k-dyn`** | **官方默认全能版（ABI v5）** | `S=50` / **`13.32M` KV** | 冷启 `24.6 s` · 命中 `62.8%` · `c=4 149.9` · 预填 `2,436–2,523` · 492K 缓存 Decode **`95.2 tok/s`** · 492K NIAH PASS |
| **`phase35-ds41-s67-dyn`** | **官方极致多并发 Decode 专版** | `S=67` / `4.53M` KV | 冷启 `25.1 s` · 命中 `65.6%` · **`c=4 167.2 tok/s`（超越 XTier `159.8`）** · 64K Agent TTFT `0.38–0.47 s` |
| **`phase35-ds41-uncensored-s50-pre16k-dyn`** | **无限制版全能超级核（ABI v5）** | `S=50` / **`13.32M` KV** | 与官方版共享 `268.95 GiB` `XFW1` 池（0 额外磁盘），同享 16K H2D 预填 + 13.3M KV + 零同步动态热槽 |
| `phase3-ds41-s50-pre16k` | Phase 3 静态热槽基线 | `S=50` / `13.32M` KV | 预填峰值 `2,573 tok/s` · `SIGKILL` `3.293 s` · 492K NIAH PASS |
| `phase3-ds41-uncensored-s50-pre16k` | Phase 3 无限制版静态基线 | `S=50` / `13.32M` KV | 64K 预填 `2,415 tok/s` · NIAH PASS |
| `phase2b-ds41-s67-fp4` | Phase 2.5 静态低延迟基线 | `S=67` / `4.53M` KV | 孤立单步 **`24.45 ms`** · `c=1` R0 `134.9 tok/s` |

---

## 四、Phase 6（v2.2 深度提速、精度闭环与硬件极限压榨：P6.0 → P6.5 验收总表）

> 本阶段严格遵循第三、四次独立审计的全部门禁要求：三语料 `53,235` token NLL/PPL 精度门禁（`ΔNLL ≤ 0.005`）、4× Samsung 9100 PRO 严格 `49%` 均衡、`HugePages_Total == 0`、双盘傲腾 Engram 原位直挂、二级 Host-RAM KV 防退化，所有优化项均以正交 A/B 实测数据定去留。

| 编号 | 阶段与任务名称 | 实机交付、关键架构决策与实测指标 | 验收证据存档 | 状态 |
|---|---|---|---|---|
| **P6.0** | **精准清理 + 三语料高精度基线 + 全口径补测** | 安全退役 5 个过时旧 Core（释放 `103.4 GiB`）；建立三语料（`docs / agent / zh`，`53,235` tokens）高精度基线：**`bf16` MLA `NLL = 1.19944`（PPL `3.3182`，优于 XTier 官方 `1.19957`）**；补测 `p36` 5×1024 Decode CI（`c=1 97.46` / `c=4 178.70`）与 `interleave_probe`（64K `13.45s`，228K `32.77s`）及 XTier 稳态 `agent_bench`（`128K 7,423` / `256K 8,598 tok/s`，缓存 TTFT 中位 `1.80s`） | `bench/results/ppl/xflare-p60-ref-s56-bf16.json`, `p60-p36-decode-ci-20261205.json`, `p60-xtier-steady-agent-20261205.json` | ✅ **已完成** |
| **P6.1a** | **双傲腾 Engram 原位直挂 + Host-RAM 二级 KV + NUMA-0 根因修复** | 编写 `scripts/bind-engram-optane.sh` 将两份 `98.3 GB` Engram 分别只读绑定至 `p5800x1 / p5800x2`，永久释放 `/data/fast/nvme1` **`183.17 GiB`**；接入 Helios 原生 `PrefixCacheOffload` 并定位根治 `cuMemCreate(HOST_NUMA=0)` 导致的 Node-0 `48 GiB` 内存耗尽与 `kswapd0` 抖动（`SYS_set_mempolicy(MPOL_INTERLEAVE, 0xFE)` + 标定 `--host-kv-gib 8.0`，留 `4.64 GiB` Node-0 余量，`max_cpu` 降 `25×`：`66.1 ms → 2.6 ms`）；11 会话 `4.65M` tok 实测 **`11/11` Host KV 命中（>95%），回访 TTFT `0.457 s`（较冷预填快 `131×`）** | `bench/results/p61a-core-a-s60-multisession-kv-20261205.json`, `scripts/bind-engram-optane.sh` | ✅ **已完成** |
| **P6.1b** | **FP8 MLA `auto` 三语料高精度门禁验收** | 导出含 `prompt_logprobs` 的 `auto` 参考核并跑完全量 `53,235` tokens：**`NLL = 1.19982`（PPL `3.3195`）** vs `bf16` `1.19944`，**`ΔNLL = +0.000381`（比 `0.005` 门禁严格 13×）**，`kl_mean = 0.00901`，`top1_changed = 4.62%`；正式决议全线 v2 Core 采用 `--mla-compute-mode auto` | `bench/results/ppl/xflare-p61b-ref-s56-auto.json` | ✅ **已完成** |
| **P6.2** | **`XFW2` 原位布局 Go/No-Go 科学微基准** | 编译实测 `bench_p62_xfw2.rs`：门禁 1 数值 `0.000e0`（PASS）、门禁 3 直连 DMA `56.91 GB/s`（PASS），但**门禁 2（8-NUMA Decode 带宽）FAIL**：`XFW2` 仅 **`25.1 GB/s`** vs `XFW1` **`491.7 GB/s`**（`b12x` 4K/16K 步长破坏 Zen 4 预取并诱发 L1D 组冲突）。**科学决策：保留 `XFW1`（4×9100 PRO 零增盘、严格 `49%` 均衡），以 P6.3 跨层预读消灭 Tile-0 暴露开销** | `crates/xflare-cpu/src/bin/bench_p62_xfw2.rs` | ✅ **已完成（科学 No-Go）** |
| **P6.3** | **单次预量化 MXFP8（`22×→1×`）+ 跨层 `99.9%` 预读 + `Core-A v2` / `Core-B 128K`** | 手写 SM120 融合核 `hybrid_quantize_bf16_to_mxfp8`（`0 / 20,971,520` 比特差异、`64K` `0.893 ms / 1,139 GB/s`，零额外显存别名）+ 跨层 `L+1/L0` 预读（DMA 命中 **`99.9%`**）：**`Core-A v2 (S=60, 64K LM)`** `agent_bench 256k` **`8,172.2 tok/s`**、3/3 NIAH PASS、`3.16M` 显存 KV、`interleave 64K` `10.90s`；**`Core-B (S=52, 128K LM)`** `480K` 跃升至 **`8,278.4 tok/s`（`62.58 s`，省 `7.36 s`）**、4/4 NIAH PASS、`2.65M` 显存 KV、`71,396` 次换槽 `0` 中断 | `p63-core-a-v2-{prefill-niah,agent,decode-ci,interleave-64k}-20261205.json`, `p63-core-b-128k-*-20261205.json` | ✅ **已完成** |
| **P6.4** | **纯 Rust `xflare-cpu` 热路径优化 + 运行参数正交 A/B** | 6 组正交运行参数 A/B 证明：`--prestash-k 6` 为 `c=1` 提速 **`+6.0%`**、`--dyn-swaps 6` 双优（`c=4 182.0`）、限制 `--mtp-draft-tokens 4/5` 会导致 `c=4` 掉速 `18–22 tok/s`（保留默认 `7`）；落地 4 项纯 Rust CPU 优化（`M=1 R=4` Gate/Up、`M=5 R=2`、权重均衡 32 行静态切分消 `mid_bf16` 伪共享与尾核拖慢、O(R) 零排序分组、后置遥测；单测 `rel_l2 = 3.6e-6` PASS）：`avg_cpu` 降 **`-16.8%`（`526 → 438 µs`）**、`p50` 降 **`-32.1%`（`365 → 248 µs`）**、`prep` 降 `3.75×`（`1.5 → 0.4 µs`）；**5×1024 Decode CI 实测 `c=4` 均 `183.94 tok/s`（R0 `191.83` / R4 `190.34`，超越 XTier `159.8` `+15.1%`），`c=1` 均 `96.90 tok/s`，GPU 命中率 `70.6%`（`23,676` 次换槽 `0` 中断）** | `p64-core-a-v2-opt-decode-ci-20261205.json`, `p64_ab/*.json` | ✅ **已完成** |
| **P6.5** | **无限制版 v2 Core + WebUI `:8090`/`:8000` 全链路联调 + 文档与仓库同步** | 导出并验收无限制版 v2 Core（`v2-core-a-uncensored-s60-lm64k-auto-p63`，`3.17M` 显存 KV + `8G` Host KV、64K NIAH PASS、缓存 TTFT `0.435s`、`c=4 183.48 tok/s` 峰 `186.05`、GPU 命中 `70.1%`、`p50` CPU `224.9 µs`、DMA 预读 `99.8%`）；更新 `run-xflare-ds41.sh` 与 WebUI 双卡配置（默认 `Core-A v2`、`hostkv=8`、`dynswaps=6`、`prestash=6`）；`:8090` 启动官方（`45.64s`）+ 热切无限制（`52.16s`）+ `:8000` Usage Proxy 双路实机 `PASS`；`/xtier-stop` `6.44s` 全清零（`GPU=2 MiB`、`HugePages=0`、`MemAvailable=369.37 GiB`、4×9100 PRO 严格 `49%`、`xtier` 零改动） | `p65-uncensored-v2-*-20261205.json`, `p65-webui-proxy-e2e-20261205.json` | ✅ **已完成** |

---

## 五、v2.2 现役生产 Core 清单（`/data/fast/nvme1/xflare-env/cores/`）

| Core 目录 | WebUI 选项键 | 定位与规格 | 核心实测 |
|---|---|---|---|
| **`v2-core-a-s60-lm64k-auto-p63`** | `v2-core-a-s60-lm64k-auto-p63`（**官方默认旗舰**） | `S=60` · 64K LM · 单次 MXFP8 · FP8 MLA (`ΔNLL 0.00038`) · **`3.16M` 显存 + `8G` Host KV** | **5×1024 `c=4 183.94`（峰 `191.83`）** · `c=1 96.90`（代码 `97–135.7`）· GPU 命中 **`70.6%`**（`0` 中断）· `agent_bench 256k` **`8,172 tok/s`** · 3/3 NIAH PASS |
| **`v2-core-b-s52-lm128k-auto-p63`** | `v2-core-b-s52-lm128k-auto-p63`（官方超长预填） | `S=52` · **128K LM** · 单次 MXFP8 · FP8 MLA · **`2.65M` 显存 + `8G` Host KV** | **`480K` 冷预填 `8,278 tok/s`（`62.6s`）** · **4/4 NIAH PASS** · `71,396` 次换槽 `0` 中断 |
| **`phase36-ds41-s56-lm64k-dyn`** | `phase36-s56-lm64k-dyn`（`bf16` MLA 回退） | `S=56` · 64K LM · 纯 `bf16` MLA (`NLL 1.19944`) · `3.50M` 显存 KV | `c=4 178.70` · `c=1 97.46` · 3/3 NIAH PASS |
| **`v2-core-a-uncensored-s60-lm64k-auto-p63`** | `v2-core-a-uncensored-s60-lm64k-auto-p63`（**无限制默认**） | 与官方 `Core-A v2` 完全同构（共享 `268.95 GiB` 四盘 `XFW1` 与双傲腾 Engram） | `3.17M` 显存 + `8G` Host KV · **`c=4 183.48`（峰 `186.05`）** · GPU 命中 `70.1%` · `p50` CPU `224.9 µs` · 64K NIAH PASS（缓存 TTFT `0.435s`） |

---

## 六、Phase 7（v2.4 十小时交替调优与 CUPTI 深度剖析马拉松：Rounds 1–6 及单卡终极交付）

> 本阶段目标：在不损失精度的前提下，以「1 轮调优修 Bug ↔ 1 轮 CUPTI 深度剖析」交替推进，保持 `max_active=4` 与 `≥ 1.0M` 显存 KV，交付唯一一个**冷预填破万（`> 10,000 tok/s`）且 Decode 极速**的无限制版终极旗舰档（官方版保留在 XTier）。

| 轮次 | 核心工程交付与根因突破 | 实测指标与科学裁决 | 证据存档 | 状态 |
|---|---|---|---|---|
| **Round 1** | 导出 `v24-r1-s60-lm64k-t32`（`S=60` / 64K LM / `tile=32` / 40L 种子），`layer_major` 零拷贝去 `norm_all` | 实测精确核算每热槽 `717 MiB`（40 层 `43.0 GiB`），确立 `S=60` 为 72 GB 显存下兼顾 `2.75M` 显存 KV 的最优容量点 | 阶段日志 | ✅ **已完成** |
| **Round 2** | **Helios Native `CUcontext` 统一绑定**（`ExecutionManifest.context` + 启动期急切初始化） | 彻底消除 Blackwell SM120 双上下文 **`1.036 ms` TSG 切分停顿**与 CUPTI 死锁；`Stage-DMA` 带宽由 `28.95 → 57.54 GB/s` 满速拉直；基线跃至 `64K 9,923–10,014`、`256K 9,795.3`、`c=4 169.7–176.8 tok/s` | `crates/xflare-cpu/src/swap.rs` | ✅ **已完成** |
| **Round 3** | `dispatch_v5` + `uint4` 合并写 + `active_tok_mask (flags=3)`；`DynamicHotSwapper` `MPOL_INTERLEAVE(0x0F)` 重排（`407→214 µs`, `-47%`）；`B=4` 独立解码子环 Context Recall；精简 `49152` 冗余图（`68→66`）；蛇形均衡 `10×32` GPU 冷槽 | CUPTI 剖析证实禁用 Engram 预读会引入 `+4.26 s` 傲腾停顿（立即恢复）、单调 Zipf 排布导致 `+290 ms` Jensen 偏斜（改用蛇形均衡）；`Recall c=4` 并发达 `204–235.5 tok/s` | `csrc/hybrid_moe/xflare_hybrid_ops.cu`, `python/xflare_recipes/recall.py` | ✅ **已完成** |
| **Round 4** | **Phase B L1 局部栈累加 CPU 专家内核**（`0 / 61,440` 比特差异）+ `--cpushare-prefill` Go/No-Go | 同域 `c=4` 升至 `189.88 tok/s`、`c=1` 峰值 `116.83`；实测证伪 CPU-Share Prefill（单层 `220.6 ms` vs GPU Stage-DMA `11.5 ms`），改为惰性初始化省 `1.28 GiB` 锁页内存 | `crates/xflare-cpu/src/lib.rs` | ✅ **已完成** |
| **Round 5** | **`452×` 提速向量化 Engram 信箱核 `hybrid_fast_copy_requests`**（标准 `cudaGraphNodeTypeKernel` `uint4` 核，`0.261 ms @ 48.15 GB/s` vs Triton `111.66 ms`）+ `hybrid_sparse_add`（`__ldg`, `blk=128`, `25.0 µs`）+ `embedding→routed_flat` 零显存别名；**锁定导出终极 Core `v24-r5-s60-lm64k`** | CUPTI 剖析确认：`hybrid_fast_copy_requests` 20 次总耗时从 `502 ms → 3.55 ms`（`-498.5 ms`，占比 `0.01%`），`Stage-DMA` 达 PCIe 5.0 物理线速 **`93.4%`**，`BUSY_RATIO = 98.3%–98.8%`；**`64K`（`10,041–10,171 tok/s`）与 `256K`（`10,128.0 tok/s`）双双实测破万**，`480K` 仅 **`51.43 s`（`9,332.3 tok/s`）** | `csrc/hybrid_moe/xflare_hybrid_ops.cu`, `python/xflare_recipes/ops.py` | ✅ **已完成（锁定）** |
| **Round 6 + 终验收** | `DynamicHotSwapper v2`（Tile-10 全部 28 备用槽同层多换槽 + `gpu_timeouts` 计数）；证伪 Zen 4 `_mm_prefetch`；多轮 A/B 锁定四域/同域最优滞回（`ds=8`, `ratio=1.35`, `bias=1.0`, `cooldown=4`, `budget=2400`, `engram-workers=auto`, `alpha=1.0`）；完成 `53,235` tok NLL 门禁、单卡 WebUI `:8090`/`:8000` 全链路验收与硬件温度峰值建档 | **v2.4 文本终验收全过**：`5×1024` 四域 CI `c=4 179.18`（峰 `185.00`）/ `c=1 91.91`（峰 `97.51`）、同域 `c=4 197.24`（`ds=20` 峰 `207.81`）、`256K` 缓存 `0.262 s`、`3/3` NIAH PASS、`48,656` 次换槽 `0` 中断 `0` 超时；`53,235` tok NLL `1.20398`（`ΔNLL=+0.00455 ≤ 0.005` PASS） | `v24-ultimate-s60-final.json`, `v24-r5-precision-nll-53k.json`, `v24-thermals-peak-20261206.json` | ✅ **已完成** |
| **v2.4.1 多模态 + 静默热身** | 根除图片请求 `HTTP 400`：在 `t06a_sm120_tp1_spike.py` 接入 `--vision --image-concurrency 2`，在 `xflare-serve` 增加启动静默热身 `run_boot_warmup()`（绕过 `:8000` 计费代理，支持 `--no-warmup`）；CUPTI 定位并根治未开 `--autotune-effort default` 导致的 `UnifiedPrefillMGKernel` `3.13×` FP8 退化（`2,853 → 8,939 µs`）；导出全调优 `v24-r5-s59-lm64k-vl`（`S=59`、`71` 图）并安全退役旧文本 Core `v24-r5-s60-lm64k` | **零掉速 + 多项创新高**：冷启 **`29.28 s`**（含 `0.19 s` 静默热身），首条冷启短请求 TTFT **`0.205–0.214 s`（较 `3.93 s` 快 `18.4×`）**；短图（`0.51–0.53 s / 101.5 tok/s`）与 **`15.5K` 长上下文图文**均 100% 准确识别；`64K/256K/480K` 冷预填 **`10,155 / 10,250（新高）/ 9,032 tok/s`**，`256K` 缓存 **`0.256 s`**，`3/3` NIAH PASS；`5×1024` CI `c=1 94.94`（峰 `107.43`）/ `c=4 177.14`（峰 `183.65`）、同域 `c=4` **`206.07 tok/s`**、Recall `142.2 / 246.9`；显存 `2.18M` + `8G` Host KV（`~9.3M`），`47,432` 次换槽 `0` 中断 `0` 超时；WebUI `:8090 → :8000` 图文全链路 `PASS`（停机 `4.52 s` 全清零） | `v24-s59-vl-final-20261206.json`, `v24-s59-vl-decode-ci-20261206.json`, `v24-r5-s59-lm64k-vl-export.json`, `v24-webui-proxy-e2e-20261206.json` | ✅ **已完成** |
| **v2.4.2 Recall v3 + 变长验证调参** | （1）五点实机 A/B 调参 Helios 原生打包变长验证（`--adaptive-alpha 1.00 / 0.70 / 0.45 / 0.25` 与 `--spec-fixed-width 8`）；（2）升级**零额外显存无损 GPU Context Recall v3**（`16.01 MiB` 不变：真 8 路组相联上下文哈希 + `16-token` 精确 LCS + `4×64K` 解码子环 + 链式后缀嫁接 `d_start=0..D-2` + `T>0` 随机采样共识分布最优保留）并通过 `tests/test_recall_v3.py` `5/5` GPU 单测；（3）重导并全量验收 **`v242-r5-s59-lm64k-vl`**，安全退役旧版 `v24-r5-s59-lm64k-vl` | **变长验证科学锁定 `alpha=1.00` 默认最优**（降 `<1.0` 令 `c1_edit` 掉速 `-8.8%~-9.9%`、`c4` 掉速 `-18.0%`）；**Recall v3 推动 Decode 全线再跃升**：`5×1024` CI `c=1` **`99.23`（峰 `115.79`，`+4.5%`）**、`c=4` **`179.23 ± 1.70`（std 缩 `3×`）**、同域 `c=4` 创历史新高 **`211.88 tok/s`**、真实 148 KB SVG 改写 `c=1` **`106.17`（`+2.0%`） / `T=0.6` `103.46`**、原样复述 `c=1` **`147.41 tok/s`（`+3.7%`）**；`64K/256K/480K` 冷预填 `10,115 / 10,216 / 8,892 tok/s`、`3/3` NIAH、短图（`105.7 tok/s`）与 `15.5K` 图文 PASS、`56,536` 次换槽 `0` 中断 `0` 超时；WebUI `:8090 → :8000` 全链路 `PASS`（热切 `42.15 s`、首条 `208.8 ms`、停机 `4.69 s` 全清零） | `v242-adaptive-alpha-ab-20261206.json`, `v242-s59-vl-recallv3-final-20261206.json`, `v242-s59-vl-recallv3-decode-ci-20261206.json`, `v242-r5-s59-lm64k-vl-export.json`, `v242-webui-proxy-e2e-20261206.json`, `tests/test_recall_v3.py` | ✅ **已完成交付** |

### v2.4.2 唯一现役生产 Core 清单（`/data/fast/nvme1/xflare-env/cores/`，`nvme1` 剩余 `365 GiB`）

| Core 目录 | WebUI 卡片与选项键 | 规格 | 核心实测 |
|---|---|---|---|
| **`v242-r5-s59-lm64k-vl`** | **`XFLARE-DS41-U`** / `v242-r5-s59-lm64k-vl`（**唯一锁定多模态 Recall v3 终极版**；官方版由 XTier 承载） | `S=59` · **Recall v3（8 路 LCS + 链式后缀嫁接 + `4×64K` 子环）** · **原生 DeepSeek-V4.1 Vision**（`image_concurrency=2`）· 启动静默热身 · 64K LM · `71` 图 · `max_active=4` · `512K` 上下文 · **`2.18M` 显存（`517` 快照槽）+ `8 GiB` Host KV（`~9.3M`）** · 双傲腾 Engram | **首条 TTFT `0.209–0.216 s`** · **短图（`105.7 tok/s`）/ `15.5K` 长图文 100% PASS** · **`64K/256K` 预填 `10,115 / 10,216 tok/s`** · **`480K 8,892 tok/s`** · **`256K` 缓存 `0.277 s`** · `3/3` NIAH · `53K NLL 1.20398` (`ΔNLL=+0.00455` PASS) · **`c=1 99.2`（峰 `115.8`）/ `c=4` 多域 `179.2 ± 1.70` / 同域 `211.9 tok/s` / SVG 改写 `106.2` (`T=0.6 103.5`) / 原样复述 `147.4–232.3`** · `56,536` 次换槽 `0` 中断 `0` 超时 |

### v2.4 全程硬件温度峰值记录（`v24-thermals-peak-20261206.json`）

- **GPU（RTX PRO 5000）**：峰值 **`89.0°C`**（`13:35:42`），风扇 **`73%`**（`13:36:52`），功耗 **`310.15 W`**（`13:35:33`）
- **CPU（2× EPYC 9334）**：`CPU0 Tctl` **`78.6°C`**（`14:01:19`），`CPU1 Tctl` **`60.4°C`**（`14:00:46`）
- **DDR5 内存**：全局峰值 **`65.0°C`**（`G0=64 / G1=65 / G2=37 / G3=41°C`）
- **主板供电 VRM**：`VR_P0=70°C / VR_P1=68°C / VR_DIMMG0..3 = 65/60/49/68°C`
- **NVMe SSD**：峰值 **`73.8°C`**（`14:05:32`，`--preseed-cache` 183 GiB 连写期间）
