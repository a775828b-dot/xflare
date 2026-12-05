# XFlare 分阶段计划执行与最终验收总表（v1.0 · 生产交付版）

> 目标机型：单卡 Blackwell 推理主机（1× RTX PRO 5000 72 GB SM120 + 2× `AMD Eng Sample 100-000000897-03` 64C/128T Zen 4 NPS4 377 GiB DDR5-4800 + 4× Samsung 9100 PRO + 2× Optane P5800X + 1× 990 PRO）  
> 首发模型：`DeepSeek-V4.1-Flash-1017`（官方版 + 无限制版，共享同一份 `268.95 GiB` 四盘条带化 `XFW1` 路由专家池；KV 唯一锁定 HyperFlare 原生 `890 B/tok`）  
> 上游基线：`NVIDIA/hyperflare-inference` 与 `local-inference-lab/hyperflare-recipes`（2026-12 主线，零改动上游与 `/data/fast/workspaces/xtier`）  
> 交付日期：`2026-12-05`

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
