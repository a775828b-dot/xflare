# XFlare 分阶段计划执行表与物理速度门禁（v0.3 · 审计修订版）

> 目标机型：单卡 Blackwell 推理主机（1× RTX PRO 5000 72 GB SM120 + 2× `AMD Eng Sample 100-000000897-03` 32C Zen 4 NPS4 377 GiB DDR5-4800 + 4× 9100 PRO + 2× 傲腾 P5800X）
> 首发模型：`DeepSeek-V4.1-Flash-1017`（官方版与无限制版共用同一份编译图 Core；KV 唯一锁定 HyperFlare 原生 `890 B/tok`）
> 上游基线：`NVIDIA/hyperflare-inference`（`f705086+`，2026-12-04）与 `local-inference-lab/hyperflare-recipes`（`d248db6+`，含 PR `#150/#156` `ShadowRecurDepthAttn`、`sm103.py` TP1 工具函数及 `recipes/inkling2`；注：`.23` 旧目录 `flare-local-inference-20261022` 为 10 月改名拆分前旧快照，不作参考，`T0.1` 直接拉取最新双仓）。

---

## 一、一阶物理下限核算与关键架构修订（响应 2026-12-05 审计）

### 1. 单步 Decode 一阶带宽下限（`bs=1`，每层平均激活 `24` 个不同专家 = `451.2 MB/层`）
根据同机 XTier 实测剖析（`2026-11-11-decode-step.md`）与 `v0.1.15` 融合索引器改进：
- **非 MoE 固定底盘**：注意力与共享专家 FP8 投影（`~7.6–8.0 ms`）+ BF16 词表头（`1.3–1.4 ms`）+ 3 层 DSpark 草稿（`nvfp4` 草稿头化后 `~1.5–1.8 ms`）≈ **`10.8–11.8 ms/步`**（已顶在单卡 `1.0–1.15 TB/s` 显存带宽墙上）。
- **MoE 混合并行下限**：
  - **Phase 1（无 L3 预装，仅静态热槽 + 双向主动溢出均衡）**：由 GPU（`~1.05 TB/s`）与 CPU（实测 `~0.62–0.68 TB/s`）共同分摊 `451.2 MB/层`，计入两段同步与核启动开销，每层下限 `~275–295 µs`（40 层 `11.0–11.8 ms`）→ **整步物理区间 `22.8–24.0 ms`**（对应 `agent_bench` **`200–212 tok/s`**，`speed4` `accept≈3.47` **`145–153 tok/s`**）。
  - **Phase 2（加入注意力闲窗 L3 预装，按现实预测命中 `~80%–85%` 计）**：每层 `~200 µs` GPU 注意力闲窗内，CPU 花 `~18 µs` 跑预测器并在剩余 `~180 µs` 以 `650 GB/s` 预装 **`5–6` 个**预测未命中专家（`~94–113 MB`）入 8×CCD L3，MoE 墙钟降至 `~200–225 µs/层`（40 层 `8.0–9.0 ms`）→ **整步现实目标 `20.0–21.5 ms`**（冲刺 `19.5 ms`；对应 `agent_bench` **`220–242 tok/s`**、`speed4` **`162–175 tok/s`**，不引入未经证实的接受长度膨胀假设）。
- **多并发（`bs=2 / bs=4`，归属 Phase 4）**：`bs=4` 每层激活约 `73` 个不同专家（`1.37 GB/层`），受 `GPU + CPU` 总带宽（`~1.75 TB/s`）约束，光 MoE 即需 `≥ 31 ms/步`，现实目标定为 **`bs=2: 235–265 tok/s`**、**`bs=4: 300–335 tok/s`**。

### 2. 去掉全局 CSF，采用 `b12x` 原生 `MXFP4` 热槽
- `56–66` 槽/层的原始 `ue8m0` scale 总共仅占 `2.36–2.78 GiB`，与 `2.40 GiB` 全量静态 CSF 表几乎等大（差值 `< 0.4 GiB`），去掉 CSF 可直接复用上游 `b12x` 原生 `w4a8_mx` 算子，彻底消除自研寄存器解码核与熵超限风险。

### 3. 显存账与超块 Layer-Major Prefill 共存方案
- **热槽数不预设死 72**：先由 **`T0.7`** 导出 `Ignition` TP1 真实 `memory_report`（精确拿到 `kv_bytes`、`operator_scratch_bytes` 与 64 档静态图占用），再确定常驻槽数（预计 **`56–66 槽/层`**）。
- **`128K` 超块残差不上显存常驻**：`[128K, 4, 5120]` BF16 `mHC` 残差（`5.0 GiB`）放在 **Node 0 锁页主机内存**，GPU 仅开 `2 × 640 MiB` 双缓冲按 `16K` 子块流式换入换出（单次 H2D+D2H `~13 ms` 完全藏在 `~40 ms` 子块计算背后）；Prefill 期间通过 CUDA VMM `2 MiB` 粒度临时借出 `12–16` 个弹性槽位（`~8.4–11.2 GiB`）作专家双缓冲 staging，保留 `44–50` 个基础热槽不拆毁。
- **抢占粒度细化至 `(layer, 16K 子块)`（`~40 ms`）**：无论 64K 还是 520K 提示，活跃 Decode 最大停顿统一压在 **`≤ 150–200 ms`**。

---

## 二、架构与本机运维红线

1. **核心底座模型无关**：`crates/xflare-cpu`、`crates/xflare-prefill`、`crates/xflare-console`、`csrc/hybrid_moe` 与 `Helios` 挂载层严禁出现具体模型分支；模型差异全部隔离在 `recipes/<model>/`。
2. **零污染与独立工具链**：`.23` 系统 `/usr/bin/nvcc` 为 12.0（不支持 `sm_120`），必须在 `/data/fast/nvme1/xflare-env` 独立安装 **CUDA 13.0 Toolkit**、`rustup`（1.89+）、`protoc` 与 `uv`，不借用、不改动 `/data/fast/workspaces/xtier` 与 `xtier-dev/env`。
3. **`kill -9` 内存安全与守卫兼容**：
   - 大页回收绝不依赖进程自身退出代码：在 `T0.2` 实测对比 ① **外部 `systemd` 停止钩子强制清零 `nr_hugepages=0`** 与 ② **`MADV_HUGEPAGE + MADV_POPULATE_WRITE`（内核在 `kill -9` 时自动回收）**，以及页缓存占满状态（如 Node 0 仅剩 `<1 GB` free）下的分配耗时与成功率，择优固化；确保 `home-server-release-model-memory`（`MemAvailable >= 230,000 MiB`）100% 通过。
   - 运行期严守 `MemAvailable >= 35 GiB`（Selene DRAM KV 池设为 `46 GiB`），兼容 `20 GiB` `mem_guard.sh`。
   - GPU 图内自旋核强制内置 `globaltimer` 硬件超时与主机 `abort_flag` 检测，严防 CPU 异常导致 GPU 永久锁死。
   - 本机一切测试与压测客户端强制通过 `/data/fast/workspaces/xtier/tools/low_cpu.sh` 运行。

---

## 三、Phase 0 → Phase 5 完整计划执行表

| 编号 | 阶段与任务名称 | 核心交付内容 | 验收与速度硬门禁（Go / No-Go） | 预计工期 | 状态 |
|---|---|---|---|---|---|
| **T0.0** | **基线复跑与 JSON 冻结** | 用 `low_cpu.sh` 在现役 XTier `v0.1.15` 上实测冻结 `speed4`（1/2/4 路）、`agent_bench`、520K prefill/decode 与冷启动耗时 JSON，逐项登记报告出处 | 全部对照基线有本机同口径 JSON 留档，零口径歧义 | 0.5 天 | 待启动 |
| **T0.1** | **独立 CUDA 13 + Rust 环境** | 在 `/data/fast/nvme1/xflare-env` 独立安装 CUDA 13.0（支持 `sm_120`）、Rust 1.89+、`protoc`、`liburing-dev` 与 `uv`，拉取最新 `hyperflare-inference` 与 `hyperflare-recipes` 并锁定 commit SHA | `nvcc -arch=sm_120`、`cargo check` 与 `ignition` 导入全绿；`xtier-dev` 零触碰 | 1 天 | 待启动 |
| **T0.2** | **页缓存满载下大页与强杀测试** | 在页缓存占满实况下对比 `2 MiB` 静态大页（配外部 `systemd` 清零守护）与 `MADV_HUGEPAGE + MADV_POPULATE_WRITE` 的分配耗时、TLB 命中及 `kill -9` 回收表现 | 页缓存满载下稳定分配 `270 GiB`；`kill -9` 后 `<1 s` 通过 `home-server-release-model-memory`（`>=230,000 MiB`） | 1 天 | 待启动 |
| **T0.3** | **Rust 8-CCD 两段同步 AVX-512 基准** | 实现 `[32B gate \| 32B up]` 单流交织布局、`Gate/Up (I/8)` → **跨路 `110 KiB` 中间态栅栏同步** → `Down (H/8)` 完整两段 `MXFP8 × MXFP4` 内核 | 含跨路同步在内：通过线 **`≥ 650 GB/s`（`≤ 29 µs`/专家）**，冲刺线 **`≥ 700 GB/s`（`≤ 27 µs`/专家）** | 2–3 天 | 待启动 |
| **T0.4** | **Zen4 L3 闲窗预装（5–6 专家）基准** | 模拟 `180 µs` 注意力闲窗流式预读 **`5–6` 个专家**（`~94–113 MB`）入 8×CCD L2/L3，实测随后的两段 MoE 耗时 | `180 µs` 内完成 5–6 专家预装；L3 热态单专家耗时 **`≤ 15 µs`**（6 专家总计 `≤ 95 µs`） | 2 天 | 待启动 |
| **T0.5** | **Node 0 图内信箱与超时自愈基准** | 捕获静态 CUDA Graph 测 `dispatch → 8-CCD 唤醒汇聚 → combine` 往返，并注入 CPU 挂死故障验证 `globaltimer` 超时退出与重置 | 空载往返 **`≤ 5 µs`**；模拟 CPU 线程卡死时 GPU 按设定超时优雅报错退出，不锁死上下文 | 1.5 天 | 待启动 |
| **T0.6** | **解锁 DS4.1 TP1 最小导出骨架** | 基于最新 `hyperflare-recipes/recipes/deepseek41` 打通 `world_size=1` + 原生 `890 B/tok` KV 的 `Ignition` 捕获与 `Helios` 加载 | 最小单卡 Core 成功导出并由 `Helios` 实例化 | 2 天 | 待启动 |
| **T0.7** | **TP1 精确显存账与热槽定容** | 运行 `Ignition` TP1 内存规划输出精确 `kv_bytes / operator_scratch_bytes / graph_bytes`，据此锁定常驻热槽数与 Prefill VMM 弹性借槽数 | 峰值显存严控 `≤ 70.2 GiB`（留 `≥ 1 GiB` 驱动余量），产出逐字节显存表 | 1 天 | 待启动 |
| **T0.8** | **跨层预测器离线路由回放评估** | 用本机生产路由轨迹离线回放官方 `deepseek41` `ShadowRecurDepthAttn` 权重，专门评估扣除热槽命中后的 **「CPU 未命中专家集合召回率」** | 若 CPU 未命中集合召回率 **`≥ 75%`** 则进 Phase 2 移植；若不达标则降级为轻量路由外推 | 1 天 | 待启动 |
| **T1.1** | **四盘条带化双版本权重打包器** | 为 `cold1..4` 官方版/无限制版生成：`b12x` 原生 `MXFP4` 热槽源与 4×9100 PRO 条带 8-NUMA 单流交织包 + `POSIX_FADV_DONTNEED` + `RLIMIT_CORE=0` | 269 GiB 专家冷读入内存 **`< 8 s`**；官方版与无限制版共享同一份图 Core | 3 天 | 待启动 |
| **T1.2** | **SM120 `hybrid_moe_dispatch` 算子** | 对齐 `b12x` 的 block-32 `MXFP8` 激活量化、热槽查表、**命中专家双向主动溢出**与 Node 0 门铃 | 切分逻辑单测 100% 精确，单层 dispatch `< 6 µs` | 4 天 | 待启动 |
| **T1.3** | **SM120 原地 `b12x` 热槽执行核** | 免 `gather` 搬运，直接按 `slot_table` 原地读取定长 `17.93 MiB` 原生 `b12x` MXFP4 热槽，与共享专家并发重叠 | 与上游 `b12x` 参考核输出逐位一致（`torch.equal`），省去每层 `113 MB/tok` 搬运 | 3–4 天 | 待启动 |
| **T1.4** | **SM120 带超时 `hybrid_moe_combine`** | 带硬件超时自旋验 `done_seq`、零拷贝读取 8 节点互不重叠 `640×8` 列输出并融合 `mHC` | 8 节点无原子锁写回，单层合并核 `< 5 µs` | 2–3 天 | 待启动 |
| **T1.5** | **`Helios` `HostExpertAttachment` 薄接入** | `<300` 行挂载 Node 0 信箱、`DEVICE_POOL` 与常驻自旋线程池；解锁 `temperature ∈ [1e-6, 1.5]` | 零改动 `format.rs::Node` 枚举，编译出单一 `xflare` 二进制 | 3 天 | 待启动 |
| **T1.6** | **Phase 1 单流 DSpark 闭环验收** | 联调 `890 B/tok` 1M KV、`host_embed_tokens`、`nvfp4` 草稿头 + `fp8` Markov 头 + BF16 主词表头 | 照抄 8 段 `0` 错、`\|ΔNLL\| < 0.002`；静态热槽下 `bs=1` **`22.8–24.0 ms/步`（`agent_bench 200–212 tok/s`）** | 3–4 天 | 待启动 |
| **T2.1** | **Rust CPU 侧跨层预测器** | 移植 `T0.8` 验过的 `ShadowRecurDepthAttn`（`48 MiB` 共享层驻 L3），注意力闲窗开头预测下一层候选 | CPU 耗时 `≤ 20 µs/层`，**GPU 占用 = `0.00 ms`** | 4 天 | 待启动 |
| **T2.2** | **注意力闲窗 `5–6` 专家 L3 预装** | 筛除已在 HBM 热槽中的专家，利用剩余 `~180 µs` 注意力窗口把 `5–6` 个预测未命中专家拉入 8×CCD L3 | 实测整步耗时压入 **`20.0–21.5 ms`**（冲刺 `19.5 ms`） | 3–4 天 | 待启动 |
| **T2.3** | **背包热槽分配与后台异步换槽** | 按 `knapsack.layer_weights` 分配 40 层槽数；独立低优 Copy Engine 异步换入 `17.93 MiB` 原生块 | 换槽与主图 100% 重叠，减少长尾高未命中层波动 | 4 天 | 待启动 |
| **T2.4** | **通用无损 `Recall` + `W=1..8` 图目录** | Rust 侧上下文重复片段检索草稿 + `packed_speculative_depth_shapes` 64 图动态宽度调度 | **`agent_bench` `220–242 tok/s`（冲刺 `245`）**，`speed4` `bs=1` **`162–175 tok/s`** | 4–5 天 | 待启动 |
| **T3.1** | **单层 `8K/16K` 静态 Prefill 图导出** | 集成 SM120 融合 MXFP4 DSA 索引器、`mHC` 原地核、跳过中间块 `L20–39` SWA 重放 | 单块算子精度对齐，配合 VMM 弹性借槽显存峰值 `≤ 70.2 GiB` | 5–6 天 | 待启动 |
| **T3.2** | **Layer-Major 驱动 + Node 0 锁页残差环** | `128K` 超块残差驻 Node 0 锁页内存并按 `16K` 子块双缓冲流式换入；外层按层循环使每层专家仅上传 1 次 + `CPU_SHARE` | 64K 冷 Prefill **`10,000–11,500 tok/s`**，256K–520K **`11,000–12,800 tok/s`** | 6–7 天 | 待启动 |
| **T3.3** | **`(layer, 16K 子块)` 粒度毫秒级抢占** | 每跑完一个 `16K` 单层子块（`~40 ms`）检查活跃 Decode 队列，支持利用保留的 `44–50` 基础热槽立即穿插一帧 Decode | 64K–520K 冷提示注入时活跃 Decode 最大停顿统一 **`≤ 150–200 ms`** | 4–5 天 | 待启动 |
| **T4.1** | **傲腾 Engram 原位零拷贝挂载** | 复用 `engram.rs` `EventWait` 旁路流直读 `p5800x1..2` 现成只读分片 + `8 GiB` W-TinyLFU 缓存 + 跨块预取 | 0 字节额外占盘，128K/520K 精度与吞吐零退化 | 3–4 天 | 待启动 |
| **T4.2** | **Selene `46GiB` DRAM + 4×NVMe KV 池** | 二级 DDR5 热前缀池（`~5,550 万 token`）+ `cold1..4` 三级环池，严守 `MemAvailable >= 35 GiB` | ~120K 挤出后从 DRAM 恢复 **TTFT `0.12–0.25 s`**（较现役 NVMe `0.58–0.63 s` 快 `2.5×–5×`） | 3–4 天 | 待启动 |
| **T4.3** | **`B ∈ {1,2,4}` 多并发均衡标定** | 标定 2/4 并发下的主动溢出曲线与验证宽度预算 | `speed4` `bs=2` **`235–265 tok/s`**，`bs=4` **`300–335 tok/s`** | 3 天 | 待启动 |
| **T5.1** | **启动台遥测与 OpenAI/Responses 对齐** | 输出 `xtier/console/core.py` 兼容 6 阶段进度与实时 `Decode/Prefill/cache` 日志，对齐 `:8000` `cached_tokens` | 启动台圆盘、折线、`DECODE`、`接受长度`、`运行请求` 全部原生亮起 | 2 天 | 待启动 |
| **T5.2** | **`qwen-runtime` 启动卡片接入** | 私有层注册 `XFlare` 官方/无限制卡片（`:39504`、`xtier-dev.scope`），挂接外部内存回收守卫与省电联动 | 与全部现有 XTier 卡片/生产 profile 往返互切 10 次零残留、零报错 | 1–2 天 | 待启动 |
| **T5.3** | **生产全维度门禁验收** | 经 `:8000` 通关 `/api-benchmark`、真实 `dsh` 编程闭环、视觉 VLM、Tool Calling、JSON 与 64K–520K NIAH | 全项 PASS 后上线常驻 | 2 天 | 待启动 |
