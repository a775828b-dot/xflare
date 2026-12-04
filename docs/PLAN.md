# XFlare 分阶段计划执行表与速度门禁

> 目标机型：单卡 Blackwell 推理主机（1× RTX PRO 5000 72 GB SM120 + 2× EPYC 9334 NPS4 377 GiB DDR5 + 4× 9100 PRO + 2× 傲腾 P5800X）
> 首发模型：`DeepSeek-V4.1-Flash-1017`（官方版与无限制版共用同一份编译图 Core；KV 唯一锁定 HyperFlare 原生 `890 B/tok`）

---

## 一、架构红线

1. **核心底座模型无关**：`crates/xflare-cpu`、`crates/xflare-prefill`、`crates/xflare-console`、`csrc/hybrid_moe` 与 `Helios` 挂载层严禁硬编码具体模型名称或层数；模型差异全部收敛于编译期 `recipes/<model>/`。
2. **零改动 Helios 图节点枚举**：图内 GPU↔CPU 同步严格只用合法的 `Kernel`（Mapped-Host 自旋核）与 `EventWait`（旁路流外部事件）节点。
3. **本机共存与零污染铁律**：
   - 不修改 `/data/fast/workspaces/xtier` 公开仓与 `/data/fast/workspaces/xtier-dev/env` 环境；
   - 动态 `2 MiB` 大页严格遵循「启动前按需划拨、停服/崩溃瞬间归零」，确保 `/usr/local/sbin/home-server-release-model-memory` 的 `MemAvailable >= 230,000 MiB` 检查 100% 秒过；
   - 运行期系统 `MemAvailable` 常留 `>= 35 GiB`，兼容 `xtier_launcher.py` 的 `20 GiB` `mem_guard.sh` 看门狗；
   - 本机一切测试/压测客户端强制经 `/data/fast/workspaces/xtier/tools/low_cpu.sh`（`CPUWeight=1`）运行。

---

## 二、Phase 0 → Phase 5 完整计划执行表

| 编号 | 阶段与任务名称 | 核心交付内容 | 验收与速度硬门禁（Go / No-Go） | 预计工期 | 状态 |
|---|---|---|---|---|---|
| **T0.1** | **隔离工具链搭建** | 在 `/data/fast/nvme1/xflare-env` 配置 Rust 1.89+、`protoc`、`liburing-dev` 与独立 `uv` Python 编译环境，拉取 `hyperflare-inference` / `hyperflare-recipes` 基线 | `cargo check` 与 `ignition --help` 通过；现役 `xtier-dev` 零改动 | 1 天 | 待启动 |
| **T0.2** | **动态 2MiB 大页收发器** | 按 8 个 NPS4 节点精确申请/清零 `2 MiB` 大页（`270 GiB`）的幂等守卫，挂接退出清理钩子 | 模拟 `kill -9` 后 `<1 s` 自动归零，`home-server-release-model-memory` 返回 `0` | 1 天 | 待启动 |
| **T0.3** | **Rust 8-CCD 单流交织 AVX-512 微基准** | 实现 `[32B gate \| 32B up]` 64B 对齐单流交织布局与 `MXFP8 × MXFP4`（`BF16 + VBMI`）并行核 | 纯 DDR5 专家边际读带宽 **`≥ 700 GB/s`**（单专家耗时 **`≤ 25 µs`**） | 2–3 天 | 待启动 |
| **T0.4** | **Zen4 256MiB L3 闲窗预装微基准** | 模拟 `207 µs` 注意力闲窗流式预读 `6–8` 个专家分片至 8×CCD L2/L3 后执行 MoE 核 | 8 专家 L3 热态总耗时 **`≤ 120 µs`**（单专家等效 `≤ 15 µs`） | 2 天 | 待启动 |
| **T0.5** | **Node 0 静态图信箱往返基准** | RTX PRO 5000（Node 0）静态 CUDA Graph 内 `dispatch → 8-CCD 唤醒汇聚 → combine` 压测 | 空载往返 **`≤ 5 µs`**，连续 `10^6` 次零死锁、零超时 | 1–2 天 | 待启动 |
| **T0.6** | **解锁 DS4.1 TP1 最小导出骨架** | 参考上游 `sm103.py` 打通 `world_size=1` + `890 B/tok` KV 的 `Ignition` 图捕获与 `Helios` 加载 | 单层/最小图 Core 成功导出并由 `Helios` 正常实例化 | 2 天 | 待启动 |
| **T1.1** | **四盘条带化双版本权重打包器** | 为 `cold1..4` 官方版与无限制版生成：`2.40 GiB` 全量静态 1-bit CSF 表 + 4×9100 PRO 条带 8-NUMA 单流交织包 + `POSIX_FADV_DONTNEED` + `RLIMIT_CORE=0` | 269 GiB 专家冷读入大页 **`< 8 s`**；两版本共享同一份图 Core | 3–4 天 | 待启动 |
| **T1.2** | **SM120 `hybrid_moe_dispatch` 算子** | 对齐 `b12x` 的 block-32 `MXFP8` 激活量化、热槽查表、**命中专家双向主动溢出**与 Node 0 门铃 | 切分逻辑单测 100% 精确，单层 dispatch 核 `< 6 µs` | 4 天 | 待启动 |
| **T1.3** | **SM120 原地热槽 + 静态 CSF 执行核** | 免 `gather` 拷贝，原地读 `47.6 GiB`（平均 `72 槽/层`）纯 FP4 槽位 + 寄存器内联解 CSF Scale 表，与共享专家并发重叠 | 对比上游参考输出逐位/相对误差 `< 1e-5`，省去每层 `113 MB/tok` 搬运 | 4–5 天 | 待启动 |
| **T1.4** | **SM120 `hybrid_moe_combine` 算子** | 自旋等待 `done_seq`、零拷贝读取 8 节点互不重叠 `640×8` 列输出并融合 `mHC` | 8 节点无原子锁写回，单层合并核 `< 5 µs` | 2–3 天 | 待启动 |
| **T1.5** | **`Helios` `HostExpertAttachment` 薄接入** | `<300` 行挂载 Node 0 信箱、`DEVICE_POOL` 与常驻自旋线程池；解锁 `temperature ∈ [1e-6, 1.5]` | 零改动 `format.rs::Node` 枚举，编译出单一 `xflare` 二进制 | 3 天 | 待启动 |
| **T1.6** | **Phase 1 单流 DSpark 闭环验收** | 接入 `890 B/tok` 1M KV、`host_embed_tokens`、`nvfp4` 草稿头 + `fp8` Markov 头 + BF16 主词表头 | 照抄 8 段 `0` 错、PPL 无损；静态热槽下 `bs=1` **`≤ 22.5 ms/步`（`205–225 tok/s`）** | 3–4 天 | 待启动 |
| **T2.1** | **Rust CPU 侧跨层预测器** | 移植 `ShadowRecurDepthAttn`（`48 MiB` 共享层常驻 L3，去 NVMe 分支），利用信箱已有激活在注意力闲窗开头预测下一层 top-16 | CPU 耗时 `≤ 20 µs/层`，**GPU 占用 = `0.00 ms`**，top-16 召回 `≥ 93%` | 4 天 | 待启动 |
| **T2.2** | **注意力闲窗 DDR5 → L3 自动预装** | 筛除已在 HBM 热槽中的专家，利用剩余 `~180 µs` 注意力闲窗把 `5–8` 个预测未命中专家拉入 8×CCD L3 | 实测 CPU 每层 MoE 中位耗时压至 **`≤ 150 µs`**，GPU 等 CPU 间隙趋近 `0` | 3–4 天 | 待启动 |
| **T2.3** | **背包热槽分配与后台异步换槽** | 按 `knapsack.layer_weights` 分配 40 层槽数；独立低优 Copy Engine 异步换入 `16.875 MiB` 纯 FP4 块 | 换槽与主图 100% 重叠，稳态热槽命中率 `≥ 68%` | 4 天 | 待启动 |
| **T2.4** | **通用无损 `Recall` + `W=1..8` 图目录** | Rust 侧上下文重复片段检索草稿 + `packed_speculative_depth_shapes` 64 图动态宽度调度 | **`bs=1` 单步 `17.8–20.0 ms`**，`agent_bench` **`235–275 tok/s`** | 4–5 天 | 待启动 |
| **T3.1** | **单层 `8K/16K` 静态 Prefill 图导出** | 集成 SM120 融合 MXFP4 DSA 索引器、`mHC` 原地写回、跳过中间块 `L20–39` SWA 重放 | 单块算子精度对齐，显存峰值 `≤ 70.5 GiB` | 5–6 天 | 待启动 |
| **T3.2** | **超块 Layer-Major 驱动 + `CPU_SHARE`** | `128K` 超块切 `8×16K` 子块，外层遍历 `layer 0..39`，每层专家仅经双缓冲上传 1 次复用于全子块 | 64K 冷 Prefill **`≥ 10,500 tok/s`**，256K–520K **`≥ 11,500 tok/s`** | 6–7 天 | 待启动 |
| **T3.3** | **逐层毫秒级 Decode 抢占调度** | 每完成 1 层 Prefill 检查活跃 Decode 队列并穿插一帧投机解码，保留常驻热槽池不拆毁 | 64K 冷提示注入时活跃 Decode 最大 ITL **`≤ 250 ms`**（原 `7,400 ms`） | 4–5 天 | 待启动 |
| **T4.1** | **傲腾 Engram 原位零拷贝挂载** | 复用 `Helios` `engram.rs` `EventWait` 旁路流直读 `p5800x1..2` 现成分片 + `8 GiB` W-TinyLFU 缓存 + 跨块预取 | 0 字节额外占盘，128K/520K 精度与吞吐零退化 | 3–4 天 | 待启动 |
| **T4.2** | **Selene `48GiB` DRAM + 4×NVMe KV 池** | 二级 DDR5 热前缀池（`~5,500 万 token`）+ `cold1..4` 三级环池，严守 `MemAvailable >= 35 GiB` | 128K 挤出后从 DRAM 恢复 **TTFT `≤ 0.25 s`**，暗号 100% 还原 | 3–4 天 | 待启动 |
| **T4.3** | **`B ∈ {1,2,4}` 多并发均衡标定** | 标定 2/4 并发下的主动溢出曲线与验证宽度预算 | `bs=2` **`280–330 tok/s`**，`bs=4` **`360–450 tok/s`** | 3 天 | 待启动 |
| **T5.1** | **启动台遥测与 OpenAI/Responses 对齐** | 输出 `xtier/console/core.py` 兼容的 6 阶段进度与实时 `Decode/Prefill/cache` 日志，对齐 `:8000` `cached_tokens` 记账 | 右侧圆盘、折线图、`DECODE`、`接受长度`、`运行请求` 全部原生亮起 | 2 天 | 待启动 |
| **T5.2** | **`qwen-runtime` 启动卡片接入** | 在 `qwen-runtime` 私有层注册 `XFlare` 卡片（支持官方版/无限制版，端口 `:39504`），接入大页自动收发与省电联动 | 与全部现有 XTier 卡片/生产 profile 往返切换 10 次零残留、零报错 | 1–2 天 | 待启动 |
| **T5.3** | **生产全维度门禁验收** | 跑通 `/api-benchmark`、真实 `dsh` 编程闭环、视觉 VLM、Tool Calling、JSON 模式与 64K–520K NIAH | 全项 PASS 后正式上线常驻 | 2 天 | 待启动 |

---

## 三、分阶段速度演进预期汇总

| 里程碑 | 单步耗时 (`bs=1`) | `speed4` 单路 | `agent_bench` 单路 | 4 并发合计 | 64K / 520K 冷 Prefill | 并发注入最大卡顿 |
|---|---:|---:|---:|---:|---:|---:|
| 现役基线（XTier `v0.1.15`） | `25.6–27.7 ms` | `127–134 tok/s` | `174–191 tok/s` | `255–268 tok/s` | `8,024 / 9,409 tok/s` | `7,400 ms` |
| **Phase 1 完成** | `21.0–22.5 ms` | `165–180 tok/s` | `205–225 tok/s` | — | `~8,500 tok/s`（基础块） | — |
| **Phase 2 完成** | **`17.8–20.0 ms`** | **`195–215 tok/s`** | **`235–275 tok/s`** | — | `~8,500 tok/s` | — |
| **Phase 3–5 终态** | **`17.8–20.0 ms`** | **`195–215 tok/s`** | **`235–275 tok/s`** | **`360–450 tok/s`** | **`10.5K–12K / 11.5K–12.8K tok/s`** | **`≤ 250 ms`** |
