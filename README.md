# XFlare

[架构设计](docs/architecture.md) · [计划执行表](docs/PLAN.md)

XFlare 是通用 CPU/GPU/NVMe 混合 MoE 推理引擎，基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)（2026-12 主线）的「编译期 Python `Ignition` 静态图导出 + 运行期 100% 纯 Rust `Helios`」架构，将运行期核心构建为与模型无关的原生混合底座，通过编译期配方（`recipes/`）按模型隔离适配。

**状态：架构立项与早期开发**（[计划执行表 v0.4](docs/PLAN.md)）。首发主力适配 **DeepSeek V4.1 Flash 1017**（官方版与无限制版共用同一份编译图 Core；前置硬门禁为 `T0.6a` 在标准 SM120 `b12x` 路径上打通单卡 `TP=1` 导出），后续可扩展至同机 Inkling-2-Small、GLM-5.3 Flash、Qwen3.8 Flash Next。

- **通用混合底座、模型配方隔离**：`crates/`（Rust AVX-512 专家引擎、Layer-Major 预填驱动）与 `csrc/`（SM120 图内混合算子）仅参数化 `(H, I, E, top_k, 量化格式, 门控激活)`；模型图构建与 `TP=1` 适配封装在独立 `recipes/<model>/` 配方中。
- **零运行期 Python**：Python 仅在离线导出阶段完成算子调优、内存规划与全图捕获；线上服务为单一纯 Rust 二进制，冷启动免除在线重捕获 CUDA Graph。
- **为什么用 CPU 算未命中专家而非上游 GPU DMA 搬运**：本机 PCIe 5.0 ×16（`57.5 GB/s`）搬运 1 个未命中专家（`17.93 MiB`）需 `~327 µs`，而双路 24 通道 DDR5 CPU 直接算完仅需 `~29 µs`（快 `11×`）；热槽直接采用 `b12x` 原生 `MXFP4`（去掉 CSF 自研解码风险），GPU 与 CPU 统一消费同一份 block-32 `MXFP8` 量化激活。
- **闲窗变现与双向均衡**：利用每步 GPU 注意力窗口（`~207 µs/层`）在 CPU 侧零 GPU 开销运行跨层路由预测，并将 `5–6` 个预测未命中专家提前读入 `256 MiB` L3；热槽命中过高时自动向空闲 CPU 主动溢出，收敛至双端等时最优。
- **逐节点内存隔离与零干扰共存**：将超块残差环与二级 KV 池避开 GPU 所在的 Node 0（Node 0 常留 `~12.5 GiB` 空闲，整机 `MemAvailable ≈ 51 GiB`），通过外部守护管理大页回收确保 `kill -9` 安全，原生接入 WebUI 启动台、`:8000` 代理与省电调度。

## 计划目录结构

> 注：当前处于立项阶段，仅提交 `docs/` 与基础配置；源码目录与上游基线锁定在 Phase 0（`T0.1`）落位。

```
xflare/
├── crates/
│   ├── xflare-cpu/       模型无关纯 Rust 8-CCD AVX-512 (BF16+VBMI) 单流交织专家核、两段跨路同步、CPU 预测与 L3 预装
│   ├── xflare-prefill/   超块按层主序（Layer-Major）驱动器、弹性借槽、16K 子块粒度 Decode 抢占状态机
│   └── xflare-console/   WebUI 启动台遥测格式兼容层与外部内存回收守卫
├── csrc/hybrid_moe/      SM120 通用图内算子：dispatch（MXFP8 量化 + 主动溢出门铃）、原地 b12x 热槽执行、带超时 combine
├── recipes/deepseek41/   首发模型独立配方：基于 SM120 b12x 标准路径适配 TP1（T0.6a）、原生 890 B/tok KV 与分层 Prefill 图
├── tools/                四盘条带化离线权重重排打包器、基线冻结、拓扑体检、微基准与分层验证工具
└── docs/                 架构设计（architecture.md）与分阶段计划执行表（PLAN.md）
```

## 存储、显存与逐 NUMA 节点内存预算（DeepSeek V4.1）

| 层级 | 容量预算 | 承载内容与关键机制 |
|---|---:|---|
| **GPU 显存（RTX PRO 5000）** | `71.12 GiB` 可用 | 非专家骨干 `7.30 GiB` · BF16 词表头 `1.23 GiB` · DSpark 3 层草稿 `7.05 GiB` · 1M 原生 KV 池（`890 B/tok`）`1.00 GiB` · 图目录与工作区（由 `T0.7` 实测，预估 `6–10 GiB`）· **`b12x` 原生 MXFP4 热槽 `~39–46 GiB`（`56–66 槽/层`；Prefill 期经 VMM 借出 `12–16` 弹性槽）** |
| **Node 0 主机内存（GPU 直连）** | `34.4 GiB` / `46.9 GiB` | 仅放专家分片 `0`（`33.62 GiB`）+ Node 0 信箱/DMA 中转（`0.60 GiB`）+ 词表/预测器分片（`0.20 GiB`）；**常留 `~12.5 GiB` 给内核与驱动页表** |
| **Node 1..3 主机内存（同路 Socket 0）** | 各 `41.3 GiB` / `47.2 GiB` | 专家分片（各 `33.62 GiB`）+ **超块 `5.0 GiB` 锁页残差环均摊（各 `1.67 GiB`，同插槽零跨 UPI）** + Selene DRAM KV 与 Engram 缓存分片（各 `6.0 GiB`）；各留 `~5.9 GiB` |
| **Node 4..7 主机内存（Socket 1）** | 各 `39.6 GiB` / `47.2 GiB` | 专家分片（各 `33.62 GiB`）+ Selene DRAM KV 与 Engram 缓存分片（各 `6.0 GiB`）；各留 `~7.6 GiB`（**整机合计：Selene `36 GiB` + Engram `6 GiB`，`MemAvailable ≈ 51 GiB` 远高于 `20 GiB` 守卫线**） |
| **NVMe（9100 PRO ×4 + 傲腾 ×2）** | 原位复用 | 4× 9100 PRO 条带存放重排权重包（冷加载 `<8 s`）与 Selene 三级 KV 环池；2× 傲腾 P5800X 原位只读挂载 189 GB Engram 分片 |

## 测试机硬件配置

| 部件 | 规格 |
|---|---|
| GPU | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，73,415 MiB，PCIe 5.0 ×16，NUMA Node 0） |
| CPU | 2× AMD EPYC 9334 级工程版（`AMD Eng Sample 100-000000897-03`，共 64 核 128 线程，Zen 4，256 MiB L3，AVX-512 BF16/VBMI，8-NUMA NPS4） |
| 内存 | 384 GiB DDR5-4800（24 通道，理论 921.6 GB/s，系统可用 377 GiB） |
| 存储 | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe）· 2× Optane P5800X 400 GB U.2（Engram）· 1× 990 PRO 1 TB |
| 系统与软件 | Ubuntu 24.04.4 LTS（Linux 7.0.0-44）· NVIDIA 595.99.02 · 独立 CUDA 13.0 Toolkit · Rust 1.89+ |

## 预期速度（DeepSeek V4.1 · 计入固定开销与路由计算开销的物理校准值）

单位 `tok/s`。同机基线将在 `T0.0` 统一在 `v0.1.15` 下复跑冻结 JSON；详细成本模型见 [docs/PLAN.md](docs/PLAN.md)。

### 1. Decode 预期速度（1M KV 池 · DSpark 投机解码 + Recall）

| 场景 / 指标 | XTier 同机实测基线（出处与版本） | Phase 1 预期<br>（静态热槽 + 主动溢出） | **Phase 2 预期**<br>（+闲窗 L3 预装 + 动态换槽） | **Phase 4 预期**<br>（多并发标定） |
|---|---:|---:|---:|---:|
| 单流验证步耗时（`bs=1, 16K–64K`） | `25.6–27.7 ms/步`（`v0.1.15` README / 交接） | `22.9–24.0 ms/步` | **`20.5–22.0 ms/步`**（冲刺 `20.3`） | `20.5–22.0 ms/步` |
| `speed4` 单路纯生成（`bs=1`，`acc≈3.47`） | `127–134`（`v0.1.15` 交接 §二.3） | `145–152` | **`158–169`** | **`158–169`** |
| `agent_bench` 单路编码代理（`acc≈4.75`） | `174.0–191.4`（`v0.1.14/15` README L121,165） | `199–208` | **`215–232`**（冲刺 `~234`） | **`215–232`** |
| 500K–520K 长文缓存 Decode（`bs=1`） | **双口径待 `T0.0` 冻结**：单提示满宽 `29.41 ms/步`（README L165） vs `agent_bench` 含 Recall/变长 `19.4–19.5 ms/步`（`benchmarks.md` L28） | 较 `T0.0` 同口径基线快 `12%–16%` | **较 `T0.0` 同口径满宽基线压至 `21.5–23.0 ms/步`**（含 Recall 口径同步优于基线） | 同左 |
| `speed4` 2 并发合计（`bs=2`） | `190–196`（`v0.1.15` 交接 §二.3） | — | — | **`230–250`** |
| `speed4` 4 并发合计（`bs=4`） | `255–260`（`agent_bench` 新写 `268`） | — | — | **`300–335`** |

### 2. Prefill、二级缓存恢复与并发抗卡顿预期（Phase 3–4）

| 场景 / 指标 | XTier 同机实测基线（出处与版本） | **XFlare Phase 3–4 终态预期** | 关键机制 |
|---|---:|---:|---|
| 64K 冷 Prefill | `8,024`（`v0.1.14` README L116） | **`10,000–11,500`**（TTFT `~5.7–6.5 s`） | `b12x` 稠密投影 + 单层静态图融合 MXFP4 DSA 索引器 |
| 256K 冷 Prefill | `9,082`（`v0.1.14` README L120） | **`11,000–12,500`**（TTFT `~21–23.8 s`） | 超块 Layer-Major（PCIe H2D 理论上限 `~16.5K tok/s`，目标占链路 `67%–76%`） |
| 500K–520K 冷 Prefill | `9,409–9,476`（`v0.1.15` README L165） | **`10,800–12,200`**（TTFT `~43–48 s`） | 同上 + 跳过中间块 `L20–39` SWA 重放 + 傲腾 Engram 预取 |
| ~120K 挤出后二级缓存恢复 TTFT | `0.576–0.630 s`（`v0.1.11` NVMe 读回，`2026-11-26-nvme-kv-offload.md` L45；冷预填 `5.76–6.09 s`） | **`0.12–0.25 s`**（较 NVMe 快 `~2.5×–5×`） | Selene `36 GiB` DDR5 池直传 `~111 MiB` 压缩 KV 回显存 |
| 长冷提示注入时活跃 Decode 最大停顿 | `7,400 ms`（`2026-11-11` `v0.1.4+` 227K 提示 48K 分块 72 步，`T0.0` 于 `v0.1.15` 复测） | **`≤ 150–200 ms`**（全长度通用） | 按 `(layer, 16K 子块)` 粒度（`~40 ms`）让出并穿插 Decode |
| 停机冷启动至 `/v1/models` 就绪 | `185–201 s`（`2026-10-27` PCIe 4.0 盘记录，`T0.0` 于 `v0.1.15` 4×9100 PRO 复测） | **`25–45 s`** | 离线已编好静态图 Core + 4×9100 PRO 条带 `<8 s` 直读 |
