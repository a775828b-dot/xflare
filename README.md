# XFlare

[架构设计](docs/architecture.md) · [计划执行表](docs/PLAN.md)

XFlare 是通用 CPU/GPU/NVMe 混合 MoE 推理引擎，基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes)（2026-12 主线）的「编译期 Python `Ignition` 静态图导出 + 运行期 100% 纯 Rust `Helios`」架构，将运行期核心构建为与模型无关的原生混合底座，通过编译期配方（`recipes/`）按模型隔离适配。

**状态：架构立项与早期开发**（[计划执行表](docs/PLAN.md)）。首发主力适配 **DeepSeek V4.1 Flash 1017**（官方版与无限制版共用同一份编译图 Core），后续可直接扩展至同机 Inkling-2-Small、GLM-5.3 Flash、Qwen3.8 Flash Next（上游 `hyperflare-recipes` 均已提供对应配方目录）。

- **通用混合底座、模型配方隔离**：`crates/`（Rust AVX-512 专家引擎、Layer-Major 预填驱动）与 `csrc/`（SM120 图内混合算子）仅参数化 `(H, I, E, top_k, 量化格式, 门控激活)`，不在运行期核心写模型专属分支。
- **零运行期 Python**：Python 仅在离线导出阶段完成算子调优、内存规划与全图捕获；线上服务为单一纯 Rust 二进制，冷启动免除在线重捕获 CUDA Graph。
- **原生 `b12x` MXFP4 热槽与双端对齐**：去掉自研 CSF 压缩风险，热槽直接使用 `b12x` 原生 `MXFP4` 格式（`17.93 MiB`/专家，含原始 `ue8m0` scale）；GPU 热槽与 CPU 路径统一消费同一份 block-32 `MXFP8` 量化激活（仅浮点累加顺序差，由 PPL 与照抄门禁守卫）。
- **闲窗变现与双向均衡**：利用每步 GPU 注意力窗口（`~207 µs/层`）在 CPU 侧零 GPU 开销运行跨层路由预测，并将 `5–6` 个预测未命中专家提前读入 `256 MiB` L3；热槽命中过高时自动向空闲 CPU 主动溢出，贴近 `GPU + CPU` 合并带宽物理下限。
- **与现役框架零干扰共存**：通过外部守护钩子管理 `2 MiB` 大页（或 `MADV_HUGEPAGE + MADV_POPULATE_WRITE`，由 Phase 0 实测择优），确保 `kill -9` 后系统内存毫秒级回收，兼容 WebUI 启动台、`:8000` 统一代理与自动省电调度。

## 计划目录结构

> 注：当前处于立项阶段，仅提交 `docs/` 与基础配置；源码目录与上游基线子模块在 Phase 0（`T0.1`）落位。

```
xflare/
├── crates/
│   ├── xflare-cpu/       模型无关纯 Rust 8-CCD AVX-512 (BF16+VBMI) 单流交织专家核、两段跨路同步、CPU 预测与 L3 预装
│   ├── xflare-prefill/   超块按层主序（Layer-Major）驱动器、弹性借槽、16K 子块粒度 Decode 抢占状态机
│   └── xflare-console/   WebUI 启动台遥测格式兼容层与外部内存回收守卫
├── csrc/hybrid_moe/      SM120 通用图内算子：dispatch（MXFP8 量化 + 主动溢出门铃）、原地 b12x 热槽执行、带超时 combine
├── recipes/deepseek41/   首发模型编译期配方：TP1、原生 890 B/tok KV、host_embed_tokens、投机图集与分层 Prefill 图
├── tools/                四盘条带化离线权重重排打包器、基线冻结、拓扑体检、微基准与分层验证工具
└── docs/                 架构设计（architecture.md）与分阶段计划执行表（PLAN.md）
```

## 支持与规划的模型

| 模型 | 配方目录 | 阶段与要点 |
|---|---|---|
| DeepSeek V4.1 Flash 1017（官方版 / 无限制版） | `recipes/deepseek41` | **Phase 0–5 首发主力**：原生 `890 B/tok` KV（1M 池）、原生 `b12x` MXFP4 热槽（预计 `56–66 槽/层`，由 `T0.7` 导出内存账定准）、DSpark 全图投机 + Recall、傲腾 Engram 原位挂载 |
| Inkling-2-Small（594B / 17B，多模态） | `recipes/inkling2`（规划） | 复用上游 `hyperflare_recipes/recipes/inkling2` 与通用混合底座，消除现役 `bs=1` `63.8%` CPU 等待与 `bs=2` `4.33 ms` Host 同步间隙 |
| GLM-5.3 Flash / Qwen3.8 Flash Next | `recipes/glm53` · `qwen38`（规划） | 复用上游已有配方与跨层预测器权重接入通用混合底座 |

## 存储与显存分级预算（DeepSeek V4.1 · 单卡 72 GB + 384 GiB DDR5）

| 层级 | 容量预算 | 承载内容与关键机制 |
|---|---:|---|
| **GPU 显存（RTX PRO 5000）** | `71.12 GiB` 可用 | 非专家骨干 `7.30 GiB` · BF16 词表头 `1.23 GiB` · DSpark 3 层草稿 `7.05 GiB` · 1M 原生 KV 池（`890 B/tok`）`1.00 GiB` · 图目录与算子工作区（由 `T0.7` 实测，预估 `6–10 GiB`）· **`b12x` 原生 MXFP4 热专家槽 `~39–46 GiB`（`56–66 槽/层`；Prefill 期经 CUDA VMM 临时借出弹性槽位）** |
| **主机内存（8-NUMA DDR5）** | `~334 GiB` / `377 GiB` | 全量 15,360 专家单流交织分片 `268.95 GiB` · Node 0 锁页超块残差环（`5.0 GiB`）· `host_embed_tokens` 与跨层预测器 `1.41 GiB` · Engram 热行缓存 `8.0 GiB` · **Selene 二级 DRAM KV 池 `46.0 GiB`**（常留 `>35 GiB` 系统 `MemAvailable`） |
| **NVMe（9100 PRO ×4 + 傲腾 ×2）** | 原位复用 | 4× 9100 PRO 条带存放重排权重包（冷加载 `<8 s`）与 Selene 三级 KV 环池；2× 傲腾 P5800X 原位只读挂载 189 GB Engram 分片 |

## 测试机硬件配置

| 部件 | 规格 |
|---|---|
| GPU | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，73,415 MiB，PCIe 5.0 ×16，NUMA Node 0） |
| CPU | 2× AMD EPYC 9334 级工程版（`AMD Eng Sample 100-000000897-03`，共 64 核 128 线程，Zen 4，256 MiB L3，AVX-512 BF16/VBMI，8-NUMA NPS4） |
| 内存 | 384 GiB DDR5-4800（24 通道，理论 921.6 GB/s，系统可用 377 GiB） |
| 存储 | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe）· 2× Optane P5800X 400 GB U.2（Engram）· 1× 990 PRO 1 TB |
| 系统与软件 | Ubuntu 24.04.4 LTS（Linux 7.0.0-44）· NVIDIA 595.99.02 · 独立 CUDA 13.0 Toolkit · Rust 1.89+ |

## 预期速度（DeepSeek V4.1 · 基于一阶带宽物理下限校准）

单位 `tok/s`。同机 XTier `v0.1.15` 基线均标注精确报告出处，并在 `T0.0` 复跑冻结 JSON；详细物理推导见 [docs/PLAN.md](docs/PLAN.md)。

### 1. Decode 预期速度（1M KV 池 · DSpark 投机解码 + Recall）

| 场景 / 指标 | XTier v0.1.15 同机实测（出处） | Phase 1 预期<br>（静态热槽 + 主动溢出） | **Phase 2 预期**<br>（+闲窗 L3 预装 + 动态换槽） | **Phase 4 预期**<br>（多并发标定） |
|---|---:|---:|---:|---:|
| 单流验证步耗时（`bs=1, 16K–64K`） | `25.6–27.7 ms/步`（`xtier` README / 交接） | `22.8–24.0 ms/步` | **`20.0–21.5 ms/步`**（冲刺 `19.5`） | `20.0–21.5 ms/步` |
| `speed4` 单路纯生成（`bs=1`，接受长度 `~3.47`） | `127–134`（交接 §二.3） | `145–153` | **`162–175`** | **`162–175`** |
| `agent_bench` 单路编码代理（接受长度 `~4.75`） | `174.0–191.4`（`xtier` README L121,165） | `200–212` | **`220–242`**（冲刺 `~245`） | **`220–242`** |
| 520K 单提示缓存 Decode 步耗时（`bs=1`） | `29.41 ms/步`（`xtier` README L165，`T0.0` 复核） | `24.5–26.0 ms/步` | **`21.2–22.8 ms/步`** | **`21.2–22.8 ms/步`** |
| `speed4` 2 并发合计（`bs=2`） | `190–196`（交接 §二.3） | — | — | **`235–265`** |
| `speed4` 4 并发合计（`bs=4`） | `255–260`（`agent_bench` 新写 `268`） | — | — | **`300–335`** |

### 2. Prefill、二级缓存恢复与并发抗卡顿预期（Phase 3–4）

| 场景 / 指标 | XTier v0.1.15 同机实测（出处） | **XFlare Phase 3–4 终态预期** | 关键机制 |
|---|---:|---:|---|
| 64K 冷 Prefill | `8,024`（`xtier` README L116，TTFT `~8.1 s`） | **`10,000–11,500`**（TTFT `~5.7–6.5 s`） | `b12x` 稠密投影 + 单层静态图融合 MXFP4 DSA 索引器 |
| 256K 冷 Prefill | `9,082`（`xtier` README L120，TTFT `~28.8 s`） | **`11,200–12,800`**（TTFT `~20.5–23 s`） | 超块 Layer-Major 每层专家仅上传 1 次 + Node 0 锁页残差双缓冲 |
| 500K–520K 冷 Prefill | `9,409–9,476`（`xtier` README L165 / 交接） | **`11,000–12,500`**（TTFT `~42–47 s`） | 同上 + 跳过中间块 `L20–39` SWA 重放 + 傲腾 Engram 预取 |
| ~120K 挤出后二级缓存恢复 TTFT | `0.576–0.630 s`（NVMe 读回，`2026-11-26-nvme-kv-offload.md` L45；冷预填 `5.76–6.09 s`） | **`0.12–0.25 s`**（较 NVMe 快 `~2.5×–5×`，较冷预填快 `~25×–45×`） | Selene `46 GiB` DDR5 池直传 `~111 MiB` 压缩 KV 回显存 |
| 长冷提示注入时活跃 Decode 最大停顿 | `7,400 ms`（48K 分块 72 步，`2026-11-11-prefill-chunk.md` L84） | **`≤ 150–200 ms`**（全长度通用） | 按 `(layer, 16K 子块)` 粒度（`~40 ms`）让出并穿插 Decode |
| 停机冷启动至 `/v1/models` 就绪耗时 | `185–201 s`（DS4.1 `FAST_LOAD=1`，`2026-10-27-fast-load.md`） | **`25–45 s`** | 离线已编好静态图 Core + 4×9100 PRO 条带 `<8 s` 直读 |
