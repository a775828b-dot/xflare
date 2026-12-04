# XFlare

[架构设计](docs/architecture.md) · [计划执行表](docs/PLAN.md)

XFlare 是通用 CPU/GPU/NVMe 混合 MoE 推理引擎，采用 [HyperFlare](https://github.com/NVIDIA/hyperflare-inference) 的「编译期 Python `Ignition` 静态图导出 + 运行期 100% 纯 Rust `Helios`」架构，将运行期核心做成与模型无关的原生混合底座，通过编译期配方（`recipes/`）按模型隔离适配。

**状态：架构立项与早期开发**（[计划执行表](docs/PLAN.md)）。首发主力适配 **DeepSeek V4.1 Flash 1017**（官方版与无限制版共用同一份编译图 Core），后续可直接扩展至 Inkling-2-Small、GLM-5.3 Flash、Qwen3.8 Flash Next 等超显存 MoE 模型。

- **通用混合底座、模型配方隔离**：`crates/`（Rust AVX-512 专家引擎、Layer-Major 预填驱动）与 `csrc/`（SM120 图内混合算子）仅参数化 `(H, I, E, top_k, 量化格式, 门控激活)`，严禁在运行期核心写模型专属分支。
- **零运行期 Python**：Python 仅在离线导出阶段完成算子调优、内存规划与全图捕获；线上服务为单一纯 Rust 二进制，冷启动无需重捕获 CUDA Graph。
- **双端严格数值等价**：GPU 热专家与 CPU 专家统一消费同一份 block-32 `MXFP8` 量化激活与 `MXFP4` 权重，消除混合路径精度分叉。
- **闲窗变现与双向均衡**：每步 GPU 注意力窗口（`~207 µs/层`）内由 CPU 零 GPU 开销运行跨层路由预测并将未命中专家预装入 `256 MiB` L3；热槽命中过高时自动向空闲 CPU 主动溢出，锁死每层双端等时下限。
- **与现役框架零干扰共存**：运行期按需动态划拨 `2 MiB` 静态大页并在停服时毫秒级归零释放，原生接入现有 WebUI 启动台、`:8000` 统一代理与自动省电调度。

## 结构

```
xflare/
├── crates/
│   ├── xflare-cpu/       模型无关纯 Rust 8-CCD AVX-512 (BF16+VBMI) 单流交织专家核、动态 2MiB 大页、CPU 预测与 L3 预装
│   ├── xflare-prefill/   模型无关超块按层主序（Layer-Major）驱动器、CPU 分担预填与逐层毫秒级 Decode 抢占状态机
│   └── xflare-console/   WebUI 启动台遥测格式兼容层与动态大页生命周期守卫
├── csrc/hybrid_moe/      SM120 通用图内算子：dispatch（MXFP8 量化 + 主动溢出门铃）、原地热槽 + 静态 1-bit CSF 执行、combine
├── recipes/
│   └── deepseek41/       首发模型编译期配方：TP1、原生 890 B/tok KV、host_embed_tokens、投机图集与分层 Prefill 图
├── helios/               上游 Helios 运行时薄接入层（挂载 HostExpertAttachment，零改动 Graph Node 枚举）
├── tools/                四盘条带化离线权重重排打包器、宿主机拓扑体检、微基准与分层验证工具
└── docs/                 架构设计（architecture.md）与分阶段计划执行表（PLAN.md）
```

## 支持与规划的模型

| 模型 | 配方目录 | 阶段与要点 |
|---|---|---|
| DeepSeek V4.1 Flash 1017（官方版 / 无限制版） | `recipes/deepseek41` | **Phase 0–5 首发主力**：原生 `890 B/tok` KV（1M 池）、平均 `72 槽/层` 定长热槽 + `2.40 GiB` 全量静态 CSF 表、DSpark 全图投机 + Recall、傲腾 Engram 原位挂载 |
| Inkling-2-Small（594B / 17B，多模态） | `recipes/inkling2`（规划） | 复用同一套通用底座消除现役 `bs=1` `63.8%` CPU 等待与 `bs=2` `4.33 ms` Host 同步间隙 |
| GLM-5.3 Flash / Qwen3.8 Flash Next | `recipes/glm53` · `qwen38`（规划） | 复用上游已有配方与跨层预测器权重接入通用混合底座 |

## 存储与显存分级（DeepSeek V4.1 · 单卡 72 GB + 384 GiB DDR5）

| 层级 | 容量占用 | 承载内容与关键机制 |
|---|---:|---|
| **GPU 显存（RTX PRO 5000）** | `~70.1 GiB` | 非专家骨干 `7.30 GiB` · BF16 词表头 `1.23 GiB` · DSpark 3 层草稿 `7.05 GiB` · **全量专家静态 1-bit CSF Scale 表 `2.40 GiB`** · 1M 原生 KV 池（`890 B/tok`）`1.00 GiB` · **`47.6 GiB` 定长纯 FP4 热专家槽（平均 `72 槽/层`）** |
| **主机内存（8-NUMA DDR5）** | `~332 GiB` | 全量 15,360 专家单流交织分片 `268.95 GiB`（按需动态 `2 MiB` 大页）· `host_embed_tokens` 与跨层预测器 `1.41 GiB` · Engram 热行缓存 `8.00 GiB` · **Selene 二级 DRAM KV 缓存 `48.0 GiB`**（常留 `>35 GiB` 系统可用余量） |
| **NVMe（9100 PRO ×4 + 傲腾 ×2）** | 原位复用 | 4× 9100 PRO 条带存放重排权重包（冷加载 `<8 s`）与 Selene 三级 KV 环池；2× 傲腾 P5800X 原位只读挂载 189 GB Engram 分片 |

## 测试机硬件配置

| 部件 | 规格 |
|---|---|
| GPU | 1× NVIDIA RTX PRO 5000 72 GB Blackwell（SM120，73,415 MiB，PCIe 5.0 ×16，NUMA Node 0） |
| CPU | 2× AMD EPYC 9334（共 64 核 128 线程，Zen 4 双 GMI3，256 MiB L3，AVX-512 BF16/VBMI，8-NUMA NPS4） |
| 内存 | 384 GiB DDR5（24 通道，系统可用 377 GiB，运行期按需动态 `2 MiB` HugePages） |
| 存储 | 4× Samsung 9100 PRO 1 TB（PCIe 5.0 NVMe）· 2× Optane P5800X 400 GB U.2（Engram）· 1× 990 PRO 1 TB |
| 系统与软件 | Ubuntu 24.04.4 LTS（Linux 7.0）· NVIDIA 595.99.02 · CUDA 13.0 · Rust 1.89+ · Ignition / Helios |

## 预期速度（DeepSeek V4.1 Flash 1017 · 同机对比 XTier v0.1.15 实测基线）

单位 `tok/s`（详细推导与分阶段门禁见 [docs/PLAN.md](docs/PLAN.md)）：

### 1. Decode 预期速度（1M KV 池 · DSpark 投机解码 + Recall）

| 场景 / 指标 | XTier v0.1.15 同机实测 | XFlare Phase 1 预期 | **XFlare Phase 2 终态预期** |
|---|---:|---:|---:|
| 单流验证步耗时（`bs=1, 16K–64K`） | `25.6–27.7 ms/步` | `21.0–22.5 ms/步` | **`17.8–20.0 ms/步`** |
| `speed4` 单路纯生成（`bs=1`） | `127–134` | `165–180` | **`195–215`** |
| `agent_bench` 单路编码代理 | `174.0–191.4` | `205–225` | **`235–275`**（改写峰值 `300+`） |
| 520K 超长上下文缓存 Decode（`bs=1`） | `155–162` | `190–205` | **`215–245`** |
| 2 并发合计（`bs=2`） | `190–196` | `240–265` | **`280–330`** |
| 4 并发合计（`bs=4`） | `255–268`（峰值 `382`） | `310–350` | **`360–450`**（编辑峰值 `480+`） |

### 2. Prefill、缓存恢复与并发卡顿预期

| 场景 / 指标 | XTier v0.1.15 同机实测 | **XFlare Phase 3–4 终态预期** | 关键机制 |
|---|---:|---:|---|
| 16K 冷 Prefill | `~5,500–6,200` | **`9,500–11,000`** | 静态图零调度开销 + 72 常驻槽 + `CPU_SHARE` |
| 64K 冷 Prefill | `8,024`（TTFT `~8.1 s`） | **`10,500–12,000`**（TTFT **`~5.5–6.2 s`**） | `b12x` 稠密投影 + 单层图融合 MXFP4 DSA 索引器 |
| 256K 冷 Prefill | `9,082`（TTFT `~28.8 s`） | **`11,800–13,200`**（TTFT **`~20–22 s`**） | 超块 Layer-Major 每层专家仅上传 1 次 |
| 500K–520K 冷 Prefill | `9,409–9,476`（TTFT `~55 s`） | **`11,500–12,800`**（TTFT **`~41–45 s`**） | 同上 + 跳过中间块 `L20–39` SWA 重放 + Engram 预取 |
| 128K 挤出后二级缓存恢复 TTFT | `~6.2 s`（NVMe 读回） | **`~0.10–0.25 s`** | Selene `48 GiB` DDR5 池直传 `111 MiB` 压缩 KV |
| 64K 冷提示注入时活跃 Decode 最大卡顿 | `7,400 ms` | **`≤ 180–250 ms`** | 逐层可抢占调度，每跑完 1 层即可穿插 Decode |
| 停机冷启动至就绪耗时 | `~220–260 s` | **`~25–45 s`** | 免在线捕获 CUDA Graph + 4×9100 PRO 条带直读大页 |
