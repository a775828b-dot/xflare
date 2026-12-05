# XFlare

[架构设计](docs/architecture.md) · [计划执行与验收总表（v2.2）](docs/PLAN.md) · [工程开发交接文档](docs/HANDOVER.md)

**XFlare** 是面向单卡大显存 Blackwell GPU + 多路 NUMA DDR5 CPU + NVMe 的通用混合 MoE 推理引擎，基于 [NVIDIA/hyperflare-inference](https://github.com/NVIDIA/hyperflare-inference) 与 [local-inference-lab/hyperflare-recipes](https://github.com/local-inference-lab/hyperflare-recipes) 的「**编译期 Python `Ignition` 静态 CUDA Graph 导出 + 运行期 100% 纯 Rust `Helios` + `xflare-cpu`**」架构构建。

> **状态：v2.2 生产交付（Phase 0 → Phase 5 + Phase 6 P6.0–P6.5 全闭环验收通过）**  
> 首发主力模型：**DeepSeek-V4.1-Flash-1017**（官方版 + 无限制版，共享同一份 `268.95 GiB` 四盘条带化 `XFW1` 专家池与双盘傲腾 P5800X `188.8 GiB` Engram 表），已原生接入本机 RTX PRO 5000 WebUI 启动台（`:8090`）与 `:8000` Usage Proxy，对 `/data/fast/workspaces/xtier` 与上游仓库**零修改**。

---

## 核心特性（v2.2 实机验收版）

- **100% 零运行期 Python + 零精度损失门禁**：离线编译生成 SM120 静态 CUDA Graph Core，线上仅运行单一纯 Rust 二进制 `xflare-serve`。基于三语料 `53,235` tokens（`docs / agent / zh`）全量 NLL 评估：`bf16` MLA 总体 **`NLL = 1.19944`（PPL `3.3182`）**（优于 XTier 官方 `1.19957`），`auto` FP8 MLA 总体 **`NLL = 1.19982`（PPL `3.3195`，`ΔNLL = +0.000381`）**，比 `0.005` 回退门禁严格 **13×**，且 `64K/128K/256K/480K` 大海捞针全部 100% 召回。
- **P6.4 极速纯 Rust 8-NUMA AVX-512 VBMI CPU 专家引擎 + 动态热槽（`c=4 183.9 / 峰 191.8 tok/s`）**：
  - `M=1` 四行展开（`R=4`）Gate/Up + `M=5` 两行展开 + 权重均衡 32 行静态切分（彻底消除 `mid_bf16` 缓存行伪共享与 `c=4` 尾核拖慢）+ O(R) 零排序分组 + 后置 `done_seq` 遥测统计：实测 `avg_cpu` 下降 **`-16.8%`（`526 → 438 µs`）**、`p50` 压低 **`-32.1%`（`365 → 248 µs`）**、`prep` 压缩 `3.75×`（`1.5 → 0.4 µs`）。
  - 零同步三段流水步间异步 DMA 动态热槽（`--dyn-swaps 6`）将 GPU 热槽命中率推升至 **`70.6%`（`23,676` 次换槽 `0` 中断）**，配合闲窗 L3 预取（`--prestash-k 6`，正交 A/B 实测为 `c=1` 提速 `+6.0%`）：5×1024 Decode CI 实测 **`c=4` 均值 `183.94 tok/s`（R0 `191.83` / R4 `190.34 tok/s`，超越 XTier `159.8` 达 `+15.1%` 均值 / `+20.0%` 峰值）**，`c=1` 均值 `96.90 tok/s`（峰值 `106.62`，`agent_bench` 代码实测 **`97.1–135.7 tok/s`**）。
- **P6.3 单次预量化 MXFP8（`22× → 1×`）+ 跨层 `99.9%` 硬件 DMA 预读 + 64K / 128K Layer-Major 超块预填**：
  - 手写 SM120 融合核 `hybrid_quantize_bf16_to_mxfp8`（与 `b12x` 官方参考 **`0 / 20,971,520` 比特差异**，`64K` 仅 `0.893 ms / 1,139 GB/s`），复用 `moe_shared_scratch` 尾段零额外显存占用，每层激活量化从 `22×` 降至 `1×`。
  - 跨层 `L+1 Tile 0` 与块回卷 `L19→L0` 预读配合全 8-NUMA（`0xFF`）交织锁页内存 + 零 RFO 非临时写重排器，硬件 Copy Engine DMA 预读命中率跃升至 **`99.9%`（`12,173 / 12,180`）**。
  - `Core-A v2`（`S=60` / 64K LM）`agent_bench 256k` 冷预填达 **`8,172.2 tok/s`**（追平 XTier 稳态 `8,598` 的 `95%`）；`Core-B`（`S=52` / 128K LM）`480K`（`518K` tok）冷预填跃升至 **`8,278.4 tok/s`（`62.58 s`）** 且 4/4 大海捞针全通过。
- **分级 12M KV 缓存（3.16M 显存 + 8 GiB Host-RAM 二级卸载）+ NUMA-0 保护**：
  - 接入 Helios 原生 `PrefixCacheOffload` 并定位解决 `cuMemCreate(HOST_NUMA=0)` 物理容量上限：通过 `SYS_set_mempolicy(MPOL_INTERLEAVE, 0xFE)` 将 Engram 缓存与表元数据交织至 Node `1..7`，精确标定 `--host-kv-gib 8.0`（留出 `4.64 GiB` Node-0 安全余量，零 `kswapd0` 抖动）。
  - 实测 **11 会话 × ~423K = `4.65M` 活跃上下文**（超 3.21M 显存池 45%）实现 **`11/11` 二级 KV 命中（>95% 命中率）**，回访均值 TTFT **`0.457 s`**（较冷预填 `59.77 s` 快 **`131×`**）。
- **双傲腾 P5800X Engram 原位只读直挂 + 四盘 9100 PRO 严格均衡**：
  - `scripts/bind-engram-optane.sh` 将两份 `98.3 GB` Engram 权重分挂 `p5800x1 / p5800x2` 只读绑定（永久释放 `/data/fast/nvme1` **`183.17 GiB`**，并恢复傲腾低延迟随机读）；4× Samsung 9100 PRO（`/data/fast/cold1..4`）严格保持 **`49% / 49% / 49% / 49%`** 均衡。
- **零静态大页 · 秒级故障自愈 · 官方/无限制零冗余共享**：
  - 全程 `HugePages_Total == 0`（`drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE`，100% 2 MiB THP），`SIGKILL` / WebUI 停机后 3 秒内全清零（`GPU = 2 MiB`）；官方版与无限制版仅差 38 个 `attn.wo_b.weight`，共享同一份 `268.95 GiB` 四盘 `XFW1` 池与双傲腾 Engram 表。

---

## 同机实测成绩对比（DeepSeek-V4.1-Flash-1017 · v2.2）

> 测试平台：单卡 Blackwell 推理主机 · `1× RTX PRO 5000 72 GB Blackwell (SM120)` · `2× AMD EPYC 9334 (64C/128T Zen 4, 8-NUMA NPS4, 256 MiB L3)` · `377 GiB DDR5-4800` · `4× Samsung 9100 PRO 1 TB` + `2× Optane P5800X 400 GB` + `1× Samsung 990 PRO 1 TB`。  
> 原始实测 JSON 全部冻结存档于 `bench/results/`。

### 1. 综合核心指标（XFlare v2.2 vs XTier `v0.1.15` 同机稳态基线）

| 指标 / 场景 | XTier `v0.1.15`<br>（同机稳态基线） | **XFlare v2.2 `Core-A v2`（默认旗舰）**<br>（`S=60` · 64K LM · `auto` · P6.3+P6.4） | **XFlare v2.2 `Core-B 128K`（超长预填）**<br>（`S=52` · 128K LM · `auto` · P6.3+P6.4） | XFlare `p36` 回退版<br>（`S=56` · `bf16` MLA） |
|---|---:|---:|---:|---:|
| **三语料 53K token 精度（NLL / PPL）** | `1.19957 / 3.3187` | **`1.19982 / 3.3195`**（`ΔNLL=+0.00038` vs bf16） | **`1.19982 / 3.3195`** | **`1.19944 / 3.3182`** |
| **冷启动至就绪** | `170.4–192.1 s` | **`31–47 s`**（双盘傲腾 + 4×9100 并行） | `~45 s` | `31.6 s` |
| **KV 缓存总池**（显存 + DDR5 二级） | `1.05M`（+NVMe） | **`3.16M` 显存 + `~9M` Host = `~12.2M`** | **`2.65M` 显存 + `~9M` Host = `~11.7M`** | `3.50M` 显存 |
| **GPU 热槽命中率 / 动态换槽中断** | `37`（弹性） | **`70.6%`**（`23,676` 次 **`0` 中断**） | `66.5%`（`71,396` 次 **`0` 中断**） | `66.7%`（`0` 中断） |
| **`5×1024` Decode CI `c=4`** | `159.8 tok/s` | **`183.94 tok/s`**（峰 **`191.83`**，**`+15.1%` 超 XTier**） | `168.57`（峰 `176.87`，P6.4 前） | `178.70` |
| **`5×1024` Decode CI `c=1`** | `121.8`（含 Recall）/ 稳态 `95.4` | **`96.90 tok/s`**（峰 **`106.62`**；代码场景 **`97–135.7`**） | `91.10`（峰 `102.29`；代码 `95–118.7`） | `97.46` |
| **`agent_bench` 冷预填（`64k / 128k / 256k`）** | `— / 7,423 / 8,598` | **`6,576 / 6,880 / 8,172 tok/s`**（`10/10` 工具） | `6,344 / 6,744 / 8,090 tok/s`（`10/10` 工具） | `6,318 / 6,136 / 7,350` |
| **超长文冷预填 + 大海捞针（`256K / 480K`）** | `9,082 / 9,409` | `7,373 / 7,402 tok/s`（**3/3 PASS**） | **`7,537 / 8,278 tok/s`**（`62.6s`，**4/4 PASS**） | `7,027 / 7,113`（3/3 PASS） |
| **续轮前缀缓存 TTFT（`64K / 256K / 480K`）** | `2.93 / 2.24 / 3.55 s` | **`0.436 / 0.496 / 0.631 s`**（**快 `4.5×–6.7×`**） | **`0.452 / 0.506 / 0.624 s`** | `0.447 / 0.509 / 0.709 s` |
| **多会话超显存池 Host KV 命中** | NVMe 卸载 | **11 会话 `4.65M` tok `11/11` 命中（`0.457 s`）** | 同左 | 同左 |
| **长提示混跑 `interleave_probe 64K`** | `5.14 s` 最大停顿 | 单跑 **`10.90 s`** · 混跑最大停顿 `7.46 s` | 单跑 `11.07 s` · 混跑最大停顿 `9.99 s` | 单跑 `13.45 s` · `7.28 s` |
| **`SIGKILL` / 停机资源回收** | 需清静态页 | **`~3.3 s` 全清零**（`GPU=2 MiB` / `HugePages=0`） | 同左 | 同左 |

### 2. 三语料高精度门禁详情（`bench/results/ppl/`，共 `53,235` tokens）

| 语料 | Token 数 | XFlare `bf16` MLA（NLL / PPL） | XFlare `auto` FP8 MLA（NLL / PPL） | `ΔNLL`（门禁 `≤ 0.005`） |
|---|---:|---:|---:|---:|
| `docs`（6 段） | `24,570` | `1.17495 / 3.2380` | `1.17390 / 3.2346` | **`-0.00105`** |
| `agent`（6 段） | `24,570` | `1.09091 / 2.9770` | `1.09366 / 2.9852` | `+0.00275` |
| `zh`（1 段） | `4,095` | `1.99745 / 7.3703` | `1.99224 / 7.3320` | **`-0.00521`** |
| **全语料汇总** | **`53,235`** | **`1.19944 / 3.3182`**（XTier `1.19957`） | **`1.19982 / 3.3195`** | **`+0.000381`（严格 13× PASS）** |

---

## 系统架构与目录结构

```text
xflare/
├── crates/
│   ├── xflare-cpu/         # 纯 Rust 模型无关 8-NUMA AVX-512 (BF16+VBMI) 专家计算引擎
│   │   └── src/
│   │       ├── lib.rs      # P6.4 8-NUMA 自旋池（M=1 R=4、权重均衡 32 行切分、O(R) 分组、后置遥测）
│   │       ├── mailbox.rs  # ABI v6 8 MiB Node-0 Mapped-Host 无锁信箱与 StageBufDesc
│   │       ├── pack.rs     # 四盘 9100 PRO 条带化 XFW1 权重格式打包与 37.6 GB/s 并行加载器
│   │       ├── stage.rs    # 64 核零 RFO AVX-512 非临时写 XFW1 → b12x W4A8 实时重排器
│   │       ├── swap.rs     # 零同步三段异步 DMA 动态热槽 + 全 8-NUMA 交织 99.9% 预读 StageDmaEngine
│   │       └── bin/        # 微基准套件（bench_t03_t04, bench_p62_xfw2, xflare_pack 等）
│   └── xflare-runtime/     # 单一纯 Rust 服务端二进制 `xflare-serve`（含 MPOL_INTERLEAVE 0xFE 与 Host-KV 接入）
├── csrc/hybrid_moe/
│   └── xflare_hybrid_ops.cu # SM120 静态图算子：dispatch/combine、单次 MXFP8 量化核、跨层预读 DMA 请求
├── python/xflare_recipes/  # 编译期离线导出配方（运行期完全不加载）
│   ├── deepseek41.py       # SM120 TP1 配方（64K/128K 紧凑图阶梯、FP8/BF16 MLA 门控、隔离缓存键）
│   ├── layer_major.py      # 64K/128K 真 Layer-Major 预填解码器（4K 注意力子块 + 全块 MoE + 零额外显存别名）
│   ├── hybrid_moe.py       # HybridLayerExperts / PreparedHybridRoutedExperts + 单次 MXFP8 + 跨层预读
│   └── ops.py              # torch.library 自定义算子注册与 SM120 cubin 捕获
├── deploy/
│   └── xflare_console_models.py # WebUI 启动台私有注册模块（零侵入 xtier 仓库，接入 :39504 与 :8000）
├── scripts/
│   ├── run-xflare-ds41.sh       # 生产启动封装（默认 Core-A v2、Host-KV=8G、dyn-swaps=6、自动校验傲腾绑定）
│   └── bind-engram-optane.sh    # 双傲腾 P5800X Engram 原位只读绑定、导出前预种与 core-cache GC 工具
├── tools/                  # 离线导出器（t06a）、三语料精度评测（p60_precision_eval）、长时 CI 与多会话测试
├── bench/results/          # 全阶段冻结实测 JSON（p60–p65、p64_ab、ppl）
└── docs/                   # architecture.md、PLAN.md、HANDOVER.md、PERF-ANALYSIS-AND-PLAN-v2.md
```

---

## 显存、逐 NUMA 内存与存储账单（v2.2 实机验证）

| 层级 | 实测占用 | 承载内容与关键机制 |
|---|---:|---|
| **GPU 显存（RTX PRO 5000 · 71.12 GiB）** | `~70.4 GiB` | `Core-A v2 (S=60)`：热槽与骨干 `59.58 GiB` + 64K 图池 `6.02 GiB` + 持久缓冲 `0.82 GiB` + **显存 KV `2.6 GiB`（`3.16M` tokens）**；`Core-B (S=52)`：热槽 `53.97 GiB` + 128K 图池 + **显存 KV `2.2 GiB`（`2.65M` tokens）** |
| **宿主 DDR5（377 GiB · 8-NUMA NPS4）** | `~286 GiB` | `268.95 GiB` `XFW1` 均匀分布 Node `0..7`（每节点 `33.62 GiB`，100% 2 MiB THP，`HugePages_Total=0`）+ `8 GiB` Helios Host-RAM 二级 KV（~`9M` tok，Node-0 留 `4.64 GiB` 余量）+ `4 GiB` Engram 缓存（`MPOL_INTERLEAVE 0xFE` 分布于 Node `1..7`）+ `594 MiB` 8-NUMA 交织 Stage DMA 锁页板；**整机 `MemAvailable > 71 GiB`** |
| **4× Samsung 9100 PRO（`/data/fast/cold1..4`）** | 严格 **`49%` 均衡** | `268.95 GiB` 四盘条带化 `XFW1` 池（官方与无限制版共享，每盘 `444–447 GiB` 已用） |
| **2× Optane P5800X（`/data/fast/p5800x1..2`）** | `52% / 53%` 均衡 | 原位只读直挂 `engram-0`（`98.3 GB`，`p5800x1`）与 `engram-1`（`98.3 GB`，`p5800x2`），所有 Core 零拷贝复用 |
| **1× Samsung 990 PRO（`/data/fast/nvme1`）** | **`205 GiB` 可用** | 独立工具链（CUDA 13.2 + Rust 1.94）+ `core-cache` SHA-256 硬链接去重存放全部 4 套现役 Core（含官方/无限制 v2 + 128K + `bf16` 回退；已永久回收 `183.17 GiB` Engram 副本） |

---

## 快速上手（本机部署）

### 1. WebUI 一键启动与 `:8000` 接入（推荐）
已通过私有插件 `/data/fast/workspaces/qwen-runtime/xflare_console_models.py` 原生集成至 RTX PRO 5000 启动台（`:8090`），提供两张卡片：
- **`XFLARE-DS41`**（官方版，默认 **`v2-core-a-s60-lm64k-auto-p63`**，下拉可一键切换 `v2-core-b-s52-lm128k-auto-p63` 128K 超长预填专版 / `phase36-s56-lm64k-dyn` bf16 回退版）
- **`XFLARE-DS41-U`**（无限制版，默认 **`v2-core-a-uncensored-s60-lm64k-auto-p63`**）

### 2. 命令行直接启动纯 Rust 服务
```bash
# 默认启动 v2.2 Core-A 旗舰全能版（S=60 · 64K LM · auto FP8 MLA · 8G Host KV · dyn-swaps=6 · prestash-k=6）
/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh

# 切换为 Core-B 128K 超长预填专版（480K 冷预填 8,278 tok/s / 62.6s）
XFLARE_CORE=/data/fast/nvme1/xflare-env/cores/v2-core-b-s52-lm128k-auto-p63 \
XFLARE_HOT_SLOTS=52 /data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh
```

### 3. 编译纯 Rust 服务二进制
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo test --release -p xflare-cpu --manifest-path /data/fast/workspaces/xflare/Cargo.toml
cargo build --release --manifest-path /data/fast/workspaces/xflare/crates/xflare-runtime/Cargo.toml
# 产物：/data/fast/nvme1/xflare-env/target/release/xflare-serve
```
