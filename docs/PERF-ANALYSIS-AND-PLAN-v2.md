# XFlare 深度性能剖析与 v2.2 提速计划（第四次审计终审闭环版 · 2026-12-05）

> **修订说明**：本版（**v2.2**）完整吸纳第三次与第四次独立审计报告（`XFlare-v2计划第三次审计报告-20261205.md`、`XFlare-v2.1计划第四次审计报告-20261205.md`）全部 **P0 与 P1** 意见：① 将「退役 4 个旧 Core + `core-cache` GC + 同步改 WebUI/回退脚本」前置至 **P6.0 第 0 步**并补导出 **`prompt_logprobs` 参考 Core（`S=56`，复用已有 `47 GiB` 权重硬链接仅增 `~0.5–1 GiB`！）**；② 实事求是更正 Engram 当前位于 `/data/fast/nvme1`（990 PRO）而非傲腾，并将其迁回双盘傲腾（可永久释放 `~189 GiB` `nvme1` 空间 + 恢复傲腾低延迟随机读）纳入 P6.1a 重点评估；③ 按阶段拆分 Core-A `64K`（P6.1a `XFW1` vs P6.2 `XFW2`）并更正 Core-B 不含 CPU 分担时的 `256K/480K` 目标。  
> **状态**：**全部 4 轮审计 P0 已清零，待用户最终确认「开始」后即刻启动 P6.0 第 0 步并恢复每半小时汇报。**

---

## 零、第三、四次审计 P0 / P1 逐项闭环清零表

| 审计项 | 原缺陷 | v2.2 闭环方案 |
|---|---|---|
| **P0-A（第 4 轮新 P0）P6.0 精度基线缺 `prompt_logprobs` Core 且腾空间顺序倒置** | 现有全部 Core 导出时 `prompt_logprobs=None`，无法测 NLL/逐 token logprob；而 `nvme1` 仅剩 `26 GiB`，腾空间却排在 P6.1a | ① 将「退役 4 个过时旧 Core + `core-cache` GC + **同一步同步改 `xflare_console_models.py` 与 `run-xflare-ds41.sh`**」前置至 **P6.0 第 0 步**（立释 `48.87 GiB` → `75 GiB` 可用）；② 导出与 `p36` 同 `S=56`、仅多开 `prompt_logprobs=True`（`prefill_chunk=4096`）的 **`bf16` 精度参考 Core**（因同 `S=56` 通过 `core-cache` 硬链接共享全部 40 层权重，净占盘仅 **`~0.5–1.5 GiB`**！），并在 P6.0 验证混合 MoE `prompt_logprobs` 与小段非混合参考对拍一致后，与 XTier `ppl_eval.py` 同语料/分段/窗口对标 `NLL 1.200`。 |
| **P1-1（第 4 轮最重要 P1）Engram 实际不在傲腾上运行** | `README / HANDOVER / PLAN` 误称傲腾原位只读 0 占盘，实测 Core 内置 `weights/engram-0/1-weights.safetensors`（共 `188.8 GiB` 在 `nvme1` 990 PRO 上） | ① **立即全仓修正** `README.md`、`HANDOVER.md`、`PLAN.md`、`PERF-ANALYSIS-AND-PLAN-v2.md` 全部错误表述，如实说明当前 Engram 位于 `nvme1` 共享底座；② **将「迁移/直引 Engram 至双盘傲腾 `p5800x1 / p5800x2`（各剩 ~`266 GiB`，每盘 1 份 `94.4 GiB`）」列为 P6.1a 高优评估项**——一旦打通即可永久腾出 `nvme1` 约 **`189 GiB`** 彻底根治满盘隐患，并让长文 Engram 随机读吃回傲腾超低延迟！ |
| **P1-2 ~ P1-8（第 4 轮其余 P1）** | P6.5 自相矛盾称保留全部旧 Core；`nvme1` 导出 `Core-A` 后回落 ~97% 满盘；Core-A `64K` 目标未分 P6.1a/P6.2；Core-B `256K/480K` 残留 CPU 分担假设；Recall 未绑定 `agent_bench`；退役 `phase35-s50` 去掉 13.32M KV 选项未明示；二级 KV 与 256 MiB 快照交互缺门禁 | ① 统一措辞：保留 `phase36-s56` / `phase35-u-s50` 现役主力，P6.0 第 0 步退役 4 个旧 Core，待 `Core-A` 验收后再退役 `phase35-s67`；② 新增 `nvme1` 导出后剩余水位门禁（若 Engram 迁移傲腾未先落盘，先清 `uv-cache` 5.4G 并严控导出后剩余 `≥ 10%` 或优先完成 Engram 迁移）；③ 下表**严格分阶段标注** Core-A P6.1a（`9.5–9.9K`）vs P6.2+（`10.5–11.5K`），并按不含 CPU 分担的 `A_fixed = 2.10–2.20 s` 下调 Core-B 目标（`bf16`: **`256K 12.1–12.9K` / `480K 11.3–12.0K`**；`FP8`: **`256K 13.0–14.2K` / `480K 12.2–13.6K`**）；④ Recall 目标明确绑定 P6.0 修复后的 **`agent_bench`**；⑤ 在交接文档明示退役 `phase35-s50` 将移除 13.32M 超大池及 480K `95.2 tok/s` 旧选项（契合 ~1M KV 原则）；⑥ `≥ 8` 会话交替门禁覆盖 **总上下文 > 1M 触发 Host RAM 恢复（验证 `host_hits > 0` 与恢复 TTFT）**。 |
| **第 3 轮 P0-1/2/3 & Decode/Prefill 纠偏** | 见第三轮审计报告全部条目 | 已于 v2.1 全部闭环并经第四轮审计核验通过 ✅。 |

---

## 一、真实磁盘账本（按 inode Venn 共享集合实测，严格保持 4×9100 PRO 均衡）

在 `.23` 上逐 inode 核验 `/data/fast/nvme1/xflare-env/cores/*` 共享关系与全部 NVMe 挂载点：

### 1. `/data/fast/nvme1`（990 PRO）现有 `391.46 GiB` Core 精确去重账本
- **全 7 Core 共享底座**：`199.03 GiB`（`engram-0/1-weights` `2×91.6 GiB` + `engram-scales` `5.8 GiB` + `misc` `10.2 GiB`）——留在 `/data/fast/nvme1/xflare-env/core-cache` 可被所有 v2.1 新 Core 通过硬链接 **0 额外空间复用**（无需重复拷贝 `199 GiB`！）。
- **可立即安全退役并真正释放空间的旧 Core 组（同步更新 WebUI 卡片与 `run-xflare-ds41.sh` 避免死选项）**：
  - 官方 `S=50` 整对（`phase3-ds41-s50-pre16k` + `phase35-ds41-s50-pre16k-dyn`，已被 `phase36-ds41-s56-lm64k-dyn` 全面超越）：连带 `core-cache` GC 净释 **`44.30 GiB`**（`35.69 + 4.39 + 4.22`）；
  - 无限制旧静态版（`phase3-ds41-uncensored-s50-pre16k`，保留 `phase35-ds41-uncensored-s50-pre16k-dyn`）：连带 GC 净释 **`4.39 GiB`**；
  - 旧静态 `S=67`（`phase2b-ds41-s67-fp4`，保留 `phase35-ds41-s67-dyn` 直到被 `Core-A` 替代）：连带 GC 净释 **`0.18 GiB`**；
  - **开工前立刻净释 `48.87 GiB`**（若同时清理 `uv-cache` 独占 `5.40 GiB` 共释 `54.27 GiB`）→ `/data/fast/nvme1` 可用空间由 **`26 GiB → 75–80 GiB`**，完全够导出 `Core-A`（净增 `~50 GiB`）；
  - 待 `Core-A (S=65)` 验收超越并替代 `phase35-ds41-s67-dyn` 后，退役 `phase35-ds41-s67-dyn` 再净释 **`+54.20 GiB`**，从容导出 `Core-B (128K)`！

### 2. 全盘容量与 4×9100 PRO 均衡原则

| 挂载点 / 硬件 | 总容量 | 已用 | 当前可用 | v2.1 均衡放置策略 |
|---|---:|---:|---:|---|
| `/data/fast/nvme1`（990 PRO） | `916 GiB` | `891 GiB`（98%） | `26 GiB` → **清理后 `75–80 GiB`** | 承接 `core-cache` 与新 Core（硬链接复用 `199 GiB` Engram 底座，单新 Core 仅增 `~45–52 GiB`） |
| `/data/fast/cold1..4`（4× 9100 PRO） | 各 `916 GiB` | `444 / 444 / 447 / 444 GiB`（**全 49%**） | 各 **`470–473 GiB`** | **严格 4 盘均分，绝不单盘倾斜**：`XFW1 / XFW2` 严格 4 盘 25% 条带均分；如需超出 `nvme1` 存放多个备份 Core 或二级 Disk KV，按盘均分跨 `cold1..4` |
| `/data/fast/p5800x1..2`（2× Optane） | 各 `366 GiB` | `95 / 98 GiB`（27%） | 各 `265–268 GiB` | **当前 XFlare 的 Engram 实际仍在 `nvme1` 上（未用傲腾）**；P6.1a 优先评估将两份 `94.4 GiB` Engram 通过原生机制迁回 `p5800x1 / p5800x2`（两盘均衡各放 1 份），若可行将永久腾出 `nvme1` 约 `189 GiB` 并用回傲腾低延迟随机读！ |

---

## 二、同口径基准与 Prefill 逐微秒硬件剖析（解决 P0-2）

### 1. 同口径真冷 Prefill 基线修正
- **XTier `v0.1.15` 二轮稳态真冷基线**（剔除首请求 48K 内核编译污染与 NVMe KV 缓存命中）：
  - **`64K`**：`7,708–8,024 tok/s`（首轮含编译为 `3,126–3,946`，不再拿 `3,946` 充当稳态基线）
  - **`256K`**：`9,082–9,125 tok/s`（`interleave_probe alone` 228K 实测 `8,544 tok/s`）
  - **`520K`**：`9,409–9,476 tok/s`（XTier 交接文档第 96 行）
- **当前 XFlare `p36`（`S=56`, 64K Layer-Major）真实地位**：
  - `64K`：`7,035 tok/s`（套件）/ `8,665 tok/s`（62K 独测）→ **与 XTier 基本持平（`0.90×–1.08×`）**
  - `256K / 480K`：`7,090 / 7,133 tok/s` → **约为 XTier 真冷稳态的 `75%–78%`**

### 2. 实测阶梯缩放方程与瓶颈拆解（`phase36-ds41-s56-lm64k-dyn`）
实测 `16K / 32K / 48K / 64K` 纯冷 TTFT：`4.053 / 5.208 / 5.910 / 7.119 s`，线性拟合（`R² = 0.997`）：
$$T_{\text{chunk}}(N) = A_{\text{fixed}} + B_{\text{per\_tok}} \cdot N \approx \mathbf{2.97\text{ s}} + \mathbf{67.0\text{ }\mu\text{s/tok}} \times N$$

1. **固定冷专家流式项 `A_fixed = 2.97 s`**：
   - 本机实测 PCIe 5.0 硬件 Copy Engine DMA（`300.8 MB` = 16 专家）：Node 0 `5.23 ms (57.51 GB/s)`、Socket-0 交织 `5.25 ms (57.31 GB/s)`、**全 8 NUMA 交织 `0xFF` `5.25 ms (57.33 GB/s)`**。
   - `20` 层 × `20` 瓦片（`S=64`）纯 DMA 仅 **`2.10 s`**；多出的 `~0.87 s` 来自 `StageDmaEngine` CPU 实时重排与 DMA 争抢 Socket-0 控制器。
   - 改为 **零重排原生 `b12x` 宿主布局（`XFW2`，须满足逐位一致门禁）** 后，CPU 重排归零，`A_fixed` 稳降至 **`~2.10–2.20 s`**（若后期 P6.4b 叠加 CPU-Share 可再降 `~0.3–0.4 s` 至 `~1.80 s`，收益 ~5%，放最后做）。
2. **线性每 token 计算项 `B_per_tok = 67.0 µs/tok`（`64K` 占 `4.15 s`）**：
   - **安全无精度风险路径（保留 `bf16 MLA`）**：开启 `--autotune-effort default` + 每层单次预量化 MXFP8 激活复用至全部瓦片 + `SUB_CHUNK_TOKENS` 从 `4096 → 8192` → 预期 `B_per_tok` 降至 **`55–60 µs/tok`**；
   - **仅在通过 P6.0 精度门禁（`ΔNLL ≤ 0.005`）后启用 `FP8 MLA`（`mla_compute_mode="auto"`）**：预期 `B_per_tok` 进一步降至 **`48–52 µs/tok`**。
3. **超块放大（`64K → 128K`，`prefill_capacities(131072)` 共 15 张图）**：
   - **显存互斥说明**：`128K` 单 `res_all` 即占 `5.0 GiB`（峰值激活 ~`6.5 GiB`），无法与 `S=65` 同驻；因此明确分为两套独立配置：
     - **`Core-A（极致 Decode 平衡型：S=64–65 + 64K Layer-Major + 1.05M VRAM KV + 16 GiB Host KV）`**
     - **`Core-B（极致 Prefill 超块型：S=60–62 + 128K Layer-Major + 1.05M VRAM KV + 16 GiB Host KV）`**

---

## 三、Decode（`c=1` 与 `c=4`）实测纠偏与真实提速拆解

### 1. 修正后的分并发步时与 CPU 内部拆解
- **`c=1` 单流实测基数**（剔除 `c=4` 混测，取短独测 `24.87 ms` 与 `c=1 99.3 tok/s ÷ 2.37 ≈ 23.9 ms`）：
  - **① CPU 冷专家执行**：`~12.0 ms/步`（`40 × 300.1 µs`）。根据本项目 `t03-t04-cpu-20261205.json` 实测分解，CPU 并非受限于 DDR5 上限，而是由三部分组成：
    - **每层固定调度/栅栏开销**：`41.5–44.6 µs × 40 ≈ 1.7–1.8 ms/步`（**此前被忽略的新提速点！** 优化跨路两段栅栏、减少原子自旋与线程池唤醒抖动，目标压至 `~20–25 µs/层`，省 **`0.7–1.0 ms/步`**）；
    - **每专家访存边际**：`25.6–25.8 µs/专家`（实测边际带宽 **`728.6–734.0 GB/s`**！）；
    - **每条路由计算**：`4.1–4.9 µs/路由`；
    - **L3 预装效率问题**：`T0.4` 实测 `l3_exec_K6_R12 = 190 µs`（高于分解估算 `126 µs`，未达 v0.4 `≤ 95 µs` 门禁），需在 P6.1 专项排查缓存行驱逐与预取步幅。
  - **② GPU 层间固定计算**：`~9.1–10.4 ms/步`（`40 × 227–260 µs`，此前全部 `--autotune-effort off --mla-compute-mode bf16`）→ 真机 Autotune 预计省 `0.5–1.0 ms`，若 FP8 MLA 过精度门禁可再省 `0.8–1.4 ms`（合计 **`0.5–2.4 ms/步`**）。
  - **③ DSpark 步间开销**：`~3.8–4.5 ms/步`。实测 `draft_steps / draft_rounds = 7035 / 2690 ≈ 2.61`、`verification_drafts / verification_rounds ≈ 2.10`，说明**置信度截断已经生效**！把上限从 7 调至 5 仅省 **`≤ 0.3–0.5 ms/步`**，真正优化点在于单次草稿前向的 Autotune 与核开销压缩。
- **热槽增量与命中率修正**：
  - 通过收回 `6.3 GiB` 显存（`snapshot_budget: 4 GiB → 256 MiB` 省 `3.84 GiB` + `VRAM KV: 3.50M → 1.05M` 省 `1.95 GiB` + `reserve: 1.0 → 0.5 GiB` 省 `0.50 GiB`），`Core-A` 热槽由 `S=56 → S=64–65`。
  - 参照 `S=67` 动态实测命中 `65.6%`，将 `S=65` 命中率保守定为 **`64%–67%`**，在 `c=1` 基数 `12.0 ms` 上节省 **`2.4–3.0 ms/步`**（在 `c=4` 基数上按冷专家减少比例换算，同步结合 `S=67` 实测 `167.2 tok/s`）。
- **合并后 `c=1` 步时严谨推算**：
  - `24.87 ms` − CPU 热槽命中 (`2.4–3.0`) − CPU 固定开销/L3 整治 (`0.7–1.0`) − GPU Autotune/MLA (`0.5–2.4`) − 步间 (`0.3–0.5`) = **`18.0–21.0 ms/步`**；
  - 配合 `p36` 实测接受长度 `2.37–2.60`（不含 Recall）→ **`110–135 tok/s`**（稳态区间）；
  - `c=4` 以 `S=67` 实测 `167.2 tok/s` 为锚点，叠加 CPU 固定开销 −1 ms + Autotune/MLA + 更快动态换槽收敛 → **`175–200 tok/s`**（不含 Recall）。

---

## 四、v2.1 分配置性能目标总表（每个数字严格绑定具体 Core 与 MLA 精度条件）

| 场景 / 指标 | XTier `v0.1.15`<br>（二轮稳态真冷） | 当前 XFlare `v1.1`<br>（`p36 S=56` / `p35 S=67`） | **v2.1 `Core-A`（Decode 主力）**<br>`S=65 + 64K + 1.05M VRAM KV + 16G Host KV` | **v2.1 `Core-B`（Prefill 主力）**<br>`S=60–62 + 128K + 1.05M VRAM KV + 16G Host KV` |
|---|---:|---:|---:|---:|
| **精度门禁（固定三语料）** | `NLL 1.200`<br>（PPL ≈ `3.32`） | 待 P6.0 实测建档 | **`ΔNLL ≤ 0.005`（相对官方/bf16 基线）** + 3/3 NIAH | **`ΔNLL ≤ 0.005`** + 3/3 NIAH |
| **VRAM KV / 二级 Host KV** | `1.05M` / `100G NVMe` | `3.50M` / `无` | **`1.05M` VRAM + `16 GiB (18M)` Host RAM KV** | **`1.05M` VRAM + `16 GiB (18M)` Host RAM KV** |
| **`c=1` 单流 Decode（不含 Recall，≥5 轮均）** | `121.8`（含 Recall） | `99.3` / `107.6` | **`110–135 tok/s`**（`18–21 ms/步`） | `105–128 tok/s` |
| **`c=4` 4 并发 Decode（不含 Recall，≥5 轮均）** | `159.8` | `154.0` / `167.2` | **`175–200 tok/s`**（超 XTier **`+10%–25%`**） | `165–190 tok/s` |
| **`c=1 / c=4` Decode（P6.4a 含无损 Recall，以 `agent_bench` 实测为准）** | `agent 167–191` / `speed4 255` | — | **`145–175 / 210–245 tok/s`**（Coding/Agent，`agent_bench` 实测） | `140–168 / 200–235 tok/s` |
| **`64K` 真冷 Prefill（P6.1a `XFW1` 阶段）** | `7,708–8,024` | `7,035`（独测 `8,665`） | **`9,500–9,900 tok/s`（`bf16`）** | — |
| **`64K` 真冷 Prefill（P6.2 `XFW2` 之后 · `bf16` / `FP8 MLA`）** | **`7,708–8,024`** | `7,035`（独测 `8,665`） | **`10,500–11,500` / `11,500–12,500 tok/s`**<br>（超 XTier **`1.35×–1.55×`**） | `10,200–11,200` / `11,200–12,200 tok/s` |
| **`256K` 真冷 Prefill（P6.3 不含 CPU 分担 · `bf16` / `FP8 MLA`）** | **`9,082–9,125`** | `7,090 tok/s` | `10,000–11,000` / `11,000–12,000 tok/s` | **`12,100–12,900` / `13,000–14,200 tok/s`**<br>（超 XTier **`1.33×–1.56×`**） |
| **`480K` 真冷 Prefill（P6.3 不含 CPU 分担 · `bf16` / `FP8 MLA`）** | **`9,409–9,476`** | `7,133 tok/s` | `9,500–10,500` / `10,500–11,500 tok/s` | **`11,300–12,000` / `12,200–13,600 tok/s`**<br>（超 XTier **`1.20×–1.44×`**） |
| **多会话续轮 TTFT（≤1M / >1M 走 Host KV）** | `2.24–3.55 s` | `0.43–0.80 s`（超 3.5M 掉冷预填） | **`0.4–0.8 s`（≤1M VRAM） / `~1.0–2.5 s`（>1M Host RAM 恢复，绝不退回 69 s 冷预填）** | 同左 |
| **Prefill 期间 Decode 停顿（`interleave_probe`）** | `5.139 s`（228K） | 待 P6.0 补测 | **P6.0 实测基线并纳入 P6.5 门禁** | 同左 |

---

## 五、修订后的六阶段施工顺序（完全采纳审计第六节建议）

> 每阶段独立验收通过才进入下一阶段；批准后恢复**每半小时定时进度汇报**。

### 阶段 P6.0：清理旧核腾盘 + 精度参考 Core + 测量补课与硬基线封板（约 `2.0 h` · **必须最先做**）
0. **【第 0 步，解决 P0-A】安全退役 4 个旧 Core + `core-cache` GC + 同步改 WebUI/脚本**：
   - 删除 `phase3-ds41-s50-pre16k`、`phase35-ds41-s50-pre16k-dyn`、`phase3-ds41-uncensored-s50-pre16k`、`phase2b-ds41-s67-fp4` 并对 `core-cache` 做孤立 inode GC（实测净释 **`48.87 GiB`**，`/data/fast/nvme1` 升至 **`75 GiB` 可用**；`phase36-s56` / `phase35-s67` / `phase35-u-s50` 保持可用）；
   - **同一步同步更新** `deploy/xflare_console_models.py`（移除 4 个退役选项）、`/data/fast/workspaces/qwen-runtime/xflare_console_models.py` 与 `scripts/run-xflare-ds41.sh` 回退链，并重启 `qwen-webui.service` 验证零死选项。
1. **精度参考 Core 与基线封板（解决 P0-3 & P0-A）**：
   - 在 `t06a_sm120_tp1_spike.py` 暴露 `--prompt-logprobs` 选项，导出与 `p36` 同 `S=56`（`prefill_chunk=4096`、`bf16 MLA`）的轻量精度参考 Core（因同 `S=56` 硬链接共享 `47 GiB` 权重与 `199 GiB` 底座，净增仅 **`~0.5–1.5 GiB`**！）；
   - 先用小段语料将混合 MoE `prompt_logprobs` 与非混合参考对拍校验输出正确性，再编写 `tools/p60_precision_eval.py`，在 XTier `ppl_eval.py` 相同三语料（`md-corpus.txt`、`dsh-corpus-all.txt`、`qwen38-flash-next-opt-20260923.md`，相同 `--segments 6 --tokens 4096` 窗口）上建立 XFlare `bf16 MLA` 的 **NLL/PPL + 逐 token top-5 logprob** 基线，与 XTier `NLL 1.200` 同口径对标。
2. **补测当前默认 `p36` 的 `interleave_probe`（解决 P1-1）**：实测 `p36` 在 `64K` 和 `228K` 预填注入期间并发 Decode 的最大等待停顿与 chunk/s 衰减。
3. **升级长时 Decode 稳定压测（解决 R0/R1 噪声）**：编写固定提示集 `≥ 5 轮 × 1–2K tok` 测速器，输出 `c=1` 与 `c=4` 的**均值 ± 95% 置信区间 + 接受长度 + 步时三段分栏**。
4. **同口径补测 XTier 稳态基线（解决 P0-2）**：补跑 XTier 二轮稳态真冷 `64K / 256K` 及修复 `--tokenizer/--lsglang` 参数的 `agent_bench`（只读测试，不改 XTier）。

### 阶段 P6.1a：低风险收益确定项 + Engram 迁回傲腾评估（约 `2.5 h` · **可完全回退**）
1. **【高优评估，解决 P1-1 & 水位隐患】Engram 迁回双盘傲腾（`p5800x1 / p5800x2`）**：验证 Helios external extent / 非符号链接机制将 `engram-0/1-weights`（各 `94.4 GiB`）落到两块傲腾上；若可行，`/data/fast/nvme1` 将永久净释 **`~189 GiB`**（彻底消除 97% 水位风险）并吃回傲腾低延迟随机读！若上游限制不可外置，则清 `uv-cache`（`5.4 GiB`）并严守 `nvme1` 导出后剩余 `≥ 10%` 门禁。
2. **先接入 Helios 原生二级 Host KV 缓存（解决 P1-2 & P1-8）**：在 `crates/xflare-runtime` 暴露 `--host-kv-gib 16`（DDR5 约 `18M` KV tokens，启动后 `MemAvailable ≈ 68 GiB >> 35 GiB` 红线，不占 9100 PRO）。
3. **显存瘦身 + 联合多会话恢复门禁（解决 P1-3 & P1-8）**：开放 `--snapshot-budget-mib 256`、`--reserve-mib 512`，验证 **`≥ 8` 会话交替且总活跃上下文 `> 1M` 触发 Host KV 恢复** 场景下的命中率、`host_hits > 0` 与恢复 TTFT。
4. **CPU 固定开销与 L3 预装整治（解决 T0.3/T0.4 缺口）**：剖析并压缩 `xflare-cpu` 每层 `44 µs` 固定开销至 `≤ 25 µs`、排查 `l3_exec_K6_R12 = 190 µs` 缓存驱逐根因；同时调优 `max_swaps=8` 与热槽换入阈值。
5. **开启 SM120 真机 `--autotune-effort default`**：导出 **`Core-A`（`S=65 + 64K + bf16 MLA`）** 并跑 P6.0 全套 5 轮 Decode + `interleave_probe` + 精度验收（P6.1a 阶段 `64K` 预填预期 `9.5–9.9K tok/s`，`c=1/c=4` 即刻大涨）。

### 阶段 P6.1b：FP8 MLA 精度门控实验（约 `1.0 h` · **严格依赖 P6.0 精度基线**）
1. 以 `--mla-compute-mode auto` 导出对比 Core，在 P6.0 固定三语料上运行 NLL/PPL + top-5 logprob KL + 480K NIAH 门禁；
2. **硬门禁**：若 **`ΔNLL ≤ 0.005` 且 3/3 NIAH 全过且 KL 无异常** 则保留并收获额外提速；**否则立即锁定 `bf16 MLA` 绝不妥协！**

### 阶段 P6.2：零重排原生 `b12x` 宿主布局（`XFW2`）与全 8-NUMA 直连硬件 DMA（约 `3.0 h`）
1. 实现 `XFW2` 4×9100 PRO 条带布局与 `xflare-cpu` 直读 AVX-512 VBMI 内核；
2. **严格精度与速度双门禁**：相对 `XFW1` 要求**逐位一致 / T0.3 同级误差（`≤ 1e-6`）** 且 CPU 解码带宽下降 `≤ 2%`；`StageDmaEngine` 单瓦片耗时从 `~7.0 ms` 压至 `≤ 5.30 ms`（57.3 GB/s 全 8-NUMA 直连 DMA，动态换槽 CPU 开销 `364 µs → < 10 µs`）；若 `XFW2` 解码带宽下降超 2%，则回退保留 `XFW1` 仅升级 `0xFF` 双缓冲。

### 阶段 P6.3：每层单次预量化 MXFP8 + `128K` Layer-Major 超块（`Core-B`，约 `2.5 h`）
1. 在 `layer_major.py` 中实现每层 `L0..L19` 激活一次性预量化 MXFP8 复用至全部瓦片 + `SUB_CHUNK_TOKENS = 8192`；
2. 导出 **`Core-B`（`S=60–62 + 128K Layer-Major`）**（在 `Core-A` 验收替换 `phase35-ds41-s67-dyn` 并连带 GC 再释 `+54.20 GiB` 后导出至 `/data/fast/nvme1`，仍复用 `199 GiB` Engram 底座且保持 4×9100 PRO 均衡），验证 `64K / 256K / 480K` 真冷预填、`3/3 NIAH`、`1.05M VRAM KV + 16G Host KV` 及 `interleave_probe`。

### 阶段 P6.4（可选增强）：纯 Rust 无损上下文 Recall + Prefill CPU-Share（约 `2.5 h`）
1. **P6.4a（高收益）**：纯 Rust 无损 N-gram 上下文 Recall 草稿嫁接（严格由目标模型逐 token 精确验证，保证输出分布与官方 100% 一致），**严格以 P6.0 修复后的 `agent_bench` 作为验收指标**（`decode_speed` 无法反映 Recall 收益）；
2. **P6.4b（低收益放最后）**：评估 64 核 Prefill CPU-Share（预计额外省 `0.3–0.4 s` / ~5%），仅在净收益 `> 4%` 且零精度偏差时合入。

### 阶段 P6.5：双版上线（官方 + 无限制版）、WebUI 集成与终极验收（约 `1.5 h`）
1. 保持 `/data/fast/nvme1` 上精简后的现役 Core（`phase36-s56`、`phase35-u-s50` 及新导出的 v2.2 官方/无限制 `Core-A` / `Core-B`，旧的 4 个过时 Core 已在 P6.0 第 0 步干净退役、`phase35-s67` 在 `Core-A` 达标后退役），在 WebUI 卡片置顶 v2.2 默认项，通过 `p5_webui_verify.py`（`:8090` + `:8000` + `SIGKILL` 零残留）全绿验收，同步更新交接文档与 GitHub。
