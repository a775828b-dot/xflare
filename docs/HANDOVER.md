# XFlare 工程开发交接（2026-12-05 v2.2 生产全闭环交付版）

> **当前状态**：**v1.0/v1.1（Phase 0 → Phase 5 + ABI v5/v6）与 v2.2（Phase 6 P6.0 → P6.5）已全部实机验收通过并上线交付**！涵盖三语料 `53,235` token 高精度门禁、双傲腾 P5800X Engram 原位只读绑定、Helios 原生 Host-RAM 二级 KV 卸载与 NUMA-0 根因治理、`XFW2` 科学 No-Go 验证、单次预量化 MXFP8（`22× → 1×`）+ 跨层 `99.9%` 硬件 DMA 预读、`64K`（Core-A v2）/`128K`（Core-B）Layer-Major 超块、纯 Rust `xflare-cpu` 四项热路径优化（`c=4` 均值 **`183.94 tok/s`**、峰值 **`191.83 tok/s`**、GPU 命中 **`70.6%`** `0` 中断）、无限制版 v2 Core 以及 WebUI（`:8090`）+ `:8000` Usage Proxy 双卡全链路实机联调。  
> **GitHub 公开仓库**：`https://github.com/a775828b-dot/xflare`（本地镜像 `D:\claude_a\xflare`、服务器工作区 `/data/fast/workspaces/xflare`，三端同步一致）。  
> **严格隔离声明**：`/data/fast/workspaces/xtier`（`git status` 100% clean）、`/data/fast/workspaces/xtier-dev/env` 及上游 `hyperflare-inference` / `hyperflare-recipes` **零修改**；4× Samsung 9100 PRO 严格保持 **`49% / 49% / 49% / 49%`** 均衡；`HugePages_Total == 0`。

---

## 零、一页速览：关键路径、默认配置与红线规范

| 项目 | 位置 / 实测值 |
|---|---|
| **服务器代码仓库** | `/data/fast/workspaces/xflare`（与 `origin/main` 同步） |
| **独立工具链与 Core 根目录** | `/data/fast/nvme1/xflare-env`（CUDA 13.2.86 + Rust 1.94 + `uv` venv + `core-cache` 硬链接去重；**剩余 `205 GiB`**，容纳全部 4 套现役 Core） |
| **纯 Rust 生产二进制** | `/data/fast/nvme1/xflare-env/target/release/xflare-serve`（零运行期 Python、零 fork 上游 Helios，含 P6.4 四项 CPU 热路径优化与 `MPOL_INTERLEAVE 0xFE`） |
| **四盘条带化专家池（`XFW1`）** | `/data/fast/cold{1..4}/xflare-pools/DeepSeek-V4.1-Flash-1017/`（`268.95 GiB`，**官方与无限制版 100% 共用**，4×9100 PRO 严格 `49%` 均衡） |
| **双盘傲腾 Engram 表（原位只读）** | `/data/fast/p5800x1/xflare-engram/engram-0-weights.safetensors`（`98.3 GB`，52%）与 `/data/fast/p5800x2/xflare-engram/engram-1-weights.safetensors`（`98.3 GB`，53%）；通过 `scripts/bind-engram-optane.sh` 只读 bind-mount 至每个 Core，永久腾出 `nvme1` **`183.17 GiB`** |
| **生产启动封装脚本** | `/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh`（默认 `v2-core-a-s60-lm64k-auto-p63`、`HOT_SLOTS=60`、`DYN_SWAPS=6`、`PRESTASH_K=6`、`HOST_KV_GIB=8`、`ENGRAM_WORKERS=0`、自动检查傲腾绑定、`drop_caches=3`、`ulimit -c 0`） |
| **WebUI 启动台私有插件** | `/data/fast/workspaces/qwen-runtime/xflare_console_models.py`（两行 fail-safe 接入 `xtier_launcher.py`，原文件备份于 `xtier_launcher.py.bak-before-xflare-20261205`） |
| **WebUI 卡片与端口** | `XFLARE-DS41`（`order=28`，默认 `v2-core-a-s60-lm64k-auto-p63`，下拉可选 `v2-core-b-s52-lm128k-auto-p63` 与 `phase36-s56-lm64k-dyn`）与 `XFLARE-DS41-U`（`order=29`，默认 `v2-core-a-uncensored-s60-lm64k-auto-p63`），端口 `:39504`，对外模型名 `DeepSeek-V4.1-Flash-1017`，接入 `:8000` Usage Proxy、`xtier-dev.scope` |
| **内存与故障安全策略** | **严禁设置静态 `nr_hugepages`**（`HugePages_Total == 0`）；统一使用 `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE`（100% 2 MiB THP），停机 / `kill -9` 后 3–6 秒内释放至 `GPU = 2 MiB`、`MemAvailable ≈ 369 GiB` |

### 六条不可突破的工程与运维红线
1. **绝不修改 `/data/fast/workspaces/xtier` 或 `/data/fast/workspaces/xtier-dev/env`**（WebUI 仅通过私有插件接入）。
2. **绝不向无 DRAM 缓存的 HP FX700 写大文件**（`/`、`/data/fast/ds41`、`/data/video`）；**4× Samsung 9100 PRO（`cold1..4`）必须保持均衡（当前全盘 49%）**。
3. **Ignition 离线导出前必须 `unset PYTORCH_CUDA_ALLOC_CONF` 且先执行 `scripts/bind-engram-optane.sh --preseed-cache`**，导出完成后立即执行 `--bind <CORE> && --gc-cache`（避免 `nvme1` 被 183 GiB Engram 副本占满）。
4. **删除任何 Core 目录前，必须先 `sudo -n umount` 其 `weights/engram-{0,1}-weights.safetensors` 只读绑定**（防止误操作傲腾源盘或 `EBUSY`）。
5. **Helios Host-RAM 二级 KV 严禁在本机超过 `--host-kv-gib 8.0`**：上游 `cuMemCreate(HOST_NUMA=0)` 硬锁 Node 0（物理总量 `48.01 GiB`），配合 `XFW1` Node-0 分片（`33.75 GiB`）与 `MPOL_INTERLEAVE 0xFE`，`8.0 GiB` 是精确标定值（保留 `4.64 GiB` Node-0 余量，避免 `kswapd0` 抖动）。
6. **严禁将内网主机 IP 或凭据写入任何代码、脚本或文档仓库**。

---

## 一、v2.2 完整工程里程碑（Phase 6 · P6.0 → P6.5）

| 阶段 | 核心交付与科学决策 | 关键实测结果（证据存档于 `bench/results/`） |
|---|---|---|
| **P6.0** | 退役 5 个过时旧 Core（释放 `103.4 GiB`）；建立三语料 `53,235` token 高精度 NLL 基线；补齐 `p36` 长时 CI / `interleave_probe` 与 XTier 稳态 `agent_bench` | `bf16` MLA **`NLL = 1.19944`（PPL `3.3182`）** 优于 XTier `1.19957`；`p36` `c=1 97.46 / c=4 178.70`；XTier 稳态 `agent_bench` `128K 7,423 / 256K 8,598 tok/s`、缓存 TTFT 中位 `1.80s` |
| **P6.1a** | `bind-engram-optane.sh` 双傲腾 Engram 直挂；接入 Helios Host-RAM 二级 KV；定位并根治 Node-0 `48 GiB` 耗尽回归（`MPOL_INTERLEAVE 0xFE` + `--host-kv-gib 8.0` + 默认 `--engram-workers`） | 永久释放 `nvme1` **`183.17 GiB`**；**11 会话 `4.65M` tok（超显存池 45%）实现 `11/11` Host KV 命中（>95%）**，回访 TTFT **`0.457 s`**（较冷预填快 `131×`）；`max_cpu` 降 `25×`（`66.1 ms → 2.6 ms`） |
| **P6.1b** | `FP8 MLA (auto)` 三语料 `53,235` token 高精度门禁验收 | `auto` **`NLL = 1.19982`（PPL `3.3195`）**，`ΔNLL = +0.000381`（比 `0.005` 门禁严格 **13×**，`kl_mean = 0.00901`）；正式全线采用 `auto` |
| **P6.2** | `bench_p62_xfw2.rs` 原位布局 Go/No-Go 实测 | 门禁 1 数值 `0.000e0`（PASS）、门禁 3 直连 DMA `56.91 GB/s`（PASS），**门禁 2（8-NUMA Decode 带宽）FAIL**：`XFW2` `25.1 GB/s` vs `XFW1` `491.7 GB/s`（`b12x` 4K/16K 步长破坏 Zen 4 预取）。**科学放弃 `XFW2`，保留 `XFW1`（零增盘）** |
| **P6.3** | SM120 融合核 `hybrid_quantize_bf16_to_mxfp8`（每层量化 `22× → 1×`，零额外显存别名）+ 跨层 `L+1/L0` 预读 + 导出 `Core-A v2 (64K)` 与 `Core-B (128K)` | 单次量化 **`0 / 20,971,520` 比特差异**（`64K` `0.893 ms / 1,139 GB/s`）；DMA 预读命中 **`99.9%`**；`Core-A v2` `agent_bench 256k` **`8,172.2 tok/s`**（3/3 NIAH PASS、`interleave 64K` `10.90s`）；`Core-B 128K` `480K` 达 **`8,278.4 tok/s`（`62.58s`，省 `7.36s`）**（4/4 NIAH PASS、`71,396` 次换槽 `0` 中断） |
| **P6.4** | 6 组运行超参正交 A/B + `crates/xflare-cpu/src/lib.rs` 四项纯 Rust 热路径优化（`M=1 R=4`、`M=5 R=2`、权重均衡 32 行静态切分消伪共享、O(R) 零排序分组、后置遥测） | A/B 锁定 `--prestash-k 6`（`c=1 +6.0%`）、`--dyn-swaps 6`（双优）、保持默认 `mtp=7`；CPU 核优化单元对拍 `rel_l2 = 3.6e-6`，`avg_cpu` 降 **`-16.8%`（`526→438 µs`）**、`p50` 降 **`-32.1%`（`365→248 µs`）**、`prep` 降 `3.75×`；**5×1024 Decode CI 实测 `c=4` 均 `183.94 tok/s`（R0 `191.83` / R4 `190.34`，超 XTier `159.8` `+15.1%`），`c=1` 均 `96.90`（代码 `97–135.7`），GPU 命中 `70.6%`（`23,676` 次换槽 `0` 中断）** |
| **P6.5** | 无限制版 v2 Core 导出与验证 + WebUI `:8090` / `:8000` 全链路联调 + 文档与三端同步 | 无限制版 v2 `3.17M` 显存 + `8G` Host KV、64K NIAH PASS（缓存 TTFT `0.435s`）、`c=4` 均 **`183.48 tok/s`**（峰 `186.05`）、GPU 命中 `70.1%`、`p50` CPU `224.9 µs`；WebUI 启动官方（`45.64s`）+ 热切无限制（`52.16s`）+ `:8000` 双路 `PASS`；停机 `6.44s` 全清零（`GPU=2 MiB`、`HugePages=0`、`MemAvailable=369.37 GiB`、`xtier` 零改动） |

---

## 二、现役 4 套生产 Core 清单（`/data/fast/nvme1/xflare-env/cores/`，`nvme1` 剩余 `205 GiB`）

| Core 目录 | WebUI 选项键 | 定位与规格 | 核心实测 |
|---|---|---|---|
| **`v2-core-a-s60-lm64k-auto-p63`** | `v2-core-a-s60-lm64k-auto-p63`（**官方默认旗舰**） | `S=60` · 64K LM · 单次 MXFP8 · FP8 MLA · **`3.16M` 显存 + `8G` Host KV** | **5×1024 `c=4 183.94`（峰 `191.83`）** · `c=1 96.90`（代码 `97–135.7`）· 命中 **`70.6%`**（`0` 中断）· `256k agent` **`8,172 tok/s`** · 3/3 NIAH PASS |
| **`v2-core-b-s52-lm128k-auto-p63`** | `v2-core-b-s52-lm128k-auto-p63`（官方超长预填） | `S=52` · **128K LM** · 单次 MXFP8 · FP8 MLA · **`2.65M` 显存 + `8G` Host KV** | **`480K` 冷预填 `8,278 tok/s`（`62.6s`）** · **4/4 NIAH PASS** · `71,396` 次换槽 `0` 中断 |
| **`phase36-ds41-s56-lm64k-dyn`** | `phase36-s56-lm64k-dyn`（`bf16` 回退） | `S=56` · 64K LM · 纯 `bf16` MLA (`NLL 1.19944`) · `3.50M` 显存 KV | `c=4 178.70` · `c=1 97.46` · 3/3 NIAH PASS |
| **`v2-core-a-uncensored-s60-lm64k-auto-p63`** | `v2-core-a-uncensored-s60-lm64k-auto-p63`（**无限制默认**） | `S=60` · 64K LM · 单次 MXFP8 · FP8 MLA · **`3.17M` 显存 + `8G` Host KV** | **`c=4 183.48`（峰 `186.05`）** · 命中 `70.1%` · `p50` CPU `224.9 µs` · 64K NIAH PASS（缓存 TTFT `0.435s`） |

---

## 三、日常运维、验收与应急回滚命令速查

### 1. WebUI `:8090` + `:8000` 全链路回归验收
```bash
export XDG_RUNTIME_DIR=/run/user/$(id -u)
python3 -u /data/fast/workspaces/xflare/tools/p5_webui_verify.py
```

### 2. 纯 Rust 引擎测试与重编
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo test --release -p xflare-cpu --manifest-path /data/fast/workspaces/xflare/Cargo.toml
cargo build --release --manifest-path /data/fast/workspaces/xflare/crates/xflare-runtime/Cargo.toml
```

### 3. 更新 WebUI 卡片 / 应急一键回滚隐藏 XFlare
```bash
# 更新卡片
cp /data/fast/workspaces/xflare/deploy/xflare_console_models.py /data/fast/workspaces/qwen-runtime/xflare_console_models.py
systemctl --user restart qwen-webui.service

# 应急一键回滚（彻底隐藏 XFlare 卡片，恢复原始启动台）
cp /data/fast/workspaces/qwen-runtime/xtier_launcher.py.bak-before-xflare-20261205 /data/fast/workspaces/qwen-runtime/xtier_launcher.py
systemctl --user restart qwen-webui.service
```

> **运维副作用说明**：`scripts/run-xflare-ds41.sh` 启动前会执行 `sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'` 以保障 `268.95 GiB` `XFW1` 100% 命中 2 MiB THP。该操作会清空宿主机 Linux 页缓存，在单机单模型互斥部署下安全可控。
