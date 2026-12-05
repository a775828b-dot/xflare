# XFlare 工程开发交接（2026-12-05 v1.1 · 方案 C 终极生产交付版）

> **当前状态**：**Phase 0 → Phase 5 + Phase 3.5 零同步异步 DMA 动态热槽（ABI v5）+ Phase 3.6 方案 C 真 Layer-Major 64K 超块预填与硬件 Copy Engine DMA（ABI v6）全部开发、实机验收与 WebUI/`:8000` 联调已完成并上线交付**。  
> **GitHub 公开仓库**：`https://github.com/a775828b-dot/xflare`（本地镜像 `D:\claude_a\xflare`、服务器工作区 `/data/fast/workspaces/xflare`）。  
> **严格隔离声明**：`/data/fast/workspaces/xtier`（`git status` 100% clean）、`/data/fast/workspaces/xtier-dev/env` 及上游 `hyperflare-inference` / `hyperflare-recipes` **零修改**。

---

## 零、一页速览：关键路径、默认配置与红线规范

| 项目 | 位置 / 实测值 |
|---|---|
| **代码仓库（`.23`）** | `/data/fast/workspaces/xflare` |
| **独立工具链与 Core 根目录** | `/data/fast/nvme1/xflare-env`（CUDA 13.2.86 + Rust 1.94 + `uv` venv + `core-cache` 硬链接去重） |
| **纯 Rust 生产二进制** | `/data/fast/nvme1/xflare-env/target/release/xflare-serve`（零运行期 Python、零 fork 上游 Helios） |
| **四盘条带化专家池（`XFW1`）** | `/data/fast/cold{1..4}/xflare-pools/DeepSeek-V4.1-Flash-1017/`（`268.95 GiB`，**官方与无限制版 100% 共用**） |
| **2× 傲腾 Engram 表** | `/data/fast/p5800x{1..2}`（`188.8 GiB` 原位只读挂载，0 额外占盘） |
| **生产启动封装脚本** | `/data/fast/workspaces/xflare/scripts/run-xflare-ds41.sh`（自动 `drop_caches=3`、`ulimit -c 0`、挂载检查） |
| **WebUI 启动台私有插件** | `/data/fast/workspaces/qwen-runtime/xflare_console_models.py`（两行 fail-safe 接入 `xtier_launcher.py`，原文件备份于 `xtier_launcher.py.bak-before-xflare-20261205`） |
| **WebUI 卡片与端口** | `XFLARE-DS41`（`order=28`）与 `XFLARE-DS41-U`（`order=29`），端口 `:39504`，模型名 `DeepSeek-V4.1-Flash-1017`，接入 `:8000` Usage Proxy、`xtier-dev.scope` |
| **内存与故障安全策略** | **严禁设置静态 `nr_hugepages`**；统一使用 `drop_caches=3 + MADV_HUGEPAGE + MADV_POPULATE_WRITE`（100% 2 MiB THP，`HugePages_Total=0`，`SIGKILL` 后 `3.29 s` 零残留回收） |

### 四条不可突破的工程红线
1. **绝不修改 `/data/fast/workspaces/xtier` 或 `/data/fast/workspaces/xtier-dev/env`**：WebUI 接入完全通过独立插件 `qwen-runtime/xflare_console_models.py` 完成，随时可删两行还原。
2. **绝不向无 DRAM 缓存的 HP FX700 写大文件**（`/`、`/data/fast/ds41`、`/data/video`）：工具链与 Core 放 `/data/fast/nvme1`（990 PRO），大权重池放 `/data/fast/cold1..4`（9100 PRO）。
3. **Ignition 离线导出前必须 `unset PYTORCH_CUDA_ALLOC_CONF`**：否则 `expandable_segments:True` 会导致静态 CUDA Graph 导出失败。
4. **任何修改图内算子 / ABI 时必须更新 `deepseek41.py` 的 `identity_payload`**：`ForwardCache` 按 `identity_payload` 哈希复用已编译 forward；已内置 `dynamic_hot_swap` 与 `xflare_dispatch_abi` 字段防止跨 ABI 缓存污染。

---

## 一、核心架构与 Phase 3.5 关键技术突破

### 1. 编译期 / 运行期彻底解耦
- **编译期（Python `Ignition` + `b12x`）**：`python/xflare_recipes/deepseek41.py` 与 `hybrid_moe.py` 在标准 SM120 `b12x` 路径上解锁 `world_size=1`，通过 `PreparedRoutedExperts.__new__` 钩子无侵入挂载 `HybridLayerExperts`，将 108 张 SM120 静态图（含 `decode1/2/4`、打包投机验证 `W=1..8`、`128..16384` 双缓冲预填图）与 `csrc/hybrid_moe/xflare_hybrid_ops.cu` cubin 打包为自包含 Core。
- **运行期（100% 纯 Rust `xflare-serve`）**：
  - `crates/xflare-runtime`：零 fork 挂载上游 `Helios` 运行时，映射 `8 MiB` Node-0 Mapped-Host 无锁信箱（`xflare_mailbox`）与 `573.75 MiB` Phase 3 双缓冲中转板（`xflare_stage_slab`），并输出兼容 `xtier/console/core.py` 的 6 阶段启动与实时遥测日志。
  - `crates/xflare-cpu`：8-NUMA 64 物理核（`8/NUMA`，零 SMT 竞争）AVX-512 BF16+VBMI 引擎直接消费原生 `b12x` MXFP4 权重（实测 **`455.1 GB/s`** = 本机 DDR5 物理上限 `97%`），在 GPU 注意力闲窗运行快速 EMA（`α=0.65`）可中断 L3 预取（`K=6`，`3 µs` 门铃抢占）。

### 2. Phase 3 双缓冲 PCIe 5.0 GPU H2D 16K 预填
- `crates/xflare-cpu/src/stage.rs` 64 核实时将 `XFW1` 重排为 `b12x W4A8` 布局（实测 `51.3 GB/s`），与 SM120 向量化 `hybrid_stage_copy_kernel`（实测 **`53.50 GB/s`**，达 PCIe 5.0 ×16 硬件上限 `99%`）在双缓冲 Slab `0/1` 上全重叠执行。
- 64K / 256K / 492K 冷预填稳态 **`2,436–2,573 tok/s`**（较纯 CPU 预填 `925 tok/s` 快 `2.7×`），492K 大海捞针 100% 召回。

### 3. Phase 3.5 零同步三段流水步间异步 DMA 动态热槽（ABI v5）
- **根治 Blackwell 静态图同步停顿**：实测发现任意非主线程/非主流的 `cuStreamSynchronize` 都会阻塞 Blackwell 静态图 `1.5–2.0 ms`，且在 Layer `0..38` 间调用任何 CUDA Driver API 会引入 `+107 µs/层` 抖动。
- **终态方案（`crates/xflare-cpu/src/swap.rs`）**：
  - 仅在 Layer 39 结束后的 `3.4–3.9 ms` DSpark 闲窗内运行；全程 **0 次 `cuStreamSynchronize`**，仅用 1 条非阻塞 `CUstream` + 不可变锁页常量数组（`-1, 0..511`）驱动三段步间 FIFO 流水：
    - `Stage 1`（`~6 µs`）：先将淘汰专家 `old_eid` 写入该层冷表末尾备用槽 `(tile 20, spare_pos)`，再异步置 `hot_slot_map[old_eid] = -1`（49 热 + 335 冷 = 384 严格双射）。
    - `Stage 2`（次步，`~682 µs/专家` + `~10 µs` 入队）：此时 `victim_slot` 已过整步无人引用，64 核重排 `new_eid` 并异步 DMA 4 段权重（`18.80 MB`）至 VRAM。
    - `Stage 3`（再下一步，`~18 µs`）：非阻塞 `cuStreamQuery == CUDA_SUCCESS` 后，原子将 `old_eid` 归位至 `new_eid` 原冷槽、清空备用槽、发布 `hot_slot_map[new_eid] = victim_slot`。
  - 所有 GPU 读核（`dispatch_v4/v5`、`stage_request`、`stage_remap`）统一使用 `__ldcg` 旁路 L1 直读 L2。
  - 实测成果：**`34,364` 次在线动态换槽仅 `7` 次中断（`99.980%` 零中断）**，50/384 显存槽即达 **`62.8%` GPU 命中**（`S=67` 达 **`65.6%`**），并在大规模换槽后通过 64K / 256K / 480K 大海捞针 3/3 严格双射验证。

---

## 二、已部署生产 Core 清单与磁盘空间状态

位置：`/data/fast/nvme1/xflare-env/cores/`（通过 `core-cache` SHA-256 硬链接去重，`/data/fast/nvme1` 当前剩余 **`~74 GiB`**）：

| Core 目录 | WebUI 选项键 | 定位与规格 | 核心实测数据 |
|---|---|---|---|
| **`phase36-ds41-s56-lm64k-dyn`** | `phase36-s56-lm64k-dyn`（**官方首选默认**） | **Phase 3.6 方案 C 终极全能版（ABI v6）**：`S=56` + **`64K` Layer-Major + 硬件 DMA** + `3.50M KV` + 零同步动态热槽（`mtp_only=True`, 74 图） | 冷启 `31.58 s` · **64K/256K/480K 预填 `7,035 / 7,090 / 7,133 tok/s`（NIAH 3/3 PASS，DMA 预读命中 95.2%）** · **`c=1` R0 `115.0` / 均 `99.3`** · **`c=4` R1 `163.4 tok/s`** · `7,284` 次换槽 **`0` 中断** |
| **`phase35-ds41-s50-pre16k-dyn`** | `phase35-s50-pre16k-dyn`（官方超大池） | **Phase 3.5 大池全能版（ABI v5）**：`S=50` + `16K H2D` + `13.32M KV` + 零同步动态热槽 | 冷启 `24.56 s` · 命中 `62.8%` · `c=4 149.9 tok/s` · 预填 `2,436–2,523 tok/s` · **492K 缓存 Decode `95.2 tok/s`** · 64K/256K/480K NIAH 3/3 PASS |
| **`phase35-ds41-s67-dyn`** | `phase35-s67-dyn`（官方极致并发） | **Phase 3.5 极致 Decode**：`S=67` + `4.53M KV` + 零同步动态热槽 | 冷启 `25.11 s` · 命中 `65.6%` · **`c=4 167.2 tok/s`（超越 XTier `159.8`）** · 64K Agent 缓存 TTFT `0.38–0.47 s` |
| **`phase35-ds41-uncensored-s50-pre16k-dyn`** | `phase35-u-s50-pre16k-dyn`（无限制默认） | **无限制版全能超级核（ABI v5）**：`S=50` + `16K H2D` + `13.32M KV` + 零同步动态热槽 | 冷启 `24.82 s` · `c=4` R1 `148.5 tok/s` · 64K 预填 `2,417 tok/s` · NIAH PASS · 与官方共享 `XFW1` 池（0 额外磁盘） |
| `phase3-ds41-s50-pre16k` | `phase3-s50-pre16k` | Phase 3 静态热槽基线（`S=50`） | 预填峰值 `2,573 tok/s` · `SIGKILL 3.293 s` · 492K NIAH PASS |
| `phase3-ds41-uncensored-s50-pre16k` | `phase3-u-s50-pre16k` | Phase 3 无限制版静态基线（`S=50`） | 64K 预填 `2,415 tok/s` · NIAH PASS |
| `phase2b-ds41-s67-fp4` | `phase2b-s67-fp4` | Phase 2.5 静态低延迟基线（`S=67`） | 孤立单步 **`24.45 ms`** · `c=1` R0 `134.9 tok/s` |

---

## 三、同机实测对照总表（2026-12-05，全部可追溯至 `bench/` JSON）

| 指标 | XTier `v0.1.15`（`T0.0` 同机冻结） | XFlare Phase 3.5 全能版（`S=50` ABI v5） | XFlare Phase 3.5 极致版（`S=67`） | 证据文件 |
|---|---:|---:|---:|---|
| 真实冷启（`drop_caches=3`） | `170.39 s` | **`24.56 s`**（快 `6.94×`） | **`25.11 s`** | `p35v5-s50-pre16k-dyn-full-20261205.json` |
| WebUI 热切至 `:8000` 就绪 | `~185–201 s` | **`37.12 s`**（无限制 `43.65 s`） | **`45.65 s`** | `p5-webui-proxy-v5-e2e-20261205.json` |
| 显存直驻 KV 池 | `1.05M` tokens | **`13.32M` tokens**（`12.7×`） | **`4.53M` tokens** | `p35v5-s50-pre16k-dyn-full-20261205.json` |
| `decode_speed c=4`（2 轮均） | `159.8 tok/s`（`152.4 / 167.2`） | **`149.9 tok/s`**（`149.0 / 150.9`） | **`167.2 tok/s`**（**`165.0 / 169.3`**） | `p35v4-dyn4-decode-c4-20261205.json` |
| `decode_speed c=2`（2 轮均） | `142.5 tok/s` | `115.1 tok/s`（R0 `127.8`） | `127.9 tok/s`（R0 `145.6`） | `p35v4-dyn4-decode-c2-20261205.json` |
| `480K / 512K` 缓存 Decode | `89.4 tok/s` | **`95.2 tok/s`**（`492K`，`+6.5%`） | — | `p35v5-s50-pre16k-dyn-full-20261205.json` |
| 续轮缓存 TTFT（64K/256K/480K） | `2.93 / 2.24 / 3.55 s` | **`0.401 / 0.467 / 0.789 s`**（快 `4.5–7.3×`） | `0.38–0.47 s`（64K Agent） | `p35v5-s50-pre16k-dyn-full-20261205.json` |
| 冷 Prefill（64K/256K/492K） | `3,946 / 10,921 / 16,513` | **`2,436 / 2,479 / 2,523`**（峰值 `2,573`，3/3 NIAH PASS） | `814–926`（CPU-only） | `p3-s50-pre16k-full-20261205.json` |
| `SIGKILL` (`kill -9`) 回收 | 需外部清页 | **`3.293 s`**（`GPU=2 MiB` / `HugePages=0`） | **`3.293 s`** | `p3-s50-pre16k-full-20261205.json` |
| `c=4 × 5` 轮长稳压测 | — | **`0` 报错 · `0` 泄漏**（`MemAvail 90.5→90.6 GiB`） | — | `p4-s50-c4-stress-20261205.json` |
| WebUI 停机清理（`/xtier-stop`） | — | **`3.49 s`**（`GPU=2 MiB` · `scope=inactive`） | **`3.49 s`** | `p5-webui-proxy-v5-e2e-20261205.json` |

---

## 四、运维操作、日常验收与应急回滚命令速查

### 1. WebUI 启动与热切换验收脚本
```bash
# 完整自动验收：HTML 卡片 → 官方 ABI v5 → 无限制 ABI v5 → S=67 极致版 → :8000 流式校验 → /xtier-stop 零残留
python3 -u /data/fast/workspaces/xflare/tools/p5_webui_verify.py
```

### 2. 纯 Rust 引擎重编与部署
```bash
source /data/fast/nvme1/xflare-env/env.sh
cargo build --release -p xflare-runtime --manifest-path /data/fast/workspaces/xflare/Cargo.toml
# 无需重启 WebUI（启动脚本每次 exec 直接加载最新 target/release/xflare-serve）
```

### 3. 更新 WebUI 卡片定义
```bash
cp /data/fast/workspaces/xflare/deploy/xflare_console_models.py /data/fast/workspaces/qwen-runtime/xflare_console_models.py
systemctl --user restart qwen-webui.service
```

### 4. 一键完全回滚 WebUI 接入（如需临时隐藏 XFlare 卡片）
```bash
cp /data/fast/workspaces/qwen-runtime/xtier_launcher.py.bak-before-xflare-20261205 /data/fast/workspaces/qwen-runtime/xtier_launcher.py
systemctl --user restart qwen-webui.service
```

### 5. 高频踩坑速查
- **冷启动慢至 ~117 s**：多因刚做完 Core 导出或大文件拷贝后 Linux 页缓存未清理，导致 `MADV_POPULATE_WRITE` 与页缓存回收争抢；`scripts/run-xflare-ds41.sh` 已自动执行 `sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'`，稳定保持 `24.5–25.3 s`。
- **导出新 Core 报 `expandable_segments` 错**：务必先 `unset PYTORCH_CUDA_ALLOC_CONF`。
- **导出修改了算子的新 Core 但运行行为像旧版**：检查 `python/xflare_recipes/deepseek41.py` 中 `identity_payload` 是否包含了新开关/ABI 版本号，避免命中 `/data/fast/nvme1/xflare-env/kernel-cache/forwards/` 旧编译缓存。
- **磁盘空间回收（如需释放 ~35–40 GiB）**：当前保留了 6 个 Core（含历史基线 `phase2b-ds41-s67-fp4` 与 `phase3-ds41-s50-pre16k`）。若日后 `nvme1` 空间紧张，可直接删除早期静态基线 Core 并运行 `core-cache` 清理，保留 `phase35-*` 三个主力 Core 即可。
