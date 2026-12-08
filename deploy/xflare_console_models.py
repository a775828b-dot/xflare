"""Private WebUI console wiring for XFlare pure-Rust SM120 Hybrid MoE (zero modifications to /data/fast/workspaces/xtier).

Registers XFlare's pure-Rust SM120 hybrid MoE launch cards inside the RTX PRO 5000 launchpad console (`xtier_launcher.py`):
  1. `XFLARE-DS41-U` (`:39504`, `DeepSeek-V4.1-Flash-1017` Uncensored, `order=29`)
  2. `XFLARE-INKLING2` (`:18087`, `Inkling-2-Small` 594B/17B mixed NVFP4+MXFP8 + 4x9100 PRO io_uring cold tail, `order=39`)
Both share `xtier-dev.scope`, `:8000` Usage Proxy, mutual exclusion with all production profiles and XTier cards,
and power-save auto-stop/resume.
"""
from __future__ import annotations

import os
from pathlib import Path

XFLARE_REPO = Path("/data/fast/workspaces/xflare")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")
POOL_ROOT = Path("/data/fast/cold1/xflare-pools")
SERVED_MODEL = "DeepSeek-V4.1-Flash-1017"
INKLING2_SERVED_MODEL = "Inkling-2-Small"
INKLING2_POOL = "Inkling-2-Small"

# Official and Uncensored share 100% bit-identical routed experts (verified across 3,200 tensors / 40 layers)
# and 188.8 GiB dual-Optane Engram tables; only 38 attn.wo_b.weight tensors differ, so XFlare Uncensored
# directly reuses the single 268.95 GiB 4x9100 PRO XFW1 pool with zero extra disk footprint.
SHARED_POOL = "DeepSeek-V4.1-Flash-1017"

UNCENSORED_CORES = {
    "v242-r5-s59-lm64k-vl-up2549": (
        ENV_ROOT / "cores" / "v242-r5-s59-lm64k-vl-up2549",
        "59",
        "v2.4.3 周度上游对齐版（hyperflare-inference@cb03867 + recipes@25492fa · 每周按 5 步 SOP 同步 + check_upstream --strict 零漂移守卫）· S=59 · 冷启 27.6s · 5×1024 c=1/4 升至 95.2/185.5 tok/s · 2.22M 显存 KV",
    ),
    "v242-r5-s59-lm64k-vl": (
        ENV_ROOT / "cores" / "v242-r5-s59-lm64k-vl",
        "59",
        "v2.4.2 终极无限制多模态旗舰（回滚备份版）· S=59 · Recall v3 · 原生 Vision + 静默热身 · 64K/256K 预填 >10.1K · 2.18M 显存/8G DDR5 KV",
    ),
}

INKLING2_CORES = {
    "inkling2-s32-lm67k-vl-dspark": (
        ENV_ROOT / "cores" / "inkling2-s32-lm67k-vl-dspark",
        "32",
        "v2.5 高速弹性旗舰版（594B/17B · L0–39 NVFP4 [32+9 热槽] + L40–47 MXFP8 [32+23 热槽] · 541K 显存 KV · 67K cuBLAS 单趟 LM 预填 · 23L ViT 视觉并发=2 · 5L DSpark NVFP4 + Recall v3 · 4×9100 PRO io_uring 冷尾 1.04%）",
    ),
    "inkling2-s31-lm67k-vl-dspark": (
        ENV_ROOT / "cores" / "inkling2-s31-lm67k-vl-dspark",
        "31",
        "v2.5 泛化多精度基础回滚版（S=31 热槽 · 561K 显存 KV · 67K 单趟 LM 预填 · 23L ViT 视觉并发=2 · 5L DSpark NVFP4 + Recall v3）",
    ),
}


def _core_choices(core_map: dict):
    choices = [[k, label] for k, (path, _, label) in core_map.items() if path.is_dir()]
    if not choices:
        choices = [[k, label + "（未导出）"] for k, (_, _, label) in core_map.items()]
    return choices


def _core_unavailable(core_map: dict):
    return lambda: {k: f"Core 未导出：{path}" for k, (path, _, _) in core_map.items() if not path.is_dir()}


def _build_xflare(o: dict, port: int, core_map: dict, pool_name: str = SHARED_POOL):
    for i in range(1, 5):
        if not os.path.ismount(f"/data/fast/cold{i}"):
            raise ValueError(f"9100 PRO /data/fast/cold{i} 未挂载，拒绝启动")
    for i in (1, 2):
        if not os.path.ismount(f"/data/fast/p5800x{i}"):
            raise ValueError(f"傲腾 /data/fast/p5800x{i} 未挂载，拒绝启动")

    default_key = next(iter(core_map))
    core_key = o.get("core", default_key)
    if core_key not in core_map or not core_map[core_key][0].is_dir():
        for k, (p, _, _) in core_map.items():
            if p.is_dir():
                core_key = k
                break
    core_dir, hot_slots, _ = core_map[core_key]
    if not core_dir.is_dir():
        raise ValueError(f"XFlare Core 不存在：{core_dir}")

    pool_manifest = POOL_ROOT / pool_name / "manifest.json"
    if not pool_manifest.is_file():
        raise ValueError(f"XFW1 四盘条带池不存在：{pool_manifest}")

    env = {
        "PORT": str(port),
        "XFLARE_SERVED_MODEL": SERVED_MODEL,
        "XFLARE_CORE": str(core_dir),
        "XFLARE_POOL": str(pool_manifest),
        "XFLARE_SEED_PROFILE": str(ENV_ROOT / "xflare-seed-40l.json"),
        "XFLARE_HOT_SLOTS": hot_slots,
        "XFLARE_LANES_PER_NODE": str(o.get("lanes", "8")),
        "XFLARE_PRESTASH_K": str(o.get("prestash", "6")),
        "XFLARE_DYN_SWAPS": str(o.get("dynswaps", "8")),
        "XFLARE_HOST_KV_GIB": str(o.get("hostkv", "8")),
        "XFLARE_ENGRAM_CACHE_GIB": str(o.get("engram", "4")),
        "XFLARE_ENGRAM_WORKERS": "0",
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-ds41.sh")]


def _tags_xflare(o: dict) -> list[str]:
    tags = [
        "纯 Rust Helios v2.4.2",
        "Recall v3 后缀嫁接",
        "原生多模态视觉 Vision",
        "启动静默热身 0.22s",
        "64K/256K 预填 >10.1K",
        "2.18M 显存 KV",
        "双傲腾 Engram",
    ]
    hkv = o.get("hostkv", "8")
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 KV (~9.3M)")
    ds = o.get("dynswaps", "8")
    tags.append(f"动态热槽 v2 {ds}/步" if ds != "0" else "静态热槽")
    pk = o.get("prestash", "6")
    tags.append(f"L3 预取 K={pk}" if pk != "0" else "L3 预取关")
    lanes = int(o.get("lanes", "8"))
    tags.append(f"{lanes * 8} 核")
    return tags


def _common_options(core_map: dict):
    choices = _core_choices(core_map)
    default_core = choices[0][0]
    return [
        {
            "key": "core",
            "label": "编译 Core 档位",
            "default": default_core,
            "choices": choices,
            "unavailable": _core_unavailable(core_map),
            "hint": (
                "v2.4.2 终极无限制多模态旗舰（S=59 · Recall v3 + 原生 Vision + 启动静默热身 · 64K LM · 512K 上下文 · 4 并发）："
                "在 v2.4.1 全套成果上升级无损 GPU Context Recall v3（零额外显存：8 路组相联上下文哈希 + 16-token 精确 LCS + 4×64K 解码子环 + 链式后缀嫁接 + T>0 随机采样最优保留），"
                "并通过五点实机 A/B 锁定 Helios 原生变长验证 adaptive_alpha=1.00 最优解："
                "实测 64K/256K 冷预填 10,115 / 10,216 tok/s（5.99s / 25.07s），480K 8,892 tok/s（53.59s），256K 续轮缓存 TTFT 0.277s，3/3 NIAH 100% 召回；"
                "短图（0.53s / 105.7 tok/s）与 15.5K 长上下文图文均 100% 准确识别；"
                "Decode 全面跃升：c=1 5×1024 均 99.2（峰 115.8，+4.5%）/ c=4 多域 179.2（标准差缩 3× 至 1.70）/ 同域编码 211.9 tok/s（历史新高）/ 真实 SVG 代码改写 106.2（T=0.6 103.5）/ 原样复述 147.4–232.3 tok/s；"
                "显存 2.18M（517 共享快照槽）+ 8 GiB DDR5 二级 KV（~9.3M 总池），56,536 次热槽切换 0 中断 0 超时。"
            ),
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "8",
            "choices": [
                ["8", "8 GiB · ~7.1M 宿主 KV + 2.18M 显存 = ~9.3M 总池（Node-0 安全 · 推荐）"],
                ["0", "关 · 仅使用显存 2.18M KV 池"],
            ],
            "hint": "Helios 原生 PrefixCacheOffload 二级 KV 池；8 GiB 为本机 Node-0 48 GiB 精确标定值（保留 4.6 GiB 余量，零 kswapd0 抖动）。",
        },
        {
            "key": "dynswaps",
            "label": "动态热槽 v2（多槽同层）",
            "default": "8",
            "choices": [
                ["8", "8 专家/步 · 滞回稳态最优（多域/同域双优 · 0 中断 · 推荐）"],
                ["20", "20 专家/步 · 激进收敛（单域高复用峰值 207.8 tok/s）"],
                ["6", "6 专家/步 · 极致低抖动"],
                ["0", "关 · 纯静态热槽"],
            ],
            "hint": "DynamicHotSwapper v2 复用 Tile-10 全部 28 个备用槽实现同层多专家并发无锁换入（PCIe 5.0 硬件 Copy Engine 0 阻塞），8/步兼顾快速收敛与 0 层间溢流。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "6",
            "choices": [
                ["6", "K=6 · 快速 EMA 降序预取（推荐）"],
                ["0", "关 · 纯按需 DDR5 读"],
            ],
            "hint": "利用 GPU 注意力闲窗按快速 EMA（alpha=0.65）提前将未命中专家预读入 256 MiB L3。",
        },
        {
            "key": "lanes",
            "label": "CPU 专家线程",
            "default": "8",
            "choices": [
                ["8", "64 物理核（8/NUMA · 零 SMT 竞争 · 实测最优）"],
                ["12", "96 线程（12/NUMA）"],
            ],
            "hint": "8-NUMA 每节点 8 物理核 + Phase B L1 栈累加纯 Rust AVX-512 VBMI 内核（单测 0/61,440 比特差异，p50 层延迟 183 µs）。",
        },
        {
            "key": "engram",
            "label": "Engram 行缓存",
            "default": "4",
            "choices": [
                ["4", "4 GiB · 双傲腾 P5800X 只读直挂（推荐）"],
                ["6", "6 GiB"],
            ],
            "hint": "双傲腾 P5800X（p5800x1/2）原位只读绑定 188.8 GiB Engram 表的宿主 DRAM 缓存（节点 1..7 交织，不占 Node 0）。",
        },
    ]


def _make_card(model_id: str, name: str, code: str, order: int, core_map: dict) -> dict:
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 39504,
        "served": SERVED_MODEL,
        "spec": "DSpark",
        "arch": "40 层 · 384 专家 · 纯 Rust Helios v2.4.2 + Recall v3 + 原生 Vision + 静默热身 + 64K LM 57.5 GB/s 单上下文 DMA + 双傲腾 Engram + 9.3M 分级 KV",
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 180,
        "guard_gib": 20,
        "bench": {
            "kind": "agent",
            "dec": "179.2 / 211.9",
            "pre": "10115 / 10216",
            "title": (
                "2026-12-06 XFlare v2.4.2 终极无限制多模态 Recall v3 版同机实测（零运行期 Python，官方模型继续由 XTier 承载；"
                "三语料 53,235 token 全量精度门禁 NLL=1.20398 / PPL=3.3334，ΔNLL=+0.00455 ≤ 0.005 PASS）："
                "单卡终极 Core `v242-r5-s59-lm64k-vl`（S=59 · 无损 Recall v3 8 路 LCS 后缀嫁接 + 64K 子环 · 原生 Vision · 静默热身 · 64K LM · 512K 上下文 · 4 并发 · 2.18M 显存 + 8 GiB DDR5 二级 KV）："
                "冷启 30.5s（含 0.20s 静默热身），首条冷启短请求 TTFT 0.216s；短图（0.53s / 105.7 tok/s）与 15.5K 长上下文图文 100% 准确识别；"
                "冷预填 64K 10,115 tok/s（5.99s）、256K 10,216 tok/s（25.07s）、480K 8,892 tok/s（53.59s），256K 续轮缓存 TTFT 0.277s，3/3 NIAH 100% 召回；"
                "Decode 全面跃升：c=1 5×1024 均 99.2（峰 115.8）/ c=4 多域 179.2（峰 181.6，std 1.70）/ 同域编码 211.9 tok/s（历史新高）/ SVG 代码改写 106.2（T=0.6 103.5）/ 原样复述 147.4–232.3 tok/s；"
                "GPU 热槽命中 72.1%（56,536 次换槽 0 中断 0 超时）；五点实测锁定 Helios 原生变长验证 adaptive_alpha=1.00 最优。"
            ),
        },
        "options": _common_options(core_map),
        "notes": [
            {"when": {"prestash": "0"}, "warn": True, "text": "关闭 L3 预取后单路 Decode 实测偏慢，建议开启 K=6。"},
        ],
        "build": lambda o, port, cm=core_map: _build_xflare(o, port, cm, SHARED_POOL),
        "tags": _tags_xflare,
    }


def _build_xflare_inkling2(o: dict, port: int, core_map: dict, pool_name: str = INKLING2_POOL):
    for i in range(1, 5):
        if not os.path.ismount(f"/data/fast/cold{i}"):
            raise ValueError(f"9100 PRO /data/fast/cold{i} 未挂载，拒绝启动")

    default_key = next(iter(core_map))
    core_key = o.get("core", default_key)
    if core_key not in core_map or not core_map[core_key][0].is_dir():
        for k, (p, _, _) in core_map.items():
            if p.is_dir():
                core_key = k
                break
    core_dir, hot_slots, _ = core_map[core_key]
    if not core_dir.is_dir():
        raise ValueError(f"XFlare Inkling-2 Core 不存在：{core_dir}")

    pool_manifest = POOL_ROOT / pool_name / "manifest.json"
    if not pool_manifest.is_file():
        raise ValueError(f"XFW2 四盘条带池不存在：{pool_manifest}")

    env = {
        "PORT": str(port),
        "XFLARE_SERVED_MODEL": INKLING2_SERVED_MODEL,
        "XFLARE_CORE": str(core_dir),
        "XFLARE_POOL": str(pool_manifest),
        "XFLARE_SEED_PROFILE": "/data/fast/cold1/models/Inkling-2-Small/xtier-seed.json",
        "XFLARE_HOT_SLOTS": hot_slots,
        "XFLARE_COLD_TAIL_PCT": str(o.get("coldtail", "1.04")),
        "XFLARE_VRAM_EXCLUSIVE": "1",
        "XFLARE_LANES_PER_NODE": str(o.get("lanes", "12")),
        "XFLARE_PRESTASH_K": str(o.get("prestash", "4")),
        "XFLARE_DYN_SWAPS": str(o.get("dynswaps", "16")),
        "XFLARE_SPEC_FIXED_WIDTH": str(o.get("specwidth", "0")),
        "XFLARE_ADAPTIVE_ALPHA": str(o.get("alpha", "0.55")),
        "XFLARE_HOST_KV_GIB": str(o.get("hostkv", "6")),
        "XFLARE_HOST_NUMA_MASK": "0xEE",
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-inkling2.sh")]


def _tags_xflare_inkling2(o: dict) -> list[str]:
    tags = [
        "纯 Rust Helios v2.5",
        "NVFP4+MXFP8 混合精度",
        "4×9100 PRO io_uring 冷尾",
        "Scheme A 显存独占双向换槽",
        "23L ViT 视觉并发=2",
        "5L DSpark + Recall v3",
        "67K 单趟 LM 预填",
    ]
    hkv = o.get("hostkv", "6")
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 二级 KV")
    ds = o.get("dynswaps", "16")
    tags.append(f"双向换槽 {ds}/步" if ds != "0" else "静态热槽")
    lanes = int(o.get("lanes", "12"))
    tags.append(f"{lanes * 8} 线程动态窃取")
    return tags


def _inkling2_options(core_map: dict):
    choices = _core_choices(core_map)
    default_core = choices[0][0]
    return [
        {
            "key": "core",
            "label": "编译 Core 档位",
            "default": default_core,
            "choices": choices,
            "unavailable": _core_unavailable(core_map),
            "hint": "594B 总参 / 17B 激活混合精度（L0–39 NVFP4 + L40–47 MXFP8 + SiTU 软截断），S=31 热槽 + 67K 单趟 LM 预填 + 23L ViT 视觉 + 5L DSpark NVFP4 + Recall v3。",
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "6",
            "choices": [
                ["6", "6 GiB · 546K 显存 KV + ~300K DDR5 二级 KV（Node 1..3/5..7 交织 · 推荐）"],
                ["8", "8 GiB · 红线 5 上限"],
                ["0", "关 · 仅使用 546K 显存 KV 池"],
            ],
            "hint": "遵循红线 5（<= 8 GiB），通过 MPOL_INTERLEAVE 0xEE 保护 Node 0 与 Node 4，全 8 NUMA 节点 MemFree >= 2.0 GiB。",
        },
        {
            "key": "coldtail",
            "label": "NVMe 冷尾比例",
            "default": "1.04",
            "choices": [
                ["1.04", "1.04%（4 专家/层驻留 4×9100 PRO · 4 备用槽零驱逐 · 推荐）"],
                ["2.08", "2.08%（8 专家/层驻留 4×9100 PRO · 更高宿主余量）"],
            ],
            "hint": "纯 Rust O_DIRECT + io_uring 异步双趟重叠冷专家尾层，4×9100 PRO 四盘严格均衡。",
        },
        {
            "key": "dynswaps",
            "label": "双向动态换槽",
            "default": "16",
            "choices": [
                ["16", "16 专家/步 · 4 阶段零同步 D2H+H2D + 弹性热槽快速收敛（推荐）"],
                ["8", "8 专家/步 · 保守换槽"],
                ["0", "关 · 纯静态热槽"],
            ],
            "hint": "Scheme A 显存独占下 4 阶段无阻塞 D2H 驱逐回写 + H2D 晋升 + 非对称 MXFP8 弹性热槽流水线，零 cuStreamSynchronize。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "4",
            "choices": [
                ["4", "K=4 · 注意力闲窗 288us 全命中 L3 优先调度（推荐）"],
                ["2", "K=2 · 窄预取"],
                ["0", "关"],
            ],
            "hint": "在 GPU 注意力闲窗将高频未命中专家预读入 8×32 MiB CCD L3 并优先执行。",
        },
        {
            "key": "lanes",
            "label": "CPU 专家线程",
            "default": "12",
            "choices": [
                ["12", "96 线程（12/NUMA · 动态引导工作窃取抗抢占 · 推荐）"],
                ["8", "64 物理核（8/NUMA · 单趟静态分区）"],
                ["14", "112 线程（14/NUMA）"],
            ],
            "hint": "96 线程动态引导工作窃取消除宿主异步 DMA 抢占屏障抖动 + 9 指令 AVX-512 VBMI 双块 NVFP4/MXFP8 内核。",
        },
        {
            "key": "alpha",
            "label": "DSpark 自适应阈值",
            "default": "0.55",
            "choices": [
                ["0.55", "alpha=0.55 · L2 碰撞纯度开方对齐（实测最优 · 推荐）"],
                ["0.50", "alpha=0.50 · 标准开方对齐"],
                ["1.0", "alpha=1.0 · 保守自适应"],
            ],
            "hint": "Helios DSpark 变长投机验证阈值调节系数。",
        },
    ]


def _make_inkling2_card(model_id: str, name: str, code: str, order: int, core_map: dict) -> dict:
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 18087,
        "served": INKLING2_SERVED_MODEL,
        "spec": "DSpark",
        "arch": "48 层 · 384 专家 (L0–39 NVFP4 + L40–47 MXFP8 + SiTU) · 纯 Rust Helios + 8-NUMA AVX-512 VBMI + 4×9100 PRO io_uring 冷尾 + 23L ViT 视觉 + 5L DSpark + Recall v3",
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :18087",
        "ready_timeout": 180,
        "guard_gib": 8,
        "bench": {
            "kind": "agent",
            "dec": "62.2 / 63.2 (R1 74.5)",
            "pre": "3788 / 2324 / 1616",
            "title": (
                "2026-12-08 XFlare v0.2.0 (v2.5) 100% 模型无关多精度泛化架构 & 4×NVMe io_uring 冷专家引擎验证 · Inkling-2-Small (594B/17B, L0–39 NVFP4 + L40–47 MXFP8 + SiTU)："
                "生产 Core `inkling2-s32-lm67k-vl-dspark`（S=32 基础热槽 + 非对称弹性热槽 9 NVFP4 / 23 MXFP8 · 541K 纯显存 KV + 6G DDR5 二级 KV · 67K cuBLAS 单趟 LM 预填 · 23L ViT 视觉并发=2 · 5L DSpark NVFP4 + Recall v3 · 4×9100 PRO O_DIRECT io_uring 冷尾 1.04%）："
                "冷启就绪 30.3–34.1s（较 XTier 127.53s 快 3.7–4.2×）；6×4096 PPL ΔNLL=-0.00342 (PASS)，Copy c=1/c=2 0/8 差异，64K/262K NIAH 100%，Vision 4/4 + 分色 + 16K + 双图并发全 PASS；"
                "64K NIAH 3,788.1 tok/s 与 500K 冷预填 1,615.8 tok/s 反超 XTier，64K/262K/500K 续轮缓存 TTFT 仅 0.183s / 0.335s / 0.517s（500K 全显存命中）；"
                "9 指令 VBMI MXFP8 达 529.5 GB/s，CPU p50 层延迟压至 556.3 µs（-54.2%），GPU 热槽命中率 47.9%–50.7%，Decode c=1 57.4–62.2（R2 稳态 61.2–64.4）/ c=2 63.2（R1 满载 74.5 tok/s），speed4 48.4–58.9 / 69.1–73.9 tok/s；"
                "Scheme A+B 保障全 8 NUMA 节点 MemFree >= 2.81 GiB，192 次 NVMe 冷尾直读 0 驱逐 0 超时，四盘 59% 严格均衡。"
            ),
        },
        "options": _inkling2_options(core_map),
        "notes": [],
        "build": lambda o, port, cm=core_map: _build_xflare_inkling2(o, port, cm, INKLING2_POOL),
        "tags": _tags_xflare_inkling2,
    }


def configure(models: dict) -> dict:
    """Inject XFlare pure-Rust cards (`XFLARE-DS41-U` and `XFLARE-INKLING2`) into WebUI console."""
    # Ensure official DS4.1 XFlare card is never registered (official DS4.1 checkpoint runs on XTier)
    models.pop("xflare_ds41", None)
    if any(p.is_dir() for p, _, _ in UNCENSORED_CORES.values()):
        models["xflare_ds41_uncensored"] = _make_card(
            "xflare_ds41_uncensored",
            "XFlare v2.4.2 · DeepSeek V4.1 Flash 1017（无限制多模态 Recall v3 终极版）",
            "XFLARE-DS41-U",
            29,
            UNCENSORED_CORES,
        )
    if any(p.is_dir() for p, _, _ in INKLING2_CORES.values()):
        models["xflare_inkling2"] = _make_inkling2_card(
            "xflare_inkling2",
            "XFlare v2.5 · Inkling-2-Small（594B/17B 混合精度 NVFP4+MXFP8 + 4×9100 PRO 冷尾旗舰）",
            "XFLARE-INKLING2",
            39,
            INKLING2_CORES,
        )
    return models
