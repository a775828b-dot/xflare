"""Private WebUI console wiring for XFlare (zero modifications to /data/fast/workspaces/xtier).

Registers the XFlare pure-Rust SM120 hybrid MoE launch cards (Official + Uncensored) directly inside
the existing RTX PRO 5000 launchpad console (`xtier_launcher.py`), sharing `xtier-dev.scope`, `:39504`,
served model name `DeepSeek-V4.1-Flash-1017`, `:8000` Usage Proxy switching, mutual exclusion with
all production profiles and XTier cards, and power-save auto-stop/resume.
"""
from __future__ import annotations

import os
from pathlib import Path

XFLARE_REPO = Path("/data/fast/workspaces/xflare")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")
POOL_ROOT = Path("/data/fast/cold1/xflare-pools")
SERVED_MODEL = "DeepSeek-V4.1-Flash-1017"

# Official and Uncensored share 100% bit-identical routed experts (verified across 3,200 tensors / 40 layers)
# and 188.8 GiB Engram table; only 38 attn.wo_b.weight tensors differ, so both share the single 268.95 GiB XFW1 pool.
SHARED_POOL = "DeepSeek-V4.1-Flash-1017"

OFFICIAL_CORES = {
    "phase36-s56-lm64k-dyn": (
        ENV_ROOT / "cores" / "phase36-ds41-s56-lm64k-dyn",
        "56",
        "Phase 3.6 方案 C 终极全能版（ABI v6）· 64K Layer-Major + 硬件 DMA 7,133 tok/s + 3.50M KV + 零同步动态热槽（S=56 · c=4 163.4 / c=1 115.0 tok/s · 推荐）",
    ),
    "phase35-s50-pre16k-dyn": (
        ENV_ROOT / "cores" / "phase35-ds41-s50-pre16k-dyn",
        "50",
        "Phase 3.5 大池版（ABI v5）· 16K H2D + 13.3M 超大 KV 池 + 零同步动态热槽（S=50 · c=4 149.9 / 480K 95.2 tok/s）",
    ),
    "phase35-s67-dyn": (
        ENV_ROOT / "cores" / "phase35-ds41-s67-dyn",
        "67",
        "Phase 3.5 极致 Decode · 零同步动态热槽（S=67 · c=4 实测 167.2 tok/s 超越 XTier）",
    ),
    "phase3-s50-pre16k": (
        ENV_ROOT / "cores" / "phase3-ds41-s50-pre16k",
        "50",
        "Phase 3 静态热槽版 · 16K H2D 预填 2551 tok/s + 13.3M KV（S=50）",
    ),
    "phase2b-s67-fp4": (
        ENV_ROOT / "cores" / "phase2b-ds41-s67-fp4",
        "67",
        "Phase 2.5 静态热槽版 · 24.45ms/步 + 134.9 tok/s（S=67）",
    ),
}

UNCENSORED_CORES = {
    "phase35-u-s50-pre16k-dyn": (
        ENV_ROOT / "cores" / "phase35-ds41-uncensored-s50-pre16k-dyn",
        "50",
        "Phase 3.5 全能版 · 16K H2D 预填 + 13.3M KV + 零同步动态热槽（无限制版 S=50）",
    ),
    "phase3-u-s50-pre16k": (
        ENV_ROOT / "cores" / "phase3-ds41-uncensored-s50-pre16k",
        "50",
        "Phase 3 · 16K GPU H2D 预填 2415+ tok/s + 13.3M KV 池（无限制版 S=50）",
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
        "XFLARE_DYN_SWAPS": str(o.get("dynswaps", "4")),
        "XFLARE_ENGRAM_CACHE_GIB": str(o.get("engram", "4")),
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-ds41.sh")]


def _tags_xflare(o: dict) -> list[str]:
    tags = ["纯 Rust Helios", "890 B/tok KV"]
    core_key = str(o.get("core", ""))
    if "lm64k" in core_key:
        tags.append("64K Layer-Major · 7.1K tok/s · 3.5M KV")
    elif "pre16k" in core_key:
        tags.append("16K H2D · 13.3M KV")
    else:
        tags.append("S=67 · 167.2 tok/s c=4")
    if "dyn" in core_key:
        ds = o.get("dynswaps", "4")
        tags.append(f"动态热槽 {ds}/步" if ds != "0" else "静态热槽")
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
            "label": "编译 Core 模式",
            "default": default_core,
            "choices": choices,
            "unavailable": _core_unavailable(core_map),
            "hint": (
                "Phase 3.6 方案 C 终极全能版（S=56 · ABI v6）集成 64K Layer-Major 超块预填 + 硬件 Copy Engine 双缓冲 DMA"
                "（64K/256K/480K 恒定 7,035–7,133 tok/s、3/3 大海捞针 100% 召回）、3.50M 常驻显存 KV 池（3.5× 目标）"
                "与零同步步间异步 DMA 动态热槽（0 中断，c=1 实测 115.0 / 均 99.3 tok/s，c=4 实测 163.4 tok/s 超越 XTier）；"
                "Phase 3.5 S=50 提供 13.32M 超大 KV 池；Phase 3.5 S=67 提供 167.2 tok/s 极限 c=4 Decode。"
            ),
        },
        {
            "key": "context",
            "label": "上下文 · 显存 KV 池",
            "default": "524288",
            "choices": [["524288", "512K · 原生 890 B/tok（最高 13.32M 显存池）"]],
            "hint": "HyperFlare 原生 890 B/tok 压缩 KV，S=50 下显存直驻 13.32M tokens（XTier 的 13.3×），多轮 99.99% 缓存命中。",
        },
        {
            "key": "dynswaps",
            "label": "异步 DMA 动态热槽",
            "default": "4",
            "choices": [
                ["4", "4 专家/步 · 零同步三段流水（推荐）"],
                ["3", "3 专家/步 · 均衡保守"],
                ["2", "2 专家/步 · 轻量换入"],
                ["0", "关 · 纯静态热槽"],
            ],
            "hint": "在 DSpark 步间空闲窗通过独立 PCIe 5.0 DMA 引擎无锁换入高热专家（evict 2 µs / pub 9 µs，0 阻塞），将 GPU 热槽命中率拉升至 60%–66%。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "6",
            "choices": [
                ["6", "K=6 · 快速 EMA 降序预取（推荐）"],
                ["8", "K=8 · 激进 L3 预取"],
                ["5", "K=5 · 保守 L3 预取"],
                ["0", "关 · 纯按需 DDR5 读"],
            ],
            "hint": "利用 GPU 注意力闲窗按快速 EMA（alpha=0.65）提前将未命中专家预读入 256 MiB L3，GPU 门铃到达 3 µs 立即中断。",
        },
        {
            "key": "lanes",
            "label": "CPU 专家线程",
            "default": "8",
            "choices": [
                ["8", "64 物理核（8/NUMA · 零 SMT 竞争 · 实测最优）"],
                ["12", "96 线程（12/NUMA）"],
                ["14", "112 线程（14/NUMA）"],
            ],
            "hint": "8-NUMA 每节点 8 物理核实测达 455 GB/s（97% 本机 DDR5 物理上限），零 SMT 竞争。",
        },
        {
            "key": "engram",
            "label": "Engram 行缓存",
            "default": "4",
            "choices": [
                ["4", "4 GiB · 实测默认"],
                ["6", "6 GiB"],
            ],
            "hint": "傲腾 P5800X 189 GB Engram 表的宿主 DRAM 缓存。",
        },
    ]


def _make_card(model_id: str, name: str, code: str, order: int, core_map: dict, extra_title: str = "") -> dict:
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 39504,
        "served": SERVED_MODEL,
        "spec": "DSpark",
        "arch": "40 层 · 384 专家 · 纯 Rust Helios + 8-NUMA VBMI + 64K Layer-Major 硬件 DMA + 零同步动态热槽 · 890 B/tok KV（3.5M–13.3M 池）",
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 180,
        "guard_gib": 20,
        "bench": {
            "kind": "agent",
            "dec": "163.4",
            "pre": "7035 / 7133",
            "title": (
                "2026-12-05 XFlare 纯 Rust 引擎同机实测（零运行期 Python，零精度损失）："
                "Phase 3.6 方案 C 终极全能版（S=56 ABI v6 64K Layer-Major）：冷启 31.6 s（比 XTier 170.4 s 快 5.4×），"
                "64K/256K/480K 冷预填恒定 7,035 / 7,090 / 7,133 tok/s 且 3/3 大海捞针 100% 召回（硬件 DMA 预读命中 95.2%），"
                "缓存 TTFT 0.43–0.80 s（比 XTier 快 4.4×–6.8×），显存直驻 3.50M KV 池，"
                "decode_speed c=1 115.0 / 均 99.3 tok/s（超越 XTier 95.4）、c=4 实测 163.4 tok/s（超越 XTier 159.8），7,284 次动态换槽 0 中断；"
                "Phase 3.5 S=50 提供 13.32M 超大 KV 池（480K 缓存 Decode 95.2 tok/s）；Phase 3.5 S=67 极致 Decode 达 167.2 tok/s。"
                + extra_title
            ),
        },
        "options": _common_options(core_map),
        "notes": [
            {"when": {"prestash": "0"}, "warn": True, "text": "关闭 L3 预取后单路 Decode 约慢 5%，建议开启 K=6。"},
        ],
        "build": lambda o, port, cm=core_map: _build_xflare(o, port, cm, SHARED_POOL),
        "tags": _tags_xflare,
    }


def configure(models: dict) -> dict:
    """Inject XFlare launch cards into the XTier WebUI console model registry."""
    if any(p.is_dir() for p, _, _ in OFFICIAL_CORES.values()):
        models["xflare_ds41"] = _make_card(
            "xflare_ds41",
            "XFlare · DeepSeek V4.1 Flash 1017",
            "XFLARE-DS41",
            28,
            OFFICIAL_CORES,
        )
    if any(p.is_dir() for p, _, _ in UNCENSORED_CORES.values()):
        models["xflare_ds41_uncensored"] = _make_card(
            "xflare_ds41_uncensored",
            "XFlare · DeepSeek V4.1 Flash 1017（无限制版本）",
            "XFLARE-DS41-U",
            29,
            UNCENSORED_CORES,
            extra_title=" 无限制版与官方版共享 100% 一致的 268.95 GiB 四盘 XFW1 路由专家池（零额外磁盘占用）。",
        )
    return dict(sorted(models.items(), key=lambda kv: (kv[1].get("order", 100), kv[0])))
