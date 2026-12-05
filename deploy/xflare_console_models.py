"""Private WebUI console wiring for XFlare (zero modifications to /data/fast/workspaces/xtier).

Registers the XFlare pure-Rust SM120 hybrid MoE launch card(s) directly inside the existing
RTX PRO 5000 launchpad console (`xtier_launcher.py`), sharing `xtier-dev.scope`, `:39504`,
served model name `DeepSeek-V4.1-Flash-1017`, `:8000` Usage Proxy switching, mutual exclusion
with all production profiles and XTier cards, and power-save auto-stop/resume.
"""
from __future__ import annotations

import os
from pathlib import Path

XFLARE_REPO = Path("/data/fast/workspaces/xflare")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")
POOL_ROOT = Path("/data/fast/cold1/xflare-pools")
SERVED_MODEL = "DeepSeek-V4.1-Flash-1017"

CORES = {
    "phase3-s50-pre16k": (
        ENV_ROOT / "cores" / "phase3-ds41-s50-pre16k",
        "50",
        "Phase 3 · 16K GPU H2D 高速预填 + 极速 Decode（S=50 · 推荐）",
    ),
    "phase2b-s67-fp4": (
        ENV_ROOT / "cores" / "phase2b-ds41-s67-fp4",
        "67",
        "Phase 2.5 · 极致 Decode 专版（S=67 · NVFP4 草稿头 · 24.45ms/步）",
    ),
}


def _core_choices():
    choices = [[k, label] for k, (path, _, label) in CORES.items() if path.is_dir()]
    if not choices:
        choices = [[k, label + "（未导出）"] for k, (_, _, label) in CORES.items()]
    return choices


def _core_unavailable():
    return {k: f"Core 未导出：{path}" for k, (path, _, _) in CORES.items() if not path.is_dir()}


def _build_xflare(o: dict, port: int, pool_name: str):
    for i in range(1, 5):
        if not os.path.ismount(f"/data/fast/cold{i}"):
            raise ValueError(f"9100 PRO /data/fast/cold{i} 未挂载，拒绝启动")
    for i in (1, 2):
        if not os.path.ismount(f"/data/fast/p5800x{i}"):
            raise ValueError(f"傲腾 /data/fast/p5800x{i} 未挂载，拒绝启动")

    core_key = o.get("core", "phase3-s50-pre16k")
    if core_key not in CORES or not CORES[core_key][0].is_dir():
        # Fall back cleanly to whichever exported Core exists
        for k, (p, _, _) in CORES.items():
            if p.is_dir():
                core_key = k
                break
    core_dir, hot_slots, _ = CORES[core_key]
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
        "XFLARE_ENGRAM_CACHE_GIB": str(o.get("engram", "4")),
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-ds41.sh")]


def _tags_xflare(o: dict) -> list[str]:
    tags = ["纯 Rust Helios", "890 B/tok 原生 KV"]
    core_key = o.get("core", "phase3-s50-pre16k")
    if core_key == "phase3-s50-pre16k":
        tags.append("16K H2D 预填")
    else:
        tags.append("S=67 极致 Decode")
    pk = o.get("prestash", "6")
    tags.append(f"L3 预装 K={pk}" if pk != "0" else "L3 预装关")
    lanes = int(o.get("lanes", "8"))
    tags.append(f"{lanes * 8} 核")
    return tags


def _common_options(default_core: str):
    return [
        {
            "key": "core",
            "label": "编译 Core 模式",
            "default": default_core,
            "choices": _core_choices(),
            "unavailable": _core_unavailable,
            "hint": "Phase 3 开启 16K GPU PCIe 5.0 双缓冲高速预填；Phase 2.5 主打 67 热槽极致 Decode（24.45 ms/步）。",
        },
        {
            "key": "context",
            "label": "上下文 · 显存 KV 池",
            "default": "524288",
            "choices": [["524288", "512K · 原生 890 B/tok (4.5M+ KV 池)"]],
            "hint": "HyperFlare 原生 890 B/tok 压缩 KV，4.5M+ tokens 常驻显存，多轮 99.8% 缓存命中。",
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
            "hint": "利用 GPU 注意力闲窗按快速 EMA（alpha=0.65）提前将未命中专家预读入 256 MiB L3，GPU 门铃到达 3 µs 中断。",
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
            "hint": "8-NUMA 每节点 8 物理核实测达 455 GB/s（97% DDR5 物理上限），零 SMT 竞争。",
        },
        {
            "key": "engram",
            "label": "Engram 行缓存",
            "default": "4",
            "choices": [
                ["4", "4 GiB · 实测默认"],
                ["6", "6 GiB"],
            ],
            "hint": "傲腾 P5800X 189 GB Engram 表的 DRAM 缓存。",
        },
    ]


def configure(models: dict) -> dict:
    """Inject XFlare launch card(s) into the XTier WebUI console model registry."""
    choices = _core_choices()
    default_core = choices[0][0]
    models["xflare_ds41"] = {
        "id": "xflare_ds41",
        "name": "XFlare · DeepSeek V4.1 Flash 1017",
        "code": "XFLARE-DS41",
        "order": 28,
        "port": 39504,
        "served": SERVED_MODEL,
        "spec": "DSpark",
        "arch": "40 层 · 384 专家 · 纯 Rust Helios + 8-NUMA VBMI CPU 引擎 · 原生 890 B/tok KV (4.5M+ 池) · 25s 冷启",
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 180,
        "guard_gib": 20,
        "bench": {
            "kind": "agent",
            "dec": "133.5",
            "pre": "25s冷启 / 24.45ms步",
            "title": "XFlare 纯 Rust 引擎（零运行期 Python）：冷启动 25 s（较 XTier 170 s 快 6.8×），"
                     "原生 890 B/tok 显存 KV 池 4.53M+ tokens，单步 24.45 ms，64K Agent 峰值 148.3 tok/s。",
        },
        "options": _common_options(default_core),
        "notes": [
            {"when": {"prestash": "0"}, "warn": True, "text": "关闭 L3 预取后单路 Decode 约慢 5%，建议开启 K=6。"},
        ],
        "build": lambda o, port: _build_xflare(o, port, "DeepSeek-V4.1-Flash-1017"),
        "tags": _tags_xflare,
    }
    return dict(sorted(models.items(), key=lambda kv: (kv[1].get("order", 100), kv[0])))
