"""Private WebUI console wiring for XFlare (zero modifications to /data/fast/workspaces/xtier).

Registers the XFlare v2.2 pure-Rust SM120 hybrid MoE launch cards (Official + Uncensored) directly inside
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
# and 188.8 GiB dual-Optane Engram tables; only 38 attn.wo_b.weight tensors differ, so both share the single
# 268.95 GiB 4x9100 PRO XFW1 pool.
SHARED_POOL = "DeepSeek-V4.1-Flash-1017"

OFFICIAL_CORES = {
    "v2-core-a-s60-lm64k-auto-p63": (
        ENV_ROOT / "cores" / "v2-core-a-s60-lm64k-auto-p63",
        "60",
        "v2.2 Core-A 旗舰全能（推荐默认）· S=60 · 64K LM + 单次 MXFP8 + FP8 MLA(ΔNLL 0.00038) + 3.16M 显存/8G DDR5 KV + 双傲腾 Engram",
    ),
    "v2-core-b-s52-lm128k-auto-p63": (
        ENV_ROOT / "cores" / "v2-core-b-s52-lm128k-auto-p63",
        "52",
        "v2.2 Core-B 超长预填专版 · S=52 · 128K LM（480K 预填 8,278 tok/s / 62.6s，4/4 NIAH）+ 2.65M 显存/8G DDR5 KV",
    ),
    "phase36-s56-lm64k-dyn": (
        ENV_ROOT / "cores" / "phase36-ds41-s56-lm64k-dyn",
        "56",
        "Phase 3.6 bf16 MLA 回退版 · S=56 · 64K LM + 3.50M 显存 KV + 动态热槽",
    ),
}

UNCENSORED_CORES = {
    "v2-core-a-uncensored-s60-lm64k-auto-p63": (
        ENV_ROOT / "cores" / "v2-core-a-uncensored-s60-lm64k-auto-p63",
        "60",
        "v2.2 Core-A 无限制旗舰（推荐默认）· S=60 · 64K LM + 单次 MXFP8 + FP8 MLA + 3.16M 显存/8G DDR5 KV + 双傲腾 Engram",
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
        "XFLARE_DYN_SWAPS": str(o.get("dynswaps", "6")),
        "XFLARE_HOST_KV_GIB": str(o.get("hostkv", "8")),
        "XFLARE_ENGRAM_CACHE_GIB": str(o.get("engram", "4")),
        "XFLARE_ENGRAM_WORKERS": "0",
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-ds41.sh")]


def _tags_xflare(o: dict) -> list[str]:
    tags = ["纯 Rust Helios", "双傲腾 Engram", "890 B/tok KV"]
    core_key = str(o.get("core", ""))
    if "lm128k" in core_key:
        tags.append("128K LM · 480K 8.28K tok/s · 2.65M KV")
    elif "v2-core-a" in core_key:
        tags.append("64K LM · c=4 183.9 (峰191.8) · 3.16M KV")
    else:
        tags.append("64K LM bf16 · 3.50M KV")
    hkv = o.get("hostkv", "8")
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 KV (~12M)")
    ds = o.get("dynswaps", "6")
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
                "v2.2 Core-A 旗舰全能（S=60 · 默认推荐）集成了单次预量化 MXFP8（22×→1×）、跨层 99.9% 预读、"
                "三语料门禁验证的 FP8 MLA（ΔNLL=+0.000381）与 P6.4 4 行展开/权重均衡纯 Rust CPU 核："
                "5×1024 Decode CI 实测 c=4 均值 183.9 / 峰值 191.8 tok/s（超越 XTier 159.8 +15.1%）、"
                "GPU 命中率 70.6%（0 中断）、agent_bench 256K 达 8,172 tok/s、显存 3.16M + DDR5 8G 二级 KV 池。"
                "Core-B 128K 专版将 480K 冷预填提速至 8,278 tok/s（62.6s，4/4 NIAH）。"
            ),
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "8",
            "choices": [
                ["8", "8 GiB · ~9M 宿主 KV + 3.16M 显存 = ~12M 总池（Node-0 安全 · 推荐）"],
                ["0", "关 · 仅使用显存 2.65M–3.50M KV 池"],
            ],
            "hint": "Helios 原生 PrefixCacheOffload 二级 KV 池；8 GiB 为本机 Node-0 48 GiB 物理容量精确标定值（留 4.6 GiB 余量，零 kswapd0 抖动，11 会话 4.65M token 100% 命中、续轮 TTFT 0.457 s）。",
        },
        {
            "key": "dynswaps",
            "label": "异步 DMA 动态热槽",
            "default": "6",
            "choices": [
                ["6", "6 专家/步 · P6.4 实测最优（70.6% 命中 · 0 中断 · 推荐）"],
                ["4", "4 专家/步 · 保守均衡"],
                ["2", "2 专家/步 · 轻量换入"],
                ["0", "关 · 纯静态热槽"],
            ],
            "hint": "在 DSpark 步间空闲窗通过独立 PCIe 5.0 DMA 引擎无锁换入高热专家（evict 6 µs / pub 16 µs，0 阻塞），6 专家/步将 GPU 命中率拉升至 70.6%。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "6",
            "choices": [
                ["6", "K=6 · 快速 EMA 降序预取（c=1 实测 +6.0% · 推荐）"],
                ["8", "K=8 · 激进 L3 预取"],
                ["0", "关 · 纯按需 DDR5 读"],
            ],
            "hint": "利用 GPU 注意力闲窗按快速 EMA（alpha=0.65）提前将未命中专家预读入 256 MiB L3，P6.4 正交 A/B 实测 K=6 为 c=1 提速 +6.0%（-2.71 ms/步）。",
        },
        {
            "key": "lanes",
            "label": "CPU 专家线程",
            "default": "8",
            "choices": [
                ["8", "64 物理核（8/NUMA · 零 SMT 竞争 · 实测最优）"],
                ["12", "96 线程（12/NUMA）"],
            ],
            "hint": "P6.4 优化版 8-NUMA 每节点 8 物理核（M=1 R=4 展开 + 权重均衡 32 行静态切分），p50 层延迟压至 248 µs。",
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


def _make_card(model_id: str, name: str, code: str, order: int, core_map: dict, extra_title: str = "") -> dict:
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 39504,
        "served": SERVED_MODEL,
        "spec": "DSpark",
        "arch": "40 层 · 384 专家 · 纯 Rust Helios + P6.4 8-NUMA VBMI + 64K/128K LM 单次 MXFP8 硬件 DMA + 双傲腾 Engram + 12M 分级 KV",
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 180,
        "guard_gib": 20,
        "bench": {
            "kind": "agent",
            "dec": "183.9",
            "pre": "8172 / 8278",
            "title": (
                "2026-12-05 XFlare v2.2 纯 Rust 引擎同机实测（零运行期 Python，三语料 53K token 实测 ΔNLL=+0.000381 vs bf16，优于官方门禁 13×）："
                "Core-A v2（S=60 · 64K LM + 单次 MXFP8 + 跨层 99.9% 预读 + P6.4 CPU 核）："
                "5×1024 Decode CI c=4 均值 183.9 tok/s（峰值 191.8 tok/s，超越 XTier 159.8 +15.1%）、"
                "c=1 均 96.9 / 峰 106.6 tok/s（agent_bench 代码实测 97–135.7 tok/s）、GPU 热槽命中 70.6%（23,676 次换槽 0 中断）；"
                "agent_bench 256K 冷预填 8,172 tok/s（Core-B 128K 480K 达 8,278 tok/s / 62.6s），3/3 与 4/4 大海捞针 100% 召回；"
                "显存 3.16M + 8 GiB DDR5 二级 KV 池（11 会话 4.65M tok 100% 命中，续轮 TTFT 0.43–0.63 s）；双傲腾 P5800X 直挂 Engram。"
                + extra_title
            ),
        },
        "options": _common_options(core_map),
        "notes": [
            {"when": {"prestash": "0"}, "warn": True, "text": "关闭 L3 预取后单路 Decode 实测慢约 6%，建议开启 K=6。"},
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
            extra_title=" 无限制版与官方版共享 100% 一致的 268.95 GiB 四盘 XFW1 路由专家池及双傲腾 Engram 表（零额外磁盘占用）。",
        )
    return dict(sorted(models.items(), key=lambda kv: (kv[1].get("order", 100), kv[0])))
