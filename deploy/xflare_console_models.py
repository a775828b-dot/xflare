"""Private WebUI console wiring for XFlare v2.4 Ultimate (zero modifications to /data/fast/workspaces/xtier).

Registers ONLY the single ultimate Uncensored pure-Rust SM120 hybrid MoE launch card (`XFLARE-DS41-U`)
inside the RTX PRO 5000 launchpad console (`xtier_launcher.py`). The official checkpoint stays on XTier.
Shares `xtier-dev.scope`, `:39504`, served model name `DeepSeek-V4.1-Flash-1017`, `:8000` Usage Proxy,
mutual exclusion with all production profiles and XTier cards, and power-save auto-stop/resume.
"""
from __future__ import annotations

import os
from pathlib import Path

XFLARE_REPO = Path("/data/fast/workspaces/xflare")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")
POOL_ROOT = Path("/data/fast/cold1/xflare-pools")
SERVED_MODEL = "DeepSeek-V4.1-Flash-1017"

# Official and Uncensored share 100% bit-identical routed experts (verified across 3,200 tensors / 40 layers)
# and 188.8 GiB dual-Optane Engram tables; only 38 attn.wo_b.weight tensors differ, so XFlare Uncensored
# directly reuses the single 268.95 GiB 4x9100 PRO XFW1 pool with zero extra disk footprint.
SHARED_POOL = "DeepSeek-V4.1-Flash-1017"

UNCENSORED_CORES = {
    "v24-r5-s60-lm64k": (
        ENV_ROOT / "cores" / "v24-r5-s60-lm64k",
        "60",
        "v2.4 终极无限制旗舰（唯一锁定版）· S=60 · 64K LM（64K/256K >10K tok/s，480K 9,332 tok/s/51.4s）· 2.75M 显存/8G DDR5 KV · B=4 无损 Context Recall · 双傲腾 Engram",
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
        "纯 Rust Helios v2.4",
        "64K/256K 预填 >10K tok/s",
        "2.75M 显存 KV",
        "B=4 Context Recall",
        "双傲腾 Engram",
    ]
    hkv = o.get("hostkv", "8")
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 KV (~11.8M)")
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
                "v2.4 终极无限制旗舰（S=60 · 64K LM · 512K 上下文 · 4 并发）集成六轮剖析调优全套成果："
                "Helios 原生单 CUcontext 消除 1.036 ms 黑井上下文切分、452× 提速向量化 Engram 信箱核（0.26 ms）、"
                "57.54 GB/s Socket-0 无竞争 Layer-Ahead Stage-DMA（99.8% 命中）、Phase B L1 栈累加纯 Rust CPU 核（p50 183 µs）、"
                "B=4 独立子环无损 Context Recall 与 DynamicHotSwapper v2（48,656 次换槽 0 中断 0 超时）："
                "实测 64K/256K 冷预填 9,825–10,171 / 9,912–10,128 tok/s，480K 仅 51.4s（9,332 tok/s），256K 续轮缓存 TTFT 0.262s，3/3 NIAH 100% 召回；"
                "4 并发 Decode 多域 CI 179.2（峰 185.0）/ 同域编码 197.2（峰 207.8）/ Context Recall 244.7–257.9 tok/s；显存 2.75M + 8 GiB DDR5 二级 KV。"
            ),
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "8",
            "choices": [
                ["8", "8 GiB · ~9M 宿主 KV + 2.75M 显存 = ~11.8M 总池（Node-0 安全 · 推荐）"],
                ["0", "关 · 仅使用显存 2.75M KV 池"],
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
        "arch": "40 层 · 384 专家 · 纯 Rust Helios v2.4 + Phase B L1 VBMI + 64K LM 57.5 GB/s 单上下文 DMA + B=4 无损 Recall + 双傲腾 Engram + 11.8M 分级 KV",
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 180,
        "guard_gib": 20,
        "bench": {
            "kind": "agent",
            "dec": "179.2 / 197.2",
            "pre": "10171 / 10128",
            "title": (
                "2026-12-06 XFlare v2.4 终极无限制版同机实测（零运行期 Python，官方模型继续由 XTier 承载；"
                "三语料 53,235 token 全量精度门禁 NLL=1.20398 / PPL=3.3334，含无限制版 38 层 wo_b 权重在内 ΔNLL=+0.00455 ≤ 0.005 PASS）："
                "单卡终极 Core `v24-r5-s60-lm64k`（S=60 · 64K LM · 512K 上下文 · 4 并发 · 2.75M 显存 KV + 8 GiB DDR5 二级 KV）："
                "冷预填 64K 9,825–10,171 tok/s（6.03–6.51s）、256K 9,912–10,128 tok/s（25.29–25.83s）、480K 9,332 tok/s（51.43s），"
                "256K 多轮前缀缓存命中 99.99%（TTFT 0.262s），3/3 NIAH 100% 召回；"
                "Decode c=4 四域 5×1024 CI 179.2（峰 185.0）/ 同域编码 197.2（激进档 207.8）/ Context Recall 244.7–257.9 tok/s，"
                "c=1 均 91.9（峰 97.5，Recall 138.0–157.0 tok/s），GPU 热槽命中 72.6%（48,656 次换槽 0 中断 0 超时）；"
                "与官方版共享 100% 一致的 268.95 GiB 四盘 XFW1 路由专家池及双傲腾 P5800X Engram 表。"
            ),
        },
        "options": _common_options(core_map),
        "notes": [
            {"when": {"prestash": "0"}, "warn": True, "text": "关闭 L3 预取后单路 Decode 实测偏慢，建议开启 K=6。"},
        ],
        "build": lambda o, port, cm=core_map: _build_xflare(o, port, cm, SHARED_POOL),
        "tags": _tags_xflare,
    }


def configure(models: dict) -> dict:
    """Inject ONLY the single ultimate XFlare Uncensored card (`XFLARE-DS41-U`) into WebUI console."""
    # Ensure official XFlare card is never registered (official checkpoint runs on XTier)
    models.pop("xflare_ds41", None)
    if any(p.is_dir() for p, _, _ in UNCENSORED_CORES.values()):
        models["xflare_ds41_uncensored"] = _make_card(
            "xflare_ds41_uncensored",
            "XFlare v2.4 · DeepSeek V4.1 Flash 1017（无限制终极版）",
            "XFLARE-DS41-U",
            29,
            UNCENSORED_CORES,
        )
    return models
