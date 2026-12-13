"""Private WebUI console wiring for XFlare pure-Rust SM120 Hybrid MoE (zero modifications to /data/fast/workspaces/xtier).

Registers XFlare's pure-Rust SM120 hybrid MoE launch cards inside the RTX PRO 5000 launchpad console (`xtier_launcher.py`):
  - `XFLARE-DS41` (`:39504`, `DeepSeek-V4.1-Flash-1017` Official, `order=28`; Core `v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl`)
  - `XFLARE-DS41-U` (`:39504`, `DeepSeek-V4.1-Flash-1017` Uncensored, `order=29`; Core `v26-ds41-s61-lm2k-t32-d7-nvfp4-vl`)
  - `XFLARE-GLM53` (`:18087`, `GLM-5.3` Native-NVFP4 512K, `order=30`; Core `glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1`)
  - Note (2026-12-08): `Inkling-2-Small` architecture/NVMe-cold-tier validation is complete (released in XFlare v0.2.0) and all
    Inkling-2-Small assets have been archived to FX700 (`/data/fast/ds41/models/Inkling-2-Small*`); retired from both XTier & XFlare WebUI.
Shares `xtier-dev.scope`, `:8000` Usage Proxy, mutual exclusion with all production profiles and XTier cards, and power-save auto-stop/resume.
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
GLM53_SERVED_MODEL = "GLM-5.3"
GLM53_POOL = "GLM-5.3-UNCENSORED-NVFP4-NATIVE"

# Official and Uncensored share 100% bit-identical routed experts (verified across 3,200 tensors / 40 layers)
# and 188.8 GiB dual-Optane Engram tables; only 38 attn.wo_b.weight tensors differ, so XFlare Uncensored
# directly reuses the single 268.95 GiB 4x9100 PRO XFW1 pool with zero extra disk footprint.
SHARED_POOL = "DeepSeek-V4.1-Flash-1017"

OFFICIAL_CORES = {
    "v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl",
        "61",
        "官方原版旗舰（v2.6 运行时）· S=61 · 宽 M=1..12 + 64↔112 弹性 SMT · W-TinyLFU 抗噪换槽 · 1.53M 显存 + 8G DDR5 KV · agent_bench R1/R2 114.0/112.3 · speed4 c=2/4 160.4 / 207.2 tok/s",
    ),
}

UNCENSORED_CORES = {
    "v26-ds41-s61-lm2k-t32-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v26-ds41-s61-lm2k-t32-d7-nvfp4-vl",
        "61",
        "无限制版旗舰（v2.6）· S=61 · 38L 位精确 wo_b 叠加 · 宽 M=1..12 + 64↔112 弹性 SMT · W-TinyLFU 抗噪换槽 · Recall v3.5 · 1.57M 显存 + 8G DDR5 KV · agent_bench R1/R2 112.5/111.3 · speed4 c=1/2/4 112.2 / 151.7 / 199.4 tok/s",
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

GLM53_CORES = {
    "glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1": (
        ENV_ROOT / "cores" / "glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1",
        "20",
        "v2.8 旗舰全能版（Native-NVFP4 + Shared-NVFP4 + NVFP4 KV · S=20 加权背包 L78_MTP=64 · 64K 预填 · 587K 纯显存 + 12G DDR5 ≈ 960K 总 KV · 新 YMM 混合微核 · 64K/520K 预填 1,201/1,133 · 64K Decode 32.6 · 短文 30.7–32.4 · 520K Needle PASS）",
    ),
    "glm53-uncensored-512k-native-nvfp4-s20-v2-c1": (
        ENV_ROOT / "cores" / "glm53-uncensored-512k-native-nvfp4-s20-v2-c1",
        "20",
        "v2.7 32K 回滚版（Native-NVFP4 + Shared-NVFP4 + NVFP4 KV · S=20 均匀热槽 · 547K 纯显存 KV · 32K/64K/520K 预填 1,313/1,187/1,094 tok/s · 520K Needle PASS）",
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
        "XFLARE_ELASTIC_SMT_LANES": str(o.get("smt_lanes", "14")),
        "XFLARE_SMT_ROUTE_THRESH": "16",
        "XFLARE_SMT_PARK_MS": "15",
        "XFLARE_PRESTASH_K": str(o.get("prestash", "6")),
        "XFLARE_DYN_SWAPS": str(o.get("dynswaps", "4")),
        "XFLARE_SWAP_DOORKEEPER": "1",
        "XFLARE_SWAP_GPU_GUARD_US": "170",
        "XFLARE_HOST_KV_GIB": str(o.get("hostkv", "8")),
        "XFLARE_ENGRAM_CACHE_GIB": str(o.get("engram", "16")),
        "XFLARE_ENGRAM_WORKERS": "0",
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-ds41.sh")]


def _tags_xflare(o: dict, official: bool = False) -> list[str]:
    tags = [
        "纯 Rust Helios v2.6",
        "官方原版权重" if official else "38L 无限制叠加",
        "S=61 单核热槽",
        "Recall v3" if official else "Recall v3.5",
        "W-TinyLFU 抗噪换槽",
        "原生多模态视觉 Vision",
        "1.53M 显存 KV" if official else "1.57M 显存 KV",
        "双傲腾 Engram",
    ]
    hkv = o.get("hostkv", "8")
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 KV (~8.6M)")
    ds = o.get("dynswaps", "4")
    tags.append(f"动态热槽 v2 {ds}/步" if ds != "0" else "静态热槽")
    pk = o.get("prestash", "6")
    tags.append(f"L3 预取 K={pk}" if pk != "0" else "L3 预取关")
    lanes = int(o.get("lanes", "8"))
    smt = int(o.get("smt_lanes", "14"))
    tags.append(f"{lanes * 8}↔{smt * 8} 弹性 SMT" if smt > lanes else f"{lanes * 8} 核")
    return tags


def _common_options(core_map: dict, core_hint: str):
    choices = _core_choices(core_map)
    default_core = choices[0][0]
    return [
        {
            "key": "core",
            "label": "编译 Core 档位",
            "default": default_core,
            "choices": choices,
            "unavailable": _core_unavailable(core_map),
            "hint": core_hint,
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "8",
            "choices": [
                ["8", "8 GiB · ~7.1M 宿主 KV + 1.53M 显存 = ~8.6M 总池（Node-0 安全 · 推荐）"],
                ["0", "关 · 仅使用显存 1.53M KV 池"],
            ],
            "hint": "Helios 原生 PrefixCacheOffload 二级 KV 池；8 GiB 为本机 Node-0 48 GiB 精确标定值（零 kswapd0 抖动，MPOL_INTERLEAVE 0xFE 7 节点交织）。",
        },
        {
            "key": "dynswaps",
            "label": "动态热槽 v2（多槽同层）",
            "default": "4",
            "choices": [
                ["4", "4 专家/步 · 零步间溢流最优（4.07ms 影子窗 · 0 中断 · 推荐）"],
                ["6", "6 专家/步 · 较快域切换"],
                ["8", "8 专家/步 · 高频换槽（+1.3ms 步间溢流）"],
                ["0", "关 · 纯静态热槽"],
            ],
            "hint": "DynamicHotSwapper v2 经 0xEF 7-NUMA 向量化重排将单次重排压至 127 µs；ds=4 完整落入 ~4.0ms DSpark 步间影子窗内，避免 ds=8 引发的 +1.3–1.6 ms 步间溢流。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "6",
            "choices": [
                ["6", "K=6 · 快速 EMA 降序预取（推荐）"],
                ["0", "关 · 纯按需 DDR5 读"],
            ],
            "hint": "利用 GPU 注意力闲窗按快速 EMA（alpha=0.65）提前将未命中专家预读入 256 MiB L3（886 GB/s）。",
        },
        {
            "key": "lanes",
            "label": "CPU 基础物理核",
            "default": "8",
            "choices": [
                ["8", "64 物理核（8/NUMA · c=1 零 SMT 竞争 · 514 GB/s 最优）"],
                ["12", "96 线程（12/NUMA）"],
            ],
            "hint": "低 M=1..2 带宽墙区默认使用 8-NUMA 每节点 8 物理核（514 GB/s）+ 宽 M=1..12 零溢出 AVX-512 VBMI 微核。",
        },
        {
            "key": "smt_lanes",
            "label": "高并发弹性 SMT",
            "default": "14",
            "choices": [
                ["14", "112 线程（14/NUMA · routes≥16 自动启用 · 留 2 线程给 OS/CUDA · 推荐）"],
                ["0", "关 · 全程固定 64 物理核"],
            ],
            "hint": "v2.6 动态弹性 SMT：c=1 保持 64 物理核满带宽零竞争，c=2/c=4 重负载（routes≥16）零唤醒丢失拉起至 112 线程并在空闲 15ms 后自动休眠。",
        },
        {
            "key": "engram",
            "label": "Engram 行缓存",
            "default": "16",
            "choices": [
                ["16", "16 GiB · 双傲腾 P5800X 大热行缓存（0xFE 7 节点交织 · 推荐）"],
                ["8", "8 GiB"],
                ["4", "4 GiB · 保守内存占用"],
            ],
            "hint": "双傲腾 P5800X（p5800x1/2）原位只读绑定 188.8 GiB Engram 表的宿主 DRAM 缓存（节点 1..7 交织，不占 Node 0）。",
        },
    ]


def _make_card(
    model_id: str,
    name: str,
    code: str,
    order: int,
    core_map: dict,
    *,
    official: bool = False,
) -> dict:
    if official:
        arch = "40 层 · 384 专家 · 官方原版 · 纯 Rust Helios v2.6 (S=61 · 宽 M=1..12 + 64↔112 弹性 SMT) + W-TinyLFU 换槽 + Recall v3 + 原生 Vision + 双傲腾 Engram + 8.6M 分级 KV"
        core_hint = (
            "DeepSeek-V4.1-Flash-1017 官方原版 Core（v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl，运行于 XFlare v2.6 纯 Rust 弹性多核运行时）："
            "S=61 单核热槽 + 1.53M 显存 KV + 8 GiB DDR5 二级 KV（~8.6M 总池），与无限制版 100% 共享 268.95 GiB 四盘 XFW1 专家池与双傲腾 Engram；"
            "实测 agent_bench（64K→500K）R1/R2 长回复 114.0 / 112.3 tok/s（accept 3.15 / 3.13，64K/500K 冷预填 8,891 / 8,844 tok/s），"
            "v2.6 弹性 SMT 下 speed4 c=1/2/4 达 111.2–116.9 / 160.4 / 207.2 tok/s（41.6 ms/步，0 中断 0 超时）。"
        )
        bench = {
            "kind": "agent",
            "dec": "114.0 / 160.4 / 207.2",
            "pre": "8891 / 8844 / 10268",
            "title": (
                "2026-12-09 XFlare v2.6 · DeepSeek-V4.1-Flash-1017 官方原版同机实测（零运行期 Python，与无限制版 100% 共享 4×9100 PRO XFW1 与双傲腾 Engram）："
                "Core `v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl`（S=61 · 1.53M 显存 + 8 GiB DDR5 KV · 宽 M=1..12 + 64↔112 弹性 SMT + W-TinyLFU 换槽 + Recall v3 + 原生 Vision）："
                "agent_bench（64K→500K）R1/R2 长回复 114.0 / 112.3 tok/s（accept 3.15 / 3.13，64K/500K 冷预填 8,891 / 8,844 tok/s，续轮中位 TTFT 0.51–0.62 s）；"
                "v2.6 运行时下 speed4（16K×3000）c=1/2/4 达 111.2–116.9 / 160.4 / 207.2 tok/s（41.6 ms/步，GPU 热命中 69.9%，0 中断 0 超时）。"
            ),
        }
    else:
        arch = "40 层 · 384 专家 · 无限制版 · 纯 Rust Helios v2.6 (S=61 · 宽 M=1..12 + 64↔112 弹性 SMT) + W-TinyLFU 换槽 + Recall v3.5 + 原生 Vision + 双傲腾 Engram + 8.6M 分级 KV"
        core_hint = (
            "v2.6 弹性多核无损提速旗舰（S=61 · 38 层位精确无限制 wo_b 叠加 · 宽 M=1..12 零 ZMM 溢出微核 · 64↔112 动态弹性 SMT · W-TinyLFU 1-bit Doorkeeper + 3-bit 衰减防噪换槽 + GPU 慢腿保护 · Recall v3.5 原子防竞争与近距 4-gram 回退 · 原生 Vision + 静默热身）："
            "单并发坚守 64 物理核满带宽（514 GB/s），高并发（routes≥16）动态唤醒 112 线程并留 15ms 泊车窗跨越 DSpark 步间空隙，gpu_wait_cpu 由 235–241 µs 降至 166.5 µs（-30%），gpu_inter_step 降至 3.68 ms；"
            "保留 1.57M 显存 KV（>1M 底线）+ 8 GiB DDR5 二级 KV（~8.6M 总池）；"
            "实测 agent_bench（64K→500K）两轮长回复 112.5 / 111.3 tok/s（R2 +4.0%），500K 冷预填 R1 9,517 tok/s（+9.1%），续轮中位 TTFT 0.60–0.64 s；"
            "speed4（16K×3000）c=1/2/4 达 112.2 / 151.7 / 199.4 tok/s（c=2 +4.5% / c=4 +8.3%），decode_speed c=4 148.2 tok/s（+8.3%），短图与 15.6K 长图文 100% PASS，201 万次层调用 0 超时。"
        )
        bench = {
            "kind": "agent",
            "dec": "112.5 / 151.7 / 199.4",
            "pre": "10268 / 10214 / 9517",
            "title": (
                "2026-12-09 XFlare v2.6 DS4.1 弹性多核无损提速版同机全量实测（零运行期 Python，38/38 层无限制 wo_b SHA-256 精确一致）："
                "单卡生产 Core `v26-ds41-s61-lm2k-t32-d7-nvfp4-vl`（S=61 · 宽 M=1..12 零 ZMM 溢出微核 · 64↔112 动态弹性 SMT [th=16, park=15ms] · W-TinyLFU Doorkeeper + GPU 慢腿保护换槽 · Recall v3.5 原子防竞争与近距 4-gram 回退 · 原生 Vision · 1.57M 显存 + 8 GiB DDR5 二级 KV ≈ 8.6M 总池）："
                "agent_bench（64K→500K）两轮长回复 112.5 / 111.3 tok/s（R2 +4.0%），R1 500K 冷预填 9,517 tok/s（+9.1%），多轮续轮中位 TTFT 0.60–0.64 s；"
                "speed4（16K×3000，T=0）c=1/2/4 达 112.2 / 151.7 / 199.4 tok/s（c=2 +4.5% / c=4 +8.3%），decode_speed c=4 148.2 tok/s（+8.3%）；"
                "短图与 15.6K 长图文 100% PASS，201.6 万次层调用 gpu_wait_cpu 降至 166.5 µs（-30%）、gpu_inter_step 3.68 ms、200,144 次动态换槽 0 超时。"
            ),
        }
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 39504,
        "served": SERVED_MODEL,
        "spec": "DSpark",
        "arch": arch,
        "hardware": "RTX PRO 5000 · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 180,
        "guard_gib": 20,
        "bench": bench,
        "options": _common_options(core_map, core_hint),
        "notes": [
            {"when": {"prestash": "0"}, "warn": True, "text": "关闭 L3 预取后单路 Decode 实测偏慢，建议开启 K=6。"},
        ],
        "build": lambda o, port, cm=core_map: _build_xflare(o, port, cm, SHARED_POOL),
        "tags": lambda o, off=official: _tags_xflare(o, official=off),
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


def _build_xflare_glm53(o: dict, port: int, core_map: dict, pool_name: str = GLM53_POOL):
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
        raise ValueError(f"XFlare GLM-5.3 Core 不存在：{core_dir}")

    pool_manifest = POOL_ROOT / pool_name / "manifest.json"
    if not pool_manifest.is_file():
        raise ValueError(f"GLM-5.3 Native-NVFP4 四盘条带池不存在：{pool_manifest}")

    hostkv = str(o.get("hostkv", "12"))
    cold_tail = "5.0" if hostkv != "0" else "0"
    env = {
        "PORT": str(port),
        "XFLARE_SERVED_MODEL": GLM53_SERVED_MODEL,
        "XFLARE_CORE": str(core_dir),
        "XFLARE_POOL": str(pool_manifest),
        "XFLARE_SEED_PROFILE": str(ENV_ROOT / "glm53-seed-79l.json"),
        "XFLARE_HOT_SLOTS": hot_slots,
        "XFLARE_LANES_PER_NODE": str(o.get("lanes", "16")),
        "XFLARE_PRESTASH_K": str(o.get("prestash", "6")),
        "XFLARE_DYN_SWAPS": str(o.get("dynswaps", "8")),
        "XFLARE_VRAM_EXCLUSIVE": "1",
        "XFLARE_HOST_KV_GIB": hostkv,
        "XFLARE_COLD_TAIL_PCT": cold_tail,
        "XFLARE_DECODE_MISS_GPU": "0",
        "XFLARE_SWAP_DOORKEEPER": "1",
        "XFLARE_SWAP_MIN_STRIKES": "2",
        "XFLARE_SWAP_RATIO": "1.5",
        "XFLARE_SWAP_DECAY": "0.97",
        "XFLARE_SWAP_COOLDOWN": "12",
        "XFLARE_SWAP_SUBLINEAR": "1",
        "XFLARE_CONSOLE_TELEMETRY": "1",
        "XFLARE_NO_WARMUP": "0",
        "XFLARE_DROP_CACHES": "1",
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-glm53.sh")]


def _tags_xflare_glm53(o: dict) -> list[str]:
    core_key = o.get("core", next(iter(GLM53_CORES)))
    is_v5 = "v5" in core_key
    hkv = str(o.get("hostkv", "12"))
    tags = [
        "纯 Rust ABI v10.1 (v2.8)" if is_v5 else "纯 Rust ABI v10 (v2.7)",
        "原生 Native-NVFP4 + Shared-NVFP4",
        "587K 纯显存 NVFP4 KV" if is_v5 else "547K 纯显存 NVFP4 KV",
    ]
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 KV (~960K · 5% 冷尾)")
    else:
        tags.append("0% 冷尾 · 纯内存极速")
    if is_v5:
        tags.append("加权背包 L78_MTP=64 · 64K 预填")
    tags.append("W-TinyLFU 抗抖动换槽")
    pk = o.get("prestash", "6")
    tags.append(f"L3 预取 K={pk}" if pk != "0" else "L3 预取关")
    lanes = int(o.get("lanes", "16"))
    tags.append(f"{lanes * 8} 线程 (YMM 混合核)")
    return tags


def _glm53_options(core_map: dict):
    choices = _core_choices(core_map)
    default_core = choices[0][0]
    return [
        {
            "key": "core",
            "label": "编译 Core 档位",
            "default": default_core,
            "choices": choices,
            "unavailable": _core_unavailable(core_map),
            "hint": "GLM-5.3 Uncensored 79L/256E 在 72 GB SM120 单卡上的原生无损旗舰方案：路由与共享专家全 NVFP4 + 587K 纯显存 NVFP4 KV + S=20 加权背包（L78_MTP=64）+ 64K 预填 + Context Recall + 新 YMM 混合微核。",
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "12",
            "choices": [
                ["12", "12 GiB · +373K 宿主 + 587K 显存 = ~960K 总池（自动 5% O_DIRECT 冷尾 · 0 Swap · ≥9.5G 系统内存 · 推荐）"],
                ["0", "关 · 仅 587K 纯显存 KV + 0% 冷尾（纯内存短文极速 32.4 tok/s）"],
            ],
            "hint": "Helios 原生 PrefixCacheOffload 二级 KV 池（Node-0 0x0E 优先溢出 2.0s 分配，0 Swap）；40K 前缀被 520K 驱逐后回载 TTFT 由 34.8s 降至 0.51s（68.7× 提速）。",
        },
        {
            "key": "dynswaps",
            "label": "抗抖动动态换槽",
            "default": "8",
            "choices": [
                ["8", "8 专家/步 · W-TinyLFU Doorkeeper+次线性防抖（gpu_hit 23.4–25.3% · 推荐）"],
                ["4", "4 专家/步 · 保守换槽"],
                ["0", "关 · 纯静态热槽（gpu_hit 16.5%）"],
            ],
            "hint": "16-row 全 128 线程并发重排 + AVX-512 Unpack 将单次换槽压至 502–571 µs，搭配 Doorkeeper + strikes=2 + ratio=1.5 + cooldown=12，较静态热槽命中率提升 +8%。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "6",
            "choices": [
                ["6", "K=6 · 16 KiB 条带预取（实测最优 · 推荐）"],
                ["0", "关 · 纯按需 DDR5 读"],
            ],
            "hint": "实测 K=10/12 会引发 96%+ abort 并拖慢层间延迟，保持 K=6 最稳。",
        },
        {
            "key": "lanes",
            "label": "CPU 专家线程",
            "default": "16",
            "choices": [
                ["16", "128 线程（16/NUMA · YMM M=1 R=2 lo/hi + M=2 R=4 混合核 · 推荐）"],
                ["12", "96 线程（12/NUMA）"],
                ["8", "64 物理核（8/NUMA）"],
            ],
            "hint": "79L 256E 单路冷路由数 ~18–21，16/NUMA 搭配新 YMM NVFP4 混合微核（508.8 GB/s）与 Scheme-B 非均匀 8-NUMA 分片。",
        },
    ]


def _make_glm53_card(model_id: str, name: str, code: str, order: int, core_map: dict) -> dict:
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 18087,
        "served": GLM53_SERVED_MODEL,
        "spec": "MTP",
        "arch": "79 层 · 256 专家 (L0–2 Dense + L3–77 Native-NVFP4 + L78 NextN MTP=64 槽) · 587K 纯显存 NVFP4 KV + 12G DDR5 二级 KV (~960K) · 纯 Rust ABI v10.1 + YMM 混合核 + 64K Stage-DMA + O_DIRECT 冷尾 + Recall",
        "hardware": "RTX PRO 5000 72 GB · 2×EPYC 9334 NPS4 · :18087",
        "ready_timeout": 240,
        "guard_gib": 8,
        "bench": {
            "kind": "agent",
            "dec": "30.7–32.6 (纯内存 32.4)",
            "pre": "1143 / 1201 / 1133",
            "title": (
                "2026-12-13 XFlare v2.8 · GLM-5.3 Uncensored 72 GB SM120 单卡 Native-NVFP4 + NVFP4 KV 512K (c=1) 旗舰实测："
                "Core `glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1`（52.90 GiB 加载 · 17.57 GiB 纯显存 NVFP4 KV = 586,944 tok + 12 GiB DDR5 二级 KV [5,825 槽 ≈ +373K，2.0s 分配，0 Swap] ≈ 960K 总 KV 池 · S=20 加权背包 L78_MTP=64 · 64K 预填 · YMM M=1 R=2 lo/hi + M=2 R=4 混合微核 · 5.0% O_DIRECT 并行冷尾 · 9.51–10.82 GiB 可用系统内存）："
                "64K/520K 冷预填 1,200.6 / 1,133.2 tok/s（520K 较 v2 快 16.5s，7,800 块 Stage-DMA 99.8% 跨层预读），"
                "短文 Decode 30.71（纯内存 0% 冷尾 32.39 / Code 33.94）、64K Decode 32.61 tok/s，40K 前缀被 520K 驱逐后从 12G 二级 KV 回载 TTFT 仅 0.507s（vs 冷预填 34.81s，68.7× 提速），"
                "E2E 5/5 + 520K Needle (ORBIT-9472-DELTA) 全 PASS，182,092 次调用 0 超时、SwapDelta -1 MiB。"
            ),
        },
        "options": _glm53_options(core_map),
        "notes": [
            {"when": {"dynswaps": "0"}, "warn": True, "text": "关闭动态换槽后 gpu_hit 会由 ~24% 回落至 16.5%，建议保持默认 8。"},
            {"when": {"hostkv": "0"}, "warn": False, "text": "关闭 12G DDR5 二级 KV 后自动切 0% 冷尾纯内存模式（短文 Decode 32.4 tok/s，剩余系统内存约 4–5 GiB）。"},
        ],
        "build": lambda o, port, cm=core_map: _build_xflare_glm53(o, port, cm, GLM53_POOL),
        "tags": _tags_xflare_glm53,
    }


def configure(models: dict) -> dict:
    """Inject XFlare pure-Rust DS4.1 (`XFLARE-DS41`, `XFLARE-DS41-U`) and GLM-5.3 (`XFLARE-GLM53`) cards into WebUI console."""
    # Ensure archived Inkling-2-Small card is never registered
    models.pop("xflare_inkling2", None)
    if any(p.is_dir() for p, _, _ in OFFICIAL_CORES.values()):
        models["xflare_ds41"] = _make_card(
            "xflare_ds41",
            "XFlare v2.6 · DeepSeek V4.1 Flash 1017（官方 S=61 弹性多核版）",
            "XFLARE-DS41",
            28,
            OFFICIAL_CORES,
            official=True,
        )
    else:
        models.pop("xflare_ds41", None)
    if any(p.is_dir() for p, _, _ in UNCENSORED_CORES.values()):
        models["xflare_ds41_uncensored"] = _make_card(
            "xflare_ds41_uncensored",
            "XFlare v2.6 · DeepSeek V4.1 Flash 1017（无限制 S=61 弹性多核版）",
            "XFLARE-DS41-U",
            29,
            UNCENSORED_CORES,
            official=False,
        )
    else:
        models.pop("xflare_ds41_uncensored", None)
    if any(p.is_dir() for p, _, _ in GLM53_CORES.values()):
        models["xflare_glm53"] = _make_glm53_card(
            "xflare_glm53",
            "XFlare v2.8 · GLM-5.3 Uncensored（72G 单卡 Native-NVFP4 512K）",
            "XFLARE-GLM53",
            30,
            GLM53_CORES,
        )
    else:
        models.pop("xflare_glm53", None)
    return models
