"""Private WebUI console wiring for XFlare pure-Rust SM120 Hybrid MoE (zero modifications to /data/fast/workspaces/xtier).

Registers XFlare's pure-Rust SM120 hybrid MoE launch card inside the RTX PRO 5000 launchpad console (`xtier_launcher.py`):
  - `XFLARE-GLM54-NVFP4-VL` (`:39504`, `GLM-5.4-NVFP4` v0.9.0 · 78L/106 逻辑层 GlmLoop · 原生 24L ViT · 512K 368B NVFP4 KV + 12G Host-KV · MXFP8 DFlash2 d=7 · Recall v4, `order=30`)
  - `XFLARE-DS41-1214-U` (`:39504`, `DeepSeek-V4.1-Flash-1214` Native Uncensored v0.8.0 / v2.10 / v2.9b / v2.9 · 1M, `order=29`; default Core `v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3` + rollback `v29b-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl` & `v29-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl`, `16 GiB` DDR5 Host-KV default, zero-copy dual-Optane `1214` Engram)
  - Note (2026-12-15): Production switched to `1214`; `1017` weights/Engram archived to FX700 (`/data/fast/ds41/models/DeepSeek-V4.1-Flash-1017*`) and `XFLARE-DS41` / `XFLARE-DS41-U` retired so WebUI keeps only one XFlare DS4.1 card (`XFLARE-DS41-1214-U`).
  - Note (2026-12-14): `XFLARE-GLM53` hidden from WebUI launchpad per user request (keep XTier `glm53`; code retained).
  - Note (2026-12-08): `Inkling-2-Small` archived to FX700 (`/data/fast/ds41/models/Inkling-2-Small*`); retired from both XTier & XFlare WebUI.
Shares `xtier-dev.scope`, `:8000` Usage Proxy, mutual exclusion with all production profiles and XTier cards, and power-save auto-stop/resume.
"""
from __future__ import annotations

import os
from pathlib import Path

XFLARE_REPO = Path("/data/fast/workspaces/xflare")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")
POOL_ROOT = Path("/data/fast/cold1/xflare-pools")
SERVED_MODEL = "DeepSeek-V4.1-Flash-1017"
SERVED_MODEL_1214 = "DeepSeek-V4.1-Flash-1214"
INKLING2_SERVED_MODEL = "Inkling-2-Small"
INKLING2_POOL = "Inkling-2-Small"
GLM53_SERVED_MODEL = "GLM-5.3"
GLM53_POOL = "GLM-5.3-UNCENSORED-NVFP4-NATIVE"
GLM54_SERVED_MODEL = "GLM-5.4-NVFP4"
GLM54_POOL = "GLM-5.4-NVFP4"

# Official and Uncensored 1017 share 100% bit-identical routed experts (verified across 3,200 tensors / 40 layers)
# and 188.8 GiB dual-Optane Engram tables; only 38 attn.wo_b.weight tensors differ, so XFlare 1017 Uncensored
# directly reuses the single 268.95 GiB 4x9100 PRO XFW1 pool with zero extra disk footprint.
SHARED_POOL = "DeepSeek-V4.1-Flash-1017"

# 1214 Native Uncensored uses its own 268.95 GiB 4x9100 PRO XFW1 striped pool (67.24 GiB/drive) and
# zero-copy read-only shares dual-Optane `dsv41-1214-engram` HF shards via Helios companion direct-read (0 B extra Optane).
POOL_1214 = "DeepSeek-V4.1-Flash-1214"
ENGRAM_1214_SHARDS = (
    "/data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors",
    "/data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors",
)

OFFICIAL_CORES = {
    "v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl",
        "61",
        "官方原版旗舰（v2.7 运行时）· S=61 · ZMM M=3..4 去溢出 + 64↔112 弹性 SMT (th=24) + Engram 隔离核 70/71 · 1.53M 显存 + 8G DDR5 KV · agent_bench R1/R2 114.0/112.3 · speed4 c=2/4 160.4 / 207.2 tok/s",
    ),
}

UNCENSORED_CORES = {
    "v27-ds41-1017u-s61-1m-gb64-lm2k-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v27-ds41-1017u-s61-1m-gb64-lm2k-d7-nvfp4-vl",
        "61",
        "1017 无限制版旗舰（v2.7 · 单会话 1M）· S=61 · 1.646M 显存 + 8G DDR5 KV · ZMM M=3..4 去溢出 + 64↔112 弹性 SMT (th=24) + Engram 隔离核 70/71 · 启动 33.4s (-14.7%) · 首请求 TTFT 0.24s (3.9×) · c=2/4 152.2 / 209.9 (峰 217.1) · 81K 预填 9,448 tok/s",
    ),
    "v26-ds41-s61-lm2k-t32-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v26-ds41-s61-lm2k-t32-d7-nvfp4-vl",
        "61",
        "1017 无限制版回滚档（v2.6 · 512K）· S=61 · 38L 位精确 wo_b 叠加 · 1.53M 显存 + 8G DDR5 KV · agent_bench R1/R2 112.5/111.3 · speed4 c=1/2/4 112.2 / 151.7 / 199.4 tok/s",
    ),
}

UNCENSORED_1214_CORES = {
    "v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3": (
        ENV_ROOT / "cores" / "v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3",
        "61",
        "1214 单会话 1M 旗舰主力档（v0.8.0 · DS41-ASM 无损通用移植）· Op-2A/2B/2C + W4A16TopKSum + cuStreamWriteValue32_v2 零CE0阻塞 + 拓扑自适应19:10 + MPOL_INTERLEAVE + 1M+256 split_256 + Recall v3/v4 双档 + 纯 Rust xflare-gateway · 常驻 67.95 GiB · 2.67M 纯显存 + 16G DDR5 KV · 5域c=1均解 113.4 (code_py 127.7 +12.1%) · c=4 185.4–189.4 · 4K 1,563 (+8.6%) · 512K NIAH 11,314 · 53K |ΔNLL|=0.000773 · 10分钟 Agent Gate 62/62 (max mid-TTFT 1.644s) PASS",
    ),
    "v210-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3": (
        ENV_ROOT / "cores" / "v210-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3",
        "61",
        "1214 单会话 1M 旗舰主力档（v2.10 · v0.7.0 · 上游 73a95ac+2bbdfb3+ac3f26c2a）· ABI v10.4 512–2K 批预填 DMA + 1536 独立桶 + Zen4 L1D 4×6 微核 + S=61 + ring2 16K + s2b 压缩 + 4-Ring 傲腾 Engram · 常驻 67.92 GiB · 2.71M 纯显存 (2.75M 无 Host-KV) + 16G DDR5 KV (~16.95M 总池) · 1.5K/2K 1,189/1,233 · 64K/128K 11,705/11,732 · 512K NIAH 11,294 · 53K NLL 1.20967 · 10 分钟 Agent Gate + 全量无损门禁 PASS",
    ),
    "v29b-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v29b-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl",
        "61",
        "1214 单会话 1M 回滚档（v2.9b · ABI v10.4 · 4b29d05）· 512/1K/1.5K/2K 单发批预填 DMA + Zen4 L1D 4×6 微核 + L2 Phase B（1.5K +56% / 1K +34% / 512 +27% / 2K 稳态 1,001 tok/s）· 4K–128K (12.3K) & Decode 零回归 · 常驻 67.92 GiB · 2.71M 纯显存 + 16G DDR5 KV",
    ),
    "v29-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl": (
        ENV_ROOT / "cores" / "v29-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl",
        "61",
        "1214 单会话 1M 封板回滚档（v2.9 · v0.6.0 封板 · 0-ULP / TVD=0）· S=61 + ring2 16K (4178/4180 零 miss) + s2b Scale 压缩 (-11.1 GiB RAM) + 4-Ring 傲腾 Engram 隔离核 + 宿主 SAM & 因果停时 · 常驻 67.91 GiB · 2.72M 纯显存 KV (+28.6%) + 16G DDR5 KV (~16.95M 总池) · Tier 0–3 PASS",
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


GLM54_CORES = {
    "v090-glm54-nvfp4-vl-512k-kv368-dflash2-r4": (
        ENV_ROOT / "cores" / "v090-glm54-nvfp4-vl-512k-kv368-dflash2-r4",
        "16",
        "GLM-5.4-NVFP4 视觉多模态旗舰（v0.9.0 · 78L/106 逻辑层 GlmLoop · 原生 24L ViT · 512K 368B NVFP4 KV + 12G DDR5 KV · L26..53 2× 加权热槽 S=29.4 · W4A16_NATIVE Stage-DMA · 1.88G MXFP8 DFlash2 d=7 · 81 MiB Recall v4）",
    ),
}


def _core_choices(core_map: dict):
    choices = [[k, label] for k, (path, _, label) in core_map.items() if path.is_dir()]
    if not choices:
        choices = [[k, label + "（未导出）"] for k, (_, _, label) in core_map.items()]
    return choices


def _core_unavailable(core_map: dict):
    return lambda: {k: f"Core 未导出：{path}" for k, (path, _, _) in core_map.items() if not path.is_dir()}


def _build_xflare(
    o: dict,
    port: int,
    core_map: dict,
    pool_name: str = SHARED_POOL,
    served_model: str = SERVED_MODEL,
    engram_shards: tuple[str, str] | None = None,
):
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

    s2b_manifest = POOL_ROOT / f"{pool_name}-s2b" / "manifest.json"
    pool_manifest = s2b_manifest if s2b_manifest.is_file() else (POOL_ROOT / pool_name / "manifest.json")
    if not pool_manifest.is_file():
        raise ValueError(f"XFW 四盘条带池不存在：{pool_manifest}")

    seed_1214 = ENV_ROOT / "xflare-seed-1214-40l.json"
    seed_path = seed_1214 if (pool_name == POOL_1214 and seed_1214.is_file()) else (ENV_ROOT / "xflare-seed-40l.json")
    dyn_swaps = str(o.get("dynswaps", "4"))
    burst_max = "0" if dyn_swaps == "0" else "12"
    env = {
        "PORT": str(port),
        "XFLARE_SERVED_MODEL": served_model,
        "XFLARE_CORE": str(core_dir),
        "XFLARE_POOL": str(pool_manifest),
        "XFLARE_SEED_PROFILE": str(seed_path),
        "XFLARE_HOT_SLOTS": hot_slots,
        "XFLARE_LANES_PER_NODE": str(o.get("lanes", "14")),
        "XFLARE_ELASTIC_SMT_LANES": str(o.get("smt_lanes", "0")),
        "XFLARE_SMT_ROUTE_THRESH": "24",
        "XFLARE_SMT_PARK_MS": "15",
        "XFLARE_ENGRAM_PIN_BASE": "70,71,78,79,86,87,94,95",
        "XFLARE_EAGER_CPUSHARE": "1",
        "XFLARE_PRIOR_MODEL": "v2",
        "XFLARE_PRESTASH_K": str(o.get("prestash", "6")),
        "XFLARE_DYN_SWAPS": dyn_swaps,
        "XFLARE_SWAP_BURST_MAX": burst_max,
        "XFLARE_SWAP_BURST_MAX_TOKENS": "12",
        "XFLARE_SWAP_DOORKEEPER": "1",
        "XFLARE_SWAP_GPU_GUARD_US": "170",
        "XFLARE_HOST_KV_GIB": str(o.get("hostkv", "16")),
        "XFLARE_ENGRAM_CACHE_GIB": str(o.get("engram", "16")),
        "XFLARE_ENGRAM_WORKERS": "4",
        "XFLARE_ENV_ROOT": str(ENV_ROOT),
    }
    if engram_shards is not None:
        s0, s1 = engram_shards
        if not Path(s0).is_file() or not Path(s1).is_file():
            raise ValueError(f"双傲腾 Engram 原始分片缺失：{s0} / {s1}")
        env["XFLARE_ENGRAM_SHARD0"] = s0
        env["XFLARE_ENGRAM_SHARD1"] = s1
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-ds41.sh")]


def _tags_xflare(o: dict, variant: str = "1017u") -> list[str]:
    core_key = o.get("core", "")
    is_v27 = variant == "1214u" or core_key.startswith("v27-") or (variant == "1017u" and not core_key)
    if variant == "1214u":
        is_v080 = core_key.startswith("v080-") or not core_key
        is_v210 = core_key.startswith("v210-")
        is_v29b = core_key.startswith("v29b-")
        is_v29 = core_key.startswith("v29-")
        ver_tag = (
            "纯 Rust Helios v0.8.0 · DS41-ASM 无损移植 · 单会话 1M"
            if is_v080
            else (
                "纯 Rust Helios v2.10 · v0.7.0 · 单会话 1M"
                if is_v210
                else (
                    "纯 Rust Helios v2.9b · ABI v10.4 · 单会话 1M"
                    if is_v29b
                    else "纯 Rust Helios v2.9 · 单会话 1M"
                )
            )
        )
        tags = [
            ver_tag,
            "Op-2A/2B/2C + Recall v3/v4 + Rust Gateway" if is_v080 else "1214 外部权重叠加 + s2b 0-ULP 压缩",
            "W4A16TopKSum + 1M+256 split_256 + 零CE0换槽" if is_v080 else ("512–2K 单发批预填 DMA (+22%~+56%)" if (is_v210 or is_v29b) else "S=61 + ring2 16K 零 miss 跨层预填"),
            "Recall v3/v4 双档 + 0-VmLck REST" if is_v080 else "Recall v3.6 + 宿主 SAM + 因果停时",
            "W-TinyLFU 抗噪换槽",
            "原生多模态视觉 Vision",
            "2.67M 显存 KV (+16G DDR5)" if is_v080 else ("2.71M 显存 KV (+28.5%)" if (is_v210 or is_v29b) else "2.72M 显存 KV (+28.6%)"),
            "4-Ring 双傲腾 1214 Engram",
        ]
    elif variant == "1017":
        tags = [
            "纯 Rust Helios v2.7",
            "1017 官方原版权重",
            "S=61 单核热槽",
            "Recall v3",
            "W-TinyLFU 抗噪换槽",
            "原生多模态视觉 Vision",
            "1.53M 显存 KV",
            "双傲腾 1017 Engram",
        ]
    else:
        tags = [
            "纯 Rust Helios v2.7 · 单会话 1M" if is_v27 else "纯 Rust Helios v2.6 · 512K",
            "1017 38L 无限制叠加",
            "S=61 单核热槽",
            "Recall v3.5",
            "W-TinyLFU 抗噪换槽",
            "原生多模态视觉 Vision",
            "1.646M 显存 KV" if is_v27 else "1.53M 显存 KV",
            "双傲腾 1017 Engram",
        ]
    hkv = str(o.get("hostkv", "16"))
    if hkv != "0":
        if variant == "1214u":
            tot_map = {"16": "~16.95M", "12": "~13.4M", "8": "~9.8M"}
            tags.append(f"+{hkv}G DDR5 KV ({tot_map.get(hkv, '~16.95M')})")
        else:
            tags.append(f"+{hkv}G DDR5 KV (~8.7M)")
    ds = o.get("dynswaps", "4")
    tags.append(f"动态热槽 v2 {ds}↔12/步(域切换突发)" if ds != "0" else "静态热槽")
    pk = o.get("prestash", "6")
    tags.append(f"L3 预取 K={pk}" if pk != "0" else "L3 预取关")
    lanes = int(o.get("lanes", "14"))
    smt = int(o.get("smt_lanes", "0"))
    if smt > lanes:
        tags.append(f"{lanes * 8}↔{smt * 8} 弹性 SMT")
    elif lanes > 8:
        tags.append(f"{lanes * 8} 线程原生(物理核 8KiB 预取)")
    else:
        tags.append(f"{lanes * 8} 物理核")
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
            "default": "16",
            "choices": [
                ["16", "16 GiB · ~14.23M 宿主 KV + 2.72M 显存 = ~16.95M 总池（大池优先 · 末尾 4.3G 同路溢出 · 0 Swap · 推荐）"],
                ["12", "12 GiB · ~10.7M 宿主 KV + 2.72M 显存 = ~13.4M 总池（Node-0 零跨节点溢出 · 0 Swap）"],
                ["8", "8 GiB · ~7.1M 宿主 KV + 2.72M 显存 = ~9.8M 总池（保守占用档）"],
                ["0", "关 · 仅使用显存 KV 池"],
            ],
            "hint": "Helios 原生 PrefixCacheOffload 二级 KV 池；s2b Scale 无损压缩后每 NUMA 节点专家分片降至 32.23 GiB，默认 16 GiB 提供 ~16.95M 超大总 KV 池（全机仍余 ~59.5 GiB 空闲内存，0 Swap）；12 GiB 为 Node-0 零跨节点溢出甜点档。",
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
            "label": "CPU 专家线程",
            "default": "14",
            "choices": [
                ["14", "112 线程原生（14/NUMA · 8 物理核 8KiB L3 预取 + L3-Hot-First · 推荐）"],
                ["8", "64 物理核（8/NUMA · 可配合下方弹性 SMT）"],
                ["12", "96 线程（12/NUMA）"],
            ],
            "hint": "14/NUMA 原生 112 线程零 futex 唤醒开销（每节点留 2 逻辑核给 Helios/Engram 70-71/OS），PrestashL3 自动限定 8 物理核 + 8 KiB 中断步长 + L3-Hot-First 优先调度，单冷专家 CPU 耗时再降 -4.7%、gpu_wait_cpu 降 -6.1%。",
        },
        {
            "key": "smt_lanes",
            "label": "高并发弹性 SMT",
            "default": "0",
            "choices": [
                ["0", "关 · 原生 112 线程零唤醒开销（推荐）"],
                ["14", "112 线程弹性（仅配合 64 物理核档 · routes≥24 自动唤醒）"],
            ],
            "hint": "配合 112 线程原生档时默认关闭；若将上方切回 64 物理核，可开启 14/NUMA 弹性 SMT 在重负载（routes≥24）自动拉起至 112 线程。",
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
    variant: str = "1017u",
    served_model: str = SERVED_MODEL,
    pool_name: str = SHARED_POOL,
    engram_shards: tuple[str, str] | None = None,
) -> dict:
    if variant == "1214u":
        arch = "40 层 · 384 专家 · 1214 单会话 1M · 纯 Rust Helios v0.8.0 (DS41-ASM 无损通用移植 · Op-2A/2B/2C + W4A16TopKSum + cuStreamWriteValue32_v2 零CE0阻塞 + 拓扑自适应19:10 + MPOL_INTERLEAVE + 1M+256 split_256 + Recall v3/v4 双档 + 纯 Rust xflare-gateway) + 原生 Vision + 16.9M 分级 KV (2.67M+16G)"
        core_hint = (
            "DeepSeek-V4.1-Flash-1214 单会话 1M 旗舰主力档（XFlare v0.8.0，默认 v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3，保留 v210 / v29b / v29 三代回滚档）："
            "零上游源码改动完成 DS41-ASM 无损通用移植（Op-2A/2B/2C + W4A16TopKSum + cuStreamWriteValue32_v2 零CE0阻塞 + 拓扑自适应19:10 + MPOL_INTERLEAVE + 1M+256 split_256 + Recall v3/v4 双档 + 纯 Rust xflare-gateway），"
            "通过全量 6 道无损发版门禁：Copy 0/28、T15 PASS (c=1 104.11 +6.3%)、Quality 9/9、Multimodal 6/6、NIAH 3/3 (512K 11,314 tok/s)、53K |ΔNLL|=0.000773 (NLL 1.21044)、nsys Op-2A/2B/2C & W4A16TopKSum 实锤命中、Live xflare-gateway PNG 重编码 100% KV 命中、10 分钟经 xflare-gateway 转发 Agent Gate 62/62 PASS (mid-band max 1.644s)。"
        )
        bench = {
            "kind": "agent",
            "dec": "104.1–127.7 / 140.4–146.7 / 185.4–189.4",
            "pre": "1563 (4K) / 10308 (128K) / 11314 (512K) / 11019 (933K)",
            "title": (
                "2026-12-29 XFlare v0.8.0（DS41-ASM 无损通用移植）· DeepSeek-V4.1-Flash-1214 单会话 1M 全量 6 门禁与 v210 同口径 A/B 实测："
                "Core `v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3`（74 图，常驻 67.95 GiB，2.67M 纯显存 + 16 GiB DDR5 KV，冷启 31.5s，est_step 36.82ms vs v210 37.73ms [10分钟实战 26.58ms]，avg_cpu 346.4us，timeouts=0，Swap +0 B）："
                "5 域 c=1 均解 113.37 tok/s vs v210 110.01 (+3.1%，code_py 127.65 +12.1%，code_json 149.81 +8.1%)，c=4 185.43–189.42，T15 c=1 104.11 (+6.3%)，4K 预填 1,563 (+8.6%)，933K 冷预填 11,018.5 (+1.6%)；"
                "c=1 Recall v4 (81.01 MiB GPU SAM, 0-VmLck) 20K 代码重构 115.59 tok/s；全套无损门禁 Copy 0/28、Quality 9/9、Multimodal 6/6、NIAH 3/3 (512K 11,314)、53K |ΔNLL|=0.000773 (NLL 1.21044)、nsys Op-2A/2B/2C & W4A16TopKSum 实锤命中、Live xflare-gateway PNG 重编码 100% KV 命中、10 分钟经 xflare-gateway 转发 Agent Gate 62/62 (mid-band max 1.644s) 与 WebUI :8090→:8000 E2E 全 PASS。"
            ),
        }
    elif variant == "1017":
        arch = "40 层 · 384 专家 · 1017 官方原版 · 纯 Rust Helios v2.7 (S=61 · 宽 M=1..12 + 64↔112 弹性 SMT + Engram 隔离核 70/71) + W-TinyLFU 换槽 + Recall v3 + 原生 Vision + 双傲腾 Engram + 8.6M 分级 KV"
        core_hint = (
            "DeepSeek-V4.1-Flash-1017 官方原版 Core（v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl，运行于 XFlare v2.7 纯 Rust 弹性多核运行时）："
            "S=61 单核热槽 + 1.53M 显存 KV + 8 GiB DDR5 二级 KV（~8.6M 总池），与 1017 无限制版 100% 共享 268.95 GiB 四盘 XFW1 专家池与双傲腾 Engram；"
            "实测 agent_bench（64K→500K）R1/R2 长回复 114.0 / 112.3 tok/s（accept 3.15 / 3.13，64K/500K 冷预填 8,891 / 8,844 tok/s），"
            "speed4 c=1/2/4 达 111.2–116.9 / 160.4 / 207.2 tok/s（41.6 ms/步，0 中断 0 超时）。"
        )
        bench = {
            "kind": "agent",
            "dec": "114.0 / 160.4 / 207.2",
            "pre": "8891 / 8844 / 10268",
            "title": (
                "2026-12-09/15 XFlare v2.7 · DeepSeek-V4.1-Flash-1017 官方原版同机实测（零运行期 Python，与 1017 无限制版 100% 共享 4×9100 PRO XFW1 与双傲腾 Engram）："
                "Core `v25-ds41-official-s61-lm2k-t32-d7-nvfp4-vl`（S=61 · 1.53M 显存 + 8 GiB DDR5 KV · 宽 M=1..12 + 64↔112 弹性 SMT + W-TinyLFU 换槽 + Recall v3 + 原生 Vision）："
                "agent_bench（64K→500K）R1/R2 长回复 114.0 / 112.3 tok/s（accept 3.15 / 3.13，64K/500K 冷预填 8,891 / 8,844 tok/s，续轮中位 TTFT 0.51–0.62 s）；"
                "speed4（16K×3000）c=1/2/4 达 111.2–116.9 / 160.4 / 207.2 tok/s（41.6 ms/步，GPU 热命中 69.9%，0 中断 0 超时）。"
            ),
        }
    else:
        arch = "40 层 · 384 专家 · 1017 无限制版 · 纯 Rust Helios v2.7 (单会话 1M · S=61 · ZMM M=3..4 去溢出 + 64↔112 弹性 SMT + Engram 隔离核 70/71) + W-TinyLFU 换槽 + Recall v3.5 + 原生 Vision + 双傲腾 Engram + 8.7M 分级 KV"
        core_hint = (
            "v2.7 弹性多核 1M 升级版（默认 Core `v27-ds41-1017u-s61-1m-gb64-lm2k-d7-nvfp4-vl`，保留 `v26` 回滚档）："
            "升级上游 Helios + FlashInfer/b12x、消除 MXFP4 M=3..4 ZMM 溢出并向量化激活写回、增加 24576 预填中点图、将 Helios Engram 线程从 CPU 2/3 隔离至空闲核 70/71 消除 Node-0 核冲突，"
            "单会话上下文由 512K 扩至 1M（显存 KV 1.53M→1.646M）；较 v2.6 基线实测冷启 39.1→33.4s (-14.7%)、首请求 TTFT 0.954→0.243s (3.9×)、"
            "c=2 148.0→152.2 (+2.8%)、c=4 198.0→209.9 (峰 217.1，+6.0%)、81K 预填 8,742→9,448 (峰 9,567，+8.1%)、18K Recall TTFT 3.64→3.21s (-11.9%)，0 超时。"
        )
        bench = {
            "kind": "agent",
            "dec": "99.7 / 152.2 / 209.9 (峰 217.1)",
            "pre": "9448 / 9567 (81K)",
            "title": (
                "2026-12-15 XFlare v2.7 · DeepSeek-V4.1-Flash-1017 无限制版 1M 同口径提速实测（vs v2.6 基线，38/38 层无限制 wo_b 位精确一致）："
                "Core `v27-ds41-1017u-s61-1m-gb64-lm2k-d7-nvfp4-vl`（S=61 · 单会话 1M · 1.646M 显存 + 8 GiB DDR5 二级 KV · ZMM M=3..4 去溢出 + 64↔112 弹性 SMT [th=24] + Engram 隔离核 70/71 + Recall v3.5 + 原生 Vision）："
                "冷启 39.08→33.35s（-14.7%，Engram 准备 11.6→1.1s）、首请求 TTFT 0.954→0.243s（3.9×，decode 82.2→92.2 +12.1%）、"
                "c=2 148.00→152.17（+2.8%，峰 154.5）、c=4 198.03→209.85（+6.0%，峰 217.1，wall 163.8→171.5）、"
                "81K 冷预填 8,742→9,448 tok/s（+8.1%，峰 9,567）、18K Recall TTFT 3.640→3.208s（-11.9%），0 超时、HugePages=0。"
            ),
        }
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 39504,
        "served": served_model,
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
        "build": lambda o, port, cm=core_map, pn=pool_name, sm=served_model, es=engram_shards: _build_xflare(
            o, port, cm, pn, sm, es
        ),
        "tags": lambda o, v=variant: _tags_xflare(o, variant=v),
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
        "XFLARE_KV_COMPRESSION": "cpu",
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


def _build_xflare_glm54(o: dict, port: int, core_map: dict, pool_name: str = GLM54_POOL):
    for i in range(1, 5):
        if not os.path.ismount(f"/data/fast/cold{i}"):
            raise ValueError(f"9100 PRO /data/fast/cold{i} 未挂载，拒绝启动")

    default_key = next(iter(core_map))
    core_key = o.get("core", default_key)
    if core_key not in core_map or not core_map[core_key][0].is_dir():
        for k, (cp, _, _) in core_map.items():
            if cp.is_dir():
                core_key = k
                break
    core_dir, hot_slots, _ = core_map[core_key]
    if not core_dir.is_dir():
        raise ValueError(f"XFlare GLM-5.4 Core 不存在：{core_dir}")

    pool_manifest = POOL_ROOT / pool_name / "manifest.json"
    if not pool_manifest.is_file():
        raise ValueError(f"GLM-5.4 Native-NVFP4 四盘条带池不存在：{pool_manifest}")

    hostkv = str(o.get("hostkv", "12"))
    cold_tail = str(o.get("coldtail", "8.5" if hostkv != "0" else "5.0"))
    seed_prof = XFLARE_REPO / "bench" / "results" / "v090_glm54_20261229" / "glm54_hot_profile_full.json"
    env = {
        "PORT": str(port),
        "XFLARE_SERVED_MODEL": GLM54_SERVED_MODEL,
        "XFLARE_CORE": str(core_dir),
        "XFLARE_POOL": str(pool_manifest),
        "XFLARE_HOT_SLOTS": hot_slots,
        "XFLARE_LANES_PER_NODE": str(o.get("lanes", "14")),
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
    if seed_prof.is_file():
        env["XFLARE_SEED_PROFILE"] = str(seed_prof)
    return env, [str(XFLARE_REPO / "scripts" / "run-xflare-glm54.sh")]


def _tags_xflare_glm54(o: dict) -> list[str]:
    hkv = str(o.get("hostkv", "12"))
    tags = [
        "纯 Rust Helios v0.9.0 · GlmLoop 106 逻辑层",
        "原生 24L BF16 ViT 视觉多模态",
        "512K 纯显存 368B NVFP4 KV",
    ]
    if hkv != "0":
        tags.append(f"+{hkv}G DDR5 KV (0 Swap)")
    else:
        tags.append("纯显存 512K 极速")
    tags.append("L26..53 2× 热槽 (S=29.4) + W4A16_NATIVE Stage-DMA")
    tags.append("1.88G MXFP8 DFlash2 (d=7) + 81M Recall v4")
    pk = o.get("prestash", "6")
    tags.append(f"L3 预取 K={pk}" if pk != "0" else "L3 预取关")
    lanes = int(o.get("lanes", "14"))
    tags.append(f"{lanes * 8} 线程 (8-NUMA 拓扑自适应)")
    return tags


def _glm54_options(core_map: dict):
    choices = _core_choices(core_map)
    default_core = choices[0][0]
    return [
        {
            "key": "core",
            "label": "编译 Core 档位",
            "default": default_core,
            "choices": choices,
            "unavailable": _core_unavailable(core_map),
            "hint": "GLM-5.4-NVFP4 (GlmLoop 78物理/106逻辑层 · 256E) 单卡 72 GB SM120 旗舰：原生 24L ViT + 512K 368B NVFP4 KV + L26..53 2.0× 加权背包热槽 (S=29.4) + W4A16_NATIVE 无损 Stage-DMA + 1.88 GiB MXFP8 DFlash2 (d=7) + 81 MiB Recall v4。",
        },
        {
            "key": "hostkv",
            "label": "DDR5 二级 KV 池",
            "default": "12",
            "choices": [
                ["12", "12 GiB · 512K 纯显存 + 12G 宿主前缀缓存（8.5% O_DIRECT 冷尾 · CPU 无损压缩 · 0 Swap · 推荐）"],
                ["0", "关 · 仅 512K 纯显存 KV（5% 冷尾）"],
            ],
            "hint": "Helios 原生 PrefixCacheOffload 二级 KV 池，368B NVFP4 页零误编码直通，保证 0 B Swap。",
        },
        {
            "key": "dynswaps",
            "label": "抗抖动动态换槽",
            "default": "8",
            "choices": [
                ["8", "8 专家/步 · W-TinyLFU Doorkeeper + cuStreamWriteValue32_v2（推荐）"],
                ["4", "4 专家/步 · 保守换槽"],
                ["0", "关 · 纯静态热槽"],
            ],
            "hint": "零 CE0 阻塞 W-TinyLFU 热换槽，对双循环 L26..53 天然 2× 累积热度。",
        },
        {
            "key": "prestash",
            "label": "闲窗 L3 预取 (K)",
            "default": "6",
            "choices": [
                ["6", "K=6 · 16 KiB 条带预取（实测最优 · 推荐）"],
                ["0", "关 · 纯按需 DDR5 读"],
            ],
            "hint": "注意力闲窗预取冷专家至 Zen 4 L3 缓存。",
        },
        {
            "key": "lanes",
            "label": "CPU 专家线程",
            "default": "14",
            "choices": [
                ["14", "112 线程（14/NUMA · 拓扑自适应 19:10 · 推荐）"],
                ["16", "128 线程（16/NUMA · 全 SMT）"],
                ["8", "64 物理核（8/NUMA）"],
            ],
            "hint": "8-NUMA NPS4 拓扑自适应权重，14/NUMA 留出 2 SMT 核服务网络/网关与 io_uring 冷尾。",
        },
    ]


def _make_glm54_card(model_id: str, name: str, code: str, order: int, core_map: dict) -> dict:
    return {
        "id": model_id,
        "name": name,
        "code": code,
        "order": order,
        "port": 39504,
        "served": GLM54_SERVED_MODEL,
        "spec": "DFlash2",
        "arch": "78 物理 / 106 逻辑层 GlmLoop · 256E Native-NVFP4 (L26..53 2× 热槽 S=29.4) · 原生 24L BF16 ViT · 512K 368B NVFP4 KV + 12G Host-KV · W4A16_NATIVE Stage-DMA · 1.88G MXFP8 DFlash2 (d=7) · 81M Recall v4",
        "hardware": "RTX PRO 5000 72 GB · 2×EPYC 9334 NPS4 · :39504",
        "ready_timeout": 240,
        "guard_gib": 16,
        "bench": {
            "kind": "agent",
            "dec": "18.4–21.6 tok/s（工具峰 45.0 · 500K 19.4）",
            "pre": "613–839 tok/s（Stage-DMA 52 GB/s · 增量 512–1K 4.9–6.8s · L2 59×）",
            "title": "XFlare v0.9.0 · GLM-5.4-NVFP4 (24L Vision + 512K 368B NVFP4 KV + 1.88G MXFP8 DFlash2 d=7 + Recall v4 + W4A16_NATIVE Stage-DMA)",
        },
        "options": _glm54_options(core_map),
        "notes": [
            {"when": {"dynswaps": "0"}, "warn": True, "text": "关闭动态换槽会降低 L26..53 循环层热命中率，建议保持默认 8。"},
        ],
        "build": lambda o, port, cm=core_map: _build_xflare_glm54(o, port, cm, GLM54_POOL),
        "tags": _tags_xflare_glm54,
    }


def configure(models: dict) -> dict:
    """Inject single XFlare pure-Rust DS4.1 card (`XFLARE-DS41-1214-U`, 1214 Native Uncensored 1M) into WebUI console."""
    # Retired / hidden cards (production migrated to 1214; only keep XFLARE-DS41-1214-U for XFlare DS4.1)
    models.pop("xflare_inkling2", None)
    models.pop("xflare_ds41", None)
    models.pop("xflare_ds41_uncensored", None)
    models.pop("xflare_glm53", None)
    if any(p.is_dir() for p, _, _ in UNCENSORED_1214_CORES.values()):
        models["xflare_ds41_1214_uncensored"] = _make_card(
            "xflare_ds41_1214_uncensored",
            "XFlare v0.8.0 · DeepSeek V4.1 Flash 1214（单会话 1M · DS41-ASM 无损移植 · 2.67M+16G KV · S=61）",
            "XFLARE-DS41-1214-U",
            29,
            UNCENSORED_1214_CORES,
            variant="1214u",
            served_model=SERVED_MODEL_1214,
            pool_name=POOL_1214,
            engram_shards=ENGRAM_1214_SHARDS,
        )
    else:
        models.pop("xflare_ds41_1214_uncensored", None)
    if any(cp.is_dir() for cp, _, _ in GLM54_CORES.values()):
        models["xflare_glm54_nvfp4_vl"] = _make_glm54_card(
            "xflare_glm54_nvfp4_vl",
            "XFlare v0.9.0 · GLM-5.4-NVFP4 视觉多模态旗舰（512K · 24L ViT · 368B KV · DFlash2 d=7 · Recall v4）",
            "XFLARE-GLM54-NVFP4-VL",
            30,
            GLM54_CORES,
        )
    else:
        models.pop("xflare_glm54_nvfp4_vl", None)
    return models
