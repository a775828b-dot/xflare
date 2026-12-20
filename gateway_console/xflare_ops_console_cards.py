# SPDX-License-Identifier: Apache-2.0
"""Single-card 4+4 (Dual TP4) launch definition for XFlare Ops Console."""

from __future__ import annotations

CARD_DS41_4X2_ID = "ds41-4x2"
# Aliases kept for backwards compatibility with console internals/tests
CARD_DS41_TP8_ID = CARD_DS41_4X2_ID
DEFAULT_CARD_ID = CARD_DS41_4X2_ID

CORE_PROFILES: dict[str, dict[str, str]] = {
    "tp4_12m": {
        "core_name": "ds41-1214-tp4-e256d216-c24-img24-64k-lm4k-mc32k-rs-v052-vl",
        "label": "TP4 12M 极速版 v0.5.2 (Enc256/Dec216 Row-Shard · 24 图槽全并发多模态 · 推荐默认)",
        "default_slabs": "128",
        "hot_slots": "236",
    },
    "tp4_12m_v050": {
        "core_name": "ds41-1214-tp4-e256d216-c24-64k-lm4k-mc32k-rs-v050-vl",
        "label": "TP4 12M v0.5.0 备选 (Enc256/Dec216 Row-Shard · 2 图槽 · 单实例 12.57M KV)",
        "default_slabs": "128",
        "hot_slots": "236",
    },
    "tp4_12m_legacy": {
        "core_name": "ds41-1214-tp4-e256d216-c24-64k-lm4k-mc32k-rs-vl",
        "label": "TP4 12M 旧版备选 (Enc256/Dec216 Row-Shard · 单实例 11.77M)",
        "default_slabs": "128",
        "hot_slots": "236",
    },
    "tp4_20m": {
        "core_name": "ds41-1214-tp4-s186-c24-64k-lm4k-ring2-vl",
        "label": "TP4 20.5M 大显存版 (S=186 · 单实例 20.53M / 集群 41.06M 纯显存 KV · 1M×24 全驻留)",
        "default_slabs": "160",
        "hot_slots": "186",
    },
}

CARDS: list[dict] = [
    {
        "id": CARD_DS41_4X2_ID,
        "code": "XFlare 4+4 Cluster (TP4 + TP4) · 实例 A (GPU 0-3 / NUMA 0 :30001) + 实例 B (GPU 4-7 / NUMA 1 :30002) · 48 并发",
        "title": "DeepSeek-V4.1-Flash-1214 · XFlare 4+4 双 TP4 集群",
        "tag": "4+4 TP4+TP4",
        "mode": "4x2",
        "served_model": "DeepSeek-V4.1-Flash",
        "devices": "0,1,2,3 + 4,5,6,7",
        "backend_port": 30001,
        "backend_ports": [30001, 30002],
        "tmux_sessions": ["xf_4x2_a", "xf_4x2_b"],
        "instances": [
            {
                "name": "A",
                "port": 30001,
                "devices": "0,1,2,3",
                "numa_node": "0",
                "numa_mask": "0x1",
                "tmux": "xf_4x2_a",
                "log_file": "xflare_4x2_a.log",
                "label": "4+4 实例 A (:30001 · NUMA 0 / GPU 0-3)",
            },
            {
                "name": "B",
                "port": 30002,
                "devices": "4,5,6,7",
                "numa_node": "1",
                "numa_mask": "0x2",
                "tmux": "xf_4x2_b",
                "log_file": "xflare_4x2_b.log",
                "label": "4+4 实例 B (:30002 · NUMA 1 / GPU 4-7)",
            },
        ],
        "arch": (
            "8×RTX PRO 5000 72GB 按双路 NUMA 物理隔离切分为 2×TP4 独立副本："
            "实例 A 独占 Socket 0 (CPU 0-383, 1,142 GiB DDR5, GPU 0-3, :30001)，"
            "实例 B 独占 Socket 1 (CPU 384-767, 1,140 GiB DDR5, GPU 4-7, :30002)；"
            "单实例 24 并发 → 整机 48 并发，统一经 :8000 BLAKE2b 前缀粘滞多 Key 网关对外服务。"
        ),
        "hw": (
            "8×NVIDIA RTX PRO 5000 72GB (576 GiB 总显存 · 双路 PCIe 5.0 聚合 448 GB/s DMA) · "
            "2×AMD EPYC 9K65 (384C/768T) · 2.2 TiB DDR5 · 统一入口 :8000"
        ),
        "dec_summary": "单实例 TP4 v0.5.0 实测 C=1 294–330 / C=24 1,772–2,027 tok/s · 双实例 48 并发物理隔离",
        "pre_summary": "默认 v0.5.0 Enc256/Dec216 Row-Shard 极速版 · 单实例 64K 33.0K / 512K 30.4K / 1M 26.9K tok/s",
        "notes": [
            "两套 TP4 实例分别硬绑 NUMA 0 / NUMA 1（各自加载 1n 269 GiB XFW1 专家池 + 独立本地 Stage-DMA 通道），完全消除跨 Socket 内存与 CPU 抢占。",
            "支持在同一张 4+4 卡片内下拉切换 Core 档位（默认 12M 极速版 Enc256/Dec216 Row-Shard 集群 23.44M KV；或 20.5M 大显存版 S=186 集群 41.06M KV），默认满配 1,024 GiB (2×512 GiB) ZKV1。",
            ":8000 网关采用 BLAKE2b 前缀粘滞路由 + 最少活跃请求均衡，兼顾多轮对话高 KV 命中与 48 并发满载扩展，且支持多 Key 零重启热加载。",
        ],
        "options": [
            {
                "key": "core_profile",
                "label": "TP4 Core 档位（双实例同款）",
                "default": "tp4_12m",
                "choices": [
                    {"value": "tp4_12m", "label": "12M 极速版 v0.5.2 (Enc256/Dec216 Row-Shard · 24 图槽多模态零排队 · 推荐默认)"},
                    {"value": "tp4_12m_v050", "label": "12M v0.5.0 备选 (2 图槽 · 单实例 12.57M KV)"},
                    {"value": "tp4_12m_legacy", "label": "12M 旧版备选 (Enc256/Dec216 Row-Shard)"},
                    {"value": "tp4_20m", "label": "20.5M 大显存版 (S=186 · 集群 41.06M 纯显存 KV · 1M×24 全驻留)"},
                ],
            },
            {
                "key": "engram_storage",
                "label": "Engram 词表存放位置",
                "default": "ram",
                "choices": [
                    {"value": "ram", "label": "RAM 驻留（188.8 GiB · 极速推荐默认）"},
                    {"value": "disk", "label": "NVMe 前瞻预取（大幅省内存 · 完整专家全在 RAM）"},
                ],
            },
            {
                "key": "engram_cache_gib",
                "label": "NVMe Engram 行缓存 (仅 disk 模式)",
                "default": "0",
                "choices": [
                    {"value": "0", "label": "默认 4 GiB（实测最快且最省内存）"},
                    {"value": "16", "label": "16 GiB 行缓存"},
                ],
            },
            {
                "key": "host_kv_gib",
                "label": "单实例 Host ZKV1 二级 KV 池（集群 ×2）",
                "default": "512",
                "choices": [
                    {"value": "512", "label": "512 GiB / 实例（整机 1,024 GiB = 1 TiB ZKV1 · 拉满默认）"},
                    {"value": "400", "label": "400 GiB / 实例（整机 800 GiB ZKV1 · 标准）"},
                    {"value": "200", "label": "200 GiB / 实例（整机 400 GiB ZKV1 · 均衡）"},
                    {"value": "128", "label": "128 GiB / 实例（整机 256 GiB ZKV1 · 高余量）"},
                    {"value": "0", "label": "关闭（仅使用纯显存 KV）"},
                ],
            },
            {
                "key": "stage_slabs",
                "label": "Stage-DMA 锁页缓存槽位 (每卡)",
                "default": "128",
                "choices": [
                    {"value": "160", "label": "160 slabs/GPU（兼容 S=186/S=225 全驻留 · 0ms repack 默认）"},
                    {"value": "128", "label": "128 slabs/GPU（S=225 满驻留 · 省锁页内存）"},
                    {"value": "64", "label": "64 slabs/GPU（省锁页内存）"},
                    {"value": "16", "label": "16 slabs/GPU（极限省内存档）"},
                ],
            },
            {
                "key": "lanes",
                "label": "单实例 CPU 冷专家核数 (独占各自 NUMA)",
                "default": "96",
                "choices": [
                    {"value": "96", "label": "96 lanes / Socket（推荐默认 · 留足 OS/DMA 核）"},
                    {"value": "128", "label": "128 lanes / Socket（高并发压榨）"},
                    {"value": "64", "label": "64 lanes / Socket（低功耗档）"},
                ],
            },
            {
                "key": "prestash_k",
                "label": "L3 闲窗预取深度 (Prestash K)",
                "default": "2",
                "choices": [
                    {"value": "2", "label": "K=2（实测最优默认）"},
                    {"value": "4", "label": "K=4（更深预取）"},
                    {"value": "0", "label": "关闭 L3 预取"},
                ],
            },
            {
                "key": "dyn_swaps",
                "label": "步间锁步异步热槽置换上限",
                "default": "12",
                "choices": [
                    {"value": "12", "label": "12 槽/步（默认推荐）"},
                    {"value": "8", "label": "8 槽/步（稳态保守）"},
                    {"value": "0", "label": "关闭动态换槽"},
                ],
            },
            {
                "key": "gpu_reserve_gib",
                "label": "每卡显存安全预留",
                "default": "1.0",
                "choices": [
                    {"value": "1.0", "label": "1.0 GiB（默认推荐）"},
                    {"value": "0.5", "label": "0.5 GiB（单实例再多 +0.6M 纯显存 KV）"},
                    {"value": "2.0", "label": "2.0 GiB（高余量保守）"},
                ],
            },
        ],
    },
]


def get_card(card_id: str) -> dict | None:
    for c in CARDS:
        if c["id"] == card_id:
            return c
    return None


def get_core_name(profile: str) -> str:
    return CORE_PROFILES.get(profile, CORE_PROFILES["tp4_12m"])["core_name"]


def get_default_options(card_id: str) -> dict[str, str]:
    card = get_card(card_id)
    if not card:
        return {}
    return {opt["key"]: str(opt["default"]) for opt in card.get("options", [])}


def get_profile_hot_slots(profile: str) -> str:
    return CORE_PROFILES.get(profile, CORE_PROFILES["tp4_12m"]).get("hot_slots", "236")
