# SPDX-License-Identifier: Apache-2.0
"""CPU-only unit tests for DeepSeek-V4.1-Flash TP2 / TP4 hybrid export hooks & geometry."""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from xflare_recipes.deepseek41_tp import (
    DS41_NUM_EXPERTS,
    DS41_NUM_MOE_LAYERS,
    MAILBOX_ABI_VERSION,
    MAILBOX_STRUCT_BYTES,
    b12x_mxfp4_expert_bytes,
    estimate_ds41_hybrid_device_bytes,
    resolve_ds41_hot_expert_ids,
    write_ds41_tp_hot_init_manifest,
)


def test_b12x_mxfp4_expert_bytes_exact():
    # Verified bit-exact against DeepSeekWeightLoader.load_experts() on SM120 Blackwell
    assert b12x_mxfp4_expert_bytes(1) == 18_800_640
    assert b12x_mxfp4_expert_bytes(2) == 9_400_320
    assert b12x_mxfp4_expert_bytes(4) == 4_700_160
    assert b12x_mxfp4_expert_bytes(8) == 2_350_080


def test_estimate_hybrid_device_bytes_fits_72gb_gpus():
    tp2_bytes = estimate_ds41_hybrid_device_bytes(hot_slots=120, world_size=2, stage_tile_experts=32)
    tp4_bytes = estimate_ds41_hybrid_device_bytes(hot_slots=240, world_size=4, stage_tile_experts=32)
    # Must comfortably fit inside 2x72GB (144GB) and 4x72GB (288GB) with KV cache headroom
    assert 90 * (1024**3) < tp2_bytes < 130 * (1024**3)
    assert 170 * (1024**3) < tp4_bytes < 220 * (1024**3)


def test_hot_init_manifest_roundtrip(tmp_path: Path):
    hot_ids = resolve_ds41_hot_expert_ids(hot_slots=140)
    assert len(hot_ids) == DS41_NUM_MOE_LAYERS
    assert all(len(r) == 140 for r in hot_ids)
    assert all(0 <= e < DS41_NUM_EXPERTS for e in hot_ids[0])

    meta_path = write_ds41_tp_hot_init_manifest(
        tmp_path,
        world_size=2,
        hot_ids_per_layer=hot_ids,
        stage_tile_experts=32,
        devices=[0, 4],
    )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    assert data["world_size"] == 2
    assert data["devices"] == [0, 4]
    assert data["hot_slots"] == 140
    assert data["stage_tile_experts"] == 32
    assert data["mailbox_abi_version"] == MAILBOX_ABI_VERSION
    assert data["mailbox_struct_bytes"] == MAILBOX_STRUCT_BYTES
    assert data["context_recall"] is True
    assert len(data["hot_eids"]) == DS41_NUM_MOE_LAYERS


def test_tp2_ring8_and_tp4_double_bank_geometry():
    from xflare_recipes.hybrid_moe import HybridMoeConfig

    # TP2 Ultra S=129: 384 - 129 = 255 cold + 1 swap spare = exact 8 x 32 tiles (fits ring8 0-DMA norm_b!)
    tp2_cold = DS41_NUM_EXPERTS - 129
    tp2_tiles = (tp2_cold + 1 + 31) // 32
    assert tp2_tiles == 8
    tp2_bytes = estimate_ds41_hybrid_device_bytes(hot_slots=129, world_size=2, stage_tile_experts=32, stage_ring_bufs=8)
    assert 95 * (1024**3) < tp2_bytes < 120 * (1024**3)

    # TP4 Ultra c=24 S=264 + Double-Bank 2x4 ring8: 384 - 264 = 120 cold + 1 spare = 4 tiles -> 2 * 4 == 8
    tp4_cold = DS41_NUM_EXPERTS - 264
    tp4_tiles = (tp4_cold + 1 + 31) // 32
    assert tp4_tiles == 4
    assert 2 * tp4_tiles <= 8
    tp4_bytes = estimate_ds41_hybrid_device_bytes(hot_slots=264, world_size=4, stage_tile_experts=32, stage_ring_bufs=8)
    assert 185 * (1024**3) < tp4_bytes < 215 * (1024**3)

    cfg = HybridMoeConfig(
        num_layers=DS41_NUM_MOE_LAYERS,
        num_experts=DS41_NUM_EXPERTS,
        hidden_size=5120,
        intermediate_size=576,
        top_k=8,
        hot_slots=264,
        stage_ring_bufs=8,
        stage_double_bank=True,
    )
    assert cfg.stage_ring_bufs == 8
    assert cfg.stage_double_bank is True
