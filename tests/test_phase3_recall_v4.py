# SPDX-License-Identifier: Apache-2.0
"""Phase 3 (P4) verification tests for Multi-Tier Safe Context Recall v4 & v3."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from xflare_recipes.common import write_hot_init_manifest
from xflare_recipes.op2_hooks import clear_draft_logit_bias_hook, get_draft_logit_bias_hook
from xflare_recipes.ops import ensure_custom_ops_registered, load_hybrid_ops
from xflare_recipes.recall import (
    RECALL_HT3_ENTRIES,
    RECALL_HT5_ENTRIES,
    RECALL_MAX_SLOTS,
    RECALL_RING_SIZE,
    RecallState,
    resolve_recall_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resolve_recall_tier_auto_and_fail_closed() -> None:
    assert resolve_recall_tier("auto", world_size=1, max_active=1) == "v4"
    assert resolve_recall_tier("auto", world_size=1, max_active=2) == "v3"
    assert resolve_recall_tier("auto", world_size=1, max_active=4) == "v3"
    assert resolve_recall_tier("auto", world_size=2, max_active=1) == "v3"
    assert resolve_recall_tier("auto", world_size=4, max_active=16) == "v3"
    assert resolve_recall_tier("v3", world_size=1, max_active=1) == "v3"
    assert resolve_recall_tier("v4", world_size=1, max_active=1) == "v4"

    with pytest.raises(ValueError, match="requires TP1"):
        resolve_recall_tier("v4", world_size=1, max_active=4)
    with pytest.raises(ValueError, match="requires TP1"):
        resolve_recall_tier("v4", world_size=2, max_active=1)
    with pytest.raises(ValueError, match="requires TP1"):
        resolve_recall_tier("v4", world_size=4, max_active=16)
    with pytest.raises(ValueError, match="Unsupported recall_tier"):
        resolve_recall_tier("v99", world_size=1, max_active=1)


def test_write_hot_init_manifest_persists_recall_tier(tmp_path: Path) -> None:
    p_v4 = write_hot_init_manifest(tmp_path / "c_v4", [[0, 1], [2, 3]], recall_tier="v4")
    d_v4 = json.loads(p_v4.read_text(encoding="utf-8"))
    assert d_v4["recall_tier"] == "v4"

    p_v3 = write_hot_init_manifest(tmp_path / "c_v3", [[0, 1], [2, 3]])
    d_v3 = json.loads(p_v3.read_text(encoding="utf-8"))
    assert d_v3["recall_tier"] == "v3"


def test_export_ds41_tp_cli_recall_tier_fail_closed_and_auto() -> None:
    # Explicit v4 on TP2 must fail closed immediately even in --dry-run
    p_bad = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "tools/export_ds41_tp.py"),
            "--model",
            "/tmp/dummy-model",
            "--output",
            "/tmp/dummy-out",
            "--world-size",
            "2",
            "--recall-tier",
            "v4",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_bad.returncode != 0
    assert "requires TP1" in (p_bad.stderr + p_bad.stdout)

    # auto on TP2 / TP4 succeeds cleanly in --dry-run
    for ws in ("2", "4"):
        p_ok = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools/export_ds41_tp.py"),
                "--model",
                "/tmp/dummy-model",
                "--output",
                "/tmp/dummy-out",
                "--world-size",
                ws,
                "--recall-tier",
                "auto",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p_ok.returncode == 0, f"TP{ws} --dry-run failed: {p_ok.stderr}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Recall v4/v3 GPU kernel tests")
def test_recall_state_v4_zero_dummy_tensors_and_v3_full_allocation() -> None:
    ensure_custom_ops_registered()
    dev = torch.device("cuda:0")

    r_v4 = RecallState(dev, tier="v4")
    assert r_v4.is_v4
    assert r_v4.sam_ws is not None
    assert 80 * 1024 * 1024 <= r_v4.sam_ws.nbytes <= 82 * 1024 * 1024
    # Zero 1-element dummy tensors in v4 mode!
    assert r_v4.ring_tokens is None
    assert r_v4.ring_meta is None
    assert r_v4.ht_5gram is None
    assert r_v4.ht_3gram is None
    assert r_v4.slot_tail is None
    assert r_v4.slot_meta is None
    assert get_draft_logit_bias_hook() is not None

    r_v3 = RecallState(dev, tier="v3")
    assert not r_v3.is_v4
    assert r_v3.sam_ws is None
    assert r_v3.ring_tokens is not None and r_v3.ring_tokens.numel() == RECALL_RING_SIZE
    assert r_v3.ht_5gram is not None and r_v3.ht_5gram.numel() == RECALL_HT5_ENTRIES
    assert r_v3.ht_3gram is not None and r_v3.ht_3gram.numel() == RECALL_HT3_ENTRIES
    assert r_v3.slot_tail is not None and r_v3.slot_tail.shape[0] == RECALL_MAX_SLOTS
    assert get_draft_logit_bias_hook() is None
    clear_draft_logit_bias_hook()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Recall v4 kernel verification")
def test_recall_v4_prefill_packed_decode_propose_wraparound_and_trigram() -> None:
    ensure_custom_ops_registered()
    ext = load_hybrid_ops()
    dev = torch.device("cuda:0")

    ws_b = int(ext.recall_v4_ws_bytes())
    assert 80 * 1024 * 1024 <= ws_b <= 82 * 1024 * 1024
    sam_ws = torch.zeros((ws_b,), dtype=torch.uint8, device=dev)
    ext.recall_v4_init_ws(sam_ws)

    # Allocate a mini 303,232-byte SamRecallDesc buffer with mode_flags = SAM_MODE_FLAG_V4_GPU_SAM (1 << 8)
    # and enabled = 0 to prove bit 8 NEVER accidentally disables GPU SAM or N-gram!
    ctrl_u8 = torch.zeros((303232,), dtype=torch.uint8, device=dev)
    ctrl_u32 = ctrl_u8.view(torch.int32)
    ctrl_u32[0] = 0          # enabled = 0 (no host REST mounted -> 0 PCIe writes)
    ctrl_u32[5] = 1 << 8     # mode_flags = SAM_MODE_FLAG_V4_GPU_SAM (bit 8)

    # 1. Single-row prefill ingestion with repeated pattern + unique continuation
    # Pattern: [1001..1010] -> [2001, 2002, 2003, 2004, 2005, 2006] + filler + repeat prefix [1001..1009]
    prompt = (
        list(range(1001, 1011))
        + [2001, 2002, 2003, 2004, 2005, 2006]
        + list(range(5000, 5060))
        + list(range(1001, 1010))
    )
    toks = torch.tensor(prompt, dtype=torch.int64, device=dev)
    live = torch.tensor([len(prompt)], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([7], dtype=torch.int64, device=dev)

    torch.ops.xflare.recall_v4_ingest_prefill(sam_ws, ctrl_u8, toks, live, slots, gens)

    # Propose & gate with pending = 1010 and deliberately wrong draft proposals -> must override to [2001..2006]
    # and stamp exact one-hot probabilities (sum == 1.0) at first divergence!
    B, D, V = 1, 7, 4096
    submitted = torch.tensor([1], dtype=torch.uint8, device=dev)
    prefix_limits = torch.tensor([D + 1], dtype=torch.int32, device=dev)
    candidates = torch.tensor([[1010, 99, 98, 97, 96, 95, 94, 93]], dtype=torch.int64, device=dev)
    drafts = torch.tensor([[99, 98, 97, 96, 95, 94, 93]], dtype=torch.int64, device=dev)
    valid = torch.ones((B, D), dtype=torch.uint8, device=dev)
    probs = torch.full((B, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    raw_conf = torch.full((B, D), 0.5, dtype=torch.float32, device=dev)
    cal_conf = torch.zeros_like(raw_conf)
    sel_m = torch.zeros((B,), dtype=torch.int32, device=dev)
    empty_u8 = torch.zeros((0,), dtype=torch.uint8, device=dev)
    empty_f32 = torch.zeros((0,), dtype=torch.float32, device=dev)

    torch.ops.xflare.recall_v4_propose_and_gate(
        sam_ws, ctrl_u8, slots, gens, submitted, prefix_limits,
        candidates, drafts, valid, probs, raw_conf, cal_conf, sel_m, empty_u8, empty_f32
    )
    torch.cuda.synchronize()
    assert drafts[0, :6].tolist() == [2001, 2002, 2003, 2004, 2005, 2006]
    assert candidates[0, 1:7].tolist() == [2001, 2002, 2003, 2004, 2005, 2006]
    for d in range(6):
        assert abs(float(probs[0, d].sum().item()) - 1.0) < 1e-5
        assert float(probs[0, d, 2001 + d].item()) == 1.0
    # Verify ctrl->prefill_write_seq stayed 0 (0 PCIe writes when enabled == 0!)
    assert int(ctrl_u8[64:72].view(torch.int64).item()) == 0

    # 2. Multi-row packed prefill ingestion (rows=2, NO v3.6 fallback!)
    ext.recall_v4_init_ws(sam_ws)
    row0 = list(range(300, 310)) + [801, 802, 803, 804] + list(range(400, 420))
    row1 = list(range(600, 610)) + [901, 902, 903, 904] + list(range(600, 609))
    packed_toks = torch.tensor(row0 + row1, dtype=torch.int64, device=dev)
    q_start = torch.tensor([0, len(row0), len(row0) + len(row1)], dtype=torch.int32, device=dev)
    lengths = torch.tensor([len(row0), len(row1)], dtype=torch.int32, device=dev)
    p_slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    p_gens = torch.tensor([11, 12], dtype=torch.int64, device=dev)
    torch.ops.xflare.recall_v4_ingest_prefill_packed(
        sam_ws, ctrl_u8, packed_toks, q_start, lengths, p_slots, p_gens
    )
    out_meta = torch.zeros((8,), dtype=torch.int32, device=dev)
    out_toks = torch.full((16,), -1, dtype=torch.int32, device=dev)
    ext.recall_v4_query_debug(sam_ws, 1, 609, torch.empty((0,), dtype=torch.int32, device=dev), out_meta, out_toks)
    torch.cuda.synchronize()
    assert int(out_meta[0].item()) == 1, f"packed prefill row1 must match, meta={out_meta.tolist()}"
    assert out_toks[:4].tolist() == [901, 902, 903, 904]

    # 3. >1M wraparound reset: ingest 17 x 65,536 = 1,114,112 tokens so wraparound triggers cleanly
    # and clears online_ht6 + v.edges + v.edge_next, then verify post-wrap recall works with 0 corruption!
    ext.recall_v4_init_ws(sam_ws)
    chunk_64k = torch.arange(65536, dtype=torch.int64, device=dev) % 50000 + 100
    live_64k = torch.tensor([65536], dtype=torch.int32, device=dev)
    for step in range(15):
        g = torch.tensor([100 + step], dtype=torch.int64, device=dev)
        torch.ops.xflare.recall_v4_ingest_prefill(sam_ws, ctrl_u8, chunk_64k, live_64k, slots, g)
    # Push num_tokens to 983,054 + 1 + 65,500 = 1,048,555 so the very next post_wrap (len=63) triggers wraparound
    filler = chunk_64k[:65500].contiguous()
    filler_live = torch.tensor([65500], dtype=torch.int32, device=dev)
    torch.ops.xflare.recall_v4_ingest_prefill(
        sam_ws, ctrl_u8, filler, filler_live, slots, torch.tensor([199], dtype=torch.int64, device=dev)
    )
    # 17th chunk triggers >1M wraparound reset and writes a fresh unique pattern
    post_wrap = (
        list(range(70001, 70011))
        + [88001, 88002, 88003, 88004]
        + list(range(75000, 75040))
        + list(range(70001, 70010))
    )
    pw_toks = torch.tensor(post_wrap, dtype=torch.int64, device=dev)
    pw_live = torch.tensor([len(post_wrap)], dtype=torch.int32, device=dev)
    pw_gen = torch.tensor([200], dtype=torch.int64, device=dev)
    torch.ops.xflare.recall_v4_ingest_prefill(sam_ws, ctrl_u8, pw_toks, pw_live, slots, pw_gen)
    ext.recall_v4_query_debug(sam_ws, 0, 70010, torch.empty((0,), dtype=torch.int32, device=dev), out_meta, out_toks)
    torch.cuda.synchronize()
    assert int(out_meta[0].item()) == 1, f"post-wrap query must succeed, meta={out_meta.tolist()}"
    assert int(out_meta[5].item()) == len(post_wrap), "num_tokens must reset cleanly after >1M wraparound"
    assert out_toks[:4].tolist() == [88001, 88002, 88003, 88004]

    # 4. Decode ingest + Session Trigram soft log-prior step verification (strict dominance c0 >= 8)
    ext.recall_v4_init_ws(sam_ws)
    # Seed 10 repetitions of trigram (51, 52) -> 53 via decode ingest on slot 0, gen 300
    dec_gen = torch.tensor([300], dtype=torch.int64, device=dev)
    for _ in range(10):
        cands = torch.tensor([[51, 52, 53, 54]], dtype=torch.int64, device=dev)
        emitted = torch.tensor([[52, 53, 54, 55]], dtype=torch.int64, device=dev)
        ecnt = torch.tensor([3], dtype=torch.int32, device=dev)
        torch.ops.xflare.recall_v4_ingest_decode(sam_ws, ctrl_u8, slots, dec_gen, cands, emitted, ecnt)

    # Apply trigram soft prior at prefix_offset=1 with pending=51, candidates[0, 0]=52 -> boosts logit[53]!
    pending_tbl = torch.full((8,), 51, dtype=torch.int64, device=dev)
    cand_mat = torch.tensor([[52, 0, 0, 0]], dtype=torch.int64, device=dev)
    draft_logits = torch.zeros((1, 256), dtype=torch.float32, device=dev)
    torch.ops.xflare.recall_v4_apply_ngram_prior_step(
        sam_ws, ctrl_u8, pending_tbl, cand_mat, 1, slots, draft_logits, 0.45
    )
    torch.cuda.synchronize()
    assert float(draft_logits[0, 53].item()) > 0.0, "Dominant trigram (51, 52)->53 must apply positive soft prior"
    assert float(draft_logits[0, 53].item()) <= 0.1001, "Soft prior must remain bounded <= 0.10"
    assert float(draft_logits[0, 54].item()) == 0.0, "Non-trigram tokens must remain untouched"
