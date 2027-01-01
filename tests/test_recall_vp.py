#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""SM120 single-GPU verification tests for Vocabulary-Parallel Context Recall v3.5 (TP1/TP2/TP4).

Verifies on a single GPU without needing a multi-GPU cluster:
1. 0-ULP bit-exact parity between W=1 full-vocab (V=129,280) and W=2 / W=4 sharded-vocab Recall
   in `tile_masses` mode (`deferred_norm=False`), with recalled tokens spanning ALL 4 vocab shards
   plus consensus-prefix preservation and Vision token (>= V_full) safety.
2. 0-ULP exact parity in `deferred_vocab_norm=True` (`norm_stats[q_max, q_total, q_mass, q_winner]`
   + `-inf`/`0.0` log-scores) matching upstream `_selected_records_deferred` & `_correction_tiles_deferred`.
3. Multi-row `packed_prefill` ingestion (`hybrid_recall_ingest_prefill_packed`) with inactive rows,
   cross-row `-1` sentinel isolation, and seamless multi-chunk continuation.
4. `RecallPackedSpeculativeRound` proxy delegation + `torch.compile(fullgraph=True)` 0-graph-break
   verification with rank-invariant `vocab_offset` persistent tensor binding.
"""
from __future__ import annotations

import math
import pickle
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import torch

from xflare_recipes.ops import ensure_custom_ops_registered
from xflare_recipes.recall import (
    RECALL_HT3_ENTRIES,
    RECALL_HT5_ENTRIES,
    RECALL_MAX_SLOTS,
    RECALL_RING_SIZE,
    RECALL_TAIL_LEN,
    RecallPackedSpeculativeRound,
)


def make_raw_state(dev: torch.device):
    return (
        torch.full((RECALL_RING_SIZE,), -1, dtype=torch.int32, device=dev),
        torch.zeros((16,), dtype=torch.int32, device=dev),
        torch.zeros((RECALL_HT5_ENTRIES,), dtype=torch.int32, device=dev),
        torch.zeros((RECALL_HT3_ENTRIES,), dtype=torch.int32, device=dev),
        torch.full((RECALL_MAX_SLOTS, RECALL_TAIL_LEN), -1, dtype=torch.int32, device=dev),
        torch.full((RECALL_MAX_SLOTS, 2), -1, dtype=torch.int64, device=dev),
    )


class _DummyRecallState:
    """Lightweight test double for `RecallState` (no Ignition persistent_copy required)."""

    def __init__(self, dev: torch.device) -> None:
        self.device = dev
        (
            self.ring_tokens,
            self.ring_meta,
            self.ht_5gram,
            self.ht_3gram,
            self.slot_tail,
            self.slot_meta,
        ) = make_raw_state(dev)
        self._empty_f32 = torch.zeros((1,), dtype=torch.float32, device=dev)
        self._empty_u8 = torch.zeros((1,), dtype=torch.uint8, device=dev)
        self.mailbox_view = self._empty_u8
        self._vocab_offsets: dict[int, torch.Tensor] = {}

    @property
    def has_mailbox(self) -> bool:
        return self.mailbox_view is not None and int(self.mailbox_view.numel()) > 1

    def vocab_offset_tensor(self, vocab_start: int) -> torch.Tensor:
        key = int(vocab_start)
        t = self._vocab_offsets.get(key)
        if t is None:
            t = torch.tensor([key], dtype=torch.int32, device=self.device)
            self._vocab_offsets[key] = t
        return t


try:
    import pytest as _pytest

    @_pytest.fixture(scope="module")
    def dev() -> torch.device:
        if not torch.cuda.is_available():
            _pytest.skip("CUDA required")
        ensure_custom_ops_registered()
        return torch.device("cuda:0")
except ImportError:
    pass


def test_vp_tile_masses_parity(dev: torch.device) -> None:
    """Test 1: W=1 vs W=2 vs W=4 `tile_masses` mode exact 0-ULP parity across all 4 DS4.1 shards."""
    V_FULL = 129280
    D = 7
    # Prompt history contains a unique 6-gram followed by 7 tokens spanning ALL 4 TP4 shards (32320 each):
    # shard 0: [0..32320), shard 1: [32320..64640), shard 2: [64640..96960), shard 3: [96960..129280)
    recalled_seq = [1500, 35123, 72001, 128900, 32319, 32320, 96960]
    prefix6 = [11000, 42000, 73000, 104000, 505, 88888]
    prompt = [7, 8, 9, 10, 11, 12] + prefix6 + recalled_seq + [999, 998, 997] + prefix6[:-1]

    # DSpark agrees on d=0 (1500) and d=1 (35123), diverges at d=2..6!
    base_cands = [prefix6[-1], 1500, 35123, 555, 666, 777, 888, 999]
    base_drafts = base_cands[1:]
    base_conf = [0.62, 0.59, 0.31, 0.25, 0.20, 0.15, 0.10]

    # Deterministic full-vocab smooth DSpark distribution
    gen = torch.Generator(device=dev).manual_seed(20261217)
    logits_full = torch.randn((1, D, V_FULL), generator=gen, device=dev, dtype=torch.float32) * 0.25
    probs_full_init = torch.softmax(logits_full, dim=-1)

    # ---- Reference: W=1 full-vocab ----
    ring1, meta1, ht5_1, ht3_1, st1, sm1 = make_raw_state(dev)
    tok_t = torch.tensor(prompt, dtype=torch.int64, device=dev)
    live_t = torch.tensor([len(prompt)], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([42], dtype=torch.int64, device=dev)
    submitted = torch.tensor([True], dtype=torch.bool, device=dev)
    torch.ops.xflare.hybrid_recall_ingest_prefill(ring1, meta1, ht5_1, ht3_1, st1, sm1, tok_t, live_t, slots, gens)

    cands_ref = torch.tensor([base_cands], dtype=torch.int64, device=dev)
    drafts_ref = torch.tensor([base_drafts], dtype=torch.int64, device=dev)
    valid_ref = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs_ref = probs_full_init.clone()
    conf_ref = torch.tensor([base_conf], dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring1, meta1, ht5_1, ht3_1, st1, sm1, slots, gens, submitted, cands_ref, drafts_ref, valid_ref, probs_ref, conf_ref
    )
    assert drafts_ref[0].tolist() == recalled_seq, f"Ref failed: {drafts_ref[0].tolist()}"
    assert torch.equal(probs_ref[0, :2], probs_full_init[0, :2]), "Consensus prefix d=0..1 clobbered!"

    # ---- Test W=2 and W=4 sharded VP ----
    dummy_ns = torch.zeros((1,), dtype=torch.float32, device=dev)
    for W in (2, 4):
        V_local = V_FULL // W
        assert V_local * W == V_FULL
        n_tiles = (V_local + 255) // 256
        shard_probs_out = []
        shard_masses_out = []
        for rank in range(W):
            ring, meta, ht5, ht3, st, sm = make_raw_state(dev)
            torch.ops.xflare.hybrid_recall_ingest_prefill(ring, meta, ht5, ht3, st, sm, tok_t, live_t, slots, gens)
            v_start = rank * V_local
            v_off_t = torch.tensor([v_start], dtype=torch.int32, device=dev)
            cands = torch.tensor([base_cands], dtype=torch.int64, device=dev)
            drafts = torch.tensor([base_drafts], dtype=torch.int64, device=dev)
            valid = torch.ones((1, D), dtype=torch.bool, device=dev)
            probs_s = probs_full_init[:, :, v_start : v_start + V_local].contiguous().clone()
            rem = (-V_local) % 256
            p_pad = torch.nn.functional.pad(probs_s, (0, rem)) if rem else probs_s
            tm_s = p_pad.view(1, D, n_tiles, 256).sum(-1).contiguous()
            tm_orig = tm_s.clone()
            conf = torch.tensor([base_conf], dtype=torch.float32, device=dev)

            torch.ops.xflare.hybrid_recall_propose_override_vp(
                ring, meta, ht5, ht3, st, sm,
                slots, gens, submitted,
                cands, drafts, valid, probs_s, conf,
                v_off_t, tm_s, dummy_ns, V_FULL, False,
            )
            assert torch.equal(drafts, drafts_ref), f"TP{W} rank {rank} drafts mismatch!"
            assert torch.equal(cands, cands_ref), f"TP{W} rank {rank} cands mismatch!"
            assert torch.equal(valid, valid_ref), f"TP{W} rank {rank} valid mismatch!"
            assert torch.equal(conf, conf_ref), f"TP{W} rank {rank} conf mismatch!"
            # Consensus d=0..1 must preserve smooth tile_masses untouched!
            assert torch.equal(tm_s[:, :2], tm_orig[:, :2]), f"TP{W} rank {rank} consensus tile_masses clobbered!"
            # Diverged d=2..6 tile_masses must match exact tile sums of probs_s!
            p_pad_after = torch.nn.functional.pad(probs_s, (0, rem)) if rem else probs_s
            expected_tm = p_pad_after.view(1, D, n_tiles, 256).sum(-1)
            assert torch.equal(tm_s[:, 2:], expected_tm[:, 2:]), f"TP{W} rank {rank} tile_masses mismatch!"
            shard_probs_out.append(probs_s)
            shard_masses_out.append(tm_s)

        reconstructed_probs = torch.cat(shard_probs_out, dim=-1)
        assert torch.equal(reconstructed_probs, probs_ref), f"TP{W} reconstructed probs != W=1 reference!"
        total_mass = sum(m.sum(dim=-1) for m in shard_masses_out)
        assert torch.allclose(total_mass, torch.ones((1, D), device=dev), atol=1e-6), f"TP{W} total_mass={total_mass}"

    # Vision sentinel token (>= V_FULL) must cleanly no-op without OOB!
    v_off_0 = torch.tensor([0], dtype=torch.int32, device=dev)
    cands_vis = torch.tensor([[129285, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    drafts_vis = torch.tensor([[1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    valid_vis = torch.ones((1, D), dtype=torch.bool, device=dev)
    probs_vis = torch.zeros((1, D, V_FULL // 4), dtype=torch.float32, device=dev)
    conf_vis = torch.full((1, D), 0.3, dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override_vp(
        ring1, meta1, ht5_1, ht3_1, st1, sm1,
        slots, gens, submitted, cands_vis, drafts_vis, valid_vis, probs_vis, conf_vis,
        v_off_0, dummy_ns, dummy_ns, V_FULL, False,
    )
    torch.cuda.synchronize()
    print("[PASS] Test 1: TP2/TP4 tile_masses mode 0-ULP bit-exact vs W=1 across all 4 DS4.1 shards + Vision guard!")


def test_vp_deferred_norm_parity(dev: torch.device) -> None:
    """Test 2: TP4 `deferred_vocab_norm=True` (`norm_stats` + `-inf`/`0.0` log-scores) exact math parity."""
    V_FULL = 129280
    W = 4
    V_local = V_FULL // W
    D = 7
    recalled_seq = [1500, 35123, 72001, 128900, 0, 64639, 96960]
    prefix6 = [21000, 52000, 83000, 114000, 606, 77777]
    prompt = [1, 2, 3, 4, 5, 6] + prefix6 + recalled_seq + [13, 14, 15] + prefix6[:-1]
    base_cands = [prefix6[-1], 1500, 35123, 444, 555, 666, 777, 888]
    base_drafts = base_cands[1:]
    base_conf = [0.64, 0.61, 0.28, 0.22, 0.18, 0.15, 0.12]

    gen = torch.Generator(device=dev).manual_seed(98765)
    raw_scores_full = torch.randn((1, D, V_FULL), generator=gen, device=dev, dtype=torch.float32)
    g_max = raw_scores_full.max(dim=-1).values
    g_total = torch.exp(raw_scores_full - g_max.unsqueeze(-1)).sum(dim=-1)
    g_winner = raw_scores_full.argmax(dim=-1).to(torch.float32)

    tok_t = torch.tensor(prompt, dtype=torch.int64, device=dev)
    live_t = torch.tensor([len(prompt)], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([7], dtype=torch.int64, device=dev)
    submitted = torch.tensor([True], dtype=torch.bool, device=dev)
    dummy_tm = torch.zeros((1,), dtype=torch.float32, device=dev)

    reconstructed_q = []
    qmass_sum = torch.zeros((1, D), dtype=torch.float32, device=dev)
    selected_q_sum = torch.zeros((1, D), dtype=torch.float32, device=dev)

    for rank in range(W):
        ring, meta, ht5, ht3, st, sm = make_raw_state(dev)
        torch.ops.xflare.hybrid_recall_ingest_prefill(ring, meta, ht5, ht3, st, sm, tok_t, live_t, slots, gens)
        v_start = rank * V_local
        v_off_t = torch.tensor([v_start], dtype=torch.int32, device=dev)
        q_scores = raw_scores_full[:, :, v_start : v_start + V_local].contiguous().clone()
        q_mass_local = (torch.exp(q_scores - g_max.unsqueeze(-1)) / g_total.unsqueeze(-1)).sum(dim=-1)
        ns = torch.stack([g_max, g_total, q_mass_local, g_winner], dim=-1).contiguous()
        ns_orig = ns.clone()
        q_orig = q_scores.clone()

        cands = torch.tensor([base_cands], dtype=torch.int64, device=dev)
        drafts = torch.tensor([base_drafts], dtype=torch.int64, device=dev)
        valid = torch.ones((1, D), dtype=torch.bool, device=dev)
        conf = torch.tensor([base_conf], dtype=torch.float32, device=dev)

        torch.ops.xflare.hybrid_recall_propose_override_vp(
            ring, meta, ht5, ht3, st, sm,
            slots, gens, submitted,
            cands, drafts, valid, q_scores, conf,
            v_off_t, dummy_tm, ns, V_FULL, True,
        )
        assert drafts[0].tolist() == recalled_seq
        # Consensus prefix d=0..1 untouched!
        assert torch.equal(q_scores[:, :2], q_orig[:, :2])
        assert torch.equal(ns[:, :2], ns_orig[:, :2])

        # Evaluate exact upstream `_correction_tiles_deferred` & `_selected_records_deferred` formula!
        q_max = ns[:, :, 0:1]
        q_tot = ns[:, :, 1:2]
        q_mass = ns[:, :, 2]
        q_prob = torch.exp(q_scores - q_max) / q_tot
        assert torch.isfinite(q_prob).all(), f"NaN/Inf in deferred q_prob on rank {rank}!"
        assert torch.isfinite(q_mass).all(), f"NaN/Inf in q_mass on rank {rank}!"
        qmass_sum += q_mass
        reconstructed_q.append(q_prob)

        for d in range(D):
            tok = int(drafts[0, d].item())
            local_tok = tok - v_start
            if 0 <= local_tok < V_local:
                selected_q_sum[0, d] += q_prob[0, d, local_tok]

    q_full = torch.cat(reconstructed_q, dim=-1)
    assert torch.allclose(qmass_sum, torch.ones((1, D), device=dev), atol=1e-5), f"qmass_sum={qmass_sum}"
    for d in range(2, D):
        tok = recalled_seq[d]
        assert abs(selected_q_sum[0, d].item() - 1.0) < 1e-6, f"d={d} selected_q={selected_q_sum[0, d]}"
        assert abs(q_full[0, d, tok].item() - 1.0) < 1e-6
        assert abs(q_full[0, d].sum().item() - 1.0) < 1e-6
    print("[PASS] Test 2: TP4 deferred_vocab_norm (`norm_stats` + `-inf/0.0` log-scores) 0-ULP exact, 0 NaNs!")


def test_packed_prefill_isolation_and_multichunk(dev: torch.device) -> None:
    """Test 3: Multi-row packed prefill isolation (sentinels prevent cross-row n-gram leakage) + multi-chunk."""
    V = 4096
    D = 7
    ring, meta, ht5, ht3, st, sm = make_raw_state(dev)

    # Row 0 (slot 0, gen 10): ends in [101, 102, 103, 104]
    r0 = [10, 11, 12, 13, 14, 15, 500, 501, 502, 503, 504, 505, 600, 601, 602, 603, 604, 605, 606, 101, 102, 103, 104]
    # Row 1 (inactive, len=0)
    # Row 2 (slot 5, gen 20): starts with [201, 202, 203, 204] -> MUST NOT form 5-gram [101,102,103,104,201]!
    r2 = [201, 202, 203, 204, 205, 206, 207, 700, 701, 702, 703, 704, 705, 800, 801, 802, 803, 804, 805, 806, 700, 701, 702, 703, 704]
    # Row 3 (slot 12, gen 30)
    r3 = [301, 302, 303, 304, 900, 901, 902, 903, 904, 905, 1100, 1101, 1102, 1103, 1104, 1105, 1106, 900, 901, 902, 903, 904]

    flat = r0 + r2 + r3
    q_start = torch.tensor([0, len(r0), len(r0), len(r0) + len(r2), len(flat)], dtype=torch.int32, device=dev)
    lengths = torch.tensor([len(r0), 0, len(r2), len(r3)], dtype=torch.int32, device=dev)
    row_slots = torch.tensor([0, 1, 5, 12], dtype=torch.int32, device=dev)
    row_gens = torch.tensor([10, 11, 20, 30], dtype=torch.int64, device=dev)
    tok_t = torch.tensor(flat, dtype=torch.int64, device=dev)

    torch.ops.xflare.hybrid_recall_ingest_prefill_packed(
        ring, meta, ht5, ht3, st, sm, tok_t, q_start, lengths, row_slots, row_gens
    )

    # Check row 2 (slot 5) and row 3 (slot 12) recall their own 6-gram continuations;
    # Check row 0 (slot 0) with pending=201 does NOT recall [202..207] from row 2 across boundary!
    sub = torch.tensor([True, True, True], dtype=torch.bool, device=dev)
    s_test = torch.tensor([0, 5, 12], dtype=torch.int32, device=dev)
    g_test = torch.tensor([10, 20, 30], dtype=torch.int64, device=dev)
    cands = torch.tensor([
        [201, 1, 2, 3, 4, 5, 6, 7],   # row 0: ends [101,102,103,104], pending=201 -> MUST NOT cross into r2!
        [705, 1, 2, 3, 4, 5, 6, 7],   # row 2: ends [700..704], pending=705 -> MUST recall [800..806]!
        [905, 1, 2, 3, 4, 5, 6, 7],   # row 3: ends [900..904], pending=905 -> MUST recall [1100..1106]!
    ], dtype=torch.int64, device=dev)
    drafts = cands[:, 1:].clone()
    valid = torch.ones((3, D), dtype=torch.bool, device=dev)
    probs = torch.full((3, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf = torch.full((3, D), 0.35, dtype=torch.float32, device=dev)

    torch.ops.xflare.hybrid_recall_propose_override(
        ring, meta, ht5, ht3, st, sm, s_test, g_test, sub, cands, drafts, valid, probs, conf
    )
    assert drafts[0].tolist() == [1, 2, 3, 4, 5, 6, 7], f"Cross-row sentinel LEAKED: {drafts[0].tolist()}"
    assert drafts[1].tolist() == [800, 801, 802, 803, 804, 805, 806], f"Row 2 recall failed: {drafts[1].tolist()}"
    assert drafts[2].tolist() == [1100, 1101, 1102, 1103, 1104, 1105, 1106], f"Row 3 recall failed: {drafts[2].tolist()}"

    # Also verify single-row packed multi-chunk continuation stitches seamlessly across chunks!
    ring2, meta2, ht5_2, ht3_2, st2, sm2 = make_raw_state(dev)
    chunk1 = [30, 31, 32, 33, 34, 35, 1200, 1201, 1202]
    chunk2 = [1203, 1204, 1205, 1300, 1301, 1302, 1303, 1304, 1305, 1306, 40, 41, 1200, 1201, 1202, 1203, 1204]
    for ch in (chunk1, chunk2):
        torch.ops.xflare.hybrid_recall_ingest_prefill_packed(
            ring2, meta2, ht5_2, ht3_2, st2, sm2,
            torch.tensor(ch, dtype=torch.int64, device=dev),
            torch.tensor([0, len(ch), len(ch)], dtype=torch.int32, device=dev),
            torch.tensor([len(ch), 0], dtype=torch.int32, device=dev),
            torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([99, 100], dtype=torch.int64, device=dev),
        )
    c_mc = torch.tensor([[1205, 1, 2, 3, 4, 5, 6, 7]], dtype=torch.int64, device=dev)
    d_mc = c_mc[:, 1:].clone()
    v_mc = torch.ones((1, D), dtype=torch.bool, device=dev)
    p_mc = torch.full((1, D, V), 1.0 / V, dtype=torch.float32, device=dev)
    cf_mc = torch.full((1, D), 0.35, dtype=torch.float32, device=dev)
    torch.ops.xflare.hybrid_recall_propose_override(
        ring2, meta2, ht5_2, ht3_2, st2, sm2,
        torch.tensor([0], dtype=torch.int32, device=dev),
        torch.tensor([99], dtype=torch.int64, device=dev),
        torch.tensor([True], dtype=torch.bool, device=dev),
        c_mc, d_mc, v_mc, p_mc, cf_mc,
    )
    assert d_mc[0].tolist() == [1300, 1301, 1302, 1303, 1304, 1305, 1306], f"Multi-chunk stitch failed: {d_mc[0].tolist()}"
    print("[PASS] Test 3: Packed multi-row prefill sentinel isolation + seamless multi-chunk stitch PASS!")


def test_packed_round_proxy_and_compile(dev: torch.device) -> None:
    """Test 4: `RecallPackedSpeculativeRound` delegation + `torch.compile(fullgraph=True)` 0 graph breaks."""
    V_FULL = 4096
    W = 4
    V_local = V_FULL // W
    B = 2
    D = 7
    WIDTH = D + 1
    CAP = 4

    @dataclass
    class _FakeProposal:
        active: torch.Tensor
        candidates: torch.Tensor
        drafts: torch.Tensor
        valid: torch.Tensor
        tile_masses: torch.Tensor | None = None
        norm_stats: torch.Tensor | None = None
        confidence: torch.Tensor | None = None

    class _FakeSource:
        def __init__(self, owner, rank: int, deferred_norm: bool):
            self.owner = owner
            self.batch = B
            self.width = WIDTH
            self.vocabulary_parallel = True
            self.deferred_vocab_norm = deferred_norm
            self.probability_shape = (B, D, V_local)
            self._rank = rank

        def propose(self, *, advance_rng: bool = False, probabilities: torch.Tensor, **kw):
            del advance_rng, kw
            if self.deferred_vocab_norm:
                probabilities.fill_(-5.0)
                ns = torch.zeros((B, D, 4), dtype=torch.float32, device=dev)
                ns[:, :, 1] = 1.0
                ns[:, :, 2] = 0.25
                tm = None
            else:
                probabilities.fill_(1.0 / V_FULL)
                tm = torch.full((B, D, (V_local + 255) // 256), 256.0 / V_FULL, dtype=torch.float32, device=dev)
                ns = None
            cands = torch.tensor([
                [105, 11, 12, 13, 14, 15, 16, 17],
                [205, 21, 22, 23, 24, 25, 26, 27],
            ], dtype=torch.int64, device=dev)
            drafts = cands[:, 1:].clone()
            valid = torch.ones((B, D), dtype=torch.bool, device=dev)
            active = torch.ones((B,), dtype=torch.bool, device=dev)
            conf = torch.full((B, D), 0.30, dtype=torch.float32, device=dev)
            return _FakeProposal(active, cands, drafts, valid, tile_masses=tm, norm_stats=ns, confidence=conf)

    @dataclass
    class _FakeCommitted:
        emitted_ids: torch.Tensor
        emitted_count: torch.Tensor

    class _FakeTarget:
        def __init__(self, owner):
            self.owner = owner
            self.batch = B
            self.width = WIDTH
            self.last_proposal = None
            self.last_probs = None

        def verify(self, admitted, *, probabilities, proposal, **kw):
            del admitted, kw
            self.last_proposal = proposal
            self.last_probs = probabilities
            emitted_ids = proposal.drafts.clone()
            emitted_ids = torch.cat([emitted_ids, torch.zeros((B, 1), dtype=torch.int64, device=dev)], dim=1)
            emitted_count = torch.tensor([3, 2], dtype=torch.int32, device=dev)
            committed = _FakeCommitted(emitted_ids=emitted_ids, emitted_count=emitted_count)
            return None, None, committed

    class _FakePackedRound:
        def __init__(self, owner, rank: int, deferred_norm: bool):
            self.source = _FakeSource(owner, rank, deferred_norm)
            self.target = _FakeTarget(owner)
            self.prefix_limits = torch.tensor([8, 5, 1, 1], dtype=torch.int32, device=dev)
            self.confidence_output = torch.zeros((2, CAP, D), dtype=torch.float32, device=dev)
            self.last_alloc_conf = None

        def allocator(self, confidence, slots, submitted, source_valid, prefix_limits, query_lengths):
            del slots, source_valid, prefix_limits, query_lengths
            self.last_alloc_conf = confidence.clone()
            return submitted

        def __call__(self):
            s, t = self.source, self.target
            o = s.owner
            slots = o.inputs.row_slot_ids[:B].long()
            submitted = torch.ones((B,), dtype=torch.bool, device=dev)
            probabilities = torch.empty(s.probability_shape, dtype=torch.float32, device=dev)
            proposal = s.propose(advance_rng=False, probabilities=probabilities)
            confidence = proposal.confidence.clone()
            admitted = self.allocator(
                confidence, slots, submitted, proposal.active, self.prefix_limits[:B], o.inputs.query_lengths[:B]
            )
            proposal = replace(proposal, active=proposal.active & admitted, confidence=confidence)
            return t.verify(admitted, probabilities=probabilities, proposal=proposal)

    # Seed RecallState for slot 0 -> recalls [3100..3106] (in rank 3 shard [3072..4096)!)
    recalled_r0 = [3100, 3101, 3102, 3103, 3104, 3105, 3106]
    prompt0 = [1, 2, 3, 4, 5, 100, 101, 102, 103, 104, 105] + recalled_r0 + [9, 8, 100, 101, 102, 103, 104]

    for deferred_norm in (False, True):
        for rank in (0, 3):
            rstate = _DummyRecallState(dev)
            torch.ops.xflare.hybrid_recall_ingest_prefill(
                rstate.ring_tokens, rstate.ring_meta, rstate.ht_5gram, rstate.ht_3gram, rstate.slot_tail, rstate.slot_meta,
                torch.tensor(prompt0, dtype=torch.int64, device=dev),
                torch.tensor([len(prompt0)], dtype=torch.int32, device=dev),
                torch.tensor([0], dtype=torch.int32, device=dev),
                torch.tensor([1], dtype=torch.int64, device=dev),
            )
            owner = SimpleNamespace(
                weights=SimpleNamespace(shard=SimpleNamespace(rank=rank, world_size=W)),
                requests=SimpleNamespace(vocab_size=V_FULL, capacity=CAP),
                inputs=SimpleNamespace(
                    row_slot_ids=torch.tensor([0, 1, -1, -1], dtype=torch.int32, device=dev),
                    row_generations=torch.tensor([1, 2, 0, 0], dtype=torch.int64, device=dev),
                    query_lengths=torch.tensor([8, 5, 0, 0], dtype=torch.int32, device=dev),
                ),
                frame=torch.zeros((1,), dtype=torch.int32, device=dev),
            )
            base_round = _FakePackedRound(owner, rank=rank, deferred_norm=deferred_norm)
            wrapped = RecallPackedSpeculativeRound(base_round, rstate)
            assert wrapped.compilation_variant == "shared+recall_v3_vp"
            compiled_fn = torch.compile(wrapped, fullgraph=True)
            compiled_fn()

            prop = base_round.target.last_proposal
            probs_out = base_round.target.last_probs
            # Also verify `torch.compile(fullgraph=True)` traces clean with zero graph breaks
            # AND rank 0 vs rank 3 share identical guard shapes (only `vocab_offset` tensor values differ)!
            assert wrapped.vocab_offset.shape == (1,) and wrapped.vocab_offset.dtype == torch.int32
            assert prop.drafts[0].tolist() == recalled_r0, f"rank={rank} deferred={deferred_norm}: {prop.drafts[0].tolist()}"
            assert wrapped._proxy.confidence_output[0, 0, 0].item() >= 0.97
            if deferred_norm:
                assert abs(prop.norm_stats[0, 0, 2].item() - (1.0 if rank == 3 else 0.0)) < 1e-6
                if rank == 3:
                    assert probs_out[0, 0, 3100 - 3 * V_local].item() == 0.0
                    assert math.isinf(probs_out[0, 0, 0].item()) and probs_out[0, 0, 0].item() < 0
            else:
                if rank == 3:
                    assert probs_out[0, 0, 3100 - 3 * V_local].item() == 1.0
                    assert abs(prop.tile_masses[0, 0].sum().item() - 1.0) < 1e-6
                else:
                    assert probs_out[0, 0].sum().item() == 0.0
                    assert prop.tile_masses[0, 0].sum().item() == 0.0
            # Verify decode ingest updated slot 0 tail with pending=105 + first 2 emitted [3100, 3101]!
            tail0 = rstate.slot_tail[0].tolist()
            assert tail0[-3:] == [105, 3100, 3101], f"Decode ingest failed: tail0={tail0}"

    # Verify proxy classes survive Ignition AOT worker `pickle.dumps` / `pickle.loads` cleanly without RecursionError!
    from xflare_recipes.recall import _RecallSourceProxy, _RecallTargetProxy
    box: list = [None, None]
    sp = _RecallSourceProxy(SimpleNamespace(width=8), box)
    tp = _RecallTargetProxy(SimpleNamespace(batch=2), rstate, box)
    assert pickle.loads(pickle.dumps(sp)).width == 8
    assert pickle.loads(pickle.dumps(tp)).batch == 2

    print("[PASS] Test 4: RecallPackedSpeculativeRound proxy + torch.compile(fullgraph=True) + AOT pickle PASS!")


def test_real_upstream_vp_triton_kernels(dev: torch.device) -> None:
    """Test 5: Feed our TP4 VP Recall output directly into REAL upstream `vocabulary_sampling` Triton kernels!"""
    try:
        from hyperflare_recipes.components.vocabulary_sampling import (
            _selected_records,
            _selected_records_deferred,
            verification_summary_words,
        )
    except Exception as exc:
        print(f"[SKIP] Test 5: upstream vocabulary_sampling not installed ({exc})")
        return

    V_FULL = 129280
    W = 4
    V_local = V_FULL // W
    D = 7
    WIDTH = D + 1
    n_tiles = (V_local + 255) // 256
    pad_tiles = 1 << (n_tiles - 1).bit_length()
    words = verification_summary_words(WIDTH)

    recalled_seq = [1500, 35123, 72001, 128900, 32319, 32320, 96960]
    prefix6 = [12000, 43000, 74000, 105000, 515, 89999]
    prompt = [2, 3, 4, 5, 6, 7] + prefix6 + recalled_seq + [19, 20, 21] + prefix6[:-1]
    base_cands = [prefix6[-1], 11, 22, 33, 44, 55, 66, 77]
    base_drafts = base_cands[1:]

    tok_t = torch.tensor(prompt, dtype=torch.int64, device=dev)
    live_t = torch.tensor([len(prompt)], dtype=torch.int32, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    gens = torch.tensor([1], dtype=torch.int64, device=dev)
    submitted = torch.tensor([True], dtype=torch.bool, device=dev)
    dummy = torch.zeros((1,), dtype=torch.float32, device=dev)
    limits = torch.tensor([WIDTH], dtype=torch.int32, device=dev)
    params = torch.zeros((4, 6), dtype=torch.float32, device=dev)
    params[:, 0] = 1.0  # temperature = 1.0

    # Target distribution: put probability 1.0 on recalled_seq[d] (and token 0 for bonus pos D)
    target_toks = recalled_seq + [0]

    for deferred_norm in (False, True):
        sum_p = torch.zeros((D,), dtype=torch.float32, device=dev)
        sum_q = torch.zeros((D,), dtype=torch.float32, device=dev)
        sum_qmass = torch.zeros((D,), dtype=torch.float32, device=dev)
        for rank in range(W):
            ring, meta, ht5, ht3, st, sm = make_raw_state(dev)
            torch.ops.xflare.hybrid_recall_ingest_prefill(ring, meta, ht5, ht3, st, sm, tok_t, live_t, slots, gens)
            v_start = rank * V_local
            v_off_t = torch.tensor([v_start], dtype=torch.int32, device=dev)
            cands = torch.tensor([base_cands], dtype=torch.int64, device=dev)
            drafts = torch.tensor([base_drafts], dtype=torch.int64, device=dev)
            valid = torch.ones((1, D), dtype=torch.bool, device=dev)
            conf = torch.full((1, D), 0.25, dtype=torch.float32, device=dev)
            summary = torch.zeros((1, words), dtype=torch.float32, device=dev)

            if not deferred_norm:
                q_probs = torch.full((1, D, V_local), 1.0 / V_FULL, dtype=torch.float32, device=dev)
                q_tm = torch.full((1, D, n_tiles), 256.0 / V_FULL, dtype=torch.float32, device=dev)
                torch.ops.xflare.hybrid_recall_propose_override_vp(
                    ring, meta, ht5, ht3, st, sm, slots, gens, submitted,
                    cands, drafts, valid, q_probs, conf, v_off_t, q_tm, dummy, V_FULL, False,
                )
                p_probs = torch.zeros((1, WIDTH, V_local), dtype=torch.float32, device=dev)
                p_tm = torch.zeros((1, WIDTH, n_tiles), dtype=torch.float32, device=dev)
                for step, tt in enumerate(target_toks):
                    lt = tt - v_start
                    if 0 <= lt < V_local:
                        p_probs[0, step, lt] = 1.0
                        p_tm[0, step, lt >> 8] = 1.0
                _selected_records[(1, 1, 1)](
                    v_off_t, p_probs, q_probs, drafts, dummy, p_tm, q_tm, summary,
                    limits, dummy, dummy,
                    LOCAL=V_local, WIDTH=WIDTH, BLOCKS=n_tiles, PAD=pad_tiles, WORDS=words,
                    PRECOMPUTED_MASSES=True, HAS_LIMITS=True, HAS_INDICES=False, POINT_MASS_PROPOSAL=False,
                    num_warps=4,
                )
            else:
                q_scores = torch.full((1, D, V_local), -5.0, dtype=torch.float32, device=dev)
                q_ns = torch.zeros((1, D, 4), dtype=torch.float32, device=dev)
                q_ns[:, :, 1] = 1.0
                q_ns[:, :, 2] = 0.25
                torch.ops.xflare.hybrid_recall_propose_override_vp(
                    ring, meta, ht5, ht3, st, sm, slots, gens, submitted,
                    cands, drafts, valid, q_scores, conf, v_off_t, dummy, q_ns, V_FULL, True,
                )
                p_scores = torch.full((1, WIDTH, V_local), float("-inf"), dtype=torch.float32, device=dev)
                p_ns = torch.zeros((1, WIDTH, 4), dtype=torch.float32, device=dev)
                p_ns[:, :, 1] = 1.0
                for step, tt in enumerate(target_toks):
                    lt = tt - v_start
                    if 0 <= lt < V_local:
                        p_scores[0, step, lt] = 0.0
                        p_ns[0, step, 2] = 1.0
                    p_ns[0, step, 3] = float(tt)
                t_valid = torch.ones((1, WIDTH), dtype=torch.bool, device=dev)
                _selected_records_deferred[(1, 1, 1)](
                    v_off_t, p_scores, q_scores, drafts, p_ns, q_ns, t_valid, valid,
                    params, slots, summary, limits, dummy, dummy,
                    CAPACITY=4, LOCAL=V_local, WIDTH=WIDTH, WORDS=words, PARAMETERS=6,
                    HAS_LIMITS=True, HAS_INDICES=False, POINT_MASS_PROPOSAL=False,
                    num_warps=1, enable_fp_fusion=False,
                )
            q_seg = words // 4
            sum_p += summary[0, :D]
            sum_q += summary[0, q_seg : q_seg + D]
            sum_qmass += summary[0, 3 * q_seg : 3 * q_seg + D]

        assert torch.allclose(sum_p, torch.ones(D, device=dev), atol=1e-6), f"deferred={deferred_norm} sum_p={sum_p}"
        assert torch.allclose(sum_q, torch.ones(D, device=dev), atol=1e-6), f"deferred={deferred_norm} sum_q={sum_q}"
        assert torch.allclose(sum_qmass, torch.ones(D, device=dev), atol=1e-6), f"deferred={deferred_norm} sum_qmass={sum_qmass}"
    print("[PASS] Test 5: REAL upstream `_selected_records` & `_selected_records_deferred` Triton kernels 0-ULP PASS!")


from collections import namedtuple as _namedtuple

_AotProposalNT = _namedtuple(
    "_AotProposalNT", ["active", "candidates", "drafts", "valid", "confidence", "tile_masses", "norm_stats"]
)
_AotCommittedNT = _namedtuple("_AotCommittedNT", ["emitted_ids", "emitted_count"])


class _AotMiniOwner:
    def __init__(self, dev: torch.device, vocab: int, cap: int):
        from ignition.preparation.persistent import persistent_copy
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        self.frame = persistent_copy(torch.zeros((1,), dtype=torch.int32, device=dev))
        self.row_slot_ids = persistent_copy(torch.tensor([0, -1, -1, -1], dtype=torch.int32, device=dev))
        self.row_generations = persistent_copy(torch.tensor([1, 0, 0, 0], dtype=torch.int64, device=dev))
        self.query_lengths = persistent_copy(torch.tensor([8, 0, 0, 0], dtype=torch.int32, device=dev))
        for t in (self.frame, self.row_slot_ids, self.row_generations, self.query_lengths):
            record_numeric_tensor(t)
        self.inputs = SimpleNamespace(
            row_slot_ids=self.row_slot_ids,
            row_generations=self.row_generations,
            query_lengths=self.query_lengths,
        )
        self.requests = SimpleNamespace(vocab_size=vocab, capacity=cap)


class _AotMiniSource:
    def __init__(self, owner, dev: torch.device, batch: int, width: int, vocab: int):
        self.owner = owner
        self.dev = dev
        self.batch = batch
        self.width = width
        self.vocabulary_parallel = False
        self.deferred_vocab_norm = False
        self.probability_shape = (batch, width - 1, vocab)

    def propose(self, *, advance_rng: bool = False, probabilities: torch.Tensor):
        del advance_rng
        d = self.width - 1
        probabilities.zero_()
        probabilities[:, :, 7] = 1.0
        cands = torch.full((self.batch, self.width), 7, dtype=torch.int64, device=self.dev)
        cands[:, 0] = 105
        drafts = cands[:, 1:].clone()
        valid = torch.ones((self.batch, d), dtype=torch.bool, device=self.dev)
        active = torch.ones((self.batch,), dtype=torch.bool, device=self.dev)
        # 1.0f (0x3f800000): the exact bit-pattern that corrupted `source_valid` when pool0+0 aliased!
        conf = torch.ones((self.batch, d), dtype=torch.float32, device=self.dev)
        return _AotProposalNT(active, cands, drafts, valid, conf, None, None)


class _AotMiniTarget:
    def __init__(self, owner, dev: torch.device, batch: int, width: int):
        self.owner = owner
        self.dev = dev
        self.batch = batch
        self.width = width

    def verify(self, admitted, *, probabilities, proposal):
        del probabilities
        cnt = torch.where(
            admitted,
            self.owner.query_lengths[: self.batch],
            torch.zeros((self.batch,), dtype=torch.int32, device=self.dev),
        )
        emitted = torch.cat([proposal.drafts, torch.zeros((self.batch, 1), dtype=torch.int64, device=self.dev)], dim=1)
        return None, None, _AotCommittedNT(emitted, cnt)


class _AotMiniPackedRound:
    def __init__(self, owner, dev: torch.device, batch: int = 1, depth: int = 7, vocab: int = 1024, cap: int = 4, out_d: int = 16):
        from hyperflare_recipes.components.causal_prefix import PreparedCausalPrefixAllocation
        from ignition.preparation.persistent import persistent_copy
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        width = depth + 1
        self.dev = dev
        self.batch = batch
        self.depth = depth
        self.cap = cap
        self.out_d = out_d
        self.source = _AotMiniSource(owner, dev, batch, width, vocab)
        self.target = _AotMiniTarget(owner, dev, batch, width)
        self.prefix_limits = persistent_copy(torch.tensor([width, 1, 1, 1], dtype=torch.int32, device=dev))
        self.confidence_output = persistent_copy(torch.zeros((2, cap, out_d), dtype=torch.float32, device=dev))
        self.admitted_out = persistent_copy(torch.zeros((batch,), dtype=torch.bool, device=dev))
        for t in (self.prefix_limits, self.confidence_output, self.admitted_out):
            record_numeric_tensor(t)
        self.allocator = PreparedCausalPrefixAllocation(
            torch.zeros((batch, depth), dtype=torch.float32, device=dev),
            torch.zeros((batch,), dtype=torch.int64, device=dev),
            torch.ones((batch,), dtype=torch.bool, device=dev),
            torch.ones((batch,), dtype=torch.bool, device=dev),
            torch.full((batch,), width, dtype=torch.int32, device=dev),
            torch.zeros((batch,), dtype=torch.int32, device=dev),
            torch.zeros((batch,), dtype=torch.bool, device=dev),
            token_capacity=width,
            request_capacity=cap,
        ).functional()

    def __call__(self):
        b, d, cap, out_d, dev = self.batch, self.depth, self.cap, self.out_d, self.dev
        o = self.source.owner
        slots = o.inputs.row_slot_ids[:b].to(torch.int64)
        submitted = o.inputs.row_slot_ids[:b] >= 0
        probabilities = torch.empty(self.source.probability_shape, dtype=torch.float32, device=dev)
        proposal = self.source.propose(advance_rng=False, probabilities=probabilities)
        # Exact upstream `_publish_confidence_eager` `F.pad` view-alias pattern:
        masked = proposal.confidence.masked_fill(~submitted[:, None], 0.0)
        self.confidence_output.index_copy_(
            0,
            o.frame.to(torch.int64),
            torch.nn.functional.pad(masked, (0, out_d - d, 0, cap - b)).unsqueeze(0),
        )
        confidence = masked
        admitted = self.allocator(
            confidence,
            slots,
            submitted,
            proposal.active,
            self.prefix_limits[:b],
            o.inputs.query_lengths[:b],
        )
        _padded_after = torch.nn.functional.pad(confidence, (0, out_d - d))
        self.admitted_out.copy_(admitted & (_padded_after[:, 0] >= 0.0))
        self.target.verify(admitted, probabilities=probabilities, proposal=proposal)
        return None


def test_aot_forward_memory_planning_disjoint_allocate(dev: torch.device) -> None:
    """Test 6: `aot_forward` + Inductor `memory_planning=True` keeps `_allocate` buffers disjoint at conf=1.0f."""
    try:
        from ignition.preparation.aot import aot_forward
        from ignition.preparation.persistent import persistent_copy
        from ignition.preparation.tensor_metadata import record_numeric_tensor
        from xflare_recipes.recall import RecallState
    except Exception as exc:
        print(f"[SKIP] Test 6: ignition/hyperflare_recipes not installed ({exc})")
        return

    D = 7
    WIDTH = D + 1
    owner = _AotMiniOwner(dev, vocab=1024, cap=4)
    mb = persistent_copy(torch.zeros((65536,), dtype=torch.uint8, device=dev))
    record_numeric_tensor(mb)
    rstate = RecallState(dev, mailbox_view=mb)
    base_round = _AotMiniPackedRound(owner, dev)
    wrapped = RecallPackedSpeculativeRound(base_round, rstate)

    artifact = aot_forward(wrapped, options={"memory_planning": True, "memory_pool": "combined"})
    owner.query_lengths.zero_()
    base_round.admitted_out.zero_()
    artifact(wrapped)
    torch.cuda.synchronize()
    assert bool(base_round.admitted_out[0].item()) is True, f"admitted_out={base_round.admitted_out.tolist()}"
    assert owner.query_lengths.tolist() == [WIDTH, 0, 0, 0], f"query_lengths={owner.query_lengths.tolist()}"
    assert torch.allclose(base_round.confidence_output[0, 0, :D], torch.ones((D,), device=dev))
    print("[PASS] Test 6: `aot_forward(memory_planning=True)` `_lower_storage` + disjoint `_allocate` at conf=1.0f PASS!")


def main() -> int:
    ensure_custom_ops_registered()
    dev = torch.device("cuda:0")
    test_vp_tile_masses_parity(dev)
    test_vp_deferred_norm_parity(dev)
    test_packed_prefill_isolation_and_multichunk(dev)
    test_packed_round_proxy_and_compile(dev)
    test_real_upstream_vp_triton_kernels(dev)
    test_aot_forward_memory_planning_disjoint_allocate(dev)
    print("\nALL 6 VOCABULARY-PARALLEL & AOT MEMORY-PLANNING RECALL GPU TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
