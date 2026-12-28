# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 1 (P1): Op-2A/2B/2C SM120a kernels & zero-intrusion hooks."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

import xflare_recipes.ops as xops  # noqa: E402
from xflare_recipes import op2_hooks  # noqa: E402


def _has_cuda() -> bool:
    return torch.cuda.is_available()


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_op2a_parity_and_glm54_vocab():
    xops.load_hybrid_ops()
    dev = torch.device("cuda:0")
    for V in (129280, 154880):
        R = 2
        torch.manual_seed(42 + V)
        scores = torch.randn((R, V), dtype=torch.float32, device=dev) * 2.5
        valid = torch.ones((R,), dtype=torch.uint8, device=dev)
        top_k = torch.tensor([64, V], dtype=torch.int32, device=dev)
        top_p = torch.tensor([0.92, 0.95], dtype=torch.float32, device=dev)
        params = torch.zeros((4, 6), dtype=torch.float32, device=dev)
        params[:, 2] = 0.01  # min_p
        slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        out = torch.empty((R, V), dtype=torch.float32, device=dev)

        torch.ops.xflare.op2a_filter_norm_probs(
            scores, valid, top_k, top_p, params, slots, 4, 6, 1, out
        )
        torch.cuda.synchronize()

        assert valid.tolist() == [1, 1]
        assert torch.isfinite(out).all()
        assert (out >= 0.0).all()
        sums = out.sum(dim=-1)
        assert torch.allclose(sums, torch.ones_like(sums), atol=1e-4, rtol=1e-4), f"V={V} sums={sums}"
        # Row 0 had top_k=64: at most 64 nonzero entries
        assert int((out[0] > 0).sum().item()) <= 64
        # Argmax token must preserve highest probability
        assert int(out[0].argmax().item()) == int(scores[0].argmax().item())
        assert int(out[1].argmax().item()) == int(scores[1].argmax().item())


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_op2b_survival_tail_fill_and_glm54_vocab():
    xops.load_hybrid_ops()
    dev = torch.device("cuda:0")
    for V in (129280, 154880):
        B, width, draft_k, survival_cols = 2, 8, 7, 10  # survival_cols > draft_k tests tail fill!
        torch.manual_seed(7 + V)
        # Sparse valid distributions summing to 1.0
        draft_probs = torch.zeros((B, draft_k, V), dtype=torch.float32, device=dev)
        target_probs = torch.zeros((B, width, V), dtype=torch.float32, device=dev)
        draft_ids = torch.full((B, draft_k), 5, dtype=torch.int64, device=dev)
        for b in range(B):
            for c in range(draft_k):
                draft_probs[b, c, 5] = 0.6
                draft_probs[b, c, 10] = 0.4
            for c in range(width):
                target_probs[b, c, 5] = 0.8
                target_probs[b, c, 10] = 0.2

        draft_valid = torch.ones((B, draft_k), dtype=torch.uint8, device=dev)
        target_valid = torch.ones((B, width), dtype=torch.uint8, device=dev)
        slots = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        generations = torch.tensor([11, 22], dtype=torch.int64, device=dev)
        live_rows = torch.tensor([1], dtype=torch.int32, device=dev)  # row 0 live, row 1 inactive!
        state_gen = torch.tensor([11, 22, 0, 0], dtype=torch.int64, device=dev)
        state_status = torch.tensor([1, 1, 0, 0], dtype=torch.int32, device=dev)
        state_seed = torch.tensor([12345, 67890, 0, 0], dtype=torch.int64, device=dev)
        rng_gen = torch.tensor([11, 22, 0, 0], dtype=torch.int64, device=dev)
        rng_offset = torch.zeros((4,), dtype=torch.int64, device=dev)

        out_tokens = torch.full((B, width), 999, dtype=torch.int64, device=dev)
        out_proposed = torch.full((B,), 999, dtype=torch.int32, device=dev)
        out_accepted = torch.full((B,), 999, dtype=torch.int32, device=dev)
        out_offered = torch.full((B,), 999, dtype=torch.int32, device=dev)
        out_valid = torch.full((B,), 99, dtype=torch.uint8, device=dev)
        out_rng_inc = torch.full((B,), 999, dtype=torch.int64, device=dev)
        # Poison survival buffer to guarantee every column (including tail 7..9) is overwritten!
        out_survival = torch.full((B, survival_cols), 42.0, dtype=torch.float32, device=dev)

        torch.ops.xflare.op2b_stochastic_verify(
            draft_probs, draft_ids, draft_valid, target_probs, target_valid,
            slots, generations, live_rows, state_gen, state_status, state_seed,
            rng_gen, rng_offset, None,
            out_tokens, out_proposed, out_accepted, out_offered,
            out_valid, out_rng_inc, out_survival,
            4, 16, draft_k, survival_cols,
        )
        torch.cuda.synchronize()

        assert out_valid.tolist() == [1, 0]
        # Row 0: q=0.8 >= p=0.6 at all 7 draft positions -> all 7 accepted, survival[:7] == 1.0, survival[7:] == -1.0!
        assert int(out_accepted[0].item()) == 7
        assert int(out_proposed[0].item()) == 8
        assert torch.allclose(out_survival[0, :draft_k], torch.ones(draft_k, device=dev))
        assert torch.all(out_survival[0, draft_k:] == -1.0), f"Tail not filled with -1.0: {out_survival[0]}"
        # Row 1 (invalid): ALL survival_cols filled with -1.0!
        assert torch.all(out_survival[1] == -1.0), f"Invalid row survival not filled with -1.0: {out_survival[1]}"
        assert torch.all(out_tokens[1] == -1)


@pytest.mark.skipif(not _has_cuda(), reason="CUDA required")
def test_op2c_bf16_and_draft_logit_bias_hook():
    xops.load_hybrid_ops()
    dev = torch.device("cuda:0")
    B, V, cap = 1, 129280, 4
    num_blocks = (V + 4095) // 4096
    logits = torch.full((B, V), -5.0, dtype=torch.bfloat16, device=dev)
    logits[0, 1234] = 10.0
    histogram = torch.zeros((cap, V), dtype=torch.int32, device=dev)
    prefix_ids = torch.zeros((B, 4), dtype=torch.int64, device=dev)
    slots = torch.tensor([0], dtype=torch.int32, device=dev)
    generations = torch.tensor([1], dtype=torch.int64, device=dev)
    live_rows = torch.tensor([1], dtype=torch.int32, device=dev)
    state_gen = torch.tensor([1, 0, 0, 0], dtype=torch.int64, device=dev)
    state_status = torch.tensor([1, 0, 0, 0], dtype=torch.int32, device=dev)
    state_topk = torch.tensor([1, 1, 1, 1], dtype=torch.int32, device=dev)
    params = torch.zeros((cap, 6), dtype=torch.float32, device=dev)
    params[:, 0] = 1.0  # temp
    params[:, 1] = 1.0  # top_p
    params[:, 3] = 1.0  # rep_penalty
    grammar_mask = torch.zeros((cap, (V + 31) // 32), dtype=torch.int32, device=dev)
    grammar_en = torch.zeros((cap,), dtype=torch.int32, device=dev)
    seed = torch.tensor([42], dtype=torch.int64, device=dev)
    offset = torch.tensor([0], dtype=torch.int64, device=dev)
    local_cands = torch.empty((B * num_blocks * 64,), dtype=torch.int64, device=dev)
    block_max = torch.empty((B * num_blocks,), dtype=torch.float32, device=dev)
    maximum = torch.empty((B,), dtype=torch.float32, device=dev)
    valid_u8 = torch.empty((B,), dtype=torch.uint8, device=dev)
    packed_topk = torch.empty((B,), dtype=torch.int32, device=dev)
    packed_topp = torch.empty((B,), dtype=torch.float32, device=dev)
    sampled = torch.empty((B,), dtype=torch.int64, device=dev)
    sup_ids = torch.empty((B, 64), dtype=torch.int64, device=dev)
    sup_probs = torch.empty((B, 64), dtype=torch.float32, device=dev)

    torch.ops.xflare.op2c_draft_score_select_sample(
        logits, V, None, 0, histogram, V, prefix_ids, 4, 1,
        slots, generations, live_rows, state_gen, state_status, state_topk,
        params, grammar_mask, grammar_mask.stride(0), grammar_en, seed, offset,
        local_cands, block_max, maximum, valid_u8, packed_topk, packed_topp,
        None, sampled, sup_ids, sup_probs, False, B, V, cap,
    )
    torch.cuda.synchronize()
    assert valid_u8.tolist() == [1]
    assert sampled.tolist() == [1234]
    assert sup_ids[0, 0].item() == 1234
    assert abs(float(sup_probs[0, 0].item()) - 1.0) < 1e-5


def test_pdd_snapshot_dtype_alignment_after_release_scratch():
    # Simulate PreparedDraftDistribution after release_scratch() cleared self.source_logits = None!
    dummy_pdd = SimpleNamespace(
        source_logits=None,
        source_bias=None,
        _xflare_prepared_src_dtype=torch.bfloat16,
        _xflare_prepared_bias_dtype=torch.bfloat16,
    )
    fp32_src = torch.randn((1, 16), dtype=torch.float32)
    fp32_bias = torch.randn((1, 16), dtype=torch.float32)
    aligned_src, aligned_bias = op2_hooks._align_fallback_pdd_tensors(dummy_pdd, fp32_src, fp32_bias)
    assert aligned_src is not None and aligned_src.dtype == torch.bfloat16
    assert aligned_bias is not None and aligned_bias.dtype == torch.bfloat16

    # When prepared in fp32 and runtime passes bf16, align back to fp32!
    dummy_pdd_fp32 = SimpleNamespace(
        source_logits=None,
        source_bias=None,
        _xflare_prepared_src_dtype=torch.float32,
        _xflare_prepared_bias_dtype=torch.float32,
    )
    bf16_src = torch.randn((1, 16), dtype=torch.bfloat16)
    aligned_src2, _ = op2_hooks._align_fallback_pdd_tensors(dummy_pdd_fp32, bf16_src, None)
    assert aligned_src2 is not None and aligned_src2.dtype == torch.float32


def test_dspark_tiny_decode_hook_strictly_128_experts_only(monkeypatch):
    import b12x.moe._shared.kernels.tiny_decode as _b12x_td

    monkeypatch.setenv("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "0")
    monkeypatch.setenv("XFLARE_DSPARK_TINY_DECODE", "1")
    monkeypatch.setenv("XFLARE_DSPARK_TINY_DECODE_MAX_M", "7")
    orig = _b12x_td._xflare_orig_tiny_decode_max_tokens

    # 128-expert DSpark silu gets max_m=7
    assert _b12x_td.tiny_decode_max_tokens("silu", 128) == 7
    # Non-128-expert models (GLM-5.4 256E, DS4.1 384E) MUST match upstream verbatim including kwargs!
    for num_exp in (256, 384, None):
        assert _b12x_td.tiny_decode_max_tokens("silu", num_exp, sparse_max_tokens=16) == orig(
            "silu", num_exp, sparse_max_tokens=16
        )
    # Deterministic output=1 defaults XFLARE_DSPARK_TINY_DECODE to OFF when unset
    monkeypatch.delenv("XFLARE_DSPARK_TINY_DECODE", raising=False)
    monkeypatch.setenv("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "1")
    assert _b12x_td.tiny_decode_max_tokens("silu", 128) == orig("silu", 128)


def test_draft_logit_bias_hook_decoupled_from_recall():
    assert "xflare_recipes.recall" not in sys.modules or op2_hooks.get_draft_logit_bias_hook() is None
    called = []
    op2_hooks.register_draft_logit_bias_hook(
        lambda s: called.append(("prep", s)),
        lambda s, c, sl, t: called.append(("run", s)),
    )
    assert op2_hooks.get_draft_logit_bias_hook() is not None
    op2_hooks.clear_draft_logit_bias_hook()
    assert op2_hooks.get_draft_logit_bias_hook() is None
