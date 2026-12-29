# SPDX-License-Identifier: Apache-2.0
"""Unit tests for XFlare GLM-5.4 Stage 1 & Stage 2 contracts (zero upstream source edits)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from xflare_recipes.glm54 import (
    KV_RECORD_BYTES_NVFP4,
    KV_RECORD_U64_NVFP4,
    enable_glm54_nvfp4_kv_hook,
    load_glm54_hot_expert_profile,
    write_glm54_hot_init_manifest,
)
from xflare_recipes.hybrid_moe import HybridLayerExperts, PreparedHybridRoutedExperts


def test_glm54_loop_2x_weighted_knapsack(tmp_path: Path) -> None:
    """[P1-2] Verify L26..53 explicit layer_weights=2.0 allocates significantly more slots than Prelude/Coda."""
    # Construct identical Zipf distribution across all 75 routed layers (L3..77) + 3 dense zeros (L0..2)
    counts = [[0.0] * 256 for _ in range(3)]
    zipf = [1000.0 / ((e + 1) ** 1.05) for e in range(256)]
    for _ in range(75):
        counts.append(list(zipf))
    prof = tmp_path / "glm54_profile.json"
    prof.write_text(json.dumps({"counts": counts}))

    hot = load_glm54_hot_expert_profile(
        prof,
        num_layers=75,
        num_experts=256,
        hot_slots=18,
        weighted_knapsack=True,
        first_routed_layer=3,
        loop_start=26,
        loop_end=54,
        loop_layer_weight=2.0,
        include_mtp=False,
    )
    assert len(hot) == 75
    prelude_avg = sum(len(hot[phys - 3]) for phys in range(3, 26)) / 23.0
    loop_avg = sum(len(hot[phys - 3]) for phys in range(26, 54)) / 28.0
    coda_avg = sum(len(hot[phys - 3]) for phys in range(54, 78)) / 24.0
    assert loop_avg >= 28.0, f"Expected loop L26..53 avg >= 28, got {loop_avg:.2f}"
    assert loop_avg > 2.0 * prelude_avg, f"loop={loop_avg:.2f} prelude={prelude_avg:.2f}"
    assert loop_avg > 2.0 * coda_avg, f"loop={loop_avg:.2f} coda={coda_avg:.2f}"
    # Every layer obeys b12x top_k=8 minimum and step=4 quantization
    for row in hot:
        assert len(row) >= 8 and len(row) <= 64 and len(row) % 4 == 0


def test_glm54_hot_init_manifest_physical_layer_ids(tmp_path: Path) -> None:
    """[P0-1] Verify xflare_hot_init.json retains [[], [], []] dense prefix and physical IDs 3..78."""
    routed = [[0, 1, 2, 3, 4, 5, 6, 7] for _ in range(76)]  # L3..77 + L78 MTP
    full = [[], [], []] + routed
    out = write_glm54_hot_init_manifest(tmp_path, full, hot_slots=8, recall_tier="v4")
    data = json.loads(out.read_text())
    assert len(data["hot_eids"]) == 79
    assert data["hot_eids"][:3] == [[], [], []]
    assert len(data["hot_eids"][3]) == 8
    assert len(data["hot_eids"][78]) == 8
    assert data["recall_tier"] == "v4"
    assert all(fmt == "b12x_nvfp4" for fmt in data["layer_formats"])


def test_glm54_nvfp4_kv_7point_atomic_hook() -> None:
    """[P0-4] Verify 7-module atomic 368 B NVFP4 KV hook, _RECORD_U64=46, and non-LATENT_656 codec."""
    from hyperflare_recipes.recipes.glm54 import (
        contract,
        dcp,
        mla,
        pool,
        recipe,
        stack,
        state,
    )
    from ignition.preparation import contract as ic

    assert contract.LATENT_RECORD_BYTES == 656
    assert stack._RECORD_U64 == 82

    with enable_glm54_nvfp4_kv_hook():
        assert contract.LATENT_RECORD_BYTES == KV_RECORD_BYTES_NVFP4 == 368
        assert state.LATENT_RECORD_BYTES == 368
        assert pool.LATENT_RECORD_BYTES == 368
        assert dcp.LATENT_RECORD_BYTES == 368
        assert recipe._LATENT_RECORD_BYTES == 368
        assert recipe._LATENT_PAGE_BYTES == 64 * 368
        assert stack.LATENT_RECORD_BYTES == 368
        assert stack._RECORD_U64 == KV_RECORD_U64_NVFP4 == 46
        assert mla.LATENT_RECORD_BYTES == 368
        assert mla.PreparedGlmNsaLatentCacheWriter.__name__ == "PreparedGlm54Nvfp4LatentCacheWriter"

        # CRITICAL: 368 B latent pages MUST NOT be tagged CodecEncoding.LATENT_656 (both torch.uint8 & str)!
        for dt in (torch.uint8, "torch.uint8"):
            enc_368 = contract.checkpoint_encoding("layers.0.latent", dt, (64, 368))
            assert enc_368 == ic.CodecEncoding.BYTES, f"Got {enc_368} for {dt}, expected BYTES"
            enc_swa = contract.checkpoint_encoding("layers.26.loop.latent", dt, (128, 368))
            assert enc_swa == ic.CodecEncoding.BYTES
            # Index 132 B must still use INDEX_132
            enc_idx = contract.checkpoint_encoding("layers.0.index", dt, (64, 132))
            assert enc_idx == ic.CodecEncoding.INDEX_132

    # Clean restoration after exiting context manager
    assert contract.LATENT_RECORD_BYTES == 656
    assert stack._RECORD_U64 == 82
    assert mla.LATENT_RECORD_BYTES == 656


def test_hybrid_layer_experts_glm54_moe_interface() -> None:
    """Verify HybridLayerExperts exposes _expert_geometry attrs and _is_tiered_routed_experts."""
    assert getattr(PreparedHybridRoutedExperts, "_is_tiered_routed_experts", False) is True
    assert hasattr(HybridLayerExperts, "hidden_size")
    assert hasattr(HybridLayerExperts, "intermediate_size")
    assert hasattr(HybridLayerExperts, "num_experts")


def test_w4a16_native_6plane_extraction_prefers_representation_global_scales():
    from types import SimpleNamespace
    import torch
    from xflare_recipes.hybrid_moe import _extract_b12x_nvfp4_6planes

    w13 = torch.zeros((16, 4096, 3072), dtype=torch.uint8)
    s13 = torch.zeros((16, 4096, 384), dtype=torch.uint8)
    g13_real = torch.ones((16,), dtype=torch.float32) * 3.5
    g13_fake_alpha = torch.zeros((16,), dtype=torch.float32)
    w2 = torch.zeros((16, 6144, 1024), dtype=torch.uint8)
    s2 = torch.zeros((16, 6144, 128), dtype=torch.uint8)
    g2_real = torch.ones((16,), dtype=torch.float32) * 2.25
    g2_fake_alpha = torch.zeros((16,), dtype=torch.float32)

    rv = SimpleNamespace(
        w13=w13,
        w13_scale=s13,
        w13_global_scale=g13_real,
        w2=w2,
        w2_scale=s2,
        w2_global_scale=g2_real,
    )
    prepared = SimpleNamespace(
        w1_fp4=w13,
        w1_blockscale=s13,
        w1_alphas=g13_fake_alpha,
        w2_fp4=w2,
        w2_blockscale=s2,
        w2_alphas=g2_fake_alpha,
        representation=SimpleNamespace(value=rv),
    )
    planes = _extract_b12x_nvfp4_6planes(prepared)
    assert planes is not None
    assert planes[2] is g13_real
    assert planes[5] is g2_real


def test_glm54_dflash2_config_and_step8_no_stub_knapsack():
    from pathlib import Path
    from types import SimpleNamespace
    import torch
    from xflare_recipes.glm54 import (
        Glm54DFlash2Preparation,
        _Glm54DFlash2Meta,
        load_glm54_dflash2_config,
        load_glm54_hot_expert_profile,
    )

    dflash_dir = Path("/data/fast/cold1/models/GLM-5.4-DFlash2")
    if dflash_dir.is_dir():
        dcfg = load_glm54_dflash2_config(dflash_dir)
        assert tuple(dcfg.target_layers) == (82, 88, 94, 100, 106)
        assert int(dcfg.noise_token) == 154856
        assert int(dcfg.block_size) == 8
        assert dcfg.is_causal is False

    # Verify step=8 no-stub knapsack when hot_slots >= 16
    prof_path = Path("bench/results/v090_glm54_20261229/glm54_hot_profile_full.json")
    if prof_path.is_file():
        hot = load_glm54_hot_expert_profile(
            prof_path,
            num_layers=75,
            num_experts=256,
            hot_slots=19,
            weighted_knapsack=True,
            loop_layer_weight=2.0,
            include_mtp=False,
            knapsack_step=8,
        )
        assert len(hot) == 75
        loop_lens = [len(hot[phys_l - 3]) for phys_l in range(26, 54)]
        nonloop_lens = [len(hot[phys_l - 3]) for phys_l in (*range(3, 26), *range(54, 78))]
        assert sum(loop_lens) / len(loop_lens) >= 28.0
        assert sum(loop_lens) / len(loop_lens) > 2.0 * (sum(nonloop_lens) / len(nonloop_lens))
        assert all((256 - s) % 8 == 0 for s in loop_lens + nonloop_lens)

    # Verify _Glm54DFlash2Meta dtype contract matches PreparedWindowStaging
    dm = SimpleNamespace(
        token_ids=torch.tensor([10, 11, 12, -1], dtype=torch.int64),
        sample_indices=torch.tensor([2], dtype=torch.int64),
        indexed=SimpleNamespace(
            positions=torch.tensor([100, 101, 102, -1], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 3], dtype=torch.int32),
            requests=torch.tensor([0, 0, 0, 0], dtype=torch.int32),
            state_slots=torch.tensor([5], dtype=torch.int32),
            num_tokens=torch.tensor([3], dtype=torch.int32),
        ),
    )
    mv = _Glm54DFlash2Meta.from_decoder_metadata(dm)
    assert mv.starts.dtype == torch.int64 and mv.starts.tolist() == [100]
    assert mv.state_rows.dtype == torch.int64 and mv.state_rows.tolist() == [5]
    assert mv.query_start_loc.dtype == torch.int32 and mv.query_start_loc.tolist() == [0, 3]
    assert mv.lengths.dtype == torch.int32 and mv.lengths.tolist() == [3]

    # Verify Glm54DFlash2Preparation.__getstate__ strips unpicklable session/workspace/weights
    dummy = object.__new__(Glm54DFlash2Preparation)
    dummy.__dict__.update(
        session=object(),
        workspace=object(),
        collectives={"runtime": object()},
        base_weights=object(),
        weights=object(),
        draft_weights=object(),
        block_size=8,
    )
    st = dummy.__getstate__()
    assert st["session"] is None and st["workspace"] is None and st["weights"] is None
    assert st["block_size"] == 8


def test_glm54_topk20_pack_unpack_bit_exact():
    import torch
    from xflare_recipes.glm54 import _pack_topk20, _unpack_topk20

    # Test boundary values: -1 (invalid), 0, 1, 65535, 524287 (512K-1), 1048574 (1M-2)
    rng = torch.Generator().manual_seed(42)
    x = torch.randint(-1, 524288, (16, 2048), dtype=torch.int32, generator=rng)
    x[0, :6] = torch.tensor([-1, 0, 1, 65535, 524287, 1048574], dtype=torch.int32)
    packed = _pack_topk20(x)
    assert packed.shape == (16, 683) and packed.dtype == torch.int64
    unpacked = _unpack_topk20(packed, cols=2048)
    assert unpacked.shape == x.shape and unpacked.dtype == torch.int32
    assert torch.equal(unpacked, x)


def test_glm54_dflash2_recall_v4_eff_limits_and_commit_lag_none():
    """Verify [P0-2] draft_context_lag=None and [P0-3] Recall v4 eff_limits -> Op-2B valid=True."""
    import inspect
    import torch
    from xflare_recipes.glm54 import (
        Glm54DFlash2SpeculativeDecode,
        load_glm54_hot_expert_profile,
    )

    # 1. Source contract checks: draft_context_lag=None and eff_limits propagated to all 4 consumers
    prep_src = inspect.getsource(Glm54DFlash2SpeculativeDecode.prepare)
    assert "draft_context_lag=None" in prep_src
    fwd_src = inspect.getsource(Glm54DFlash2SpeculativeDecode.forward)
    assert "eff_limits = torch.where(" in fwd_src
    assert "pack_speculative_metadata(\n            row_slots_raw,\n            eff_limits," in fwd_src
    assert "token_limits=eff_limits," in fwd_src
    assert "commit(logits_3d, acceptance=acceptance, inputs=candidates, token_limits=eff_limits)" in fwd_src

    # 2. [P0-4] hs=16, min_per_layer=8, step=8 weighted knapsack hits L26..53 avg S >= 28, min >= top_k=8, 0 stubs
    prof = Path("bench/results/v090_glm54_20261229/glm54_hot_profile_full.json")
    if prof.is_file():
        rows = load_glm54_hot_expert_profile(
            prof,
            num_layers=75,
            num_experts=256,
            hot_slots=16,
            weighted_knapsack=True,
            first_routed_layer=3,
            loop_start=26,
            loop_end=54,
            loop_layer_weight=2.0,
            include_mtp=False,
            min_per_layer=8,
            knapsack_step=8,
        )
        lens = [len(r) for r in rows]
        loop_avg = sum(lens[23:51]) / 28.0
        assert min(lens) >= 8, "every routed layer must have >= top_k=8 hot experts for b12x route_topk"
        assert sum(lens) <= 1200
        assert sum(1 for s in lens if (256 - s) % 32 == 4) == 0
        assert loop_avg >= 28.0, f"L26..53 avg S={loop_avg:.2f} < 28"

    # 3. Live CUDA check: Recall v4 trimmed valid + eff_limits passes Op-2B without INVALID_DISTRIBUTION
    if not torch.cuda.is_available():
        return
    import xflare_recipes.hybrid_moe as _hm  # noqa: F401 - loads torch.ops.xflare
    from xflare_recipes.recall import RecallState

    dev = torch.device("cuda:0")
    B, W, V = 1, 8, 64
    from xflare_recipes import op2_hooks
    prev_hook = op2_hooks.get_draft_logit_bias_hook()
    r = RecallState(tier="v4", device=dev)
    row_slots = torch.tensor([0], dtype=torch.int32, device=dev)
    row_gens = torch.tensor([1], dtype=torch.int64, device=dev)
    active = torch.tensor([True], dtype=torch.bool, device=dev)
    limits = torch.tensor([W], dtype=torch.int32, device=dev)
    candidates = torch.arange(W, dtype=torch.int64, device=dev).view(B, W)
    drafts = candidates[:, 1:].clone()
    valid = torch.ones((B, W - 1), dtype=torch.bool, device=dev)
    probs = torch.full((B, W - 1, V), 1.0 / V, dtype=torch.float32, device=dev)
    conf = torch.full((B, W - 1), 0.15, dtype=torch.float32, device=dev)
    cal_out = torch.empty_like(conf)
    eff_pl = torch.empty_like(limits)
    torch.ops.xflare.recall_v4_propose_and_gate(
        r.sam_ws,
        r._empty_u8,
        row_slots,
        row_gens,
        active,
        limits,
        candidates,
        drafts,
        valid,
        probs,
        conf,
        cal_out,
        eff_pl,
        r._empty_u8[:0],
        r._empty_f32[:0],
    )
    eff_limits = torch.where(active, eff_pl.clamp(1, W).to(limits.dtype), limits).contiguous()
    draft_pos = torch.arange(W - 1, device=dev)
    valid.logical_and_(draft_pos[None, :] < (eff_limits[:, None] - 1))
    # Every draft slot strictly below eff_limits - 1 MUST remain valid=True (Op-2B invariant)
    lim_val = int(eff_limits[0].item())
    assert 1 <= lim_val <= W
    assert bool(valid[0, : max(0, lim_val - 1)].all().item())
    assert not bool(valid[0, max(0, lim_val - 1) :].any().item())
    if prev_hook is None:
        op2_hooks.clear_draft_logit_bias_hook()
    else:
        op2_hooks.register_draft_logit_bias_hook(*prev_hook)


def test_glm54_dflash2_disjoint_candidates_and_eff_limits_clamped_to_limits():
    glm_src = Path("python/xflare_recipes/glm54.py").read_text(encoding="utf-8")
    assert "torch.cat((pending[:, None], drafts), dim=1)" not in glm_src, (
        "torch.cat((pending[:, None], drafts), dim=1) triggers Inductor ConcatKernel aliasing on pool0!"
    )
    assert "candidates = torch.empty((b, w), dtype=torch.int64, device=device)" in glm_src
    assert "torch.minimum(eff_pl.clamp(1, w).to(limits.dtype), limits)" in glm_src
    hm_src = Path("python/xflare_recipes/hybrid_moe.py").read_text(encoding="utf-8")
    assert 'os.environ.get("XFLARE_EXPORT_DECODE_MISS_GPU", "0") != "0"' in hm_src
