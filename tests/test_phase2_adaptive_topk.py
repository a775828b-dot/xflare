# SPDX-License-Identifier: Apache-2.0
"""Phase 2 (P3) unit tests: model-agnostic adaptive_topk split & 4-disk export CLI guards."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from xflare_recipes.common import (
    EXPERT_FMT_B12X_MXFP4,
    EXPERT_FMT_B12X_NVFP4,
    EXPERT_FMT_ROW_MXFP8,
)
from xflare_recipes.hybrid_moe import compute_adaptive_topk_plan


def test_adaptive_topk_preserves_batch_prefill_dma_mid_buckets():
    """512..2048 MUST return None when batch_prefill_dma=True (preserving ABI v10.4 BatchPrefillDma)."""
    for tok in (1, 16, 128, 512, 1024, 1536, 2048):
        plan = compute_adaptive_topk_plan(
            tokens=tok,
            layer=5,
            num_layers=40,
            stage_min_tokens=4096,
            hidden_size=5120,
            intermediate_size=2304,
            expert_format=EXPERT_FMT_B12X_MXFP4,
            batch_prefill_dma=True,
            profile="adaptive_topk",
        )
        assert plan is None, f"T={tok} should stay untouched, got {plan}"


def test_adaptive_topk_covers_256_and_4096_to_8192_model_agnostically():
    """Zero 40L hardcoding: works for 40L DS4.1 AND 80L models with linear byte scaling."""
    # DS4.1 (40L, H=5120, I=2304) T=256 => ("split_256", 8, 7)
    p256 = compute_adaptive_topk_plan(
        tokens=256,
        layer=39,
        num_layers=40,
        stage_min_tokens=4096,
        hidden_size=5120,
        intermediate_size=2304,
        expert_format=EXPERT_FMT_B12X_MXFP4,
        batch_prefill_dma=True,
        profile="adaptive_topk",
    )
    assert p256 == ("split_256", 8, 7)

    # 80L large-expert model (2x expert bytes) scales min_me linearly and uses dynamic mid_layer=40
    p256_big = compute_adaptive_topk_plan(
        tokens=256,
        layer=75,
        num_layers=80,
        stage_min_tokens=4096,
        hidden_size=6144,
        intermediate_size=3840,
        expert_format=EXPERT_FMT_B12X_MXFP4,
        batch_prefill_dma=True,
        profile="adaptive_topk",
    )
    assert p256_big is not None
    assert p256_big[0] == "split_256" and p256_big[1] == 8
    assert p256_big[2] > 7, f"expected scaled min_me > 7 for larger experts, got {p256_big}"

    # Stage-DMA 4096..8192 => in-place zero-hit pruning across arbitrary layer counts & formats
    for tok in (4096, 6144, 8192):
        for fmt in (EXPERT_FMT_B12X_MXFP4, EXPERT_FMT_B12X_NVFP4, EXPERT_FMT_ROW_MXFP8):
            p_st = compute_adaptive_topk_plan(
                tokens=tok,
                layer=50,
                num_layers=79,
                stage_min_tokens=4096,
                hidden_size=6144,
                intermediate_size=2048,
                expert_format=fmt,
                batch_prefill_dma=True,
                profile="adaptive_topk",
            )
            assert p_st == ("stage_prune", 0, 1)

    # Large chunks >=16384 stay untouched
    assert (
        compute_adaptive_topk_plan(
            tokens=16384,
            layer=0,
            num_layers=40,
            stage_min_tokens=4096,
            hidden_size=5120,
            intermediate_size=2304,
            expert_format=EXPERT_FMT_B12X_MXFP4,
            profile="adaptive_topk",
        )
        is None
    )

    # Profile off disables cleanly
    assert (
        compute_adaptive_topk_plan(
            tokens=256,
            layer=0,
            num_layers=40,
            stage_min_tokens=4096,
            hidden_size=5120,
            intermediate_size=2304,
            expert_format=EXPERT_FMT_B12X_MXFP4,
            profile="off",
        )
        is None
    )


def test_export_scripts_4disk_split_cli_args(tmp_path: Path):
    """Verify all 3 export scripts expose --kernel-cache-dir/--core-cache-dir/--staging-dir without Optane help."""
    for script in (
        "tools/t06a_sm120_tp1_spike.py",
        "tools/t06b_glm_dsa_tp1.py",
        "tools/export_ds41_tp.py",
    ):
        proc = subprocess.run(
            [sys.executable, str(ROOT / script), "--help"],
            capture_output=True,
            text=True,
            check=True,
        )
        out = proc.stdout
        assert "--kernel-cache-dir" in out, f"{script} missing --kernel-cache-dir"
        assert "--core-cache-dir" in out, f"{script} missing --core-cache-dir"
        assert "--staging-dir" in out, f"{script} missing --staging-dir"
        assert "Optane" not in out, f"{script} still has stale Optane help text"

    # Verify export_ds41_tp._ensure_flare_config always writes explicit 4-disk dirs
    spec = importlib.util.spec_from_file_location("export_ds41_tp_mod", ROOT / "tools/export_ds41_tp.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cfg_p = tmp_path / "flare_config.toml"
    k_dir = tmp_path / "cold1_k"
    c_dir = tmp_path / "cold3_c"
    s_dir = tmp_path / "cold4_s"
    written, cc_root = mod._ensure_flare_config(
        cfg_p,
        tmp_path / "fallback",
        kernel_cache_dir=str(k_dir),
        core_cache_dir=str(c_dir),
        staging_dir=str(s_dir),
    )
    assert written == cfg_p
    assert cc_root == c_dir.resolve()
    text = cfg_p.read_text(encoding="utf-8")
    assert f'kernel_cache = "{k_dir.resolve()}"' in text
    assert f'core_cache = "{c_dir.resolve()}"' in text
    assert f'export_staging = "{s_dir.resolve()}"' in text
    assert "/data/hyperflare/cache/kernels" not in text
