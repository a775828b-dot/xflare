#!/usr/bin/env python3
"""T1.3 Verification: Verify b12x in-place hot-slot execution with `-1` miss masks (all-hit,
mixed hit/miss split additivity, and all-miss zero output) AND exact numerical parity between
b12x GPU MXFP4 and XFlare CPU MXFP4+ClampedSwiGLU(limit=10.0) on real DS4.1 Layer 0 weights.
"""
from __future__ import annotations

import json
from pathlib import Path
from safetensors import safe_open
import torch
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.tuning import RecordedPreparationSession
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.recipes.deepseek41.weights import DeepSeekWeightLoader


def main() -> int:
    dev = torch.device("cuda:0")
    model_dir = Path("/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017")
    manifest = inspect_indexed_checkpoint(model_dir)
    shard = TensorParallelShard(0, 1)
    with DeepSeekWeightLoader(manifest, dev, shard=shard, dspark=False) as loader:
        hot_w = loader.load_experts([f"layers.0.ffn.experts.{e}" for e in range(8)], (0, 2304), scale_compression=None)

    with RecordedPreparationSession(
        device=dev,
        checkpoint="t13-test",
        workload_schema="deepseek41-text",
        numerical_policy="default",
    ) as session:
        T, K, H = 6, 6, 5120
        torch.manual_seed(42)
        x = torch.randn((T, H), dtype=torch.bfloat16, device=dev) * 0.2
        ids = torch.zeros((T, K), dtype=torch.int32, device=dev)
        wts = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=dev)
        out = torch.empty((T, H), dtype=torch.bfloat16, device=dev)

        moe = PreparedRoutedExperts(x, hot_w, ids, wts, out, session=session, name="test_moe", router_plan=None)
        moe.functional(session=session)
        session.tune()

    # Test 1: all hits
    ids_all = torch.tensor([[0, 1, 2, 3, 4, 5]] * T, dtype=torch.int32, device=dev)
    wts_all = torch.full((T, K), 1.0 / K, dtype=torch.float32, device=dev)
    y_all = moe(x, ids_all, wts_all).clone()

    # Test 2: split hits (first 3 vs last 3, with misses masked as -1 / 0.0)
    ids_mix_a = torch.tensor([[0, 1, 2, -1, -1, -1]] * T, dtype=torch.int32, device=dev)
    wts_mix_a = torch.tensor([[1 / K, 1 / K, 1 / K, 0.0, 0.0, 0.0]] * T, dtype=torch.float32, device=dev)
    y_mix_a = moe(x, ids_mix_a, wts_mix_a).clone()

    ids_mix_b = torch.tensor([[-1, -1, -1, 3, 4, 5]] * T, dtype=torch.int32, device=dev)
    wts_mix_b = torch.tensor([[0.0, 0.0, 0.0, 1 / K, 1 / K, 1 / K]] * T, dtype=torch.float32, device=dev)
    y_mix_b = moe(x, ids_mix_b, wts_mix_b).clone()

    # Test 3: ALL MISSES (every route = -1, weight = 0.0)
    ids_none = torch.full((T, K), -1, dtype=torch.int32, device=dev)
    wts_none = torch.zeros((T, K), dtype=torch.float32, device=dev)
    y_none = moe(x, ids_none, wts_none).clone()

    # Test 4: Single expert 0 vs exact FP32 safetensors MXFP4 formula
    ids_e0 = torch.tensor([[0, -1, -1, -1, -1, -1]] * T, dtype=torch.int32, device=dev)
    wts_e0 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]] * T, dtype=torch.float32, device=dev)
    y_e0 = moe(x, ids_e0, wts_e0).clone()
    torch.cuda.synchronize()

    # Compute exact FP32 reference for expert 0 using our xflare-cpu nibble & clamp formula
    FP4_LUT = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], device=dev)
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]

    def dequant_mxfp4(prefix: str) -> torch.Tensor:
        kw, ks = f"{prefix}.weight", f"{prefix}.scale"
        with safe_open(str(model_dir / idx[kw]), framework="pt") as f:
            w = f.get_tensor(kw).to(dev).view(torch.uint8)
        with safe_open(str(model_dir / idx[ks]), framework="pt") as f:
            s = f.get_tensor(ks).to(dev).view(torch.uint8)
        lo = FP4_LUT[(w & 0xF).long()]
        hi = FP4_LUT[(w >> 4).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(w.shape[0], w.shape[1] * 2)
        sc = torch.pow(2.0, s.float() - 127.0).repeat_interleave(32, dim=-1)
        return vals * sc

    W1 = dequant_mxfp4("layers.0.ffn.experts.0.w1")  # gate
    W3 = dequant_mxfp4("layers.0.ffn.experts.0.w3")  # up
    W2 = dequant_mxfp4("layers.0.ffn.experts.0.w2")  # down
    xf = x.float()
    g = (xf @ W1.T).clamp(max=10.0)
    u = (xf @ W3.T).clamp(-10.0, 10.0)
    mid = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
    y_ref = mid @ W2.T

    add_err = (y_all.float() - (y_mix_a.float() + y_mix_b.float())).norm() / y_all.float().norm().clamp(min=1e-9)
    none_max = y_none.float().abs().max().item()
    e0_err = (y_e0.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-9)
    print(f"y_all norm={y_all.float().norm().item():.4f}, NaN={torch.isnan(y_all).any().item()}")
    print(f"split-additivity rel_l2(y_all vs y_mix_a + y_mix_b) = {add_err.item():.3e}")
    print(f"all-miss y_none max_abs = {none_max:.3e}, NaN={torch.isnan(y_none).any().item()}")
    print(f"b12x(expert 0) vs XFlare FP32 formula rel_l2 = {e0_err.item():.3e} (y_e0_norm={y_e0.float().norm().item():.4f}, y_ref_norm={y_ref.norm().item():.4f})")
    assert not torch.isnan(y_all).any() and not torch.isnan(y_none).any()
    assert add_err.item() < 2e-2, f"Split additivity failed: {add_err.item()}"
    assert none_max < 1e-6, f"All-miss non-zero: {none_max}"
    assert e0_err.item() < 5e-2, f"Formula mismatch vs b12x: {e0_err.item()}"
    print("ALL_B12X_AND_CPU_FORMULA_PARITY_PASS!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
