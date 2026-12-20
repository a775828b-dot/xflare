#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the GLM-5.3 (``glm_moe_dsa``) recipe and MXFP4 W4A8 packing guards.

CPU-only assertions (no GPU or checkpoint needed).
"""

from __future__ import annotations

import importlib
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from xflare_recipes.common import write_hot_init_manifest
from xflare_recipes.glm_moe_dsa import config


def test_glm_moe_dsa_registered():
    pytest.importorskip("torch")
    pytest.importorskip("ignition")
    from xflare_recipes.glm_moe_dsa import recipe

    assert recipe.RECIPE.name == "glm_moe_dsa"
    assert recipe.RECIPE.checkpoints
    assert recipe.RECIPE.checkpoints[0].alias == "glm-5.3-nvfp4"


def test_glm_moe_dsa_geometry():
    expected = config.EXPECTED
    assert expected["model_type"] == "glm_moe_dsa"
    assert expected["hidden_size"] == 6144
    assert expected["num_hidden_layers"] == 78
    assert expected["first_k_dense_replace"] == 3
    assert expected["num_nextn_predict_layers"] == 1
    assert expected["n_routed_experts"] == 256
    assert expected["num_experts_per_tok"] == 8
    assert expected["kv_lora_rank"] == 512
    assert expected["qk_rope_head_dim"] == 64
    assert expected["index_head_dim"] == 128
    assert expected["index_topk"] == 2048


def test_preparation_config_and_speculative_shapes():
    pytest.importorskip("torch")
    pytest.importorskip("ignition")
    from ignition.parameters import SpeculationParameters
    from xflare_recipes.glm_moe_dsa import bootstrap, recipe

    no_mtp_cfg = bootstrap.PreparationConfig(
        parameters=recipe.GlmMoeDsaParameters(),
        context=4096,
    )
    assert no_mtp_cfg.context == 4096
    assert no_mtp_cfg.mtp is False

    mtp_cfg = bootstrap.PreparationConfig(
        parameters=recipe.GlmMoeDsaParameters(
            speculation=SpeculationParameters(draft_tokens=3),
        ),
        context=4096,
    )
    assert mtp_cfg.mtp is True
    assert mtp_cfg.speculative_shapes

    with pytest.raises(ValueError, match="one GPU on one host"):
        recipe.prepare(
            None,
            None,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
            ranks=[0, 1],
        )


def test_fp8_indexer_output_index_space_contract():
    pytest.importorskip("torch")
    pytest.importorskip("ignition")
    from xflare_recipes.fp8_indexer import PreparedFP8Indexer

    param = inspect.signature(PreparedFP8Indexer.__init__).parameters["output_index_space"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default == "logical"


def _load_glm_weights_module_with_optional_stubs(monkeypatch: pytest.MonkeyPatch):
    """Import `xflare_recipes.glm_moe_dsa.weights` using real torch/ignition if present, else minimal stubs."""
    has_real_torch = True
    try:
        import torch  # noqa: F401
        import hyperflare_recipes.components.weights  # noqa: F401
        import hyperflare_recipes.components.block_fp8  # noqa: F401
        import ignition.preparation.persistent  # noqa: F401
        import ignition.preparation.tensor_metadata  # noqa: F401
    except ImportError:
        has_real_torch = False

    if not has_real_torch:
        class _FakeTensor:
            def __init__(self, shape=(1,), dtype="float32", device="cpu", val=1.0):
                if isinstance(shape, int):
                    shape = (shape,)
                self.shape = tuple(shape)
                self.dtype = dtype
                self.device = device
                self._val = val

            @property
            def ndim(self) -> int:
                return len(self.shape)

            def item(self) -> float:
                return float(self._val)

            def copy_(self, other):
                return self

            def __getitem__(self, idx):
                if isinstance(idx, tuple) and len(idx) == 2:
                    r_idx, c_idx = idx
                    r = self._slice_len(0, r_idx)
                    c = self._slice_len(1, c_idx)
                    if r is None and c is None:
                        return _FakeTensor((), self.dtype, self.device, self._val)
                    if r is None:
                        return _FakeTensor((c,), self.dtype, self.device, self._val)
                    if c is None:
                        return _FakeTensor((r,) + self.shape[2:], self.dtype, self.device, self._val)
                    return _FakeTensor((r, c), self.dtype, self.device, self._val)
                if isinstance(idx, int):
                    return _FakeTensor(self.shape[1:], self.dtype, self.device, self._val)
                if isinstance(idx, slice):
                    r = self._slice_len(0, idx)
                    return _FakeTensor((r,) + self.shape[1:], self.dtype, self.device, self._val)
                return self

            def __setitem__(self, idx, val):
                return None

            def _slice_len(self, dim: int, sl):
                if isinstance(sl, int):
                    return None
                n = self.shape[dim]
                start, stop, step = sl.indices(n)
                return max(0, (stop - start + (step - 1 if step > 0 else step + 1)) // step)

        fake_torch = ModuleType("torch")
        fake_torch.Tensor = _FakeTensor
        fake_torch.uint8 = "uint8"
        fake_torch.bfloat16 = "bfloat16"
        fake_torch.float32 = "float32"
        fake_torch.float8_e4m3fn = "float8_e4m3fn"
        fake_torch.empty = lambda shape, dtype="float32", device="cpu": _FakeTensor(shape, dtype, device)
        fake_torch.ones = lambda shape, dtype="float32", device="cpu": _FakeTensor(shape, dtype, device, 1.0)
        fake_torch.zeros = lambda shape, dtype="float32", device="cpu": _FakeTensor(shape, dtype, device, 0.0)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)

        for mod_name in (
            "hyperflare_recipes",
            "hyperflare_recipes.components",
            "hyperflare_recipes.components.weights",
            "hyperflare_recipes.components.block_fp8",
            "ignition",
            "ignition.preparation",
            "ignition.preparation.persistent",
            "ignition.preparation.tensor_metadata",
        ):
            monkeypatch.setitem(sys.modules, mod_name, ModuleType(mod_name))
        sys.modules["hyperflare_recipes.components.weights"].DirectWeightLoader = type("DirectWeightLoader", (), {})
        sys.modules["hyperflare_recipes.components.block_fp8"].BlockFP8Weight = type("BlockFP8Weight", (), {})
        sys.modules["ignition.preparation.persistent"].persistent_copy = lambda x: x
        sys.modules["ignition.preparation.persistent"].persistent_empty = (
            lambda shape, dtype="uint8", device="cpu": _FakeTensor(shape, dtype, device)
        )
        sys.modules["ignition.preparation.tensor_metadata"].record_numeric_tensor = lambda x: None
        sys.modules.pop("xflare_recipes.glm_moe_dsa.weights", None)

    weights_mod = importlib.import_module("xflare_recipes.glm_moe_dsa.weights")
    return weights_mod


def test_glm_mxfp4_and_mxfp4_bf16_experts_forward_standard_w4a8_weight_pack(monkeypatch: pytest.MonkeyPatch):
    """P0-7 (Finding 1): Verify `_mxfp4_experts` and `_mxfp4_bf16_experts` inspect `moe.prepare_weights`
    and `b12x.moe.fused_moe.planning.prepare_weights`, passing `w4a8_weight_pack='standard'` when supported."""
    weights_mod = _load_glm_weights_module_with_optional_stubs(monkeypatch)
    torch_mod = weights_mod.torch

    hidden, local = 64, 32
    monkeypatch.setattr(weights_mod, "persistent_copy", lambda x: x)
    monkeypatch.setattr(
        weights_mod,
        "persistent_empty",
        lambda shape, dtype=torch_mod.uint8, device="cpu": torch_mod.empty(shape, dtype=dtype, device=device),
    )
    monkeypatch.setattr(weights_mod, "record_numeric_tensor", lambda t: None)
    monkeypatch.setattr(
        weights_mod,
        "_nvfp4_to_mxfp4_gpu",
        lambda w, s, s2: (
            torch_mod.empty(w.shape, dtype=torch_mod.uint8, device=w.device),
            torch_mod.empty((w.shape[0], (w.shape[1] * 2) // 32), dtype=torch_mod.uint8, device=w.device),
        ),
    )
    monkeypatch.setattr(
        weights_mod,
        "_bf16_to_mxfp4_gpu",
        lambda w: (
            torch_mod.empty((w.shape[0], w.shape[1] // 2), dtype=torch_mod.uint8, device=w.device),
            torch_mod.empty((w.shape[0], w.shape[1] // 32), dtype=torch_mod.uint8, device=w.device),
        ),
    )

    def _make_loader():
        loader = object.__new__(weights_mod.GlmWeightLoader)
        loader.config = SimpleNamespace(hidden=hidden, moe_intermediate=local)
        loader.device = "cpu"
        loader._session = SimpleNamespace(flush=lambda: None)
        loader._copy = lambda dst, src, numeric=False: dst.copy_(src)
        sources = {}
        for eid in (0, 1):
            ep_nv = f"model.layers.3.mlp.experts.{eid}"
            for proj, r, c in (
                ("up_proj", local, hidden),
                ("gate_proj", local, hidden),
                ("down_proj", hidden, local),
            ):
                sources[f"{ep_nv}.{proj}.weight"] = torch_mod.empty((r, c // 2), dtype=torch_mod.uint8)
                sources[f"{ep_nv}.{proj}.weight_scale"] = torch_mod.empty((r, c // 16), dtype=torch_mod.float8_e4m3fn)
                sources[f"{ep_nv}.{proj}.weight_scale_2"] = torch_mod.ones((1,), dtype=torch_mod.float32)

            ep_bf = f"model.layers.78.mlp.experts.{eid}"
            for proj, r, c in (
                ("up_proj", local, hidden),
                ("gate_proj", local, hidden),
                ("down_proj", hidden, local),
            ):
                sources[f"{ep_bf}.{proj}.weight"] = torch_mod.empty((r, c), dtype=torch_mod.bfloat16)
        loader._sources = sources
        return loader

    def _install_fake_b12x(*, planning_has_param: bool, wrapper_has_param: bool):
        captured_calls: list[dict] = []
        b12x_pkg = ModuleType("b12x")
        moe_pkg = ModuleType("b12x.moe")
        fused_mod = ModuleType("b12x.moe.fused_moe")
        planning_mod = ModuleType("b12x.moe.fused_moe.planning")

        for cls_name in ("PackedSource", "ActivationSpec", "MoEGeometry", "WeightPlanConstraints", "PackedWeights"):
            setattr(fused_mod, cls_name, lambda **kw: SimpleNamespace(**kw))
        fused_mod.plan_weights = lambda **kw: SimpleNamespace(**kw)

        if planning_has_param:
            def _planning_prepare(plan, weights, scale_scratch=None, allocate=None, w4a8_weight_pack="canonical_presplit"):
                captured_calls.append({"w4a8_weight_pack": w4a8_weight_pack, "via": "planning"})
                return SimpleNamespace(w1_fp4="w1", w1_blockscale="s1", w2_fp4="w2", w2_blockscale="s2")
        else:
            def _planning_prepare(plan, weights, scale_scratch=None, allocate=None):
                captured_calls.append({"via": "planning_legacy"})
                return SimpleNamespace(w1_fp4="w1", w1_blockscale="s1", w2_fp4="w2", w2_blockscale="s2")

        planning_mod.prepare_weights = _planning_prepare

        if wrapper_has_param:
            def _wrapper_prepare(plan, weights, scale_scratch=None, allocate=None, w4a8_weight_pack="canonical_presplit"):
                captured_calls.append({"w4a8_weight_pack": w4a8_weight_pack, "via": "direct"})
                return SimpleNamespace(w1_fp4="w1", w1_blockscale="s1", w2_fp4="w2", w2_blockscale="s2")
        else:
            def _wrapper_prepare(**kwargs):
                return planning_mod.prepare_weights(**kwargs)

        fused_mod.prepare_weights = _wrapper_prepare
        fused_mod.planning = planning_mod
        moe_pkg.fused_moe = fused_mod
        b12x_pkg.moe = moe_pkg

        monkeypatch.setitem(sys.modules, "b12x", b12x_pkg)
        monkeypatch.setitem(sys.modules, "b12x.moe", moe_pkg)
        monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe", fused_mod)
        monkeypatch.setitem(sys.modules, "b12x.moe.fused_moe.planning", planning_mod)
        return captured_calls

    loader = _make_loader()

    # Case 1: Upstream b12x wrapper `prepare_weights(**kwargs)` delegating to `planning.prepare_weights(..., w4a8_weight_pack=...)`
    calls_via_planning = _install_fake_b12x(planning_has_param=True, wrapper_has_param=False)
    loader._mxfp4_experts("model.layers.3.mlp.experts", (0, 1), 0, local)
    loader._mxfp4_bf16_experts("model.layers.78.mlp.experts", (0, 1), 0, local)
    assert len(calls_via_planning) == 2
    assert calls_via_planning[0]["w4a8_weight_pack"] == "standard"
    assert calls_via_planning[1]["w4a8_weight_pack"] == "standard"

    # Case 2: Direct `moe.prepare_weights` signature exposes `w4a8_weight_pack`
    calls_direct = _install_fake_b12x(planning_has_param=False, wrapper_has_param=True)
    loader._mxfp4_experts("model.layers.3.mlp.experts", (0, 1), 0, local)
    loader._mxfp4_bf16_experts("model.layers.78.mlp.experts", (0, 1), 0, local)
    assert len(calls_direct) == 2
    assert calls_direct[0]["w4a8_weight_pack"] == "standard"
    assert calls_direct[1]["w4a8_weight_pack"] == "standard"

    # Case 3: Older b12x without `w4a8_weight_pack` continues to work without unexpected-kwarg TypeError
    calls_legacy = _install_fake_b12x(planning_has_param=False, wrapper_has_param=False)
    loader._mxfp4_experts("model.layers.3.mlp.experts", (0, 1), 0, local)
    loader._mxfp4_bf16_experts("model.layers.78.mlp.experts", (0, 1), 0, local)
    assert len(calls_legacy) == 2
    assert all("w4a8_weight_pack" not in c for c in calls_legacy)


def test_glm_hot_init_manifest_mean_hot_slots_and_cold_rank_order(tmp_path: Path):
    """P0-8 (Finding 2): GLM-5.3 has 3 leading empty dense layers `[[], [], []]`; `write_hot_init_manifest`
    must compute mean `hot_slots` over non-empty routed layers (not `len(row[0]) == 0`) and serialize `cold_rank_order`."""
    hot_ids = [[], [], []] + [list(range(16)), list(range(24))]
    cold_order = [[], [], []] + [list(reversed(range(32))), list(range(32))]
    out_p = write_hot_init_manifest(
        tmp_path,
        hot_ids,
        model_name="GLM-5.3-NVFP4",
        layer_formats=["b12x_nvfp4"] * 5,
        cold_rank_order=cold_order,
    )
    payload = json.loads(out_p.read_text(encoding="utf-8"))
    assert payload["num_layers"] == 5
    assert payload["hot_slots"] == 20
    assert payload["cold_rank_order"] == cold_order

    # Without cold_rank_order, key is omitted cleanly
    out_p2 = write_hot_init_manifest(tmp_path / "no_cold", hot_ids, model_name="GLM-5.3-NVFP4")
    payload2 = json.loads(out_p2.read_text(encoding="utf-8"))
    assert payload2["hot_slots"] == 20
    assert "cold_rank_order" not in payload2


def test_glm53_and_inkling2_scripts_no_blocking_sync_and_redline5(tmp_path: Path):
    """Verify `run-xflare-glm53.sh` and `run-xflare-inkling2.sh` drop `sync;` before `drop_caches`
    and `run-xflare-glm53.sh` enforces Redline #5 (`HOST_KV_GIB > 8` requires `COLD_TAIL_PCT >= 5.0`)."""
    glm_sh = (ROOT / "scripts" / "run-xflare-glm53.sh").read_text(encoding="utf-8")
    ink_sh = (ROOT / "scripts" / "run-xflare-inkling2.sh").read_text(encoding="utf-8")
    assert "sync;" not in glm_sh
    assert "sync;" not in ink_sh
    assert "${XFLARE_COLD_TAIL_PCT:+x}" in glm_sh
    assert "XFLARE_ALLOW_LOW_COLD_TAIL" in glm_sh

    t06b_src = (ROOT / "tools" / "t06b_glm_dsa_tp1.py").read_text(encoding="utf-8")
    assert "WARNING: --layer-major-prefill is ignored" in t06b_src

    bash_bin = shutil.which("bash") or (
        r"C:\Program Files\Git\bin\bash.exe" if Path(r"C:\Program Files\Git\bin\bash.exe").is_file() else None
    )
    if bash_bin:
        env_bad = {
            "PATH": "/usr/bin:/bin",
            "XFLARE_HOST_KV_GIB": "12",
            "XFLARE_COLD_TAIL_PCT": "0",
        }
        res = subprocess.run(
            [bash_bin, str(ROOT / "scripts" / "run-xflare-glm53.sh")],
            capture_output=True,
            text=True,
            env=env_bad,
        )
        assert res.returncode == 1
        assert "Redline #5" in res.stderr
