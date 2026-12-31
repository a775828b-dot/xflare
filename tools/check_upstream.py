#!/usr/bin/env python3
"""Upstream Contract Guard for XFlare (`hyperflare-inference` / `ignition` / `hyperflare-recipes` / `b12x`).

Modeled after XTier's `tools/check_sglang.py --strict`:
  - Guards all public and private upstream symbols XFlare imports, hooks, subclasses, or links against
    (Audit R6: `_CONTEXT`, `_forward_factories`, `_selected_names`, `ModelConfig.load`, `validate_shard`,
    `MiniWeightLoader`, `mini_experts.load_experts` / `expert_format`, `PreparedRoutedExperts`,
    `PreparedSiTUExperts`, `collectives`, `PreparedGeneration`, and Rust `flare-helios` `LoadOptions` /
    `VerifiedCore` / `NativeModel` / `ExecutionManifest`).
  - Records parameter signatures, required class attributes, and normalized AST SHA-256 fingerprints
    in `tools/upstream_contracts.json`.

Usage:
  # Freeze or refresh contract snapshot after verified upgrade:
  python tools/check_upstream.py --freeze

  # Strict pre/post-upgrade verification (exits non-zero on missing symbols/attrs or signature breakage;
  # flags any AST drift on hooked/overridden private methods):
  python tools/check_upstream.py --strict [--report /tmp/upstream-check.json]
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Iterable


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONTRACT_PATH = REPO_ROOT / "tools" / "upstream_contracts.json"
DEFAULT_ENV_ROOT = Path(os.environ.get("XFLARE_ENV", "/data/fast/nvme1/xflare-env"))


# Declarative specification of every upstream symbol XFlare depends on.
# `kind`:
#   - "hook_or_override": XFlare subclasses, monkey-hooks `__new__`, or overrides internals (AST drift checked!)
#   - "api": XFlare calls or instantiates directly (existence + callable signature + required_attrs checked)
#   - "constant": XFlare reads module-level constant / dataclass / enum
PYTHON_SYMBOL_SPECS: list[dict[str, Any]] = [
    # --- Audit R6: DeepSeek41 private & public recipe hooks ---
    {
        "module": "hyperflare_recipes.recipes.deepseek41.bootstrap",
        "symbol": "_CONTEXT",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.bootstrap",
        "symbol": "_forward_factories",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.bootstrap",
        "symbol": "_prepare_speculation_catalog",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.config",
        "symbol": "ModelConfig",
        "kind": "hook_or_override",
        "required_attrs": ["load"],
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.weights",
        "symbol": "DeepSeekWeightLoader",
        "kind": "hook_or_override",
        "required_attrs": ["_selected_names", "load_layer", "load_experts", "load_tensor", "load_linear"],
        "optional_attrs": ["load_mxfp4_experts"],
        "critical_defaults": ["expert_scale_compression", "weight_pack"],
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.weights",
        "symbol": "DSparkWeights",
        "kind": "api",
        "required_attrs": ["load"],
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.decoder",
        "symbol": "PreparedLayer",
        "kind": "hook_or_override",
        "required_attrs": ["__init__", "__call__", "_run"],
        "required_params": ["index", "weights", "mode", "pipelined_ffn"],
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.attention",
        "symbol": "PreparedAttention",
        "kind": "hook_or_override",
        "required_attrs": ["__init__", "__call__", "_run"],
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.decoder",
        "symbol": "Scratch",
        "kind": "api",
        "required_attrs": ["allocate"],
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.decoder",
        "symbol": "_mean_four_streams_bf16",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.deepseek41.decoder_prefill",
        "symbol": "PreparedDecoderSuffix",
        "kind": "api",
    },
    # --- Audit R6 & B2: Inkling2 private & public recipe hooks ---
    {
        "module": "hyperflare_recipes.recipes.inkling2.config",
        "symbol": "ModelConfig",
        "kind": "hook_or_override",
        "required_attrs": ["load", "validate_shard"],
    },
    {
        "module": "hyperflare_recipes.recipes.inkling2.mini_weights",
        "symbol": "MiniWeightLoader",
        "kind": "hook_or_override",
        "required_attrs": ["_selected_names", "load_layer"],
    },
    {
        "module": "hyperflare_recipes.recipes.inkling2.mini_experts",
        "symbol": "load_experts",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.inkling2.mini_experts",
        "symbol": "expert_format",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.inkling2.mini_decoder",
        "symbol": "PreparedMiniDecoder",
        "kind": "hook_or_override",
        "optional_fallback_symbols": ["PreparedDecoder"],
    },
    # --- GLM-5.4 (`hyperflare_recipes.recipes.glm54.*`) zero-edit runtime hooks ---
    {
        "module": "hyperflare_recipes.recipes.glm54.bootstrap",
        "symbol": "PreparationConfig",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.bootstrap",
        "symbol": "prepare_rank",
        "kind": "hook_or_override",
        "required_params": ["snapshot", "config", "core_storage"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.weights",
        "symbol": "Glm54WeightLoader",
        "kind": "hook_or_override",
        "required_attrs": ["_selected_names", "load_experts", "load_mlp", "load_mtp"],
        "attr_required_params": {
            "load_experts": ["layer", "expert_ids", "scale_scratch", "draft", "use_shared_columns"],
        },
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.contract",
        "symbol": "checkpoint_encoding",
        "kind": "hook_or_override",
        "required_params": ["name", "dtype", "shape"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.pool",
        "symbol": "ContinuationPool",
        "kind": "hook_or_override",
        "required_attrs": ["allocate"],
        "attr_required_params": {
            "allocate": ["storage", "maximum_pages", "maximum_rows"],
        },
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.state",
        "symbol": "continuation_layout",
        "kind": "hook_or_override",
        "required_params": ["page_tokens", "mtp", "paged_swa", "dcp_size"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.stack",
        "symbol": "DecoderScratch",
        "kind": "hook_or_override",
        "required_attrs": ["allocate", "rows", "layer"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.indexer",
        "symbol": "IndexMetadata",
        "kind": "api",
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.stack",
        "symbol": "PreparedGlm54Stack",
        "kind": "hook_or_override",
        "required_attrs": ["forward", "functional", "commit_swa_records", "_run_cycle1_ring_staged"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.mla",
        "symbol": "PreparedGlm54MLA",
        "kind": "hook_or_override",
        "required_attrs": ["_init_attention", "prepare_cycle1", "__call__"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.decoder",
        "symbol": "PreparedGlm54DecoderLayer",
        "kind": "hook_or_override",
        "required_attrs": ["prepare_cycle1", "functional", "forward", "__call__"],
        "required_params": ["layer_weights", "mode", "dual_bank"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.moe",
        "symbol": "PreparedGlm54Moe",
        "kind": "hook_or_override",
        "required_attrs": ["__call__"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.speculative",
        "symbol": "PreparedSpeculativeDecode",
        "kind": "hook_or_override",
        "required_attrs": ["prepare", "commit_state", "_verify", "forward"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.recipe",
        "symbol": "Glm54Parameters",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.dcp",
        "symbol": "PreparedGlm54DcpReconstruct",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.weights",
        "symbol": "ModelWeights",
        "kind": "hook_or_override",
        "required_attrs": ["load", "embedding_gather"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.contract",
        "symbol": "prepare",
        "kind": "hook_or_override",
        "required_params": ["signatures", "buffers", "pool", "draft_lag"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.pool",
        "symbol": "page_bytes",
        "kind": "hook_or_override",
        "required_params": ["page_tokens", "mtp", "paged_swa", "dcp_size"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.generation",
        "symbol": "PreparedGeneration",
        "kind": "hook_or_override",
        "required_attrs": ["forward", "rebind_pages"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.speculative",
        "symbol": "SpeculativePreparation",
        "kind": "hook_or_override",
        "required_attrs": ["release_examples"],
    },
    {
        "module": "hyperflare_recipes.recipes.glm54.speculative",
        "symbol": "PreparedPrefill",
        "kind": "hook_or_override",
        "required_attrs": ["forward", "rebind_pages"],
    },
    # --- GLM-5.4 Stage 2c DFlash2 shared components ---
    {
        "module": "hyperflare_recipes.components.dflash2_geometry",
        "symbol": "DFlash2Config",
        "kind": "hook_or_override",
        "required_attrs": ["from_dict"],
    },
    {
        "module": "hyperflare_recipes.components.dflash2_geometry",
        "symbol": "draft_context_specs",
        "kind": "hook_or_override",
        "required_params": ["config", "shard"],
    },
    {
        "module": "hyperflare_recipes.components.dflash2_weights",
        "symbol": "DraftWeights",
        "kind": "hook_or_override",
        "required_attrs": ["load"],
    },
    {
        "module": "hyperflare_recipes.components.dflash2",
        "symbol": "PreparedContextCapture",
        "kind": "hook_or_override",
        "required_attrs": ["begin", "functional", "write_selected", "__call__"],
    },
    {
        "module": "hyperflare_recipes.components.dflash2",
        "symbol": "PreparedContext",
        "kind": "hook_or_override",
        "required_attrs": ["functional", "__call__"],
    },
    {
        "module": "ignition.preparation.examples",
        "symbol": "declaration_tensor",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.aot",
        "symbol": "CompiledStage",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.aot",
        "symbol": "StageTensorSpec",
        "kind": "api",
    },
    {
        "module": "ignition.components.grammar_delivery",
        "symbol": "publish_single_token_grammar_proposals",
        "kind": "api",
    },
    {
        "module": "hyperflare_recipes.components.dflash2",
        "symbol": "PreparedDraft",
        "kind": "hook_or_override",
        "required_attrs": ["forward", "__call__"],
    },
    {
        "module": "hyperflare_recipes.components.dflash2",
        "symbol": "DraftScratch",
        "kind": "hook_or_override",
        "required_attrs": ["allocate", "rows"],
    },
    {
        "module": "hyperflare_recipes.components.dflash2",
        "symbol": "PreparedCandidateSelector",
        "kind": "hook_or_override",
        "required_attrs": ["prepare_shortlists", "apply_shortlist"],
    },
    {
        "module": "hyperflare_recipes.components.paged_batch",
        "symbol": "Metadata",
        "kind": "hook_or_override",
        "required_attrs": ["allocate", "pack"],
    },
    # --- Shared `hyperflare_recipes.components` hooks ---
    {
        "module": "hyperflare_recipes.components.moe",
        "symbol": "PreparedRoutedExperts",
        "kind": "hook_or_override",
        "required_attrs": ["__call__"],
    },
    {
        "module": "hyperflare_recipes.components.situ_experts",
        "symbol": "PreparedSiTUExperts",
        "kind": "hook_or_override",
        "required_attrs": ["__call__"],
    },
    {
        "module": "hyperflare_recipes.components.weights",
        "symbol": "DirectWeightLoader",
        "kind": "hook_or_override",
        "required_attrs": ["_selected_names", "load_tensor", "load_linear"],
    },
    {
        "module": "hyperflare_recipes.components.collectives",
        "symbol": "readiness_barrier",
        "kind": "api",
    },
    {
        "module": "hyperflare_recipes.components.dspark",
        "symbol": "PreparedContext",
        "kind": "api",
    },
    {
        "module": "hyperflare_recipes.components.dspark",
        "symbol": "PreparedMarkov",
        "kind": "hook_or_override",
        "required_attrs": ["__init__", "__call__"],
    },
    {
        "module": "hyperflare_recipes.components.markov_sampling",
        "symbol": "RowScaledFP8MarkovWeight",
        "kind": "api",
    },
    {
        "module": "hyperflare_recipes.components.speculation",
        "symbol": "PreparedSpeculativeDistributions",
        "kind": "hook_or_override",
        "required_attrs": ["run", "_validate_runtime_inputs"],
    },
    {
        "module": "hyperflare_recipes.components.speculation",
        "symbol": "_target_scores_kernel",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.components.speculation",
        "symbol": "_target_scores_finish",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.components.speculation",
        "symbol": "_SCORE_BLOCK",
        "kind": "constant",
        "expected_value": 4096,
    },
    {
        "module": "hyperflare_recipes.components.speculation",
        "symbol": "PreparedStochasticVerification",
        "kind": "hook_or_override",
        "required_attrs": ["run"],
    },
    {
        "module": "hyperflare_recipes.components.speculation",
        "symbol": "SpeculativeAcceptance",
        "kind": "api",
        "required_attrs": ["allocate_empty"],
    },
    {
        "module": "hyperflare_recipes.components.draft_sampling",
        "symbol": "PreparedDraftDistribution",
        "kind": "hook_or_override",
        "required_attrs": ["prepare", "run", "release_scratch"],
    },
    {
        "module": "hyperflare_recipes.components.packed_speculation",
        "symbol": "PreparedPackedSpeculativeRound",
        "kind": "hook_or_override",
        "required_attrs": ["__init__"],
    },
    {
        "module": "hyperflare_recipes.components.parallel_draft",
        "symbol": "PreparedParallelDraftRound",
        "kind": "hook_or_override",
        "required_attrs": ["__init__"],
    },
    {
        "module": "hyperflare_recipes.components.paged_batch",
        "symbol": "PreparedBatch",
        "kind": "hook_or_override",
        "required_attrs": ["validate"],
    },
    {
        "module": "ignition.components.sampling",
        "symbol": "RUNNING",
        "kind": "constant",
        "expected_value": 1,
    },
    {
        "module": "b12x.moe._shared.kernels.tiny_decode",
        "symbol": "tiny_decode_max_tokens",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.components.moe",
        "symbol": "_supports_prequant_mxfp8_tuning",
        "kind": "hook_or_override",
    },
    {
        "module": "hyperflare_recipes.components.paged_batch",
        "symbol": "Metadata",
        "kind": "api",
        "required_attrs": ["allocate"],
    },
    {
        "module": "hyperflare_recipes.components.paged_generation",
        "symbol": "PreparedGeneration",
        "kind": "hook_or_override",
        "required_attrs": ["__call__", "observe"],
    },
    {
        "module": "hyperflare_recipes.components.parallel",
        "symbol": "TensorParallelShard",
        "kind": "api",
        "required_attrs": ["partition", "padded_partition"],
    },
    {
        "module": "hyperflare_recipes.components.prompt_logprobs",
        "symbol": "PreparedScoredPrefill",
        "kind": "hook_or_override",
        "required_attrs": ["compiled_stages", "__call__"],
    },
    {
        "module": "hyperflare_recipes.components.side_streams",
        "symbol": "Task",
        "kind": "hook_or_override",
        "required_attrs": ["_require_open"],
    },
    # --- `ignition` preparation & runtime contract APIs ---
    {
        "module": "ignition.preparation.core_storage",
        "symbol": "CoreStorage",
        "kind": "api",
        "required_attrs": ["transient", "host_allocate", "retain_transient_backing"],
    },
    {
        "module": "ignition.preparation.bootstrap",
        "symbol": "BasePreparationConfig",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.capture",
        "symbol": "capture_forwards",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.collectives",
        "symbol": "CollectivePreparation",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.execution",
        "symbol": "GraphSignature",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.frontend",
        "symbol": "PromptEncoder",
        "kind": "constant",
    },
    {
        "module": "ignition.preparation.frontend",
        "symbol": "prepare_frontend",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.model",
        "symbol": "PreparedModel",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.persistent",
        "symbol": "persistent_copy",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.rebuild_manifest",
        "symbol": "declare_weights",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.rebuild_manifest",
        "symbol": "weight_container",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.tensor_metadata",
        "symbol": "record_numeric_tensor",
        "kind": "api",
    },
    {
        "module": "ignition.preparation.tuning",
        "symbol": "RecordedPreparationSession",
        "kind": "api",
    },
    # --- `b12x` kernel preparation APIs ---
    {
        "module": "b12x.preparation",
        "symbol": "PreparationSession",
        "kind": "api",
    },
    {
        "module": "b12x.moe.fused_moe",
        "symbol": "prepare_weights",
        "kind": "api",
    },
    {
        "module": "b12x.moe.fused_moe",
        "symbol": "RoutingSpec",
        "kind": "api",
        "required_params": ["deterministic_output"],
        "critical_defaults": ["deterministic_output"],
    },
    {
        "module": "b12x.moe.fused_moe.planning",
        "symbol": "prepare_weights",
        "kind": "api",
        "optional": True,
        "required_params": ["plan", "weights"],
        "critical_defaults": ["w4a8_weight_pack", "weight_pack"],
    },
]

# Critical parameter names whose default value changes (or removal behind `**kwargs`) can silently
# corrupt layout/quantization contracts (e.g., upstream #529 `w4a8_weight_pack="canonical_presplit"`).
CRITICAL_DEFAULT_PARAMS: frozenset[str] = frozenset(
    {
        "weight_pack",
        "w4a8_weight_pack",
        "scale_compression",
        "expert_scale_compression",
        "w13_layout",
        "activation_mode",
        "mla_compute_mode",
        "output_index_space",
    }
)

# Rust tokens expected inside `hyperflare-inference/helios` for `crates/xflare-runtime`
RUST_HELIOS_TOKENS: list[str] = [
    "VerifiedCore",
    "NativeModel",
    "LoadOptions",
    "Publisher",
    "Bootstrap",
    "Server",
    "StartupProgress",
    "embedding_table_cache_bytes",
    "embedding_table_workers",
    "prefix_cache",
    "mtp_draft_tokens",
]


def _strip_docstrings(node: ast.AST) -> ast.AST:
    for child in ast.walk(node):
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and child.body:
            first = child.body[0]
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                child.body = child.body[1:] or [ast.Pass()]
    return node


def _unwrap_triton_jit(obj: Any) -> Any:
    if hasattr(obj, "fn") and callable(getattr(obj, "fn")):
        return obj.fn
    return obj


def ast_fingerprint(obj: Any) -> str | None:
    obj = _unwrap_triton_jit(obj)
    try:
        src = inspect.getsource(obj)
        import textwrap

        tree = ast.parse(textwrap.dedent(src))
        tree = _strip_docstrings(tree)
        dumped = ast.dump(tree, annotate_fields=True, include_attributes=False)
        return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]
    except Exception:
        return None


def _default_repr(val: Any) -> str:
    """Stable pointer-free representation of parameter defaults for contract diffing."""
    if val is None or isinstance(val, (bool, int, float, str)):
        return repr(val)
    if isinstance(val, tuple) and all(
        x is None or isinstance(x, (bool, int, float, str)) for x in val
    ):
        return repr(val)
    return f"<{type(val).__module__}.{type(val).__qualname__}>"


def signature_record(obj: Any) -> list[dict[str, Any]] | None:
    target = _unwrap_triton_jit(obj)
    if inspect.isclass(target):
        target = target.__init__
    if not callable(target):
        return None
    try:
        sig = inspect.signature(target)
    except Exception:
        return None
    params = []
    for name, p in sig.parameters.items():
        if name == "self":
            continue
        has_def = p.default is not inspect.Parameter.empty
        rec: dict[str, Any] = {
            "name": name,
            "kind": str(p.kind.name),
            "has_default": has_def,
        }
        if has_def:
            rec["default_repr"] = _default_repr(p.default)
        params.append(rec)
    return params


def git_head(repo: Path) -> str | None:
    if not (repo / ".git").exists():
        return None
    try:
        return subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def inspect_current_upstream(env_root: Path) -> dict[str, Any]:
    hi_dir = env_root / "src" / "hyperflare-inference"
    hr_dir = env_root / "src" / "hyperflare-recipes"

    records: dict[str, Any] = {}
    errors: list[str] = []

    for spec in PYTHON_SYMBOL_SPECS:
        mod_name = spec["module"]
        sym_name = spec["symbol"]
        key = f"{mod_name}:{sym_name}"
        is_optional = bool(spec.get("optional", False))
        try:
            mod = importlib.import_module(mod_name)
        except Exception as exc:
            if not is_optional:
                errors.append(f"Missing module {mod_name}: {exc}")
            continue

        resolved_name = sym_name
        if not hasattr(mod, resolved_name):
            for alt in spec.get("optional_fallback_symbols", []):
                if hasattr(mod, alt):
                    resolved_name = alt
                    break
        if not hasattr(mod, resolved_name):
            if not is_optional:
                errors.append(f"Missing symbol {key}")
            continue

        obj = getattr(mod, resolved_name)
        req_attrs = list(spec.get("required_attrs", []))
        opt_attrs = list(spec.get("optional_attrs", []))
        missing_attrs = [a for a in req_attrs if not hasattr(obj, a)]
        if missing_attrs:
            errors.append(f"Symbol {key} missing required attributes: {missing_attrs}")

        attr_sigs: dict[str, Any] = {}
        attr_asts: dict[str, str | None] = {}
        for a in [*req_attrs, *(x for x in opt_attrs if x not in req_attrs)]:
            if hasattr(obj, a):
                sub = getattr(obj, a)
                attr_sigs[a] = signature_record(sub)
                attr_asts[a] = ast_fingerprint(sub)

        sig_rec = signature_record(obj)
        req_params = list(spec.get("required_params", []))
        if req_params:
            if sig_rec is None:
                errors.append(f"Symbol {key} declares required_params {req_params} but has no inspectable signature")
            else:
                explicit_names = {
                    p["name"]
                    for p in sig_rec
                    if p["kind"] not in ("VAR_POSITIONAL", "VAR_KEYWORD")
                }
                missing_req = [rp for rp in req_params if rp not in explicit_names]
                if missing_req:
                    errors.append(f"Symbol {key} missing explicit required_params: {missing_req}")

        attr_req_params: dict[str, list[str]] = dict(spec.get("attr_required_params", {}))
        for attr_name, a_reqs in attr_req_params.items():
            a_sig = attr_sigs.get(attr_name)
            if a_sig is None:
                errors.append(f"Symbol {key}.{attr_name} declares required_params {a_reqs} but has no signature")
            else:
                explicit_a = {
                    p["name"]
                    for p in a_sig
                    if p["kind"] not in ("VAR_POSITIONAL", "VAR_KEYWORD")
                }
                missing_a = [rp for rp in a_reqs if rp not in explicit_a]
                if missing_a:
                    errors.append(f"Symbol {key}.{attr_name} missing explicit required_params: {missing_a}")

        rec_entry: dict[str, Any] = {
            "resolved_symbol": resolved_name,
            "kind": spec["kind"],
            "type": type(obj).__name__,
            "signature": sig_rec,
            "ast_sha256_16": ast_fingerprint(obj),
            "required_attrs": req_attrs,
            "attr_signatures": attr_sigs,
            "attr_asts": attr_asts,
        }
        if req_params:
            rec_entry["required_params"] = req_params
        if attr_req_params:
            rec_entry["attr_required_params"] = attr_req_params
        if spec.get("critical_defaults"):
            rec_entry["critical_defaults"] = list(spec["critical_defaults"])
        if spec.get("kind") == "constant" and "expected_value" in spec:
            exp_val = spec["expected_value"]
            rec_entry["expected_value"] = exp_val
            rec_entry["constant_value"] = obj if isinstance(obj, (bool, int, float, str, type(None))) else repr(obj)
            if obj != exp_val:
                errors.append(f"Constant mismatch on {key}: expected {exp_val!r}, got {obj!r}")
        records[key] = rec_entry

    # Check Rust `flare-helios` source surface
    helios_src = hi_dir / "helios" / "src"
    rust_found: dict[str, bool] = {}
    if helios_src.is_dir():
        corpus = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in helios_src.rglob("*.rs"))
        for tok in RUST_HELIOS_TOKENS:
            ok = tok in corpus
            rust_found[tok] = ok
            if not ok:
                errors.append(f"Missing Rust flare-helios token: {tok}")
    else:
        errors.append(f"Rust helios source directory not found: {helios_src}")

    return {
        "hyperflare_inference_commit": git_head(hi_dir),
        "hyperflare_recipes_commit": git_head(hr_dir),
        "symbols": records,
        "rust_helios_tokens": rust_found,
        "errors": errors,
    }


def signature_compatible(
    expected: list[dict[str, Any]] | None,
    actual: list[dict[str, Any]] | None,
    *,
    critical_defaults: Iterable[str] | None = None,
    required_params: Iterable[str] | None = None,
) -> tuple[bool, str]:
    if expected is None:
        return True, "ok"
    if actual is None:
        return False, "callable signature disappeared"

    crit_set = set(CRITICAL_DEFAULT_PARAMS)
    if critical_defaults is not None:
        crit_set.update(critical_defaults)
    req_set = set(required_params) if required_params is not None else set()

    act_map = {p["name"]: p for p in actual}
    explicit_act_names = {
        p["name"]
        for p in actual
        if p["kind"] not in ("VAR_POSITIONAL", "VAR_KEYWORD")
    }
    has_var_kw = any(p["kind"] == "VAR_KEYWORD" for p in actual)

    # 0. Explicit `required_params` must remain explicit named parameters even on `**kwargs` functions
    for rp in sorted(req_set):
        if rp not in explicit_act_names:
            return False, f"missing explicit required parameter '{rp}'"

    # 1. Every parameter that existed previously must still exist (or be absorbed by **kwargs,
    #    except critical/required parameters which must never silently vanish behind **kwargs)
    for ep in expected:
        if ep["kind"] in ("VAR_POSITIONAL", "VAR_KEYWORD"):
            continue
        ename = ep["name"]
        must_stay_explicit = (ename in crit_set) or (ename in req_set)
        if ename not in act_map:
            if must_stay_explicit or not has_var_kw:
                return False, f"removed parameter '{ename}'"
            continue
        ap = act_map[ename]
        if ep.get("has_default") and not ap.get("has_default"):
            return False, f"parameter '{ename}' lost its default value"
        if (
            ename in crit_set
            and "default_repr" in ep
            and "default_repr" in ap
            and ep["default_repr"] != ap["default_repr"]
        ):
            return (
                False,
                f"changed default on critical parameter '{ename}': {ep['default_repr']} -> {ap['default_repr']}",
            )

    # 2. Any NEW parameter added upstream MUST have a default value so existing callers don't break
    exp_names = {p["name"] for p in expected}
    for ap in actual:
        if ap["kind"] in ("VAR_POSITIONAL", "VAR_KEYWORD"):
            continue
        if ap["name"] not in exp_names and not ap["has_default"]:
            return False, f"added required parameter '{ap['name']}' without default"
    return True, "ok"


def compare_against_contract(baseline: dict[str, Any], current: dict[str, Any], *, fail_on_ast_drift: bool) -> dict[str, Any]:
    breaking: list[str] = list(current.get("errors", []))
    ast_drifts: list[dict[str, Any]] = []

    base_syms = baseline.get("symbols", {})
    curr_syms = current.get("symbols", {})
    spec_by_key = {f"{s['module']}:{s['symbol']}": s for s in PYTHON_SYMBOL_SPECS}

    for key, b_rec in base_syms.items():
        if key not in curr_syms:
            breaking.append(f"Contract symbol disappeared: {key}")
            continue
        c_rec = curr_syms[key]
        spec = spec_by_key.get(key, {})
        crit_defs = [
            *CRITICAL_DEFAULT_PARAMS,
            *(b_rec.get("critical_defaults") or ()),
            *(c_rec.get("critical_defaults") or ()),
            *(spec.get("critical_defaults") or ()),
        ]
        req_params = list(b_rec.get("required_params") or spec.get("required_params") or ())
        ok, reason = signature_compatible(
            b_rec.get("signature"),
            c_rec.get("signature"),
            critical_defaults=crit_defs,
            required_params=req_params,
        )
        if not ok:
            breaking.append(f"Signature breakage on {key}: {reason}")

        attr_req_map: dict[str, list[str]] = {
            **(spec.get("attr_required_params") or {}),
            **(b_rec.get("attr_required_params") or {}),
        }
        for attr, b_asig in (b_rec.get("attr_signatures") or {}).items():
            c_asig = (c_rec.get("attr_signatures") or {}).get(attr)
            ok_a, reason_a = signature_compatible(
                b_asig,
                c_asig,
                critical_defaults=crit_defs,
                required_params=attr_req_map.get(attr),
            )
            if not ok_a:
                breaking.append(f"Signature breakage on {key}.{attr}: {reason_a}")

        if b_rec.get("kind") == "constant" and "expected_value" in b_rec:
            if c_rec.get("constant_value") != b_rec["expected_value"]:
                breaking.append(
                    f"Constant value drift on {key}: expected {b_rec['expected_value']!r}, got {c_rec.get('constant_value')!r}"
                )

        # Track AST changes on hooked/overridden internals
        if b_rec.get("kind") == "hook_or_override":
            b_ast = b_rec.get("ast_sha256_16")
            c_ast = c_rec.get("ast_sha256_16")
            if b_ast and c_ast and b_ast != c_ast:
                ast_drifts.append({"symbol": key, "before": b_ast, "after": c_ast})
            for attr, b_aast in (b_rec.get("attr_asts") or {}).items():
                c_aast = (c_rec.get("attr_asts") or {}).get(attr)
                if b_aast and c_aast and b_aast != c_aast:
                    ast_drifts.append({"symbol": f"{key}.{attr}", "before": b_aast, "after": c_aast})

    if fail_on_ast_drift and ast_drifts:
        for d in ast_drifts:
            breaking.append(f"Hooked AST drift on {d['symbol']} ({d['before']} -> {d['after']})")

    return {
        "baseline_commits": {
            "hyperflare_inference": baseline.get("hyperflare_inference_commit"),
            "hyperflare_recipes": baseline.get("hyperflare_recipes_commit"),
        },
        "current_commits": {
            "hyperflare_inference": current.get("hyperflare_inference_commit"),
            "hyperflare_recipes": current.get("hyperflare_recipes_commit"),
        },
        "checked_symbols": len(base_syms),
        "checked_rust_tokens": len(current.get("rust_helios_tokens", {})),
        "breaking_errors": breaking,
        "ast_drifts": ast_drifts,
        "status": "PASS" if not breaking else "FAIL",
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contract", default=str(DEFAULT_CONTRACT_PATH))
    ap.add_argument("--env-root", default=str(DEFAULT_ENV_ROOT))
    ap.add_argument("--freeze", action="store_true", help="Write current upstream snapshot to --contract")
    ap.add_argument("--strict", action="store_true", help="Fail on any missing symbol, signature break, or unreviewed AST drift")
    ap.add_argument("--allow-ast-drift", action="store_true", help="Check signatures/attrs strictly while reporting AST drifts for upgrade review")
    ap.add_argument("--cargo-check", action="store_true", help="Also run `cargo check` on crates/xflare-runtime")
    ap.add_argument("--report", default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    env_root = Path(args.env_root)
    contract_path = Path(args.contract)
    current = inspect_current_upstream(env_root)

    if args.cargo_check:
        rc_cargo = subprocess.run(
            ["cargo", "check", "--manifest-path", str(REPO_ROOT / "crates" / "xflare-runtime" / "Cargo.toml")],
            capture_output=True,
            text=True,
        )
        current["cargo_check_rc"] = rc_cargo.returncode
        if rc_cargo.returncode != 0:
            current["errors"].append(f"cargo check xflare-runtime failed:\n{rc_cargo.stderr[-1200:]}")

    if args.freeze:
        if current["errors"]:
            print(json.dumps({"status": "FAIL", "errors": current["errors"]}, indent=2), file=sys.stderr)
            return 1
        payload = {k: v for k, v in current.items() if k != "errors"}
        contract_path.parent.mkdir(parents=True, exist_ok=True)
        contract_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[check_upstream] Frozen {len(payload['symbols'])} Python symbols + "
            f"{len(payload['rust_helios_tokens'])} Rust tokens -> {contract_path}"
        )
        return 0

    if not contract_path.is_file():
        print(f"[check_upstream] Contract file missing: {contract_path} (run with --freeze first)", file=sys.stderr)
        return 2

    baseline = json.loads(contract_path.read_text(encoding="utf-8"))
    fail_ast = bool(args.strict and not args.allow_ast_drift)
    report = compare_against_contract(baseline, current, fail_on_ast_drift=fail_ast)
    if args.report:
        rp = Path(args.report)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        f"[check_upstream] status={report['status']} symbols={report['checked_symbols']} "
        f"rust_tokens={report['checked_rust_tokens']} breaking={len(report['breaking_errors'])} "
        f"ast_drifts={len(report['ast_drifts'])}"
    )
    for d in report["ast_drifts"]:
        print(f"  [AST DRIFT] {d['symbol']}: {d['before']} -> {d['after']}")
    for err in report["breaking_errors"]:
        print(f"  [BREAKING] {err}", file=sys.stderr)

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
