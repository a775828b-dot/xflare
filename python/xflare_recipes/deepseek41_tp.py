# SPDX-License-Identifier: Apache-2.0
"""Zero-Intrusion Multi-GPU TP2 / TP4 Hybrid CPU+GPU Export Hook for `DeepSeek-V4.1-Flash-1214`.

Unlocks balanced dual-socket multi-GPU (`TP2` e.g. GPUs `0,4` and `TP4` e.g. GPUs `0,1,4,5`)
hybrid execution on SM120 Blackwell GPUs WITHOUT modifying a single line of upstream
`hyperflare-recipes` or `hyperflare-inference`:

1. Patches `deepseek41.recipe.RECIPE` in memory:
   - Updates checkpoint `device_bytes` to reflect `S` TP-sharded GPU-hot experts/layer
     plus double-buffered `2 x S_tile` Stage-DMA buffers so Ignition's pre-flight planner
     fits 2x72GB (TP2) and 4x72GB (TP4) cleanly WITHOUT `--enable-offload`.
   - Sets realistic low-overhead `RankCosts` (4 GiB) for hybrid worlds so high-concurrency
     TP4 (`max_concurrency=16`, `10M+` pure-VRAM KV) maximizes usable KV pages.
2. Patches `deepseek41.bootstrap.PreparationConfig.__post_init__` to accept `TP2` (`world_size=2`)
   in hybrid mode (without requiring `--enable-offload` or TrellisMX sidecars).
3. Hooks `hyperflare_recipes.components.moe.PreparedRoutedExperts.__new__` via
   `install_prepared_routed_experts_hook()` to route `HybridLayerExperts` through
   `PreparedHybridRoutedExperts`.
4. Wraps `deepseek41.bootstrap.prepare_rank` per spawned TP rank (`xflare_ds41_tp_prepare_rank`):
   - Uses uniform `host_mode="mailbox"` across ALL ranks so Ignition's cross-rank AOT
     forward compilation sees 100% identical Dynamo guards across ranks.
   - At runtime, `xflare-serve` sets `TP_COOP_FLAG_DECODE_CPU` on Rank 0 ONLY (handling
     full-`I` cold misses across all CPU NUMA nodes before upstream's single `AllReduce`)
     and `TP_COOP_FLAG_STAGE_DMA` on ALL ranks (unlocking `W x PCIe 5.0` parallel Stage-DMA
     prefill and lockstep `W`-GPU dynamic hot-slot swapping!).
   - Injects `xflare_mailbox` directly into `model.buffers` on every rank so `xflare-serve`
     resolves every rank's Mapped-Host UVA directly from `manifest.buffers`.
5. Subclasses `DeepSeekWeightLoader` (`XFlareDS41HybridWeightLoader`):
   - Filters `_selected_names()` to skip cold expert safetensors during load (~3x faster load).
   - Intercepts `load_experts()` for the 40 MoE layers (`len(prefixes) == 384`, `not draft`),
     loading only the `S` GPU-hot TP-sharded experts/layer (`scale_compression=None`) and
     returning `HybridLayerExperts`.
"""
from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import re
import threading
from types import MappingProxyType
from typing import Any, Sequence

from .common import load_hot_expert_profile, write_hot_init_manifest
from .ops import (
    _install_b12x_sm110_split_lagged_fix,
    _install_side_stream_compile_guard,
)

MAILBOX_ABI_VERSION = 10
MAILBOX_STRUCT_BYTES = 6_824_832  # ABI v10.4 (v10.3 = 6,824,704 B + 128 B BatchPrefillDesc)
MAILBOX_ALLOC_BYTES = 8 * 1024 * 1024

DS41_NUM_MOE_LAYERS = 40
DS41_DECODER_START = 20
DS41_NUM_EXPERTS = 384
DS41_TOP_K = 6
DS41_HIDDEN_SIZE = 5120
DS41_MOE_INTERMEDIATE_SIZE = 2304
DS41_SWIGLU_LIMIT = 7.0
DEFAULT_LM_SUB_CHUNK = 2048

_HYBRID_GLOBAL_STATE: dict[str, Any] = {}
_ACTIVE_RANK_RUNTIME: dict[str, Any] = {}
_EXPERT_PREFIX_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)$")
_EXPERT_TENSOR_RE = re.compile(r"^layers\.(\d+)\.ffn\.experts\.(\d+)\.")


def b12x_mxfp4_expert_bytes(world_size: int) -> int:
    """Exact unpadded per-GPU `b12x` W4A8 MXFP4 expert bytes for DS4.1 (`H=5120, I=2304/W`)."""
    if world_size not in (1, 2, 4, 8):
        raise ValueError(f"Unsupported DS4.1 TP world_size={world_size} (expected 1, 2, 4, or 8)")
    i_shard = DS41_MOE_INTERMEDIATE_SIZE // world_size
    h = DS41_HIDDEN_SIZE
    return (
        (2 * i_shard) * (h // 2)
        + (2 * i_shard) * (h // 32)
        + h * (i_shard // 2)
        + h * (i_shard // 32)
    )


def estimate_ds41_hybrid_device_bytes(
    *,
    hot_slots: int,
    world_size: int,
    stage_tile_experts: int = 32,
    stage_ring_bufs: int = 2,
    enc_hot_slots: int | None = None,
    dec_hot_slots: int | None = None,
) -> int:
    """Total multi-GPU `device_bytes` estimate for Ignition's pre-flight VRAM planner."""
    per_exp = b12x_mxfp4_expert_bytes(world_size)
    # Upstream DS4.1 `device_bytes` (306.56 GB) = `offloaded_expert_bytes` (288.78 GB) + ~17.78 GB non-routed.
    non_routed_total = 18_500_000_000
    n_bufs = max(2, int(stage_ring_bufs))
    e_s = int(hot_slots if enc_hot_slots is None else enc_hot_slots)
    d_s = int(hot_slots if dec_hot_slots is None else dec_hot_slots)
    total_hot_slots = e_s * DS41_DECODER_START + d_s * (DS41_NUM_MOE_LAYERS - DS41_DECODER_START)
    routed_total = int(world_size) * (total_hot_slots + n_bufs * max(0, int(stage_tile_experts))) * per_exp
    return non_routed_total + routed_total


def resolve_ds41_hot_expert_ids(
    *,
    hot_slots: int,
    profile_path: str | Path | None = None,
    enc_hot_slots: int | None = None,
    dec_hot_slots: int | None = None,
) -> list[list[int]]:
    e_s = int(hot_slots if enc_hot_slots is None else enc_hot_slots)
    d_s = int(hot_slots if dec_hot_slots is None else dec_hot_slots)
    max_s = max(e_s, d_s)
    full = load_hot_expert_profile(
        profile_path,
        num_layers=DS41_NUM_MOE_LAYERS,
        num_experts=DS41_NUM_EXPERTS,
        hot_slots=max_s,
    )
    if e_s == d_s:
        return full
    return [
        row[:e_s] if idx < DS41_DECODER_START else row[:d_s]
        for idx, row in enumerate(full)
    ]


def resolve_ds41_cold_rank_order(
    profile_path: str | Path | None = None,
) -> list[list[int]] | None:
    """Load full per-layer descending-frequency expert order `[40][384]` when a hot profile exists."""
    if profile_path is None or not Path(profile_path).is_file():
        return None
    return load_hot_expert_profile(
        profile_path,
        num_layers=DS41_NUM_MOE_LAYERS,
        num_experts=DS41_NUM_EXPERTS,
        hot_slots=DS41_NUM_EXPERTS,
        weighted_knapsack=False,
    )


def build_ds41_hybrid_loader_class(
    base_loader_cls: type,
    *,
    hot_ids_per_layer: list[list[int]],
    runtime_getter: Any,
    cold_rank_order: list[list[int]] | None = None,
) -> type:
    """Dynamically subclass `DeepSeekWeightLoader` to load only `S` GPU-hot TP-sharded experts/layer."""
    hot_sets = [frozenset(ids) for ids in hot_ids_per_layer]

    class XFlareDS41HybridWeightLoader(base_loader_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs = dict(kwargs)
            kwargs["expert_scale_compression"] = None
            kwargs["trellismx_source"] = None
            super().__init__(*args, **kwargs)
            self._xflare_hot_ids = hot_ids_per_layer
            self._xflare_hot_sets = hot_sets
            self._xflare_cold_order = cold_rank_order

        def _selected_names(self) -> set[str]:
            names = super()._selected_names()
            kept: set[str] = set()
            for name in names:
                m = _EXPERT_TENSOR_RE.match(name)
                if m is not None:
                    layer_idx = int(m.group(1))
                    eid = int(m.group(2))
                    if 0 <= layer_idx < len(self._xflare_hot_sets) and eid not in self._xflare_hot_sets[layer_idx]:
                        continue
                kept.add(name)
            return kept

        def load_experts(
            self,
            prefixes: Sequence[str],
            interval: Any,
            *,
            scale_compression: Any = ...,
            layer: int | None = None,
            draft: bool = False,
        ) -> Any:
            rt = runtime_getter()
            if rt is not None and not draft and len(prefixes) == DS41_NUM_EXPERTS:
                if layer is None:
                    m = _EXPERT_PREFIX_RE.match(prefixes[0])
                    if m is None:
                        raise ValueError(f"Unable to parse DS4.1 layer index from prefix {prefixes[0]!r}")
                    layer_idx = int(m.group(1))
                else:
                    layer_idx = int(layer)
                if not 0 <= layer_idx < len(self._xflare_hot_ids):
                    raise ValueError(f"DS4.1 layer_idx={layer_idx} out of range")
                hot_ids = self._xflare_hot_ids[layer_idx]
                hot_prefixes = [prefixes[e] for e in hot_ids]
                # Keep GPU hot slots in `standard` W4A8 layout matching Rust `swap.rs`/`stage.rs`.
                import inspect
                text = self.config.text
                mxfp4_kw: dict[str, Any] = {
                    "hidden_size": text["hidden_size"],
                    "intermediate_size": text["moe_intermediate_size"],
                    "intermediate_range": interval,
                    "swiglu_limit": text["swiglu_limit"],
                    "scale_name": "scale",
                    "projection_names": ("w3", "w1", "w2"),
                    "scale_compression": None,
                    "scale_scratch": self._expert_scale_scratch,
                }
                sig_params = inspect.signature(self.load_mxfp4_experts).parameters
                if "shared_columns" in sig_params and hasattr(self, "_shared_reads"):
                    mxfp4_kw["shared_columns"] = self._shared_reads()
                if "weight_pack" in sig_params:
                    mxfp4_kw["weight_pack"] = "standard"
                hot_weights = self.load_mxfp4_experts(hot_prefixes, **mxfp4_kw)
                cold_order = (
                    self._xflare_cold_order[layer_idx]
                    if (self._xflare_cold_order is not None and layer_idx < len(self._xflare_cold_order))
                    else None
                )
                hot_slot_map = rt.register_layer_map(layer_idx, hot_ids, cold_rank_order=cold_order)
                rt.register_layer_weights(layer_idx, hot_weights)
                from .hybrid_moe import HybridLayerExperts

                return HybridLayerExperts(
                    layer=layer_idx,
                    hot_weights=hot_weights,
                    hot_slot_map=hot_slot_map,
                    num_total_experts=len(prefixes),
                    hot_slots=len(hot_ids),
                    runtime=rt,
                    stage_weights=(
                        rt.stage_experts_pair[0]
                        if (layer_idx == 0 and rt.stage_experts_pair is not None)
                        else None
                    ),
                    stage_weights_1=(
                        rt.stage_experts_pair[1]
                        if (layer_idx == 0 and rt.stage_experts_pair is not None)
                        else None
                    ),
                )
            return super().load_experts(
                prefixes,
                interval,
                scale_compression=scale_compression,
                layer=layer,
                draft=draft,
            )

    XFlareDS41HybridWeightLoader.__name__ = "XFlareDS41HybridWeightLoader"
    return XFlareDS41HybridWeightLoader


def xflare_ds41_tp_prepare_rank(
    snapshot: Any,
    config: Any,
    *,
    rank: int,
    group: Any,
    progress: Any = None,
    core_storage: Any,
) -> Any:
    """Top-level pickle-safe `prepare_rank` wrapper invoked inside every spawned TP rank."""
    import torch
    from .deepseek41 import _install_upstream_attention_output_compat
    from .hybrid_moe import HybridMoeConfig, HybridMoeRuntime
    from .ops import install_fast_ngram_copy_hook

    _install_upstream_attention_output_compat()
    _install_b12x_sm110_split_lagged_fix()
    _install_side_stream_compile_guard()
    install_fast_ngram_copy_hook()

    info = enable_ds41_tp_hybrid_hook_global()
    orig_prepare_rank = _HYBRID_GLOBAL_STATE["orig_prepare_rank"]
    eff_hot = int(info["hot_slots"])
    eff_stage = bool(info["stage_prefill"])
    eff_tile = int(info["stage_tile_experts"])
    eff_min_tok = int(info["stage_min_tokens"])
    eff_stage_end = info["stage_layer_end"]
    eff_max_chunk = int(info["max_moe_chunk_tokens"])
    eff_dyn = bool(info["dynamic_hot_swap"])
    eff_recall = bool(info.get("context_recall", True))
    eff_layer_major = bool(info.get("layer_major_prefill", False))
    eff_lm_sub_chunk = int(info.get("lm_sub_chunk", DEFAULT_LM_SUB_CHUNK))

    world = len(config.devices)
    dev = torch.device("cuda", int(config.devices[rank]))
    torch.cuda.set_device(dev)

    # Uniform `host_mode="mailbox"` across ALL ranks ensures 100% identical AOT Dynamo guards.
    # Runtime sets `TP_COOP_FLAG_DECODE_CPU` on Rank 0 only and `TP_COOP_FLAG_STAGE_DMA` on all ranks.
    hcfg = HybridMoeConfig(
        num_layers=DS41_NUM_MOE_LAYERS,
        num_experts=DS41_NUM_EXPERTS,
        top_k=DS41_TOP_K,
        hidden_size=DS41_HIDDEN_SIZE,
        intermediate_size=DS41_MOE_INTERMEDIATE_SIZE // world,
        hot_slots=eff_hot,
        host_mode="mailbox",
        mailbox_bytes=MAILBOX_ALLOC_BYTES,
        stage_prefill=eff_stage,
        stage_dma=eff_stage,
        stage_tile_experts=eff_tile,
        stage_min_tokens=eff_min_tok,
        stage_layer_end=eff_stage_end,
        max_moe_chunk_tokens=eff_max_chunk,
        dynamic_hot_swap=eff_dyn,
        tp_world_size=world,
        stage_ring_bufs=max(2, min(8, int(info.get("stage_ring_bufs", os.environ.get("XFLARE_STAGE_RING_BUFS", "2"))))),
        stage_double_bank=(os.environ.get("XFLARE_STAGE_DOUBLE_BANK", "0") == "1"),
    )
    rt = HybridMoeRuntime(hcfg, device=dev, core_storage=core_storage)
    if eff_stage:
        rt.allocate_and_bind_b12x_shared_arena(
            lm_workspace_bytes=0,
            swiglu_limit=DS41_SWIGLU_LIMIT,
        )

    recall_state = None
    if eff_recall:
        from .recall import RecallState, resolve_recall_tier, wrap_recall_prefill, wrap_recall_speculative

        req_tier = str(info.get("recall_tier") or os.environ.get("XFLARE_DS41_TP_RECALL_TIER", "auto"))
        eff_tier = resolve_recall_tier(req_tier, world_size=world, max_active=int(getattr(config, "max_active", 4)))
        recall_state = RecallState(dev, tier=eff_tier)

    _ACTIVE_RANK_RUNTIME["runtime"] = rt
    _ACTIVE_RANK_RUNTIME["rank"] = int(rank)
    _ACTIVE_RANK_RUNTIME["core_storage"] = core_storage
    import hyperflare_recipes.recipes.deepseek41.bootstrap as ds_boot

    orig_capture_forwards = ds_boot.capture_forwards
    orig_forward_factories = ds_boot._forward_factories
    orig_prefill_dma_tokens = ds_boot._prefill_dma_tokens
    orig_scratch_allocate = ds_boot.Scratch.allocate
    lm_disposable_refs: list[Any] = []
    lm_graph_count = 0

    if eff_layer_major and config.prefill_chunk_size > eff_lm_sub_chunk and not config.prompt_logprobs:
        from .layer_major import LayerMajorPreparedDecoder

        if config.prefill_chunk_size % eff_lm_sub_chunk != 0:
            raise ValueError(
                f"layer_major_prefill requires prefill_chunk_size ({config.prefill_chunk_size}) "
                f"to be divisible by lm_sub_chunk ({eff_lm_sub_chunk})"
            )
        if eff_lm_sub_chunk > eff_max_chunk:
            raise ValueError(
                f"layer_major_prefill requires lm_sub_chunk ({eff_lm_sub_chunk}) <= "
                f"max_moe_chunk_tokens ({eff_max_chunk})"
            )

        prefill_caps = tuple(config.prefill_capacities)
        max_prefill_cap = max(prefill_caps)
        fallback_max_cap = max(
            (c for c in prefill_caps if c <= eff_lm_sub_chunk or c % eff_lm_sub_chunk != 0),
            default=eff_lm_sub_chunk,
        )
        packed_max_tokens = int(getattr(config, "packed_prefill_max_tokens", 0) or 0)
        clamped_prefill_tokens = max(eff_lm_sub_chunk, packed_max_tokens, fallback_max_cap)

        def _lm_prefill_dma_tokens(cfg: Any) -> int:
            # Layer-Major executes Attention/Engram/MLP AllReduce in `eff_lm_sub_chunk` slices,
            # so sizing `DmaAllReduce` for `max(lm_sub_chunk, packed_prefill_max_tokens, fallback_max_cap)`
            # (1.2x for Engram AllGather) saves ~1.6-3.2 GiB/GPU of peer IPC buffer vs sizing for 64K!
            if getattr(cfg, "prompt_logprobs", False):
                return orig_prefill_dma_tokens(cfg)
            cfg_caps = tuple(getattr(cfg, "prefill_capacities", prefill_caps))
            cfg_fallback_max = max(
                (c for c in cfg_caps if c <= eff_lm_sub_chunk or c % eff_lm_sub_chunk != 0),
                default=eff_lm_sub_chunk,
            )
            cap = max(
                eff_lm_sub_chunk,
                int(getattr(cfg, "packed_prefill_max_tokens", 0) or 0),
                cfg_fallback_max,
            )
            return ((cap * 6 + 4) // 5 + 63) // 64 * 64

        @classmethod
        def _lm_scratch_allocate(
            cls: Any,
            tokens: int,
            samples: int,
            world_arg: int,
            dev_arg: Any,
            *,
            experts: int = 384,
            top_k: int = 6,
            candidate_tokens: int | None = None,
            **extra_scratch_kw: Any,
        ) -> Any:
            # Shrink `prefill_storage` from `prefill_chunk_size` (e.g. 64K) to `lm_sub_chunk` (2K),
            # saving ~5-8 GiB/GPU of unused Scratch VRAM while preserving `scored_storage` & `packed_prefill`.
            if (
                int(tokens) == int(config.prefill_chunk_size)
                and int(tokens) > clamped_prefill_tokens
                and (candidate_tokens is None or int(candidate_tokens) != int(config.prefill_chunk_size))
            ):
                tokens = clamped_prefill_tokens
                if candidate_tokens is not None:
                    candidate_tokens = min(int(candidate_tokens), clamped_prefill_tokens)
            return orig_scratch_allocate.__func__(
                cls,
                tokens,
                samples,
                world_arg,
                dev_arg,
                experts=experts,
                top_k=top_k,
                candidate_tokens=candidate_tokens,
                **extra_scratch_kw,
            )

        def _lm_forward_factories(
            mla_compute_mode: str,
            *,
            vision: Any,
            draft_vocabulary_runtime: Any,
            kv_runtime: Any,
            examples: Any,
            row_shard_prefill: bool = False,
            row_shard_attention: bool = False,
            dfly2: bool = False,
            **extra_kwargs: Any,
        ) -> Any:
            base_decoder_factory, draft_factory = orig_forward_factories(
                mla_compute_mode,
                vision=vision,
                draft_vocabulary_runtime=draft_vocabulary_runtime,
                kv_runtime=kv_runtime,
                examples=examples,
                row_shard_prefill=row_shard_prefill,
                row_shard_attention=row_shard_attention,
                dfly2=dfly2,
                **extra_kwargs,
            )
            if isinstance(examples, dict):
                lm_disposable_refs.append(examples)

            def _lm_decoder_factory(
                weights: Any,
                tables: Any,
                scratch_arg: Any,
                metadata_arg: Any,
                pool_arg: Any,
                *,
                mode: str,
                runtime: Any = None,
                suffix_runtime: Any = None,
                vocabulary_runtime: Any = None,
                coordinator: Any = None,
                session: Any = None,
                name: str = "",
                workspace: Any = None,
                scoring: Any = None,
                vocabulary_parallel: bool = False,
                encoder_only: bool = False,
                lookahead_inputs: Any = None,
                compact_logits: bool = False,
                **extra_kw: Any,
            ) -> Any:
                nonlocal lm_graph_count
                total_t = int(metadata_arg.positions.numel())
                if (
                    mode == "prefill"
                    and scoring is None
                    and int(metadata_arg.starts.numel()) == 1
                    and total_t > eff_lm_sub_chunk
                    and total_t % eff_lm_sub_chunk == 0
                ):
                    lm_graph_count += 1
                    sub_scratch = scratch_arg.rows(eff_lm_sub_chunk, 1)
                    return LayerMajorPreparedDecoder(
                        weights,
                        tables,
                        sub_scratch,
                        metadata_arg,
                        pool_arg,
                        session=session,
                        name=name,
                        workspace=workspace,
                        mla_compute_mode=mla_compute_mode,
                        examples=examples,
                        encoder_only=encoder_only,
                        lookahead_inputs=lookahead_inputs,
                        vision=vision,
                        sub_chunk=eff_lm_sub_chunk,
                        max_capacity=max_prefill_cap,
                        runtime=runtime,
                        suffix_runtime=suffix_runtime,
                        vocabulary_runtime=vocabulary_runtime,
                        coordinator=coordinator,
                        vocabulary_parallel=vocabulary_parallel,
                    )
                return base_decoder_factory(
                    weights,
                    tables,
                    scratch_arg,
                    metadata_arg,
                    pool_arg,
                    mode=mode,
                    runtime=runtime,
                    suffix_runtime=suffix_runtime,
                    vocabulary_runtime=vocabulary_runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                    workspace=workspace,
                    scoring=scoring,
                    vocabulary_parallel=vocabulary_parallel,
                    encoder_only=encoder_only,
                    lookahead_inputs=lookahead_inputs,
                    compact_logits=compact_logits,
                    **extra_kw,
                )

            return _lm_decoder_factory, draft_factory

        ds_boot._prefill_dma_tokens = _lm_prefill_dma_tokens
        ds_boot.Scratch.allocate = _lm_scratch_allocate
        ds_boot._forward_factories = _lm_forward_factories

    if recall_state is not None or eff_layer_major:
        def _xflare_capture_forwards(forwards: Any, signatures: Any, *c_args: Any, **c_kwargs: Any) -> Any:
            rt.release_examples()
            freed_lm_disp = 0
            for ex_dict in lm_disposable_refs:
                for _t in ex_dict.pop("_lm_disposable_storages", ()):
                    if _t.is_cuda and _t.untyped_storage().nbytes() > 0:
                        freed_lm_disp += _t.untyped_storage().nbytes()
                        _t.untyped_storage().resize_(0)
            if freed_lm_disp > 0:
                torch.cuda.empty_cache()
                if progress is not None and rank == 0:
                    progress(
                        f"Layer-Major TP{world} (sub_chunk={eff_lm_sub_chunk}, {lm_graph_count} graphs): "
                        f"released {freed_lm_disp / (1 << 20):.1f} MiB tuning scratch before capture"
                    )
            if recall_state is not None:
                wrapped_prefill = 0
                wrapped_spec = 0
                for gname in list(forwards.keys()):
                    sig = signatures.get(gname)
                    gkind = getattr(sig, "kind", None)
                    if gkind in ("prefill", "terminal_prefill"):
                        new_fwd = wrap_recall_prefill(forwards[gname], recall_state, gkind)
                        if new_fwd is not forwards[gname]:
                            forwards[gname] = new_fwd
                            wrapped_prefill += 1
                    elif gkind == "speculative":
                        new_fwd = wrap_recall_speculative(forwards[gname], recall_state, gkind)
                        if new_fwd is not forwards[gname]:
                            forwards[gname] = new_fwd
                            wrapped_spec += 1
                if progress is not None and rank == 0:
                    progress(
                        f"Attached VP Context Recall v3.5 ({recall_state.nbytes / (1 << 20):.2f} MiB/rank) "
                        f"to {wrapped_prefill} prefill + {wrapped_spec} speculative graphs"
                    )
            res = orig_capture_forwards(forwards, signatures, *c_args, **c_kwargs)
            if recall_state is not None:
                recall_state.reset_for_export()
            return res

        ds_boot.capture_forwards = _xflare_capture_forwards

    try:
        # Sanitize upstream DeepSeek41TP3Policy for hybrid CPU/GPU MoE:
        # 1. Disable `staged_compile`: upstream `Staged*Forward` assumes homogeneous resident
        #    `PreparedDecoder.layers` and crashes on `LayerMajorPreparedDecoder` or collapses
        #    per-layer `PreparedHybridRoutedExperts` (`layer`, `hot_slot_map`, `stage_dma`).
        # 2. Disable `use_cute_megakernel` & `prune_wide_p64`: hybrid MoE does not run all 384
        #    experts inside a resident megakernel, so disabling avoids dropping `wo.values_tiled`
        #    on TP2, avoids unused Push-v2 IPC inbox VRAM, and preserves explicit `--token-capacity`.
        # All other upstream decode/prefill policy optimizations stay enabled!
        pol = getattr(config, "policy", None)
        if pol is not None:
            pol_updates: dict[str, Any] = {}
            if hasattr(pol, "prefill") and getattr(pol.prefill, "staged_compile", False):
                pol_updates["prefill"] = replace(pol.prefill, staged_compile=False)
            if hasattr(pol, "decode"):
                dec_updates: dict[str, Any] = {}
                for _attr in (
                    "persistent_decode",
                    "use_cute_megakernel",
                    "cute_megakernel_full_layer",
                    "cute_megakernel_draft",
                    "prune_wide_p64",
                ):
                    if getattr(pol.decode, _attr, False):
                        dec_updates[_attr] = False
                if dec_updates:
                    pol_updates["decode"] = replace(pol.decode, **dec_updates)
            if pol_updates:
                config = replace(config, policy=replace(pol, **pol_updates))
        # Optional headroom override for maximizing pure-VRAM KV pages (e.g., 10M+ KV on TP4 c=16)
        hb_override = os.environ.get("XFLARE_DS41_TP_HEADROOM_MIB")
        if hb_override is not None and hb_override.strip() != "":
            config = replace(config, headroom_bytes=int(hb_override) << 20)
        model = orig_prepare_rank(
            snapshot,
            config,
            rank=rank,
            group=group,
            progress=progress,
            core_storage=core_storage,
        )
        # Expose `xflare_mailbox` + stage arena in `model._buffers` on EVERY rank so `xflare-serve`
        # resolves every rank's Mapped-Host mailbox UVA directly from `manifest.buffers`!
        from types import MappingProxyType
        new_buffers = dict(model._buffers)
        rt.register_buffers(new_buffers)
        model._buffers = MappingProxyType(new_buffers)
        # Keep `rt` (and `recall_state`) alive in `model._resources` through Core snapshot serialization.
        extra_res = (rt, recall_state) if recall_state is not None else (rt,)
        model._resources = (*model._resources, *extra_res)
        # Annotate `memory_report` with hybrid TP metadata so `xflare-serve --inspect-only` reports them cleanly.
        if isinstance(model.memory_report, dict):
            model.memory_report.setdefault("hot_slots", eff_hot)
            model.memory_report.setdefault("mapped_host_bytes", hcfg.mailbox_bytes)
            model.memory_report["context_recall"] = recall_state is not None
            model.memory_report["recall_tier"] = None if recall_state is None else recall_state.tier
            model.memory_report["recall_bytes"] = 0 if recall_state is None else recall_state.nbytes
            model.memory_report["layer_major_prefill"] = eff_layer_major
            model.memory_report["lm_sub_chunk"] = eff_lm_sub_chunk
        return model
    finally:
        ds_boot.capture_forwards = orig_capture_forwards
        ds_boot._forward_factories = orig_forward_factories
        ds_boot._prefill_dma_tokens = orig_prefill_dma_tokens
        ds_boot.Scratch.allocate = orig_scratch_allocate
        _ACTIVE_RANK_RUNTIME.clear()



_B12X_RACE_GUARD_ACTIVE = False


def enable_b12x_race_reclaim_guard() -> bool:
    """Prevent `b12x` composition races from unloading CuTe modules still held by champion CUDA graphs."""
    global _B12X_RACE_GUARD_ACTIVE
    if _B12X_RACE_GUARD_ACTIVE:
        return True
    try:
        from b12x.preparation import session as b12x_session
    except Exception:
        return False
    orig_init = b12x_session.PreparationSession.__init__

    def _guarded_init(self: Any, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("prime") is False and kwargs.get("compile_workers") == 0:
            kwargs["reclaim_programs"] = False
        max_rb = int(os.environ.get("XFLARE_B12X_RACE_BATCH", "2"))
        if max_rb > 0:
            cur_rb = kwargs.get("race_batch")
            if cur_rb is None or int(cur_rb) > max_rb:
                kwargs["race_batch"] = max_rb
        return orig_init(self, *args, **kwargs)

    b12x_session.PreparationSession.__init__ = _guarded_init
    _B12X_RACE_GUARD_ACTIVE = True
    return True



_WO_BENCH_GUARD_ACTIVE = False
_WO_BENCH_RANDN_LOCK = threading.RLock()
_WO_BENCH_RANDN_DEPTH = 0
_WO_BENCH_SAVED_RANDN: Any = None


def _run_with_bf16_randn(fn: Any, state: Any) -> Any:
    """Thread-safe & re-entrant temporary `torch.randn` BF16 default override for `WoProjection` tuning."""
    import torch

    global _WO_BENCH_RANDN_DEPTH, _WO_BENCH_SAVED_RANDN
    with _WO_BENCH_RANDN_LOCK:
        if _WO_BENCH_RANDN_DEPTH == 0:
            base_randn = torch.randn
            while getattr(base_randn, "_is_xflare_bf16_randn", False):
                base_randn = base_randn._orig_randn
            _WO_BENCH_SAVED_RANDN = base_randn

            def _bf16_randn(*args: Any, **kwargs: Any) -> Any:
                if "dtype" not in kwargs or kwargs["dtype"] is None:
                    kwargs = dict(kwargs)
                    kwargs["dtype"] = torch.bfloat16
                return base_randn(*args, **kwargs)

            _bf16_randn._is_xflare_bf16_randn = True  # type: ignore[attr-defined]
            _bf16_randn._orig_randn = base_randn  # type: ignore[attr-defined]
            torch.randn = _bf16_randn  # type: ignore[assignment]
        _WO_BENCH_RANDN_DEPTH += 1
        try:
            if torch.cuda.is_available() and torch.cuda.mem_get_info()[0] < (3 << 30):
                torch.cuda.empty_cache()
            return fn(state)
        finally:
            _WO_BENCH_RANDN_DEPTH -= 1
            if _WO_BENCH_RANDN_DEPTH == 0 and _WO_BENCH_SAVED_RANDN is not None:
                torch.randn = _WO_BENCH_SAVED_RANDN  # type: ignore[assignment]
                _WO_BENCH_SAVED_RANDN = None


def enable_low_vram_wo_benchmark_guard() -> bool:
    """Avoid 1.0 GiB FP32 temporary peak inside `attention_output.py:benchmark` during `WoProjection` tuning.

    Upstream computes `(torch.randn(val_shape) * 16).to(torch.float8_e4m3fn)` in FP32 (`512 + 512 MiB` at
    `prefill16384`). Wrapping `attention_output.declare` to replace `benchmark_call` with a thread-safe
    `bfloat16` default `torch.randn` guard saves `768 MiB` peak VRAM on 72 GB SM120 GPUs.
    """
    global _WO_BENCH_GUARD_ACTIVE
    if _WO_BENCH_GUARD_ACTIVE:
        return True
    try:
        import hyperflare_recipes.components.attention_output as ao
    except Exception:
        return False

    orig_declare = ao.declare

    def _low_vram_declare(session: Any, requests: Any) -> Any:
        patched = []
        for req in requests:
            orig_bench = getattr(req, "benchmark_call", None)
            if orig_bench is not None:
                def _wrapped_bench(state: Any, _fn: Any = orig_bench) -> Any:
                    return _run_with_bf16_randn(_fn, state)

                req = replace(req, benchmark_call=_wrapped_bench)
            patched.append(req)
        return orig_declare(session, tuple(patched))

    ao.declare = _low_vram_declare
    _WO_BENCH_GUARD_ACTIVE = True
    return True


def _patch_preparation_config_allow_tp2() -> None:
    """Allow `world_size=2` without `--enable-offload` or TrellisMX sidecar in planner & `PreparationConfig`."""
    import hyperflare_recipes.recipes.deepseek41.bootstrap as ds_boot
    import hyperflare_recipes.recipes.deepseek41.recipe as ds_recipe

    p_cls = ds_recipe.DeepSeek41Parameters
    if not getattr(p_cls, "_xflare_tp2_filter_patched", False):
        orig_filter = p_cls.filter_world_sizes

        def _xflare_filter_world_sizes(self: Any, world_sizes: tuple[int, ...], context: Any) -> tuple[int, ...]:
            sizes = orig_filter(self, world_sizes, context)
            if 2 in world_sizes and 2 not in sizes:
                sizes = tuple(sorted({*sizes, 2}))
            return sizes

        p_cls.filter_world_sizes = _xflare_filter_world_sizes
        p_cls._xflare_tp2_filter_patched = True

    cfg_cls = ds_boot.PreparationConfig
    if getattr(cfg_cls, "_xflare_tp2_patched", False):
        return
    orig_post = cfg_cls.__post_init__

    def _xflare_post_init(self: Any) -> None:
        if getattr(self, "row_shard_prefill", False) or getattr(self, "row_shard_attention", False):
            object.__setattr__(self, "row_shard_prefill", False)
            object.__setattr__(self, "row_shard_attention", False)
        if (
            self.sm103 is None
            and not self.tiered_moe_offload.enabled
            and self.trellismx_sidecar_sha256 is None
            and isinstance(self.devices, tuple)
            and len(self.devices) == 2
        ):
            # Temporarily pass a sentinel sha256 during validation only (restored immediately!) so
            # every other upstream validation invariant in `__post_init__` still runs untouched!
            object.__setattr__(self, "trellismx_sidecar_sha256", "__xflare_tp2_hybrid__")
            try:
                orig_post(self)
            finally:
                object.__setattr__(self, "trellismx_sidecar_sha256", None)
            return
        orig_post(self)

    cfg_cls.__post_init__ = _xflare_post_init
    cfg_cls._xflare_tp2_patched = True

    if not getattr(cfg_cls, "_xflare_lm_caps_patched", False):
        orig_prefill_caps = cfg_cls.prefill_capacities

        @property
        def _xflare_prefill_capacities(self: Any) -> tuple[int, ...]:
            info = _HYBRID_GLOBAL_STATE.get("info") or {}
            if info.get("layer_major_prefill") and not getattr(self, "prompt_logprobs", False):
                sub_c = int(info.get("lm_sub_chunk", DEFAULT_LM_SUB_CHUNK))
                if sub_c <= 0:
                    raise ValueError(f"lm_sub_chunk must be positive, got {sub_c}")
                chunk = int(self.prefill_chunk_size)
                if chunk > sub_c and chunk % sub_c != 0:
                    raise ValueError(
                        f"layer_major_prefill requires prefill_chunk_size ({chunk}) "
                        f"to be divisible by lm_sub_chunk ({sub_c})"
                    )
                if chunk >= 32768 and sub_c in (2048, 4096):
                    if sub_c == 4096:
                        # Compact power-of-2 ladder for lm_sub_chunk=4096: only 4 LM sizes (8K/16K/32K/64K),
                        # cutting cuGraphExec VRAM by ~2 GiB/GPU and halving AllReduce launches!
                        ladder = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304, 131072)
                    else:
                        ladder = (128, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 65536, 98304, 131072)
                    caps = [c for c in ladder if c <= chunk and (c <= sub_c or c % sub_c == 0)]
                    if chunk not in caps:
                        caps.append(chunk)
                    return tuple(caps)
                base_caps = orig_prefill_caps.fget(self)
                return tuple(c for c in base_caps if c <= sub_c or c % sub_c == 0)
            return orig_prefill_caps.fget(self)

        cfg_cls.prefill_capacities = _xflare_prefill_capacities
        cfg_cls._xflare_lm_caps_patched = True


def enable_ds41_tp_hybrid_hook_global(
    *,
    world_size: int | None = None,
    hot_slots: int | None = None,
    enc_hot_slots: int | None = None,
    dec_hot_slots: int | None = None,
    hot_profile_path: str | Path | None = None,
    stage_prefill: bool | None = None,
    stage_tile_experts: int | None = None,
    stage_min_tokens: int | None = None,
    stage_layer_end: int | None = ...,  # type: ignore[assignment]
    max_moe_chunk_tokens: int | None = None,
    dynamic_hot_swap: bool | None = None,
    context_recall: bool | None = None,
    recall_tier: str | None = None,
    layer_major_prefill: bool | None = None,
    lm_sub_chunk: int | None = None,
    stage_ring_bufs: int | None = None,
) -> dict[str, Any]:
    """Install the zero-intrusion DS4.1 TP2/TP4 Hybrid hook process-wide (spawn-safe)."""
    if _HYBRID_GLOBAL_STATE.get("active"):
        return _HYBRID_GLOBAL_STATE["info"]

    eff_world = int(world_size if world_size is not None else os.environ.get("XFLARE_DS41_TP_WORLD_SIZE", "2"))
    default_hot = 120 if eff_world == 2 else (240 if eff_world == 4 else 61)
    eff_hot = int(hot_slots if hot_slots is not None else os.environ.get("XFLARE_DS41_TP_HOT_SLOTS", str(default_hot)))
    _raw_enc = enc_hot_slots if enc_hot_slots is not None else os.environ.get("XFLARE_DS41_TP_ENC_HOT_SLOTS")
    _raw_dec = dec_hot_slots if dec_hot_slots is not None else os.environ.get("XFLARE_DS41_TP_DEC_HOT_SLOTS")
    eff_enc_hot = None if _raw_enc in (None, "") else int(_raw_enc)
    eff_dec_hot = None if _raw_dec in (None, "") else int(_raw_dec)
    eff_profile = hot_profile_path if hot_profile_path is not None else os.environ.get("XFLARE_DS41_TP_HOT_PROFILE")
    eff_stage = stage_prefill if stage_prefill is not None else (os.environ.get("XFLARE_DS41_TP_STAGE_PREFILL", "1") != "0")
    eff_tile = int(stage_tile_experts if stage_tile_experts is not None else os.environ.get("XFLARE_DS41_TP_STAGE_TILE", "32"))
    eff_min_tok = int(stage_min_tokens if stage_min_tokens is not None else os.environ.get("XFLARE_DS41_TP_STAGE_MIN_TOKENS", "8192"))
    if stage_layer_end is ...:
        raw_end = os.environ.get("XFLARE_DS41_TP_STAGE_LAYER_END", str(DS41_DECODER_START))
        eff_stage_end: int | None = None if raw_end.lower() in ("none", "", "0", "all") else int(raw_end)
    else:
        eff_stage_end = stage_layer_end
    eff_max_chunk = int(
        max_moe_chunk_tokens if max_moe_chunk_tokens is not None else os.environ.get("XFLARE_DS41_TP_MAX_MOE_CHUNK", "16384")
    )
    eff_dyn = dynamic_hot_swap if dynamic_hot_swap is not None else (os.environ.get("XFLARE_DS41_TP_DYN_SWAP", "1") != "0")
    eff_recall = context_recall if context_recall is not None else (os.environ.get("XFLARE_DS41_TP_CONTEXT_RECALL", "1") != "0")
    eff_recall_tier = recall_tier if recall_tier is not None else os.environ.get("XFLARE_DS41_TP_RECALL_TIER", "auto")
    eff_lm = (
        layer_major_prefill
        if layer_major_prefill is not None
        else (os.environ.get("XFLARE_DS41_TP_LAYER_MAJOR_PREFILL", "0") == "1")
    )
    eff_lm_sub = int(
        lm_sub_chunk
        if lm_sub_chunk is not None
        else os.environ.get("XFLARE_DS41_TP_LM_SUB_CHUNK", str(DEFAULT_LM_SUB_CHUNK))
    )
    eff_ring_bufs = max(
        2,
        min(
            8,
            int(
                stage_ring_bufs
                if stage_ring_bufs is not None
                else os.environ.get("XFLARE_STAGE_RING_BUFS", "2")
            ),
        ),
    )

    import hyperflare_recipes.recipes.deepseek41.bootstrap as ds_boot
    import hyperflare_recipes.recipes.deepseek41.recipe as ds_recipe
    import hyperflare_recipes.recipes.deepseek41.weights as ds_weights
    from ignition.declaration import RankCosts
    from .hybrid_moe import install_prepared_routed_experts_hook

    enable_b12x_race_reclaim_guard()
    enable_low_vram_wo_benchmark_guard()
    install_prepared_routed_experts_hook()
    _patch_preparation_config_allow_tp2()

    hot_ids_per_layer = resolve_ds41_hot_expert_ids(
        hot_slots=eff_hot,
        profile_path=eff_profile,
        enc_hot_slots=eff_enc_hot,
        dec_hot_slots=eff_dec_hot,
    )
    cold_rank_order = resolve_ds41_cold_rank_order(eff_profile)

    # Patch RECIPE checkpoint `device_bytes` and hybrid `RankCosts` overhead (4 GiB) so Ignition
    # pre-flight planning succeeds cleanly on 2x72GB (TP2) and 4x72GB (TP4) without `--enable-offload`!
    orig_recipe = ds_recipe.RECIPE
    hybrid_dev_bytes = estimate_ds41_hybrid_device_bytes(
        hot_slots=eff_hot,
        world_size=eff_world,
        stage_tile_experts=(eff_tile if eff_stage else 0),
        stage_ring_bufs=eff_ring_bufs,
        enc_hot_slots=eff_enc_hot,
        dec_hot_slots=eff_dec_hot,
    )

    def _low_overhead_ranks(table: MappingProxyType[int, Any]) -> MappingProxyType[int, Any]:
        return MappingProxyType({
            w: RankCosts(rc.state_row_bytes, rc.page_bytes, 4 << 30) if w in (1, 2, 4) else rc
            for w, rc in table.items()
        })

    patched_ckpts = tuple(
        replace(
            ck,
            device_bytes=hybrid_dev_bytes,
            scale_compressed_device_bytes={"csf": hybrid_dev_bytes},
        )
        for ck in orig_recipe.checkpoints
    )
    spec_methods = getattr(orig_recipe, "speculative_methods", None)
    extra_kw: dict[str, Any] = {}
    if spec_methods:
        updated_spec = {
            k: (replace(m, ranks=_low_overhead_ranks(m.ranks)) if hasattr(m, "ranks") else m)
            for k, m in spec_methods.items()
        }
        extra_kw["speculative_methods"] = MappingProxyType(updated_spec)

    ds_recipe.RECIPE = replace(
        orig_recipe,
        checkpoints=patched_ckpts,
        ranks=_low_overhead_ranks(orig_recipe.ranks),
        plain_ranks=_low_overhead_ranks(orig_recipe.plain_ranks),
        **extra_kw,
    )
    # Also update any alias imported inside `bootstrap.py`
    if hasattr(ds_boot, "RECIPE"):
        ds_boot.RECIPE = ds_recipe.RECIPE

    # Replace `prepare_rank` in BOTH `bootstrap` and `recipe` modules (because `recipe.prepare` imports `prepare_rank`)
    orig_prepare_rank = ds_boot.prepare_rank
    ds_boot.prepare_rank = xflare_ds41_tp_prepare_rank
    if hasattr(ds_recipe, "prepare_rank"):
        ds_recipe.prepare_rank = xflare_ds41_tp_prepare_rank

    orig_loader = ds_weights.DeepSeekWeightLoader
    hybrid_loader = build_ds41_hybrid_loader_class(
        orig_loader,
        hot_ids_per_layer=hot_ids_per_layer,
        runtime_getter=lambda: _ACTIVE_RANK_RUNTIME.get("runtime"),
        cold_rank_order=cold_rank_order,
    )
    ds_weights.DeepSeekWeightLoader = hybrid_loader
    if hasattr(ds_boot, "DeepSeekWeightLoader"):
        ds_boot.DeepSeekWeightLoader = hybrid_loader

    info = {
        "world_size": eff_world,
        "hot_slots": eff_hot,
        "hybrid_device_bytes": hybrid_dev_bytes,
        "stage_prefill": eff_stage,
        "stage_tile_experts": eff_tile,
        "stage_min_tokens": eff_min_tok,
        "stage_layer_end": eff_stage_end,
        "max_moe_chunk_tokens": eff_max_chunk,
        "dynamic_hot_swap": eff_dyn,
        "context_recall": eff_recall,
        "recall_tier": eff_recall_tier,
        "layer_major_prefill": eff_lm,
        "lm_sub_chunk": eff_lm_sub,
        "stage_ring_bufs": eff_ring_bufs,
        "hot_ids_per_layer": hot_ids_per_layer,
        "cold_rank_order": cold_rank_order,
        "mailbox_abi_version": MAILBOX_ABI_VERSION,
        "mailbox_struct_bytes": MAILBOX_STRUCT_BYTES,
    }
    _HYBRID_GLOBAL_STATE.update({
        "active": True,
        "info": info,
        "orig_prepare_rank": orig_prepare_rank,
        "orig_loader": orig_loader,
        "orig_recipe": orig_recipe,
    })
    return info


def write_ds41_tp_hot_init_manifest(
    core_dir: Path,
    *,
    world_size: int,
    hot_ids_per_layer: Sequence[Sequence[int]],
    stage_tile_experts: int = 32,
    stage_min_tokens: int | None = None,
    devices: Sequence[int] | None = None,
    context_recall: bool = True,
    recall_tier: str = "v3",
    layer_major_prefill: bool = False,
    lm_sub_chunk: int = DEFAULT_LM_SUB_CHUNK,
    cold_rank_order: Sequence[Sequence[int]] | None = None,
) -> Path:
    """Write `xflare_hot_init.json` into exported Core directory with TP2/TP4 & ABI v10.2 metadata."""
    out_dir = Path(core_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "xflare_hot_init.json"
    payload: dict[str, Any] = {
        "model": "DeepSeek-V4.1-Flash-1214",
        "model_name": "DeepSeek-V4.1-Flash-1214",
        "world_size": int(world_size),
        "devices": [int(d) for d in devices] if devices is not None else list(range(world_size)),
        "num_layers": len(hot_ids_per_layer),
        "num_experts": DS41_NUM_EXPERTS,
        "hot_slots": int(round(sum(len(r) for r in hot_ids_per_layer) / len(hot_ids_per_layer))) if hot_ids_per_layer else 0,
        "enc_hot_slots": len(hot_ids_per_layer[0]) if hot_ids_per_layer else 0,
        "dec_hot_slots": len(hot_ids_per_layer[-1]) if hot_ids_per_layer else 0,
        "elastic_hot_slots": 0,
        "stage_tile_experts": int(stage_tile_experts),
        **({"stage_min_tokens": int(stage_min_tokens)} if stage_min_tokens is not None and int(stage_min_tokens) > 0 else {}),
        "context_recall": bool(context_recall),
        "recall_tier": str(recall_tier).strip().lower() if recall_tier else "v3",
        "layer_major_prefill": bool(layer_major_prefill),
        "lm_sub_chunk": int(lm_sub_chunk),
        "mailbox_abi_version": MAILBOX_ABI_VERSION,
        "mailbox_struct_bytes": MAILBOX_STRUCT_BYTES,
        "mailbox_alloc_bytes": MAILBOX_ALLOC_BYTES,
        "hot_eids": [[int(e) for e in row] for row in hot_ids_per_layer],
    }
    if cold_rank_order is not None:
        payload["cold_rank_order"] = [[int(e) for e in row] for row in cold_rank_order]
    meta_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return meta_path
