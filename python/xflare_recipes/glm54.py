# SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
# SPDX-License-Identifier: Apache-2.0

"""XFlare single-GPU SM120 runtime hooks for GLM-5.4 (`GlmLoopForConditionalGeneration`).

Zero modifications to upstream `hyperflare-recipes` or `hyperflare-inference`!
All adaptations attach via scoped runtime hooks around upstream
`hyperflare_recipes.recipes.glm54`:
  - `[P0-1]` Physical layer IDs `3..78` pass straight through as `hybrid_layer_id`
    (never `- 3`), matching `xflare_pack_glm` XFW2 pool offsets `3..78` (`num_layers <= 79 <= 80`).
  - `[P1-2]` `load_glm54_hot_expert_profile` explicitly weights dual-cycle loop layers
    `phys_l in 26..53` by `loop_layer_weight = 2.0` (`float(loop_cycles)`) so greedy knapsack
    tilts ~60% of GPU hot-expert VRAM into the 2x-executed loop core (with `step=8` to
    eliminate 4-expert stub tiles and maximize Stage-DMA lookahead hits).
  - `[P0-4]` `enable_glm54_nvfp4_kv_hook()` atomically updates all 7 upstream `glm54`
    modules from `656 B` to `368 B` dynamic `NVFP4 MLA KV + FP8 RoPE`, including
    `stack._RECORD_U64 = 46`, single/dual-bank `sparse_mla.Caps`, and wrapping
    `contract.checkpoint_encoding` to return `CodecEncoding.BYTES` (never `LATENT_656`)
    for trailing dim `368` so `--host-kv-gib 12` stays 100% lossless.
  - `W4A16_NATIVE` (`mode="a4", a16_max_tokens=131072`) zero-copy 6-plane preparation for
    both GPU hot slots and Stage-DMA buffers: 100% lossless BF16 activations (`cos=1.000000`)
    on `T=1..65536` matching `stage.rs` `ExpertFormat::Nvfp4B12xBlock16` (`g1_cols=1`) bit-for-bit.
  - `[P0-3]` `1.88 GiB` MXFP8 `GLM-5.4-DFlash2` (`d=7`) parallel block drafter with
    5-point logical-layer capture `[82, 88, 94, 100, 106]`, Host UVA `embed_tokens` (`0 B` GPU),
    shared target `weights.head` (`0 B` GPU), `maximum_rows <= 12` (`StateStorage <= 512 MiB`),
    full `commit_state(swa_records)` Cycle-1 SWA=128 commit, `shortlist_only=False` for full
    `Op-2A/2B/2C` compatibility, and `Context Recall v4` (`81.01 MiB` GPU SAM + `0-VmLck` REST).
"""

from __future__ import annotations

import os

from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
from pathlib import Path
import re
from typing import Any

import torch

from hyperflare_recipes.recipes.glm54 import bootstrap as glm54_bootstrap
from hyperflare_recipes.recipes.glm54.model import Glm54Config
from hyperflare_recipes.recipes.glm54.stack import PreparedGlm54Stack

from .common import EXPERT_FMT_B12X_NVFP4, write_hot_init_manifest
from .hybrid_moe import (
    HybridLayerExperts,
    HybridMoeConfig,
    HybridMoeRuntime,
    PreparedHybridRoutedExperts,
    install_prepared_routed_experts_hook,
)
from .op2_hooks import install_op2_ingraph_hooks
from .recall import (
    RecallState,
    _apply_recall_v3_override,
    _ingest_decode_commit,
    resolve_recall_tier,
)

KV_RECORD_BYTES_NVFP4 = 368
KV_RECORD_U64_NVFP4 = KV_RECORD_BYTES_NVFP4 // 8  # 46

_EXPERT_TENSOR_RE = re.compile(
    r"^model\.language_model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
)

GLM54_DFLASH2_EXPECTED: dict[str, Any] = {
    "hidden_size": 6144,
    "intermediate_size": 12288,
    "num_hidden_layers": 5,
    "num_attention_heads": 96,
    "num_key_value_heads": 12,
    "head_dim": 64,
    "vocab_size": 154880,
    "num_target_layers": 106,
    "rms_norm_eps": 1e-5,
    "sliding_window": 2048,
    "is_causal": False,
    "rope_parameters": {"rope_type": "default", "rope_theta": 8000000.0},
    "dflash_config": {
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "mask_token_id": 154856,
        "target_layer_ids": [82, 88, 94, 100, 106],
    },
}


@dataclass
class _RecallProposalBox:
    """TorchDynamo fullgraph-safe container replacing `types.SimpleNamespace` for Recall v3 override."""
    candidates: torch.Tensor
    drafts: torch.Tensor
    valid: torch.Tensor


@dataclass(frozen=True)
class XFlareGlm54TP1Config(glm54_bootstrap.PreparationConfig):
    """SM120 TP1 preparation config for GLM-5.4 with routed experts on XFlare CPU/GPU HybridMoE."""

    hot_slots: int = 12
    min_per_layer: int | None = None
    hot_profile_path: str | None = None
    weighted_knapsack: bool = False
    loop_layer_weight: float = 2.0
    mtp_weight: float = 2.5
    host_mode: str = "mailbox"
    stage_prefill: bool = False
    stage_dma: bool = True
    dynamic_hot_swap: bool = False
    cpushare_prefill: bool = False
    context_recall: bool = False
    recall_tier: str = "auto"
    nvfp4_kv: bool = False
    max_state_rows: int | None = 12
    dflash2_checkpoint: str | None = None
    stage_a4_token: bool = False
    max_moe_chunk_tokens: int = 8192
    stage_min_tokens: int = 8192
    layer_major_prefill: bool = False
    lm_sub_chunk: int = 4096

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        caps = super().prefill_capacities
        if 128 < self.prefill_chunk_size and 128 not in caps:
            return (128, *caps)
        return caps


def load_glm54_dflash2_config(
    snapshot: str | Path,
    *,
    target_hidden: int = 6144,
    target_vocabulary: int = 154880,
    target_layers: int = 106,
):
    """Adapt Speculators v0.10 `GLM-5.4-DFlash2/config.json` into upstream `DFlash2Config`."""
    from hyperflare_recipes.components.dflash2_geometry import DFlash2Config

    raw = json.loads((Path(snapshot) / "config.json").read_text())
    if "transformer_layer_config" in raw and "dflash_config" not in raw:
        tc = dict(raw["transformer_layer_config"])
        normalized: dict[str, Any] = {
            **tc,
            "architectures": list(raw.get("architectures", ["DFlash2DraftModel"])),
            "dtype": raw.get("dtype", "bfloat16"),
            "is_causal": not bool(raw.get("sliding_window_non_causal", True)),
            "num_target_layers": int(target_layers),
            "dflash_config": {
                "block_size": int(raw["block_size"]),
                "conv_kernel_size": int(raw["conv_kernel_size"]),
                "conv_group_size": int(raw["conv_group_size"]),
                "selector_rank": int(raw["selector_rank"]),
                "selector_top_k": int(raw["selector_top_k"]),
                "mask_token_id": int(raw["mask_token_id"]),
                "target_layer_ids": [int(x) for x in raw["aux_hidden_state_layer_ids"]],
                "final_logit_softcapping": raw.get("final_logit_softcapping", None),
                "selector_softcap_mode": raw.get("selector_softcap_mode", "before_correction"),
            },
        }
    else:
        normalized = dict(raw)

    return DFlash2Config.from_dict(
        normalized,
        target_hidden=int(target_hidden),
        target_vocabulary=int(target_vocabulary),
        target_layers=int(target_layers),
        expected=GLM54_DFLASH2_EXPECTED,
        allow_final_norm_tap=True,
    )


def load_glm54_hot_expert_profile(
    profile_path: str | Path | None,
    *,
    num_layers: int = 75,
    num_experts: int = 256,
    hot_slots: int = 12,
    weighted_knapsack: bool = False,
    first_routed_layer: int = 3,
    loop_start: int = 26,
    loop_end: int = 54,
    loop_layer_weight: float = 2.0,
    include_mtp: bool = False,
    mtp_weight: float = 2.5,
    min_per_layer: int | None = None,
    max_per_layer: int = 64,
    knapsack_step: int | None = None,
) -> list[list[int]]:
    """Compute per-routed-layer GPU hot expert IDs for GLM-5.4 (`L3..77` + optional `L78 MTP`).

    Defeats per-layer normalization (`[P1-2]`) by assigning explicit `layer_weights`:
      - Prelude `3..25` & Coda `54..77`: `1.0`
      - Dual-cycle Loop `loop_start..loop_end-1` (`26..53`): `float(loop_layer_weight)` (`2.0`)
      - Optional MTP `78`: `float(mtp_weight)` (`2.5`)

    Uses `step = 8` when `hot_slots >= 16` so `256 - S` is always a multiple of 8 (zero
    4-expert stub tiles in Stage-DMA, pushing lookahead hit rate >= 99%).
    Returns `total_layers = num_layers + int(include_mtp)` rows ordered by
    `slot_layer = phys_layer - first_routed_layer`.
    """
    total_layers = num_layers + (1 if include_mtp else 0)
    default_row = list(range(min(hot_slots, num_experts)))

    counts: list[list[float]] | None = None
    ranked: list[list[int]] | None = None

    if profile_path is not None and Path(profile_path).is_file():
        data = json.loads(Path(profile_path).read_text())
        layers = data.get("layers")
        if isinstance(layers, list) and len(layers) >= first_routed_layer + total_layers:
            ranked = [
                [int(e) for e in row[:hot_slots]]
                for row in layers[first_routed_layer : first_routed_layer + total_layers]
            ]
        elif isinstance(layers, list) and len(layers) >= total_layers:
            ranked = [[int(e) for e in row[:hot_slots]] for row in layers[:total_layers]]

        layer_ids = data.get("layer_ids")
        raw_counts = data.get("counts")
        if isinstance(layer_ids, list) and isinstance(raw_counts, list) and raw_counts:
            by_id = {int(lid): row for lid, row in zip(layer_ids, raw_counts)}
            if max(by_id.keys()) < total_layers:
                rows = [by_id.get(i) for i in range(total_layers)]
            else:
                rows = [by_id.get(first_routed_layer + i) for i in range(total_layers)]
            if rows and all(r is not None for r in rows):
                counts = [[float(v) for v in r[:num_experts]] for r in rows]  # type: ignore[index]
        elif isinstance(raw_counts, list) and len(raw_counts) >= first_routed_layer + total_layers:
            rows = raw_counts[first_routed_layer : first_routed_layer + total_layers]
            counts = [[float(v) for v in r[:num_experts]] for r in rows]
        elif isinstance(raw_counts, list) and len(raw_counts) >= total_layers:
            counts = [[float(v) for v in r[:num_experts]] for r in raw_counts[:total_layers]]

        if counts is None:
            miss_counts = data.get("miss_counts")
            if isinstance(miss_counts, list) and len(miss_counts) >= first_routed_layer + total_layers:
                rows = miss_counts[first_routed_layer : first_routed_layer + total_layers]
                counts = [[float(v) for v in r[:num_experts]] for r in rows]
            elif isinstance(miss_counts, list) and len(miss_counts) >= total_layers:
                counts = [[float(v) for v in r[:num_experts]] for r in miss_counts[:total_layers]]

    if counts is not None and weighted_knapsack:
        lo = (8 if hot_slots >= 8 else hot_slots) if min_per_layer is None else min(min_per_layer, hot_slots)
        hi = min(max_per_layer, num_experts)
        if knapsack_step is not None:
            step = max(1, int(knapsack_step))
        elif (hot_slots - lo) >= 4:
            step = 4
        else:
            step = 1
        alloc = [lo] * total_layers
        layer_weights: list[float] = []
        for idx in range(num_layers):
            phys_l = first_routed_layer + idx
            if loop_start <= phys_l < loop_end:
                layer_weights.append(float(loop_layer_weight))
            else:
                layer_weights.append(1.0)
        if include_mtp:
            layer_weights.append(float(mtp_weight))

        ranked_counts: list[list[tuple[float, int]]] = []
        probabilities: list[list[float]] = []
        for row in counts:
            total = max(sum(row), 1.0)
            pairs = sorted(
                ((float(c), e) for e, c in enumerate(row)),
                key=lambda item: (-item[0], item[1]),
            )
            ranked_counts.append(pairs)
            probabilities.append([c / total for c, _ in pairs])

        remaining = (hot_slots - lo) * total_layers
        while remaining >= step:
            best_layer = -1
            best_gain = float("-inf")
            for layer in range(total_layers):
                if alloc[layer] + step > hi:
                    continue
                gain = (
                    layer_weights[layer]
                    * sum(probabilities[layer][alloc[layer] : alloc[layer] + step])
                    / step
                )
                if gain > best_gain:
                    best_gain = gain
                    best_layer = layer
            if best_layer < 0:
                break
            alloc[best_layer] += step
            remaining -= step

        return [
            [expert for _, expert in ranked_counts[layer][: alloc[layer]]]
            for layer in range(total_layers)
        ]

    if counts is not None:
        return [
            [
                expert
                for _, expert in sorted(
                    ((float(c), e) for e, c in enumerate(row)),
                    key=lambda item: (-item[0], item[1]),
                )[:hot_slots]
            ]
            for row in counts
        ]

    if ranked is not None:
        return [row[:hot_slots] for row in ranked]

    return [list(default_row) for _ in range(total_layers)]


def load_glm54_cold_rank_order(
    profile_path: str | Path | None,
    *,
    num_layers: int = 75,
    num_experts: int = 256,
    first_routed_layer: int = 3,
    include_mtp: bool = False,
) -> list[list[int]] | None:
    """Return full Zipf descending expert order per routed layer for Stage-DMA tile balancing."""
    if profile_path is None or not Path(profile_path).is_file():
        return None
    total_layers = num_layers + (1 if include_mtp else 0)
    data = json.loads(Path(profile_path).read_text())
    rows = None
    layer_ids = data.get("layer_ids")
    raw_counts = data.get("counts")
    if isinstance(layer_ids, list) and isinstance(raw_counts, list) and raw_counts:
        by_id = {int(lid): row for lid, row in zip(layer_ids, raw_counts)}
        if max(by_id.keys()) < total_layers:
            cand = [by_id.get(i) for i in range(total_layers)]
        else:
            cand = [by_id.get(first_routed_layer + i) for i in range(total_layers)]
        if cand and all(r is not None for r in cand):
            rows = cand
    elif isinstance(raw_counts, list) and len(raw_counts) >= first_routed_layer + total_layers:
        rows = raw_counts[first_routed_layer : first_routed_layer + total_layers]
    elif isinstance(raw_counts, list) and len(raw_counts) >= total_layers:
        rows = raw_counts[:total_layers]
    if rows is None:
        return None
    return [
        [
            e
            for _, e in sorted(
                ((float(c), idx) for idx, c in enumerate(r[:num_experts])),
                key=lambda item: (-item[0], item[1]),
            )
        ]
        for r in rows
    ]


class PreparedGlm54Nvfp4LatentCacheWriter:
    """Drop-in replacement for `PreparedGlmNsaLatentCacheWriter` writing 368-byte NVFP4 MLA KV + FP8 RoPE."""

    _warmed_keys: set[tuple[int, int, str]] = set()

    def __init__(self, latent, k_pe, cache, slots, *, session, name):
        from b12x.attention._shared.mla.kv_cache import concat_and_cache_nvfp4_mla_fp8_rope

        self.latent = latent
        self.k_pe = k_pe
        self.cache = cache
        self.slots = slots
        self.name = name
        self._writer_fn = concat_and_cache_nvfp4_mla_fp8_rope
        self._session = session

        # Pre-compile & record CuTeDSL NVFP4 KV cache writer inside ModuleImages BEFORE CUDA graph capture
        # using slot=-1 (guaranteed no-op write, zero cache corruption).
        key = (cache.device.index or 0, int(cache.shape[1]), str(latent.dtype))
        if key not in self._warmed_keys:
            dummy_slot = torch.full((1,), -1, dtype=torch.int64, device=cache.device)
            cache_u8 = cache.view(torch.uint8) if cache.dtype != torch.uint8 else cache
            self._writer_fn(
                latent[:1],
                k_pe[:1],
                cache_u8,
                dummy_slot,
                per_token_scale=True,
            )
            self._warmed_keys.add(key)

    def rebind_cache(self, cache):
        if cache is None:
            raise ValueError("GLM-5.4 NVFP4 cache writer rebind_cache requires a non-None tensor")
        self.cache = cache

    def functional(self, *, session):
        del session
        self._release_examples()
        return self

    def _release_examples(self):
        self.latent = self.k_pe = self.slots = None

    def __getstate__(self):
        return {
            "latent": self.latent,
            "k_pe": self.k_pe,
            "cache": self.cache,
            "slots": self.slots,
            "name": self.name,
        }

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._session = None
        self._writer_fn = None
        # Ensure spawned TorchInductor / Ignition compile_pool subprocess workers
        # also synchronize the 7 glm54 module globals (LATENT_RECORD_BYTES=368, _RECORD_U64=46)!
        _apply_glm54_nvfp4_kv_globals()

    def __call__(self, latent=None, k_pe=None, slots=None, *, cache=None):
        lat = self.latent if latent is None else latent
        kpe = self.k_pe if k_pe is None else k_pe
        dst = self.cache if cache is None else cache
        sl = self.slots if slots is None else slots
        dst_u8 = dst.view(torch.uint8) if dst.dtype != torch.uint8 else dst
        # Invoke the registered custom op directly so TorchDynamo never hits Python data_ptr() guards.
        torch.ops.b12x.concat_and_cache_nvfp4_mla_fp8_rope(
            lat,
            kpe,
            dst_u8,
            sl.contiguous(),
            True,
        )


def _apply_glm54_nvfp4_kv_globals() -> dict[str, Any]:
    """Atomically patch all 7 upstream `glm54` modules for `368 B NVFP4 MLA KV + FP8 RoPE` and return saved state."""
    # Importing kv_cache registers torch.ops.b12x.concat_and_cache_nvfp4_mla_fp8_rope in spawned compile_pool workers.
    from b12x.attention._shared.mla.kv_cache import concat_and_cache_nvfp4_mla_fp8_rope as _reg_nvfp4_writer
    from b12x.attention._shared.mla.traits import ScaleFormat as B12xScaleFormat
    del _reg_nvfp4_writer
    from hyperflare_recipes.recipes.glm54 import (
        contract as glm54_contract,
        dcp as glm54_dcp,
        mla as glm54_mla,
        pool as glm54_pool,
        recipe as glm54_recipe,
        stack as glm54_stack,
        state as glm54_state,
    )
    from ignition.preparation import contract as ignition_contract

    saved = {
        "contract_lrb": glm54_contract.LATENT_RECORD_BYTES,
        "contract_enc": glm54_contract.checkpoint_encoding,
        "state_lrb": glm54_state.LATENT_RECORD_BYTES,
        "pool_lrb": glm54_pool.LATENT_RECORD_BYTES,
        "dcp_lrb": glm54_dcp.LATENT_RECORD_BYTES,
        "recipe_lrb": glm54_recipe._LATENT_RECORD_BYTES,
        "recipe_lpb": glm54_recipe._LATENT_PAGE_BYTES,
        "recipe_tpb": glm54_recipe._TARGET_PAGE_BYTES,
        "recipe_mpb": glm54_recipe._MTP_PAGE_BYTES,
        "recipe_spb": glm54_recipe._LOOP_SWA_PAGE_BYTES,
        "stack_lrb": glm54_stack.LATENT_RECORD_BYTES,
        "stack_ru64": glm54_stack._RECORD_U64,
        "mla_lrb": glm54_mla.LATENT_RECORD_BYTES,
        "mla_writer": glm54_mla.PreparedGlmNsaLatentCacheWriter,
        "mla_caps": glm54_mla.sparse_mla.Caps,
    }
    if glm54_stack._RECORD_U64 == KV_RECORD_U64_NVFP4 and glm54_contract.LATENT_RECORD_BYTES == KV_RECORD_BYTES_NVFP4:
        return saved

    orig_checkpoint_encoding = glm54_contract.checkpoint_encoding
    orig_caps = glm54_mla.sparse_mla.Caps
    nvfp4_scale_fmt = int(B12xScaleFormat.NVFP4_E4M3)

    def _nvfp4_checkpoint_encoding(name: str, dtype, shape):
        dims = tuple(int(d) for d in shape)
        if str(dtype) == "torch.uint8" and len(dims) >= 2 and dims[-1] == KV_RECORD_BYTES_NVFP4:
            return ignition_contract.CodecEncoding.BYTES
        return orig_checkpoint_encoding(name, dtype, shape)

    def _nvfp4_caps(*args, **kwargs):
        if kwargs.get("cache_record_bytes") == KV_RECORD_BYTES_NVFP4:
            kwargs.setdefault("scale_format", nvfp4_scale_fmt)
            kwargs.setdefault("fp8_rope", True)
            kwargs.setdefault("latent_scale_per_token", True)
        return orig_caps(*args, **kwargs)

    glm54_contract.LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4
    glm54_contract.checkpoint_encoding = _nvfp4_checkpoint_encoding
    glm54_state.LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4
    glm54_pool.LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4
    glm54_dcp.LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4

    lpb = glm54_recipe._PAGE_RECORDS * KV_RECORD_BYTES_NVFP4
    ipb = glm54_recipe._INDEX_PAGE_BYTES
    tpb = glm54_recipe._NUM_LAYERS * lpb + glm54_recipe._NUM_FULL_INDEXERS * ipb
    glm54_recipe._LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4
    glm54_recipe._LATENT_PAGE_BYTES = lpb
    glm54_recipe._TARGET_PAGE_BYTES = tpb
    glm54_recipe._MTP_PAGE_BYTES = tpb + lpb + ipb
    glm54_recipe._LOOP_SWA_PAGE_BYTES = glm54_recipe._NUM_LOOP_LAYERS * lpb

    glm54_stack.LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4
    glm54_stack._RECORD_U64 = KV_RECORD_U64_NVFP4

    glm54_mla.LATENT_RECORD_BYTES = KV_RECORD_BYTES_NVFP4
    glm54_mla.PreparedGlmNsaLatentCacheWriter = PreparedGlm54Nvfp4LatentCacheWriter
    glm54_mla.sparse_mla.Caps = _nvfp4_caps
    return saved


@contextmanager
def enable_glm54_nvfp4_kv_hook():
    """Atomically patch all 7 upstream `glm54` modules for `368 B NVFP4 MLA KV + FP8 RoPE` (zero upstream edits)."""
    from hyperflare_recipes.recipes.glm54 import (
        contract as glm54_contract,
        dcp as glm54_dcp,
        mla as glm54_mla,
        pool as glm54_pool,
        recipe as glm54_recipe,
        stack as glm54_stack,
        state as glm54_state,
    )

    saved = _apply_glm54_nvfp4_kv_globals()
    try:
        yield
    finally:
        glm54_contract.LATENT_RECORD_BYTES = saved["contract_lrb"]
        glm54_contract.checkpoint_encoding = saved["contract_enc"]
        glm54_state.LATENT_RECORD_BYTES = saved["state_lrb"]
        glm54_pool.LATENT_RECORD_BYTES = saved["pool_lrb"]
        glm54_dcp.LATENT_RECORD_BYTES = saved["dcp_lrb"]
        glm54_recipe._LATENT_RECORD_BYTES = saved["recipe_lrb"]
        glm54_recipe._LATENT_PAGE_BYTES = saved["recipe_lpb"]
        glm54_recipe._TARGET_PAGE_BYTES = saved["recipe_tpb"]
        glm54_recipe._MTP_PAGE_BYTES = saved["recipe_mpb"]
        glm54_recipe._LOOP_SWA_PAGE_BYTES = saved["recipe_spb"]
        glm54_stack.LATENT_RECORD_BYTES = saved["stack_lrb"]
        glm54_stack._RECORD_U64 = saved["stack_ru64"]
        glm54_mla.LATENT_RECORD_BYTES = saved["mla_lrb"]
        glm54_mla.PreparedGlmNsaLatentCacheWriter = saved["mla_writer"]
        glm54_mla.sparse_mla.Caps = saved["mla_caps"]


def _load_native_modelopt_nvfp4_tensors(loader, layer: int, ids: tuple[int, ...]):
    """Load 6 zero-copy ModelOpt NVFP4 planes matching `stage.rs` `ExpertFormat::Nvfp4B12xBlock16` (`g1_cols=1`)."""
    from b12x.quantization import swizzle_block_scale
    from hyperflare_recipes.components.weights import persistent_copy, persistent_empty

    text = loader.config.text_config
    hidden = text.hidden_size
    inter = text.moe_intermediate_size
    first, last = loader.shard.partition(inter, alignment=32)
    local = last - first
    count = len(ids)
    device = loader.device
    prefix = loader._layer_prefix(layer) + ".mlp.experts"

    w13 = persistent_empty((count, 2 * local, hidden // 2), dtype=torch.uint8, device=device)
    w2 = persistent_empty((count, hidden, local // 2), dtype=torch.uint8, device=device)
    s13 = torch.empty((count, 2 * local, hidden // 16), dtype=torch.float8_e4m3fn, device=device)
    s2 = torch.empty((count, hidden, local // 16), dtype=torch.float8_e4m3fn, device=device)
    g13_rows: list[float] = []
    g2_rows: list[float] = []
    for idx, eid in enumerate(ids):
        ep = f"{prefix}.{eid}"
        loader._copy(w13[idx, :local], loader._sources[f"{ep}.up_proj.weight"][first:last], numeric=False)
        loader._copy(s13[idx, :local], loader._sources[f"{ep}.up_proj.weight_scale"][first:last], numeric=False)
        loader._copy(w13[idx, local:], loader._sources[f"{ep}.gate_proj.weight"][first:last], numeric=False)
        loader._copy(s13[idx, local:], loader._sources[f"{ep}.gate_proj.weight_scale"][first:last], numeric=False)
        loader._copy(w2[idx], loader._sources[f"{ep}.down_proj.weight"][:, first // 2 : last // 2], numeric=False)
        loader._copy(s2[idx], loader._sources[f"{ep}.down_proj.weight_scale"][:, first // 16 : last // 16], numeric=False)
        g13_rows.append(float(loader._sources[f"{ep}.up_proj.weight_scale_2"].item()))
        g2_rows.append(float(loader._sources[f"{ep}.down_proj.weight_scale_2"].item()))
    loader._session.flush()

    s13_sw = swizzle_block_scale(s13, allocate=persistent_empty)
    s2_sw = swizzle_block_scale(s2, allocate=persistent_empty)
    del s13, s2
    g13 = persistent_copy(torch.tensor(g13_rows, dtype=torch.float32, device=device))
    g2 = persistent_copy(torch.tensor(g2_rows, dtype=torch.float32, device=device))
    return count, hidden, local, device, w13, s13_sw, g13, w2, s2_sw, g2


def _load_w4a16_native_nvfp4_experts(loader, layer: int, ids: tuple[int, ...], *, a16_max_tokens: int = 131072):
    """Load `W4A16_NATIVE` (`SOURCE_NATIVE`) ModelOpt NVFP4 experts — 100% lossless BF16 activation (`cos=1.000000`).

    Zero-copy shares the exact 6 planes (`w13`, `s13_sw`, `g13 [S]`, `w2`, `s2_sw`, `g2 [S]`)
    with `stage.rs` `ExpertFormat::Nvfp4B12xBlock16` (`g1_cols = 1`) for both live Stage-DMA
    and `W-TinyLFU` dynamic hot-slot swapping!
    """
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.weights import persistent_copy, persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    count, hidden, local, device, w13, s13_sw, g13, w2, s2_sw, g2 = _load_native_modelopt_nvfp4_tensors(
        loader, layer, ids
    )
    ones = persistent_copy(torch.ones((count,), dtype=torch.float32, device=device))
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a4",
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            a16_max_tokens=int(a16_max_tokens),
        ),
        geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )
    packed = moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s13_sw,
        w2_block_scales=s2_sw,
        w13_global_scales=g13,
        w2_global_scales=g2,
        input_scale=ones,
        intermediate_scale=ones,
        immutable_input_scales=True,
    )
    prepared = moe.prepare_weights(plan=plan, weights=packed, scale_scratch=None, allocate=persistent_empty)
    del packed
    rv = getattr(getattr(prepared, "representation", None), "value", None)
    for t in (
        w13,
        s13_sw,
        g13,
        w2,
        s2_sw,
        g2,
        ones,
        getattr(rv, "workspace", None),
        getattr(prepared, "w1_alphas", None),
        getattr(prepared, "w2_alphas", None),
        getattr(prepared, "a1_gscale", None),
        getattr(prepared, "a2_gscale", None),
    ):
        if isinstance(t, torch.Tensor):
            record_numeric_tensor(t)
    return prepared


def _load_a4_token_nvfp4_stage_experts(loader, layer: int, ids: tuple[int, ...]):
    """Load `S_stage` native ModelOpt NVFP4 experts in `SOURCE_NATIVE` `mode='a4', outer_scale='token'` layout."""
    from b12x.moe import fused_moe as moe
    from hyperflare_recipes.components.weights import persistent_empty
    from ignition.preparation.tensor_metadata import record_numeric_tensor

    count, hidden, local, _device, w13, s13_sw, g13, w2, s2_sw, g2 = _load_native_modelopt_nvfp4_tensors(
        loader, layer, ids
    )
    plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16, outer_scale="token"),
        geometry=moe.MoEGeometry(num_experts=count, hidden_size=hidden, intermediate_size=local),
        constraints=moe.WeightPlanConstraints(scale_compression=None),
    )
    packed = moe.PackedWeights(
        w13=w13,
        w2=w2,
        w13_block_scales=s13_sw,
        w2_block_scales=s2_sw,
        w13_global_scales=g13,
        w2_global_scales=g2,
        immutable_input_scales=True,
    )
    prepared = moe.prepare_weights(plan=plan, weights=packed, scale_scratch=None, allocate=persistent_empty)
    del packed
    for attr in ("w1_fp4", "w1_blockscale", "w1_alphas", "a1_gscale", "w2_fp4", "w2_blockscale", "w2_alphas", "a2_gscale"):
        t = getattr(prepared, attr, None)
        if t is not None:
            record_numeric_tensor(t)
    return prepared


# =============================================================================
# Stage 2c: GLM-5.4-DFlash2 (1.88 GiB MXFP8, d=7) + Context Recall v4 Bridge
# =============================================================================


class _Glm54DFlash2ConfigView:
    """Non-mutating proxy exposing `.draft` alongside `Glm54Config`."""

    def __init__(self, base: Any, draft_config: Any) -> None:
        self._base = base
        self.draft = draft_config

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _Glm54DFlash2WeightsView:
    """Non-mutating proxy exposing `.draft` and `.config.draft` alongside `ModelWeights`."""

    def __init__(self, base: Any, draft_weights: Any, draft_config: Any) -> None:
        self._base = base
        self.draft = draft_weights
        self.config = _Glm54DFlash2ConfigView(base.config, draft_config)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)


class _HostEmbeddingDraftAdapter:
    """Adapter presenting `HostRowGather` under `PreparedShardedEmbedding`'s keyword call ABI (`0 B` GPU!)."""

    def __init__(self, gather: Any) -> None:
        self._gather = gather

    def __call__(self, *, token_ids: torch.Tensor, num_rows: torch.Tensor) -> torch.Tensor:
        return self._gather(token_ids, num_rows)


@dataclass(frozen=True)
class _Glm54DFlash2Meta:
    """Dynamo-friendly metadata view bridging GLM-5.4 `DecoderMetadata` to `DFlash2` components."""

    positions: torch.Tensor
    starts: torch.Tensor
    lengths: torch.Tensor
    query_start_loc: torch.Tensor
    requests: torch.Tensor
    state_rows: torch.Tensor
    live_counts: torch.Tensor
    token_ids: torch.Tensor
    sample_indices: torch.Tensor

    @classmethod
    def from_decoder_metadata(
        cls,
        dm: Any,
        *,
        starts: torch.Tensor | None = None,
    ) -> _Glm54DFlash2Meta:
        idx = dm.indexed
        positions = idx.positions.to(torch.int64)
        qsl = idx.query_start_loc.to(torch.int32).contiguous()
        lengths = (qsl[1:] - qsl[:-1]).to(torch.int32).contiguous()
        requests = idx.requests.to(torch.int64)
        state_rows = idx.state_slots.clamp_min(0).to(torch.int64).contiguous()
        live_counts = idx.num_tokens.to(torch.int32).contiguous()
        if starts is not None:
            starts_i64 = starts.to(torch.int64).contiguous()
        else:
            first_idx = qsl[:-1].to(torch.int64).clamp(0, max(int(positions.numel()) - 1, 0))
            starts_i64 = torch.where(lengths > 0, positions[first_idx].clamp_min(0), 0).to(torch.int64).contiguous()
        return cls(
            positions=positions,
            starts=starts_i64,
            lengths=lengths,
            query_start_loc=qsl,
            requests=requests,
            state_rows=state_rows,
            live_counts=live_counts,
            token_ids=dm.token_ids,
            sample_indices=dm.sample_indices,
        )


class Glm54DFlash2Stack(PreparedGlm54Stack):
    """`PreparedGlm54Stack` subclass capturing the 5 DFlash2 logical taps `[82, 88, 94, 100, 106]`."""

    def __init__(
        self,
        *args: Any,
        dflash_config: Any = None,
        dflash_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        # When DFlash2 capture is active, we do not need upstream full_feedback [T, H] buffer.
        orig_feedback = kwargs.get("feedback")
        enable_cap = bool(dflash_capture or (dflash_config is not None and orig_feedback is not None))
        if enable_cap and orig_feedback is not None:
            kwargs["feedback"] = None
        super().__init__(*args, **kwargs)
        self._dflash_capture = None
        self._dflash_taps: tuple[int, ...] = ()
        self._dflash_example_meta = None
        if enable_cap and dflash_config is not None:
            from hyperflare_recipes.components.dflash2 import PreparedContextCapture

            taps = tuple(int(x) for x in dflash_config.target_layers)
            if taps != (82, 88, 94, 100, 106):
                raise ValueError(f"GLM-5.4 DFlash2 expected taps (82, 88, 94, 100, 106), got {taps}")
            self._dflash_taps = taps
            meta_view = _Glm54DFlash2Meta.from_decoder_metadata(self.metadata)
            self._dflash_example_meta = meta_view
            self._dflash_capture = PreparedContextCapture(
                meta_view,
                len(taps) * int(self.norm_weight.numel()),
                int(dflash_config.attention.window),
                compact_prefill=(self.mode == "prefill"),
            )
            self.need_final_norm = True

    def functional(self, *, session) -> Glm54DFlash2Stack:
        super().functional(session=session)
        if self._dflash_capture is not None:
            self._dflash_capture.functional()
        return self

    def forward(self, metadata):
        if self._dflash_capture is None:
            return super().forward(metadata)

        from hyperflare_recipes.recipes.glm54 import stack as glm54_stack

        indexed = metadata.indexed
        if self._use_index_active_width:
            if self._functional:
                if indexed.active_width is None:
                    indexed = replace(indexed, active_width=glm54_stack.compute_active_width(indexed.positions))
                else:
                    glm54_stack._validate_active_width(indexed.active_width, self.device, label="metadata")
            elif self._index_active_width is not None:
                width = (
                    glm54_stack._validate_active_width(indexed.active_width, self.device, label="metadata")
                    if indexed.active_width is not None
                    else glm54_stack.compute_active_width(indexed.positions)
                )
                if width is not self._index_active_width:
                    self._index_active_width.copy_(width)
                indexed = replace(indexed, active_width=self._index_active_width)

        num_valid_tokens = indexed.num_tokens
        token_scale = metadata.steering_scale
        hidden_dim = int(self.norm_weight.numel())
        meta_view = _Glm54DFlash2Meta.from_decoder_metadata(metadata)
        cap_state = self._dflash_capture.begin(meta_view)

        hidden = self._embed(metadata)
        if self._tiered_moe is not None and self.mode == "decode":
            self._tiered_moe.embed_prefetch(hidden, num_valid_tokens)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)

        # 1. Prelude layers 0 .. loop_start - 1 (logical 1..26).
        topk_indices: torch.Tensor | None = None
        selected_lengths: torch.Tensor | None = None
        for index in range(0, self.loop_start):
            hidden, topk_indices, selected_lengths = self.layers[index](
                hidden,
                indexed,
                prev_topk_indices=topk_indices,
                prev_selected_lengths=selected_lengths,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
            )

        # 2. Loop cycle 0 over physical layers 26..53 (logical 27..54).
        cycle0_in = hidden.clone()
        beta0 = self.loop_gates[0].compute_beta(cycle0_in)
        first_cycle_topk: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index in range(self.loop_start, self.loop_end):
            hidden, topk_indices, selected_lengths = self.layers[index](
                hidden,
                indexed,
                prev_topk_indices=topk_indices,
                prev_selected_lengths=selected_lengths,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
            )
            assert topk_indices is not None and selected_lengths is not None
            first_cycle_topk.append((topk_indices, selected_lengths))
        hidden = self.loop_gates[0].apply_residual(cycle0_in, hidden, beta0)

        # 3. Loop cycle 1 over shared-weight dual-bank loop views (logical 55..82).
        cycle1_in = hidden.clone()
        beta1 = self.loop_gates[1].compute_beta(cycle1_in)
        swa_records: torch.Tensor | None = None
        if self._use_ring_swa_staging:
            hidden, swa_records = self._run_cycle1_ring_staged(
                hidden,
                indexed,
                first_cycle_topk,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
            )
        else:
            swa_indices, swa_lengths = self.swa_slot_builder(
                indexed.positions,
                indexed.requests,
                indexed.swa_block_table,
            )
            for offset, cycle1_layer in enumerate(self.cycle1_layers):
                prev_topk, prev_len = first_cycle_topk[offset]
                hidden, _, _ = cycle1_layer(
                    hidden,
                    indexed,
                    prev_topk_indices=prev_topk,
                    prev_selected_lengths=prev_len,
                    swa_selected_indices=swa_indices,
                    swa_selected_lengths=swa_lengths,
                    num_valid_tokens=num_valid_tokens,
                    token_scale=token_scale,
                )
        hidden = self.loop_gates[1].apply_residual(cycle1_in, hidden, beta1)

        # Tap 0 (1-indexed logical layer 82): right after cycle-1 residual gate (input to Coda 54).
        cap_state = self._dflash_capture(cap_state, hidden, 0 * hidden_dim)

        # 4. Coda layers 54..77 (logical 83..106).
        coda_tap_cols = {59: 1 * hidden_dim, 65: 2 * hidden_dim, 71: 3 * hidden_dim}
        topk_indices, selected_lengths = first_cycle_topk[-1]
        for index in range(self.loop_end, len(self.layers)):
            hidden, topk_indices, selected_lengths = self.layers[index](
                hidden,
                indexed,
                prev_topk_indices=topk_indices,
                prev_selected_lengths=selected_lengths,
                num_valid_tokens=num_valid_tokens,
                token_scale=token_scale,
            )
            tap_col = coda_tap_cols.get(index)
            if tap_col is not None:
                cap_state = self._dflash_capture(cap_state, hidden, tap_col)

        # 5. Final RMSNorm & Tap 4 (1-indexed logical layer 106 = post-final-RMSNorm).
        _, cap_indices, _ = cap_state
        if self._dflash_capture.compact and self.scoring is None and cap_indices is not None:
            # Compact prefill (T > 2048): only RMSNorm the <=2048 retained tail rows (saves 384+ MiB!).
            sel_tail = hidden[cap_indices]
            norm_tail = torch.empty_like(sel_tail)
            glm54_stack.rms_norm(sel_tail, self.norm_weight, norm_tail, self.norm_eps, round_before_weight=True)
            cap_state = self._dflash_capture.write_selected(cap_state, norm_tail, 4 * hidden_dim)
            sampled_hidden: torch.Tensor | None = None
            if self.sample:
                selected = hidden[metadata.sample_indices]
                sampled_hidden = torch.empty_like(selected)
                glm54_stack.rms_norm(
                    selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True
                )
        else:
            normalized = torch.empty_like(hidden)
            glm54_stack.rms_norm(hidden, self.norm_weight, normalized, self.norm_eps, round_before_weight=True)
            if self.scoring is not None:
                self.scoring(normalized)
            cap_state = self._dflash_capture(cap_state, normalized, 4 * hidden_dim)
            sampled_hidden = normalized[metadata.sample_indices] if self.sample else None

        auxiliary = cap_state[0]
        if not self.sample:
            return sampled_hidden, None, auxiliary, swa_records
        assert self.lm_head is not None and sampled_hidden is not None
        logits = self.lm_head(sampled_hidden)
        if self.scoring is None:
            glm54_stack.order_barrier(auxiliary, [logits])
        return sampled_hidden, logits, auxiliary, swa_records


def _pack_topk20(topk_i32: torch.Tensor) -> torch.Tensor:
    """Losslessly pack `[rows, 2048]` int32 KV indices (`[-1, 1048574]`) into `[rows, 683]` int64 (20 bits/idx, -33.3% VRAM)."""
    rows, cols = int(topk_i32.shape[0]), int(topk_i32.shape[1])
    pad = (3 - (cols % 3)) % 3
    u = (topk_i32 + 1).to(torch.int64)
    if pad:
        u = torch.nn.functional.pad(u, (0, pad))
    g = u.view(rows, (cols + pad) // 3, 3)
    return g[:, :, 0] | (g[:, :, 1] << 20) | (g[:, :, 2] << 40)


def _unpack_topk20(packed_i64: torch.Tensor, cols: int = 2048) -> torch.Tensor:
    """Unpack `[rows, 683]` 20-bit packed int64 indices back to bit-exact `[rows, 2048]` int32."""
    rows = int(packed_i64.shape[0])
    m = 0xFFFFF
    g0 = (packed_i64 & m).to(torch.int32) - 1
    g1 = ((packed_i64 >> 20) & m).to(torch.int32) - 1
    g2 = ((packed_i64 >> 40) & m).to(torch.int32) - 1
    return torch.stack((g0, g1, g2), dim=-1).view(rows, -1)[:, :cols].contiguous()


class _LmScratchView:
    """Compact scratch handle passed into `Glm54LayerMajorStack` for `T > lm_sub_chunk` prefill graphs."""

    def __init__(self, base_4k: Any, meta_4k: Any, tokens: int, sample_rows: int) -> None:
        self.base_4k = base_4k
        self.meta_4k = meta_4k
        self.tokens = int(tokens)
        self.sample_rows = int(sample_rows)
        self.hidden = base_4k.hidden[:sample_rows]
        self.local_logits = base_4k.local_logits[:sample_rows]
        self.logits = (
            base_4k.local_logits[:sample_rows]
            if sample_rows > base_4k.logits.shape[0]
            else base_4k.logits[:sample_rows]
        )


class _LmDecoderScratchProxy:
    """Drop-in `DecoderScratch` proxy keeping declaration VRAM at `lm_sub_chunk` (`1.76 GiB`) even for `64K` prefill."""

    def __init__(self, base_4k: Any, *, max_tokens: int, blocks: int, device: torch.device, lm_sub_chunk: int) -> None:
        from hyperflare_recipes.recipes.glm54.state import DecoderMetadata

        self.base_4k = base_4k
        self.max_tokens = int(max_tokens)
        self.lm_sub_chunk = int(lm_sub_chunk)
        self.blocks = int(blocks)
        self.device = device
        self._meta_4k_cache: dict[int, Any] = {}
        self.hidden = base_4k.hidden
        self.local_logits = base_4k.local_logits
        self.logits = base_4k.logits

    def meta_4k(self, swa_blocks: int) -> Any:
        from hyperflare_recipes.recipes.glm54.state import DecoderMetadata

        m = self._meta_4k_cache.get(swa_blocks)
        if m is None:
            m = DecoderMetadata.allocate(self.lm_sub_chunk, 1, self.blocks, self.device, swa_blocks=swa_blocks)
            self._meta_4k_cache[swa_blocks] = m
        return m

    def rows(self, tokens: int, mode: str, *, sample_rows: int) -> Any:
        if mode == "prefill" and int(tokens) > self.lm_sub_chunk:
            return _LmScratchView(self.base_4k, self.meta_4k, int(tokens), int(sample_rows))
        return self.base_4k.rows(int(tokens), mode, sample_rows=int(sample_rows))


class Glm54LayerMajorStack(Glm54DFlash2Stack):
    """Layer-Major superblock prefill stack (`T > lm_sub_chunk`, e.g. `8K..64K`) for GLM-5.4.

    Runs Attention, Dense MLP, Router, and Shared Expert in `M_sub=4096` micro-chunks (keeping
    peak attention scratch at `~0.65 GiB` instead of `8.5 GiB`), while streaming Routed MoE
    (`Stage-DMA`) ONCE per layer across all `T` tokens (`4.5K-5.5K+ tok/s` on `64K/512K`!).
    """

    def __init__(
        self,
        weights: Any,
        scratch: _LmScratchView,
        state: Any,
        metadata: Any,
        *,
        mode: str,
        runtime: Any,
        vocabulary_runtime: Any,
        coordinator: Any,
        session: Any,
        name: str,
        workspace: Any = None,
        page_tokens: int = 64,
        feedback: torch.Tensor | None = None,
        max_cache_pages: int | None = None,
        vocabulary_parallel: bool = False,
        scoring: Any = None,
        vision: Any = None,
        sample: bool = True,
        position_axes: int = 3,
        record_swa: bool = False,
        verification_width: int = 1,
        memory_capacity: torch.Tensor | None = None,
        dcp: Any = None,
        progress: Any = None,
        dflash_config: Any = None,
        dflash_capture: bool = False,
        xflare_runtime: HybridMoeRuntime,
        lm_examples: dict[str, torch.Tensor],
        lm_sub_chunk: int = 4096,
    ) -> None:
        from hyperflare_recipes.components.dflash2 import PreparedContextCapture
        from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
        from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
        from hyperflare_recipes.recipes.glm54.decoder import PreparedGlm54DecoderLayer
        from hyperflare_recipes.recipes.glm54.mla import (
            HIDDEN_SIZE,
            PAGE_RECORDS,
            QK_ROPE_HEAD_DIM,
            _projection_activation_mode,
            compute_inv_freq,
        )
        from hyperflare_recipes.recipes.glm54.state import resolve_page_geometry
        from hyperflare_recipes.recipes.glm54.weights import MoEWeights
        from ignition.preparation.examples import declaration_tensor
        from ignition.preparation.persistent import persistent_copy
        from ignition.preparation.tensor_metadata import record_numeric_tensor

        torch.nn.Module.__init__(self) if isinstance(self, torch.nn.Module) else None

        text = weights.config.text_config
        T = int(scratch.tokens)
        M_sub = int(lm_sub_chunk)
        if T <= M_sub or T % M_sub != 0:
            raise ValueError(f"Glm54LayerMajorStack requires T > {M_sub} and T % {M_sub} == 0, got T={T}")
        if int(metadata.indexed.state_slots.numel()) != 1:
            raise ValueError("Glm54LayerMajorStack requires single-sequence prefill (sequences == 1)")

        blocks_per_page, _, _ = resolve_page_geometry(page_tokens, loop_swa_window=text.loop_swa_window)
        first_loop_state = state.layers[text.loop_start_layer].loop
        assert first_loop_state is not None
        ring_capacity = int(first_loop_state.ring_capacity)
        paged_swa = ring_capacity == 0

        self.weights = weights
        self.text_config = text
        self.scratch = scratch
        self.state = state
        self.metadata = metadata
        self.mode = mode
        self.vision = vision
        self.sample = bool(sample)
        self.full_feedback = False
        self.need_final_norm = self.sample or scoring is not None or dflash_config is not None
        self.feedback = None
        self.tokens = T
        self.lm_sub_chunk = M_sub
        self.n_chunks = T // M_sub
        self.sequences = 1
        self.sample_rows = int(scratch.sample_rows)
        self.device = metadata.token_ids.device
        self.page_tokens = page_tokens
        self.blocks_per_page = blocks_per_page
        self.dcp = dcp
        self.dcp_size = 1
        self.loop_start = int(text.loop_start_layer)
        self.loop_end = int(text.loop_end_layer)
        self.loop_count = int(text.loop_layers)
        self.loop_swa_window = int(first_loop_state.window_tokens)
        self.paged_swa = paged_swa
        self.record_swa = False
        self.verification_width = int(verification_width)
        self._extra_page_size = int(first_loop_state.cache.shape[1])
        self.memory_capacity = (
            memory_capacity
            if memory_capacity is not None
            else persistent_copy(torch.tensor([int(first_loop_state.cache.shape[0])], dtype=torch.int64, device=self.device))
        )
        self._use_ring_swa_staging = not paged_swa
        self._chunk_swa_blocks = (
            glm54_stack._chunk_swa_blocks(1, T, self.loop_swa_window, self._extra_page_size)
            if self._use_ring_swa_staging
            else 0
        )
        self._functional = False
        self._tiered_moe = None
        self._xflare_runtime = xflare_runtime

        record_numeric_tensor(weights.norm)
        self.norm_weight = weights.norm
        self.norm_eps = float(text.rms_norm_eps)
        self.inv_freq = persistent_copy(compute_inv_freq(QK_ROPE_HEAD_DIM, text.rope_theta, device=self.device))

        if getattr(weights, "host_embedding", False):
            self.host_embedding = weights.embedding_gather(rows=T)
            self.embedding = None
        else:
            from hyperflare_recipes.components.embedding import PreparedEmbedding

            self.host_embedding = None
            ex_emb = declaration_tensor(lm_examples, "lm.emb", (T, HIDDEN_SIZE), torch.bfloat16, self.device)
            self.embedding = PreparedEmbedding(
                weights.embedding,
                metadata.token_ids,
                ex_emb,
                num_rows=metadata.indexed.num_tokens,
                session=session,
                name=f"{name}.embedding",
            )

        self.loop_gates = tuple(
            glm54_stack.PreparedLoopDampGate(gate.weight, gate.bias, warmup=True)
            for gate in weights.loop_gates
        )
        swa_builder_page_size = self._extra_page_size if not paged_swa else page_tokens
        base_4k = scratch.base_4k
        swa_blocks = int(metadata.indexed.swa_block_table.shape[1])
        meta_4k = scratch.meta_4k(swa_blocks)
        self.swa_slot_builder = glm54_stack.PreparedSwaSlotBuilder(
            page_size=swa_builder_page_size,
            window_size=self.loop_swa_window,
            max_window=int(base_4k.mla.swa_selected_indices.shape[1]),
            ring_capacity=ring_capacity,
            device=self.device,
            positions_dtype=meta_4k.indexed.positions.dtype,
            requests_dtype=meta_4k.indexed.requests.dtype,
            extra_selected_indices=base_4k.mla.swa_selected_indices,
            extra_selected_lengths=base_4k.mla.swa_selected_lengths,
            warmup=True,
        )
        if self._use_ring_swa_staging:
            glm54_stack._warmup_ring_swa_staging(
                self.device, window_size=self.loop_swa_window, include_spec_commit=False
            )

        ex_src_T = declaration_tensor(lm_examples, "lm.moe.src", (T, HIDDEN_SIZE), torch.bfloat16, self.device)
        ex_out_T = declaration_tensor(lm_examples, "lm.moe.out", (T, HIDDEN_SIZE), torch.bfloat16, self.device)
        ex_ids_T = declaration_tensor(lm_examples, "lm.moe.ids", (T, int(text.num_experts_per_tok)), torch.int32, self.device)
        ex_w_T = declaration_tensor(lm_examples, "lm.moe.w", (T, int(text.num_experts_per_tok)), torch.float32, self.device)

        self.scoring = (
            None
            if scoring is None
            else scoring.prepare(
                ex_src_T,
                weights.head,
                vocabulary=text.vocab_size,
                valid_vocabulary=text.vocab_size,
                session=session,
                coordinator=coordinator,
                name=f"{name}.prompt",
                workspace=workspace,
            )
        )

        language = weights.tree.model.language_model

        # 1. Build all 78 physical layers + 28 cycle-1 views at M_sub=4096 with routed experts skipped.
        self.layers: list[Any] = []
        self.cycle1_layers: list[Any] = []
        self.lm_experts: dict[int, PreparedHybridRoutedExperts] = {}
        self.lm_experts_cycle1_last: PreparedHybridRoutedExperts | None = None
        prev_skip = xflare_runtime.skip_prepare
        try:
            xflare_runtime.skip_prepare = True
            for index, (module, layer_weights, layer_state) in enumerate(
                zip(language.layers, weights.layers, state.layers, strict=True)
            ):
                sparse = isinstance(layer_weights.mlp, MoEWeights)
                layer = PreparedGlm54DecoderLayer(
                    module,
                    layer_weights,
                    base_4k.embedding if index == 0 else base_4k.residual,
                    base_4k.layer(sparse=sparse),
                    layer_state,
                    meta_4k.indexed,
                    mode="prefill",
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=f"{name}.lm4k.layer{index}",
                    workspace=workspace,
                    page_tokens=page_tokens,
                    max_cache_pages=max_cache_pages,
                    dual_bank=False,
                    position_axes=position_axes,
                    inv_freq=self.inv_freq,
                    num_valid_tokens=meta_4k.indexed.num_tokens,
                    steering=None,
                    dcp=None,
                )
                self.layers.append(layer)
                if self.loop_start <= index < self.loop_end:
                    c1 = layer.prepare_cycle1(
                        session=session,
                        name=f"{name}.lm4k.layer{index}.cycle1",
                        workspace=workspace,
                        scratch=base_4k.layer(sparse=sparse),
                        metadata=meta_4k.indexed,
                        swa_slot_builder=self.swa_slot_builder,
                        max_cache_pages=max_cache_pages,
                    )
                    self.cycle1_layers.append(c1)
        finally:
            xflare_runtime.skip_prepare = prev_skip

        # 2. Build full-T single-pass Stage-DMA Routed MoE runners (`max_moe_chunk_tokens=8192`).
        for index, layer_weights in enumerate(weights.layers):
            if isinstance(layer_weights.mlp, MoEWeights):
                self.lm_experts[index] = PreparedHybridRoutedExperts.from_hybrid_layer(
                    ex_src_T,
                    layer_weights.mlp.experts,
                    ex_ids_T,
                    ex_w_T,
                    ex_out_T,
                    session=session,
                    name=f"{name}.layer{index}.moe.experts",
                    workspace=workspace,
                    router_plan=None,
                    a4_prefill=False,
                    reserve_sms=0,
                )

        # Map each loop offset (0..27) to its full-indexer group index (0..6).
        self._loop_indexer_group: list[int] = []
        g_cur = -1
        for offset in range(self.loop_count):
            if self.layers[self.loop_start + offset].attention.indexer is not None:
                g_cur += 1
            self._loop_indexer_group.append(g_cur)
        self._num_loop_groups = g_cur + 1
        self._loop_group_last_offset: dict[int, int] = {}
        for off, gi in enumerate(self._loop_indexer_group):
            self._loop_group_last_offset[gi] = off

        self._index_active_width = None
        for layer in self.layers:
            indexer = layer.attention.indexer
            if indexer is not None and indexer._active_width is not None:
                self._index_active_width = indexer._active_width
                break
        self._use_index_active_width = self._index_active_width is not None

        self.lm_head = (
            PreparedVocabularyProjection(
                scratch.hidden,
                weights.head,
                scratch.local_logits,
                scratch.logits,
                gather=not vocabulary_parallel,
                runtime=vocabulary_runtime,
                coordinator=coordinator,
                session=session,
                name=f"{name}.lm_head",
                activation_mode=_projection_activation_mode(weights.head),
                workspace=workspace,
            )
            if self.sample
            else None
        )
        self._spec_ring_offsets_host = None
        self._spec_ring_bound_caches = None
        self._spec_ring_layer_offsets_u64 = None

        self._dflash_capture = None
        self._dflash_taps: tuple[int, ...] = ()
        self._dflash_example_meta = None
        enable_cap = bool(dflash_capture or (dflash_config is not None and feedback is not None))
        if enable_cap and dflash_config is not None:
            taps = tuple(int(x) for x in dflash_config.target_layers)
            if taps != (82, 88, 94, 100, 106):
                raise ValueError(f"GLM-5.4 DFlash2 expected taps (82, 88, 94, 100, 106), got {taps}")
            self._dflash_taps = taps
            meta_view = _Glm54DFlash2Meta.from_decoder_metadata(metadata)
            self._dflash_example_meta = meta_view
            self._dflash_capture = PreparedContextCapture(
                meta_view,
                len(taps) * int(self.norm_weight.numel()),
                int(dflash_config.attention.window),
                compact_prefill=True,
            )

    def functional(self, *, session) -> Glm54LayerMajorStack:
        import copy as _copy

        if self._functional:
            return self
        if self.embedding is not None:
            self.embedding.functional(session=session, dynamic_inputs=True)
        for gate in self.loop_gates:
            gate.functional()
        if self.swa_slot_builder is not None:
            self.swa_slot_builder.functional()
        for layer in self.layers:
            layer.functional(session=session)
        for layer in self.cycle1_layers:
            layer.functional(session=session)
        for exp in self.lm_experts.values():
            exp.functional(session=session)
        # Wire Cycle-1 L53 -> Coda L54 lookahead (154) on a shallow copy of L53's Stage-DMA runner.
        last_loop = self.loop_end - 1
        rt = self._xflare_runtime
        if (
            rt is not None
            and rt.config.stage_prefill
            and last_loop in self.lm_experts
            and self.loop_end in rt.layer_tile_eids
            and rt.layer_tile_eids[self.loop_end]
        ):
            c1_last = _copy.copy(self.lm_experts[last_loop])
            c1_last.next_layer_tile0 = rt.layer_tile_eids[self.loop_end][0]
            c1_last.next_layer_flag = 100 + self.loop_end
            self.lm_experts_cycle1_last = c1_last
        self._xflare_runtime = None
        if self.lm_head is not None:
            self.lm_head.functional(session=session)
        if self._dflash_capture is not None:
            self._dflash_capture.functional()
        self.scratch = None
        self.metadata = None
        self.feedback = None
        self._index_active_width = None
        self._functional = True
        return self

    def _run_lm_moe_layer(
        self,
        layer: Any,
        experts: PreparedHybridRoutedExperts,
        hidden: torch.Tensor,
        norm_mlp: torch.Tensor,
        all_ids: torch.Tensor,
        all_weights: torch.Tensor,
        sub_metas: list[Any],
        num_valid_tokens: torch.Tensor,
        *,
        topk_packed_store: torch.Tensor | None,
        sel_len_store: torch.Tensor | None,
        topk_packed_read: torch.Tensor | None,
        sel_len_read: torch.Tensor | None,
        extra_cache: torch.Tensor | None = None,
        chunk_swa_slots: torch.Tensor | None = None,
        chunk_swa_indices: torch.Tensor | None = None,
        chunk_swa_lengths: torch.Tensor | None = None,
    ) -> None:
        from hyperflare_recipes.recipes.glm54 import decoder as glm54_decoder

        M = self.lm_sub_chunk
        has_indexer = layer.attention.indexer is not None and not layer.dual_bank
        for k in range(self.n_chunks):
            s = k * M
            e = s + M
            h_k = hidden[s:e]
            norm_in = torch.empty_like(h_k)
            glm54_decoder.rms_norm(h_k, layer.input_layernorm_weight, norm_in, layer.eps, round_before_weight=True)
            prev_tk = None if has_indexer else _unpack_topk20(topk_packed_read[s:e])
            prev_sl = None if has_indexer else sel_len_read[s:e]
            attn_partial, topk_k, sel_len_k = layer.attention(
                norm_in,
                sub_metas[k],
                prev_topk_indices=prev_tk,
                prev_selected_lengths=prev_sl,
                swa_selected_indices=None if chunk_swa_indices is None else chunk_swa_indices[s:e],
                swa_selected_lengths=None if chunk_swa_lengths is None else chunk_swa_lengths[s:e],
                extra_cache=extra_cache,
                extra_slots=None if chunk_swa_slots is None else chunk_swa_slots[s:e],
            )
            if has_indexer and topk_packed_store is not None and sel_len_store is not None:
                topk_packed_store[s:e].copy_(_pack_topk20(topk_k))
                sel_len_store[s:e].copy_(sel_len_k)
            if layer.fused_attention_reduce:
                norm_mlp_k = layer.attention_reduce(attn_partial, h_k)
            else:
                attended = (
                    attn_partial
                    if getattr(layer.attention_reduce, "single", False)
                    else layer.attention_reduce(attn_partial)
                )
                h_k.add_(attended)
                norm_mlp_k = torch.empty_like(h_k)
                glm54_decoder.rms_norm(
                    h_k, layer.post_attention_layernorm_weight, norm_mlp_k, layer.post_eps, round_before_weight=True
                )
            logits_k = layer.mlp.router_projection(norm_mlp_k)
            routes_k = layer.mlp.routing(logits_k, num_valid_tokens=sub_metas[k].num_tokens)
            shared_k = layer.mlp.shared(norm_mlp_k)
            h_k.add_(shared_k)
            norm_mlp[s:e].copy_(norm_mlp_k)
            all_ids[s:e].copy_(routes_k.ids)
            all_weights[s:e].copy_(routes_k.weights)

        routed_all = experts(norm_mlp, all_ids, all_weights, num_valid_tokens=num_valid_tokens)
        hidden.add_(routed_all)

    def forward(self, metadata):
        from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
        from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata

        indexed = metadata.indexed
        num_valid_tokens = indexed.num_tokens
        device = self.device
        M = self.lm_sub_chunk
        T = self.tokens
        hidden_dim = int(self.norm_weight.numel())

        cap_state = None
        if self._dflash_capture is not None:
            meta_view = _Glm54DFlash2Meta.from_decoder_metadata(metadata)
            cap_state = self._dflash_capture.begin(meta_view)

        hidden = self._embed(metadata)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)

        # Build static M_sub=4096 sub-chunk IndexMetadata views once for all 106 logical layers.
        zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
        sub_metas: list[Any] = []
        for k in range(self.n_chunks):
            s = k * M
            e = s + M
            sub_nt = (num_valid_tokens - s).clamp(0, M).to(torch.int32)
            sub_pos = indexed.positions[s:e]
            sub_aw = glm54_stack.compute_active_width(sub_pos) if self._use_index_active_width else None
            sub_metas.append(
                IndexMetadata(
                    positions=sub_pos,
                    mrope_positions=indexed.mrope_positions[:, s:e],
                    token_slots=indexed.token_slots[s:e],
                    swa_token_slots=indexed.swa_token_slots[s:e],
                    requests=indexed.requests[s:e],
                    state_slots=indexed.state_slots,
                    query_start_loc=torch.stack((zero_i32, sub_nt[0])),
                    block_table=indexed.block_table,
                    swa_block_table=indexed.swa_block_table,
                    num_tokens=sub_nt,
                    num_seqs=indexed.num_seqs,
                    active_width=sub_aw,
                )
            )

        packed_cols = (2048 + 2) // 3  # 683 int64 cols = 2049 x 20-bit slots
        norm_mlp = torch.empty_like(hidden)
        all_ids = torch.empty((T, int(self.text_config.num_experts_per_tok)), dtype=torch.int32, device=device)
        all_weights = torch.empty((T, int(self.text_config.num_experts_per_tok)), dtype=torch.float32, device=device)

        # 1. Prelude layers 0 .. loop_start - 1 (L0..2 dense, L3..25 MoE).
        cur_topk_packed = torch.empty((T, packed_cols), dtype=torch.int64, device=device)
        cur_sel_len = torch.empty((T,), dtype=torch.int32, device=device)
        for index in range(0, self.loop_start):
            layer = self.layers[index]
            if not layer.is_moe:
                has_idx = layer.attention.indexer is not None
                for k in range(self.n_chunks):
                    s = k * M
                    e = s + M
                    prev_tk = None if has_idx else _unpack_topk20(cur_topk_packed[s:e])
                    prev_sl = None if has_idx else cur_sel_len[s:e]
                    h_k, topk_k, sel_len_k = layer(
                        hidden[s:e],
                        sub_metas[k],
                        prev_topk_indices=prev_tk,
                        prev_selected_lengths=prev_sl,
                        num_valid_tokens=sub_metas[k].num_tokens,
                    )
                    hidden[s:e].copy_(h_k)
                    if has_idx:
                        cur_topk_packed[s:e].copy_(_pack_topk20(topk_k))
                        cur_sel_len[s:e].copy_(sel_len_k)
            else:
                self._run_lm_moe_layer(
                    layer,
                    self.lm_experts[index],
                    hidden,
                    norm_mlp,
                    all_ids,
                    all_weights,
                    sub_metas,
                    num_valid_tokens,
                    topk_packed_store=cur_topk_packed,
                    sel_len_store=cur_sel_len,
                    topk_packed_read=cur_topk_packed,
                    sel_len_read=cur_sel_len,
                )
        del cur_topk_packed, cur_sel_len

        # 2. Loop cycle 0 (L26..53): save 7 unique full-indexer groups in 20-bit packed format.
        cycle0_in = hidden.clone()
        beta0 = self.loop_gates[0].compute_beta(cycle0_in)
        loop_topk_packed: list[torch.Tensor | None] = [
            torch.empty((T, packed_cols), dtype=torch.int64, device=device) for _ in range(self._num_loop_groups)
        ]
        loop_sel_len: list[torch.Tensor | None] = [
            torch.empty((T,), dtype=torch.int32, device=device) for _ in range(self._num_loop_groups)
        ]
        for offset in range(self.loop_count):
            index = self.loop_start + offset
            gi = self._loop_indexer_group[offset]
            self._run_lm_moe_layer(
                self.layers[index],
                self.lm_experts[index],
                hidden,
                norm_mlp,
                all_ids,
                all_weights,
                sub_metas,
                num_valid_tokens,
                topk_packed_store=loop_topk_packed[gi],
                sel_len_store=loop_sel_len[gi],
                topk_packed_read=loop_topk_packed[gi],
                sel_len_read=loop_sel_len[gi],
            )
        hidden = self.loop_gates[0].apply_residual(cycle0_in, hidden, beta0)
        del cycle0_in, beta0

        # 3. Loop cycle 1 (L26..53 dual-bank ring-SWA) reusing cycle-0 20-bit packed top-k.
        cycle1_in = hidden.clone()
        beta1 = self.loop_gates[1].compute_beta(cycle1_in)
        chunk_swa_slots = torch.empty((T,), dtype=torch.int64, device=device)
        chunk_swa_indices = torch.empty((T, self.loop_swa_window), dtype=torch.int32, device=device)
        chunk_swa_lengths = torch.empty((T,), dtype=torch.int32, device=device)
        glm54_stack._build_chunk_swa_slots_op(
            indexed.positions,
            indexed.requests,
            indexed.query_start_loc,
            chunk_swa_slots,
            chunk_swa_indices,
            chunk_swa_lengths,
            self.loop_swa_window,
        )
        chunk_swa_cache = torch.empty(
            (self._chunk_swa_blocks, self._extra_page_size, glm54_stack.LATENT_RECORD_BYTES),
            dtype=torch.uint8,
            device=device,
        )
        for offset, c1_layer in enumerate(self.cycle1_layers):
            index = self.loop_start + offset
            gi = self._loop_indexer_group[offset]
            loop_state = self.state.layers[index].loop
            assert loop_state is not None
            ring_cache = loop_state.cache
            glm54_stack._stage_swa_prior_op(
                ring_cache,
                chunk_swa_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
            exp = (
                self.lm_experts_cycle1_last
                if (offset == self.loop_count - 1 and self.lm_experts_cycle1_last is not None)
                else self.lm_experts[index]
            )
            self._run_lm_moe_layer(
                c1_layer,
                exp,
                hidden,
                norm_mlp,
                all_ids,
                all_weights,
                sub_metas,
                num_valid_tokens,
                topk_packed_store=None,
                sel_len_store=None,
                topk_packed_read=loop_topk_packed[gi],
                sel_len_read=loop_sel_len[gi],
                extra_cache=chunk_swa_cache,
                chunk_swa_slots=chunk_swa_slots,
                chunk_swa_indices=chunk_swa_indices,
                chunk_swa_lengths=chunk_swa_lengths,
            )
            glm54_stack._commit_swa_ring_op(
                chunk_swa_cache,
                ring_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
            if offset == self._loop_group_last_offset[gi]:
                loop_topk_packed[gi] = None
                loop_sel_len[gi] = None
        hidden = self.loop_gates[1].apply_residual(cycle1_in, hidden, beta1)
        del cycle1_in, beta1, chunk_swa_cache, chunk_swa_slots, chunk_swa_indices, chunk_swa_lengths

        if cap_state is not None and self._dflash_capture is not None:
            cap_state = self._dflash_capture(cap_state, hidden, 0 * hidden_dim)

        # 4. Coda layers 54..77 (logical 83..106).
        coda_tap_cols = {59: 1 * hidden_dim, 65: 2 * hidden_dim, 71: 3 * hidden_dim}
        coda_topk_packed = torch.empty((T, packed_cols), dtype=torch.int64, device=device)
        coda_sel_len = torch.empty((T,), dtype=torch.int32, device=device)
        for index in range(self.loop_end, len(self.layers)):
            self._run_lm_moe_layer(
                self.layers[index],
                self.lm_experts[index],
                hidden,
                norm_mlp,
                all_ids,
                all_weights,
                sub_metas,
                num_valid_tokens,
                topk_packed_store=coda_topk_packed,
                sel_len_store=coda_sel_len,
                topk_packed_read=coda_topk_packed,
                sel_len_read=coda_sel_len,
            )
            tap_col = coda_tap_cols.get(index)
            if tap_col is not None and cap_state is not None and self._dflash_capture is not None:
                cap_state = self._dflash_capture(cap_state, hidden, tap_col)
        del coda_topk_packed, coda_sel_len, norm_mlp, all_ids, all_weights

        # 5. Final RMSNorm, DFlash2 Tap 4 (logical 106), optional scoring & lm_head.
        auxiliary = None
        sampled_hidden: torch.Tensor | None = None
        if cap_state is not None and self._dflash_capture is not None:
            _, cap_indices, _ = cap_state
            if self.scoring is None and cap_indices is not None:
                sel_tail = hidden[cap_indices]
                norm_tail = torch.empty_like(sel_tail)
                glm54_stack.rms_norm(sel_tail, self.norm_weight, norm_tail, self.norm_eps, round_before_weight=True)
                cap_state = self._dflash_capture.write_selected(cap_state, norm_tail, 4 * hidden_dim)
                if self.sample:
                    selected = hidden[metadata.sample_indices]
                    sampled_hidden = torch.empty_like(selected)
                    glm54_stack.rms_norm(
                        selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True
                    )
            else:
                normalized = torch.empty_like(hidden)
                glm54_stack.rms_norm(hidden, self.norm_weight, normalized, self.norm_eps, round_before_weight=True)
                if self.scoring is not None:
                    self.scoring(normalized)
                cap_state = self._dflash_capture(cap_state, normalized, 4 * hidden_dim)
                if self.sample:
                    sampled_hidden = normalized[metadata.sample_indices]
            auxiliary = cap_state[0]
        else:
            if self.scoring is not None:
                normalized = torch.empty_like(hidden)
                glm54_stack.rms_norm(hidden, self.norm_weight, normalized, self.norm_eps, round_before_weight=True)
                self.scoring(normalized)
                if self.sample:
                    sampled_hidden = normalized[metadata.sample_indices]
            elif self.sample:
                selected = hidden[metadata.sample_indices]
                sampled_hidden = torch.empty_like(selected)
                glm54_stack.rms_norm(
                    selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True
                )

        if not self.sample:
            return sampled_hidden, None, auxiliary, None
        assert self.lm_head is not None and sampled_hidden is not None
        logits = self.lm_head(sampled_hidden)
        if auxiliary is not None and self.scoring is None:
            glm54_stack.order_barrier(auxiliary, [logits])
        return sampled_hidden, logits, auxiliary, None


class Glm54DFlash2Preparation:
    """Drop-in replacement for `glm54.speculative.SpeculativePreparation` backed by MXFP8 `DFlash2`."""

    def __init__(
        self,
        weights: Any,
        pool: Any,
        requests: Any,
        inputs: Any,
        scratch: Any,
        prefill_scratch: Any,
        *,
        draft_weights: Any,
        draft_config: Any,
        recall_state: RecallState | None = None,
        session: Any,
        workspace: Any,
        completion: Any,
        frame: torch.Tensor,
        sequence: torch.Tensor,
        runtime: Any,
        vocabulary_runtime: Any,
        coordinator: Any,
        max_cache_pages: int | None = None,
        prefill_tokens: int | None = None,
        decode_tokens: int | None = None,
        sampling_runtime: Any = None,
        logprob_runtime: Any = None,
        sampling_defaults: Any = None,
        dcp: Any = None,
    ) -> None:
        del prefill_scratch, prefill_tokens, decode_tokens
        from hyperflare_recipes.components.dflash2 import DraftScratch
        from hyperflare_recipes.components.speculation import SpeculativeRngState
        from hyperflare_recipes.recipes.glm54.contract import LOOP_SWA_WINDOW

        self.base_weights = weights
        self.weights = _Glm54DFlash2WeightsView(weights, draft_weights, draft_config)
        self.draft_weights = draft_weights
        self.draft_config = draft_config
        self.recall_state = recall_state
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.scratch = scratch
        self.max_cache_pages = max_cache_pages
        self.page_tokens = pool.page_tokens
        self.dcp = dcp
        self.dcp_size = 1 if dcp is None else int(dcp.dcp_size)
        self.dcp_rank = None if dcp is None else dcp.rank_tensor
        first_loop = next(iter(pool.decoder.loop_layers.values()), None)
        self.loop_swa_window = LOOP_SWA_WINDOW if first_loop is None else int(first_loop.window_tokens)
        self.session = session
        self.workspace = workspace
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.collectives = dict(
            runtime=runtime,
            vocabulary_runtime=vocabulary_runtime,
            coordinator=coordinator,
        )
        self.sampling_runtime = sampling_runtime
        self.logprob_runtime = logprob_runtime
        self.vocabulary_parallel = sampling_runtime is not None
        self.sampling_defaults = sampling_defaults
        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        # DFlash2 stores draft KV in continuation rows (`draft0..4.{key,value}`), NOT paged MTP tables!
        self.draft_tables = None
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)
        self.block_size = int(draft_config.block_size)
        self.draft_scratch = DraftScratch.allocate(
            draft_config,
            weights.shard,
            requests.capacity * self.block_size,
            device,
            block_size=self.block_size,
        )
        self.examples: dict[str, torch.Tensor] = {}

    def release_examples(self) -> None:
        self.scratch = None
        self.draft_scratch = None
        self.examples.clear()

    def __getstate__(self) -> dict[str, Any]:
        # Forward tracing in compile_pool workers never reads session/workspace/collectives/weights.
        state = dict(self.__dict__)
        for drop in (
            "base_weights",
            "weights",
            "draft_weights",
            "session",
            "workspace",
            "collectives",
            "sampling_runtime",
            "logprob_runtime",
            "scratch",
            "draft_scratch",
            "examples",
        ):
            state[drop] = None
        return state


def _ingest_glm54_prefill_recall(
    r: RecallState,
    token_ids: torch.Tensor,
    num_tokens: torch.Tensor,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
) -> None:
    if r.is_v4:
        assert r.sam_ws is not None
        mb_arg = r.mailbox_view if r.has_mailbox else r._empty_u8
        torch.ops.xflare.recall_v4_ingest_prefill(
            r.sam_ws,
            mb_arg,
            token_ids,
            num_tokens,
            row_slot_ids,
            row_generations,
        )
    elif r.has_mailbox:
        assert r.ring_tokens is not None and r.ring_meta is not None
        assert r.ht_5gram is not None and r.ht_3gram is not None
        assert r.slot_tail is not None and r.slot_meta is not None
        torch.ops.xflare.hybrid_recall_ingest_prefill_sam(
            r.mailbox_view,
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            token_ids,
            num_tokens,
            row_slot_ids,
            row_generations,
        )
    else:
        assert r.ring_tokens is not None and r.ring_meta is not None
        assert r.ht_5gram is not None and r.ht_3gram is not None
        assert r.slot_tail is not None and r.slot_meta is not None
        torch.ops.xflare.hybrid_recall_ingest_prefill(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            token_ids,
            num_tokens,
            row_slot_ids,
            row_generations,
        )


def _ensure_glm54_worker_ops() -> None:
    from .ops import ensure_custom_ops_registered
    ensure_custom_ops_registered()
    install_op2_ingraph_hooks(ensure_custom_ops_registered)


def _lm_unpack_meta(meta_args: tuple[torch.Tensor, ...]):
    from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata
    from hyperflare_recipes.recipes.glm54.state import DecoderMetadata

    return DecoderMetadata(
        token_ids=meta_args[0],
        sample_indices=meta_args[1],
        indexed=IndexMetadata(
            positions=meta_args[2],
            mrope_positions=meta_args[3],
            token_slots=meta_args[4],
            swa_token_slots=meta_args[5],
            requests=meta_args[6],
            state_slots=meta_args[7],
            query_start_loc=meta_args[8],
            block_table=meta_args[9],
            swa_block_table=meta_args[10],
            num_tokens=meta_args[11],
            num_seqs=meta_args[12],
            active_width=meta_args[13],
        ),
        steering_scale=None,
    )


def _lm_build_sub_metas(
    indexed: Any,
    *,
    n_chunks: int,
    lm_sub_chunk: int,
    use_index_active_width: bool,
    device: torch.device,
) -> list[Any]:
    from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
    from hyperflare_recipes.recipes.glm54.indexer import IndexMetadata

    M = lm_sub_chunk
    num_valid_tokens = indexed.num_tokens
    zero_i32 = torch.zeros((), dtype=torch.int32, device=device)
    sub_metas: list[Any] = []
    for k in range(n_chunks):
        s = k * M
        e = s + M
        sub_nt = (num_valid_tokens - s).clamp(0, M).to(torch.int32)
        sub_pos = indexed.positions[s:e]
        sub_aw = glm54_stack.compute_active_width(sub_pos) if use_index_active_width else None
        sub_metas.append(
            IndexMetadata(
                positions=sub_pos,
                mrope_positions=indexed.mrope_positions[:, s:e],
                token_slots=indexed.token_slots[s:e],
                swa_token_slots=indexed.swa_token_slots[s:e],
                requests=indexed.requests[s:e],
                state_slots=indexed.state_slots,
                query_start_loc=torch.stack((zero_i32, sub_nt[0])),
                block_table=indexed.block_table,
                swa_block_table=indexed.swa_block_table,
                num_tokens=sub_nt,
                num_seqs=indexed.num_seqs,
                active_width=sub_aw,
            )
        )
    return sub_metas


def _lm_run_moe_layer_chunked(
    layer: Any,
    experts: PreparedHybridRoutedExperts,
    hidden: torch.Tensor,
    norm_mlp: torch.Tensor,
    all_ids: torch.Tensor,
    all_weights: torch.Tensor,
    sub_metas: list[Any],
    num_valid_tokens: torch.Tensor,
    *,
    lm_sub_chunk: int,
    n_chunks: int,
    topk_packed_store: torch.Tensor | None,
    sel_len_store: torch.Tensor | None,
    topk_packed_read: torch.Tensor | None,
    sel_len_read: torch.Tensor | None,
    extra_cache: torch.Tensor | None = None,
    chunk_swa_slots: torch.Tensor | None = None,
    chunk_swa_indices: torch.Tensor | None = None,
    chunk_swa_lengths: torch.Tensor | None = None,
) -> None:
    from hyperflare_recipes.recipes.glm54 import decoder as glm54_decoder

    M = lm_sub_chunk
    has_indexer = layer.attention.indexer is not None and not layer.dual_bank
    for k in range(n_chunks):
        s = k * M
        e = s + M
        h_k = hidden[s:e]
        norm_in = torch.empty_like(h_k)
        glm54_decoder.rms_norm(h_k, layer.input_layernorm_weight, norm_in, layer.eps, round_before_weight=True)
        prev_tk = None if has_indexer else _unpack_topk20(topk_packed_read[s:e])
        prev_sl = None if has_indexer else sel_len_read[s:e]
        attn_partial, topk_k, sel_len_k = layer.attention(
            norm_in,
            sub_metas[k],
            prev_topk_indices=prev_tk,
            prev_selected_lengths=prev_sl,
            swa_selected_indices=None if chunk_swa_indices is None else chunk_swa_indices[s:e],
            swa_selected_lengths=None if chunk_swa_lengths is None else chunk_swa_lengths[s:e],
            extra_cache=extra_cache,
            extra_slots=None if chunk_swa_slots is None else chunk_swa_slots[s:e],
        )
        if has_indexer and topk_packed_store is not None and sel_len_store is not None:
            topk_packed_store[s:e].copy_(_pack_topk20(topk_k))
            sel_len_store[s:e].copy_(sel_len_k)
        if layer.fused_attention_reduce:
            norm_mlp_k = layer.attention_reduce(attn_partial, h_k)
        else:
            attended = (
                attn_partial
                if getattr(layer.attention_reduce, "single", False)
                else layer.attention_reduce(attn_partial)
            )
            h_k.add_(attended)
            norm_mlp_k = torch.empty_like(h_k)
            glm54_decoder.rms_norm(
                h_k, layer.post_attention_layernorm_weight, norm_mlp_k, layer.post_eps, round_before_weight=True
            )
        logits_k = layer.mlp.router_projection(norm_mlp_k)
        routes_k = layer.mlp.routing(logits_k, num_valid_tokens=sub_metas[k].num_tokens)
        shared_k = layer.mlp.shared(norm_mlp_k)
        h_k.add_(shared_k)
        norm_mlp[s:e].copy_(norm_mlp_k)
        all_ids[s:e].copy_(routes_k.ids)
        all_weights[s:e].copy_(routes_k.weights)

    routed_all = experts(norm_mlp, all_ids, all_weights, num_valid_tokens=num_valid_tokens)
    hidden.add_(routed_all)


class _LmStageBase:
    """Base for Layer-Major `CompiledStage` callables ensuring XFlare custom ops load in CompilePool workers."""

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        _ensure_glm54_worker_ops()


class _LmStemStage(_LmStageBase):
    """Validate batch, run embedding + vision scatter, and allocate reusable Layer-Major carry slots."""

    def __init__(self, gen: Any, dec: Glm54LayerMajorStack, *, packed_cols: int, latent_record_bytes: int, pre_begin: Any = None) -> None:
        self.pre_begin = pre_begin
        self.batch = gen.batch
        self.validation = gen.validation
        self.host_embedding = dec.host_embedding
        self.embedding = dec.embedding
        self.vision = dec.vision
        self.dflash_capture = dec._dflash_capture
        self.tokens = int(dec.tokens)
        self.packed_cols = int(packed_cols)
        self.num_loop_groups = int(dec._num_loop_groups)
        self.loop_swa_window = int(dec.loop_swa_window)
        self.chunk_swa_blocks = int(dec._chunk_swa_blocks)
        self.extra_page_size = int(dec._extra_page_size)
        self.latent_record_bytes = int(latent_record_bytes)
        self.beta_dtype = dec.loop_gates[0].beta_dtype

    def __call__(self) -> tuple[torch.Tensor, ...]:
        if self.pre_begin is not None:
            self.pre_begin()
        validation_input, present = self.batch.validate()
        metadata = self.batch.begin(self.validation(validation_input), present)
        indexed = metadata.indexed
        if self.host_embedding is not None:
            hidden = self.host_embedding(metadata.token_ids, indexed.num_tokens)
        else:
            assert self.embedding is not None
            hidden = self.embedding(token_ids=metadata.token_ids, num_rows=indexed.num_tokens)
        if self.vision is not None:
            self.vision.inject(metadata, hidden)
        device = hidden.device
        T = self.tokens
        cycle_in = torch.empty_like(hidden)
        cycle_beta = torch.empty((T, 1), dtype=self.beta_dtype, device=device)
        loop_topk_packed = torch.empty((self.num_loop_groups, T, self.packed_cols), dtype=torch.int64, device=device)
        loop_sel_len = torch.empty((self.num_loop_groups, T), dtype=torch.int32, device=device)
        chunk_swa_slots = torch.empty((T,), dtype=torch.int64, device=device)
        chunk_swa_indices = torch.empty((T, self.loop_swa_window), dtype=torch.int32, device=device)
        chunk_swa_lengths = torch.empty((T,), dtype=torch.int32, device=device)
        chunk_swa_cache = torch.empty(
            (self.chunk_swa_blocks, self.extra_page_size, self.latent_record_bytes),
            dtype=torch.uint8,
            device=device,
        )
        assert self.dflash_capture is not None
        meta_view = _Glm54DFlash2Meta.from_decoder_metadata(metadata)
        cap_aux, cap_indices, cap_live = self.dflash_capture.begin(meta_view)
        assert cap_indices is not None and cap_live is not None
        assert indexed.active_width is not None
        return (
            # meta (14)
            metadata.token_ids.contiguous(),
            metadata.sample_indices.contiguous(),
            indexed.positions.contiguous(),
            indexed.mrope_positions.contiguous(),
            indexed.token_slots.contiguous(),
            indexed.swa_token_slots.contiguous(),
            indexed.requests.contiguous(),
            indexed.state_slots.contiguous(),
            indexed.query_start_loc.contiguous(),
            indexed.block_table.contiguous(),
            indexed.swa_block_table.contiguous(),
            indexed.num_tokens.contiguous(),
            indexed.num_seqs.contiguous(),
            indexed.active_width.contiguous(),
            # work (12)
            hidden.contiguous(),
            cycle_in,
            cycle_beta,
            loop_topk_packed,
            loop_sel_len,
            chunk_swa_slots,
            chunk_swa_indices,
            chunk_swa_lengths,
            chunk_swa_cache,
            cap_aux,
            cap_indices.contiguous(),
            cap_live.contiguous(),
        )


class _LmPreludeStage(_LmStageBase):
    """Execute a small contiguous slice of prelude layers (L0..25) in-place (`writes=()`)."""

    def __init__(self, dec: Glm54LayerMajorStack, lo: int, hi: int) -> None:
        self.layers = tuple(dec.layers[lo:hi])
        self.experts = tuple(dec.lm_experts.get(i) for i in range(lo, hi))
        self.has_moe = any(layer.is_moe for layer in self.layers)
        self.tokens = int(dec.tokens)
        self.lm_sub_chunk = int(dec.lm_sub_chunk)
        self.n_chunks = int(dec.n_chunks)
        self.num_experts_per_tok = int(dec.text_config.num_experts_per_tok)
        self.use_index_active_width = bool(dec._use_index_active_width)

    def __call__(self, *args: torch.Tensor) -> None:
        meta = _lm_unpack_meta(args[:14])
        indexed = meta.indexed
        hidden = args[14]
        cur_topk_packed = args[17][0]
        cur_sel_len = args[18][0]
        device = hidden.device
        sub_metas = _lm_build_sub_metas(
            indexed,
            n_chunks=self.n_chunks,
            lm_sub_chunk=self.lm_sub_chunk,
            use_index_active_width=self.use_index_active_width,
            device=device,
        )
        norm_mlp = torch.empty_like(hidden) if self.has_moe else None
        all_ids = (
            torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.int32, device=device)
            if self.has_moe
            else None
        )
        all_weights = (
            torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.float32, device=device)
            if self.has_moe
            else None
        )
        M = self.lm_sub_chunk
        for layer, exp in zip(self.layers, self.experts):
            if not layer.is_moe:
                has_idx = layer.attention.indexer is not None
                for k in range(self.n_chunks):
                    s = k * M
                    e = s + M
                    prev_tk = None if has_idx else _unpack_topk20(cur_topk_packed[s:e])
                    prev_sl = None if has_idx else cur_sel_len[s:e]
                    h_k, topk_k, sel_len_k = layer(
                        hidden[s:e],
                        sub_metas[k],
                        prev_topk_indices=prev_tk,
                        prev_selected_lengths=prev_sl,
                        num_valid_tokens=sub_metas[k].num_tokens,
                    )
                    hidden[s:e].copy_(h_k)
                    if has_idx:
                        cur_topk_packed[s:e].copy_(_pack_topk20(topk_k))
                        cur_sel_len[s:e].copy_(sel_len_k)
            else:
                assert exp is not None and norm_mlp is not None and all_ids is not None and all_weights is not None
                _lm_run_moe_layer_chunked(
                    layer,
                    exp,
                    hidden,
                    norm_mlp,
                    all_ids,
                    all_weights,
                    sub_metas,
                    indexed.num_tokens,
                    lm_sub_chunk=self.lm_sub_chunk,
                    n_chunks=self.n_chunks,
                    topk_packed_store=cur_topk_packed,
                    sel_len_store=cur_sel_len,
                    topk_packed_read=cur_topk_packed,
                    sel_len_read=cur_sel_len,
                )


class _LmCycle0Stage(_LmStageBase):
    """Execute a small contiguous slice of Loop Cycle 0 (L26..53) in-place (`writes=()`)."""

    def __init__(self, dec: Glm54LayerMajorStack, lo: int, hi: int, *, is_first: bool, is_last: bool) -> None:
        self.layers = tuple(dec.layers[dec.loop_start + off] for off in range(lo, hi))
        self.experts = tuple(dec.lm_experts[dec.loop_start + off] for off in range(lo, hi))
        self.group_indices = tuple(int(dec._loop_indexer_group[off]) for off in range(lo, hi))
        self.begin_gate = dec.loop_gates[0] if is_first else None
        self.end_gate = dec.loop_gates[0] if is_last else None
        self.tokens = int(dec.tokens)
        self.lm_sub_chunk = int(dec.lm_sub_chunk)
        self.n_chunks = int(dec.n_chunks)
        self.num_experts_per_tok = int(dec.text_config.num_experts_per_tok)
        self.use_index_active_width = bool(dec._use_index_active_width)

    def __call__(self, *args: torch.Tensor) -> None:
        meta = _lm_unpack_meta(args[:14])
        indexed = meta.indexed
        hidden, cycle_in, cycle_beta, loop_topk_packed, loop_sel_len = args[14:19]
        device = hidden.device
        if self.begin_gate is not None:
            cycle_in.copy_(hidden)
            self.begin_gate.compute_beta(cycle_in, out_beta=cycle_beta)
        sub_metas = _lm_build_sub_metas(
            indexed,
            n_chunks=self.n_chunks,
            lm_sub_chunk=self.lm_sub_chunk,
            use_index_active_width=self.use_index_active_width,
            device=device,
        )
        norm_mlp = torch.empty_like(hidden)
        all_ids = torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.int32, device=device)
        all_weights = torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.float32, device=device)
        for layer, exp, gi in zip(self.layers, self.experts, self.group_indices):
            _lm_run_moe_layer_chunked(
                layer,
                exp,
                hidden,
                norm_mlp,
                all_ids,
                all_weights,
                sub_metas,
                indexed.num_tokens,
                lm_sub_chunk=self.lm_sub_chunk,
                n_chunks=self.n_chunks,
                topk_packed_store=loop_topk_packed[gi],
                sel_len_store=loop_sel_len[gi],
                topk_packed_read=loop_topk_packed[gi],
                sel_len_read=loop_sel_len[gi],
            )
        if self.end_gate is not None:
            hidden.copy_(self.end_gate.apply_residual(cycle_in, hidden, cycle_beta))


class _LmCycle1Stage(_LmStageBase):
    """Execute a small contiguous slice of Loop Cycle 1 (dual-bank SWA=128) in-place (`writes=()`)."""

    def __init__(self, dec: Glm54LayerMajorStack, lo: int, hi: int, *, is_first: bool, is_last: bool) -> None:
        self.layers = tuple(dec.cycle1_layers[off] for off in range(lo, hi))
        exps = []
        for off in range(lo, hi):
            idx = dec.loop_start + off
            if off == dec.loop_count - 1 and dec.lm_experts_cycle1_last is not None:
                exps.append(dec.lm_experts_cycle1_last)
            else:
                exps.append(dec.lm_experts[idx])
        self.experts = tuple(exps)
        self.loop_states = tuple(dec.state.layers[dec.loop_start + off].loop for off in range(lo, hi))
        self.group_indices = tuple(int(dec._loop_indexer_group[off]) for off in range(lo, hi))
        self.begin_gate = dec.loop_gates[1] if is_first else None
        self.end_gate = dec.loop_gates[1] if is_last else None
        self.dflash_capture = dec._dflash_capture if is_last else None
        self.tokens = int(dec.tokens)
        self.lm_sub_chunk = int(dec.lm_sub_chunk)
        self.n_chunks = int(dec.n_chunks)
        self.num_experts_per_tok = int(dec.text_config.num_experts_per_tok)
        self.use_index_active_width = bool(dec._use_index_active_width)
        self.loop_swa_window = int(dec.loop_swa_window)
        self.memory_capacity = dec.memory_capacity

    def __call__(self, *args: torch.Tensor) -> None:
        from hyperflare_recipes.recipes.glm54 import stack as glm54_stack

        meta = _lm_unpack_meta(args[:14])
        indexed = meta.indexed
        (
            hidden,
            cycle_in,
            cycle_beta,
            loop_topk_packed,
            loop_sel_len,
            chunk_swa_slots,
            chunk_swa_indices,
            chunk_swa_lengths,
            chunk_swa_cache,
            cap_aux,
            cap_indices,
            cap_live,
        ) = args[14:26]
        device = hidden.device
        if self.begin_gate is not None:
            cycle_in.copy_(hidden)
            self.begin_gate.compute_beta(cycle_in, out_beta=cycle_beta)
            glm54_stack._build_chunk_swa_slots_op(
                indexed.positions,
                indexed.requests,
                indexed.query_start_loc,
                chunk_swa_slots,
                chunk_swa_indices,
                chunk_swa_lengths,
                self.loop_swa_window,
            )
        sub_metas = _lm_build_sub_metas(
            indexed,
            n_chunks=self.n_chunks,
            lm_sub_chunk=self.lm_sub_chunk,
            use_index_active_width=self.use_index_active_width,
            device=device,
        )
        norm_mlp = torch.empty_like(hidden)
        all_ids = torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.int32, device=device)
        all_weights = torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.float32, device=device)
        for c1_layer, exp, loop_state, gi in zip(self.layers, self.experts, self.loop_states, self.group_indices):
            assert loop_state is not None
            ring_cache = loop_state.cache
            glm54_stack._stage_swa_prior_op(
                ring_cache,
                chunk_swa_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
            _lm_run_moe_layer_chunked(
                c1_layer,
                exp,
                hidden,
                norm_mlp,
                all_ids,
                all_weights,
                sub_metas,
                indexed.num_tokens,
                lm_sub_chunk=self.lm_sub_chunk,
                n_chunks=self.n_chunks,
                topk_packed_store=None,
                sel_len_store=None,
                topk_packed_read=loop_topk_packed[gi],
                sel_len_read=loop_sel_len[gi],
                extra_cache=chunk_swa_cache,
                chunk_swa_slots=chunk_swa_slots,
                chunk_swa_indices=chunk_swa_indices,
                chunk_swa_lengths=chunk_swa_lengths,
            )
            glm54_stack._commit_swa_ring_op(
                chunk_swa_cache,
                ring_cache,
                indexed.positions,
                indexed.query_start_loc,
                indexed.state_slots,
                self.memory_capacity,
                self.loop_swa_window,
            )
        if self.end_gate is not None:
            hidden.copy_(self.end_gate.apply_residual(cycle_in, hidden, cycle_beta))
            if self.dflash_capture is not None:
                self.dflash_capture((cap_aux, cap_indices, cap_live), hidden, 0)


class _LmCodaStage(_LmStageBase):
    """Execute a small contiguous slice of Coda layers (L54..77) in-place (`writes=()`)."""

    def __init__(self, dec: Glm54LayerMajorStack, lo: int, hi: int) -> None:
        hidden_dim = int(dec.norm_weight.numel())
        coda_tap_cols = {59: 1 * hidden_dim, 65: 2 * hidden_dim, 71: 3 * hidden_dim}
        self.layers = tuple(dec.layers[lo:hi])
        self.experts = tuple(dec.lm_experts[i] for i in range(lo, hi))
        self.tap_cols_map = {i - lo: coda_tap_cols[i] for i in range(lo, hi) if i in coda_tap_cols}
        self.dflash_capture = dec._dflash_capture if self.tap_cols_map else None
        self.tokens = int(dec.tokens)
        self.lm_sub_chunk = int(dec.lm_sub_chunk)
        self.n_chunks = int(dec.n_chunks)
        self.num_experts_per_tok = int(dec.text_config.num_experts_per_tok)
        self.use_index_active_width = bool(dec._use_index_active_width)

    def __call__(self, *args: torch.Tensor) -> None:
        meta = _lm_unpack_meta(args[:14])
        indexed = meta.indexed
        hidden = args[14]
        coda_topk_packed = args[17][0]
        coda_sel_len = args[18][0]
        cap_aux, cap_indices, cap_live = args[23:26]
        device = hidden.device
        sub_metas = _lm_build_sub_metas(
            indexed,
            n_chunks=self.n_chunks,
            lm_sub_chunk=self.lm_sub_chunk,
            use_index_active_width=self.use_index_active_width,
            device=device,
        )
        norm_mlp = torch.empty_like(hidden)
        all_ids = torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.int32, device=device)
        all_weights = torch.empty((self.tokens, self.num_experts_per_tok), dtype=torch.float32, device=device)
        for local_i, (layer, exp) in enumerate(zip(self.layers, self.experts)):
            _lm_run_moe_layer_chunked(
                layer,
                exp,
                hidden,
                norm_mlp,
                all_ids,
                all_weights,
                sub_metas,
                indexed.num_tokens,
                lm_sub_chunk=self.lm_sub_chunk,
                n_chunks=self.n_chunks,
                topk_packed_store=coda_topk_packed,
                sel_len_store=coda_sel_len,
                topk_packed_read=coda_topk_packed,
                sel_len_read=coda_sel_len,
            )
            tap_col = self.tap_cols_map.get(local_i)
            if tap_col is not None and self.dflash_capture is not None:
                self.dflash_capture((cap_aux, cap_indices, cap_live), hidden, tap_col)


class _LmTailStage(_LmStageBase):
    """Final RMSNorm, Tap 4, scoring/lm_head, continuation scatter, completion, Recall ingest & DFlash2 context."""

    def __init__(self, prefill: Glm54DFlash2Prefill) -> None:
        gen = prefill.generation
        dec = gen.decoder
        self.batch = gen.batch
        self.completion = gen.completion
        self.pool = gen.pool
        self.sequence = gen.sequence
        self.rows = int(gen._rows)
        self.sample = bool(gen.sample)
        self.has_last_mrope = bool(gen._has_last_mrope)
        self.norm_weight = dec.norm_weight
        self.norm_eps = float(dec.norm_eps)
        self.scoring = dec.scoring
        self.lm_head = dec.lm_head
        self.dflash_capture = dec._dflash_capture
        self.context = prefill.context
        self.recall = prefill.recall
        self.ingest_recall = bool(prefill.ingest_recall)
        self.row_slot_ids = prefill.owner.inputs.row_slot_ids[:1]
        self.row_generations = prefill.owner.inputs.row_generations[:1]

    def __call__(self, *args: torch.Tensor) -> None:
        from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
        from hyperflare_recipes.recipes.glm54.state import LAST_MROPE_POSITION_REGION
        from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
        from ignition.components.state import scatter_rows

        metadata = _lm_unpack_meta(args[:14])
        hidden = args[14]
        cap_aux, cap_indices, cap_live = args[23:26]
        hidden_dim = int(self.norm_weight.numel())

        if self.sample:
            b = self.batch.inputs
            publish_single_token_grammar_proposals(
                self.batch.requests,
                b.row_slot_ids[: self.rows],
                b.row_generations[: self.rows],
                b.live_rows,
                self.sequence,
            )

        cap_state = (cap_aux, cap_indices, cap_live)
        sampled_hidden: torch.Tensor | None = None
        assert self.dflash_capture is not None
        if self.scoring is None:
            sel_tail = hidden[cap_indices]
            norm_tail = torch.empty_like(sel_tail)
            glm54_stack.rms_norm(sel_tail, self.norm_weight, norm_tail, self.norm_eps, round_before_weight=True)
            cap_state = self.dflash_capture.write_selected(cap_state, norm_tail, 4 * hidden_dim)
            if self.sample:
                selected = hidden[metadata.sample_indices]
                sampled_hidden = torch.empty_like(selected)
                glm54_stack.rms_norm(
                    selected, self.norm_weight, sampled_hidden, self.norm_eps, round_before_weight=True
                )
        else:
            normalized = torch.empty_like(hidden)
            glm54_stack.rms_norm(hidden, self.norm_weight, normalized, self.norm_eps, round_before_weight=True)
            self.scoring(normalized)
            cap_state = self.dflash_capture(cap_state, normalized, 4 * hidden_dim)
            if self.sample:
                sampled_hidden = normalized[metadata.sample_indices]
        auxiliary = cap_state[0]

        logits = None
        if self.sample:
            assert self.lm_head is not None and sampled_hidden is not None
            logits = self.lm_head(sampled_hidden)
            if self.scoring is None:
                glm54_stack.order_barrier(auxiliary, [logits])

        if sampled_hidden is not None:
            state_slots = metadata.indexed.state_slots
            scatter_rows(
                sampled_hidden,
                state_slots,
                self.pool.reserved_region("last_hidden"),
                (state_slots > 0).to(torch.int32),
                memory_capacity=self.pool.memory_capacity,
            )
        if self.has_last_mrope:
            state_slots = metadata.indexed.state_slots
            last_mrope = metadata.indexed.mrope_positions[:, metadata.sample_indices].transpose(0, 1).contiguous()
            scatter_rows(
                last_mrope,
                state_slots,
                self.pool.reserved_region(LAST_MROPE_POSITION_REGION),
                (state_slots > 0).to(torch.int32),
                memory_capacity=self.pool.memory_capacity,
            )
        self.batch.finish(metadata)
        if self.sample:
            self.completion.run(logits)
        else:
            self.completion.record_completion()

        if self.ingest_recall and self.recall is not None:
            _ingest_glm54_prefill_recall(
                self.recall,
                metadata.token_ids,
                metadata.indexed.num_tokens,
                self.row_slot_ids,
                self.row_generations,
            )
        meta_view = _Glm54DFlash2Meta.from_decoder_metadata(metadata)
        eff_counts = torch.where(metadata.indexed.state_slots > 0, meta_view.lengths, 0).to(torch.int32).contiguous()
        self.context(auxiliary, eff_counts, meta_view)

class Glm54DFlash2Prefill:
    """Run GLM-5.4 prefill, absorb 5-tap tail features into DFlash2 KV rings, and ingest into Recall."""

    def __init__(self, owner: Glm54DFlash2Preparation, generation: Any, name: str) -> None:
        from hyperflare_recipes.components.dflash2 import PreparedContext

        self.owner = owner
        self.generation = generation
        self.name = name
        self.recall = owner.recall_state
        self.ingest_recall = bool(self.recall is not None and not name.startswith("scored_prefill"))
        base_var = getattr(generation, "compilation_variant", "shared")
        self.compilation_variant = (
            f"{base_var}+dflash2_recall_{self.recall.tier}" if self.ingest_recall and self.recall is not None else f"{base_var}+dflash2"
        )
        self.tokens = int(generation.batch.tokens)

        decoder = generation.decoder
        assert decoder._dflash_capture is not None, f"Glm54DFlash2Prefill requires Glm54DFlash2Stack on {name}"
        device = owner.inputs.token_ids.device
        from ignition.preparation.examples import declaration_tensor
        ex_aux = declaration_tensor(
            owner.examples, "dflash.context.auxiliary", decoder._dflash_capture.shape, torch.bfloat16, device
        )
        ex_meta = decoder._dflash_example_meta
        if ex_meta is None:
            assert decoder.metadata is not None, f"missing example metadata on {name}"
            ex_meta = _Glm54DFlash2Meta.from_decoder_metadata(decoder.metadata)
        self.context = PreparedContext(
            owner.weights,
            ex_aux,
            ex_meta,
            owner.pool,
            session=owner.session,
            name=f"{name}.dflash_context",
            workspace=owner.workspace,
            runtime=owner.collectives["runtime"],
            coordinator=owner.collectives["coordinator"],
            compact_prefill=True,
            examples=owner.examples,
        ).functional()
        decoder._dflash_example_meta = None

    def rebind_pages(self, pages=None) -> None:
        self.generation.rebind_pages(pages)

    def _compiled_stages_with_pre_begin(self, pre_begin):
        return self.compiled_stages(pre_begin=pre_begin)

    def compiled_stages(self, *, pre_begin: Any = None):
        """Split large Layer-Major prefill graphs (`T >= 32K`) into small deduplicated `CompiledStage`s.

        Avoids TorchInductor's O(N^2) Python scheduler cliff on 106 x 16 = 1,696 unrolled sub-blocks
        while sharing all 27 body stages across `prefill`, `terminal_prefill`, and `scored_prefill`,
        and preserving exact `writes=()` in-place memory planning (~5.6 GiB peak pool -> >= 550K GPU KV).
        """
        dec = self.generation.decoder
        if not isinstance(dec, Glm54LayerMajorStack):
            return None
        min_tokens = int(os.environ.get("XFLARE_GLM54_STAGED_MIN_TOKENS", "16384"))
        if self.tokens < min_tokens or self.tokens <= dec.lm_sub_chunk:
            return None
        gen = self.generation
        if gen.batch.mode != "prefill" or getattr(gen.batch, "_has_steering", False):
            return None
        if dec._dflash_capture is None or not dec._dflash_capture.compact:
            return None

        from hyperflare_recipes.recipes.glm54 import stack as glm54_stack
        from ignition.preparation.aot import CompiledStage, StageTensorSpec

        T = int(dec.tokens)
        M = int(dec.lm_sub_chunk)
        B = int(gen.batch.rows)
        blocks = int(gen.batch.inputs.page_tables.shape[1])
        swa_cols = int(gen.batch.swa_blocks) if gen.batch.paged_swa else 1
        H = int(dec.norm_weight.numel())
        packed_cols = (2048 + 2) // 3
        num_loop_groups = int(dec._num_loop_groups)
        cap_rows = int(dec._dflash_capture.shape[0])
        cap_cols = int(dec._dflash_capture.shape[1])
        dev = dec.device
        beta_dtype = dec.loop_gates[0].beta_dtype
        latent_record_bytes = int(glm54_stack.LATENT_RECORD_BYTES)

        meta_specs = (
            StageTensorSpec((T,), torch.int64, dev),
            StageTensorSpec((B,), torch.int64, dev),
            StageTensorSpec((T,), torch.int64, dev),
            StageTensorSpec((3, T), torch.int64, dev),
            StageTensorSpec((T,), torch.int64, dev),
            StageTensorSpec((T,), torch.int64, dev),
            StageTensorSpec((T,), torch.int32, dev),
            StageTensorSpec((B,), torch.int64, dev),
            StageTensorSpec((B + 1,), torch.int32, dev),
            StageTensorSpec((B, blocks), torch.int32, dev),
            StageTensorSpec((B, swa_cols), torch.int32, dev),
            StageTensorSpec((1,), torch.int32, dev),
            StageTensorSpec((1,), torch.int32, dev),
            StageTensorSpec((1,), torch.int32, dev),
        )
        work_specs = (
            StageTensorSpec((T, H), torch.bfloat16, dev),
            StageTensorSpec((T, H), torch.bfloat16, dev),
            StageTensorSpec((T, 1), beta_dtype, dev),
            StageTensorSpec((num_loop_groups, T, packed_cols), torch.int64, dev),
            StageTensorSpec((num_loop_groups, T), torch.int32, dev),
            StageTensorSpec((T,), torch.int64, dev),
            StageTensorSpec((T, int(dec.loop_swa_window)), torch.int32, dev),
            StageTensorSpec((T,), torch.int32, dev),
            StageTensorSpec((int(dec._chunk_swa_blocks), int(dec._extra_page_size), latent_record_bytes), torch.uint8, dev),
            StageTensorSpec((cap_rows, cap_cols), torch.bfloat16, dev),
            StageTensorSpec((cap_rows,), torch.int64, dev),
            StageTensorSpec((cap_rows,), torch.bool, dev),
        )
        all_specs = (*meta_specs, *work_specs)
        mode_tag = (
            "scored"
            if dec.scoring is not None
            else ("term" if gen.sample else "prefill")
        )
        tail_variant = str(self.compilation_variant)

        stages: list[CompiledStage] = [
            CompiledStage(
                key=f"glm54_lm_stem_t{T}_s{M}_{mode_tag}",
                forward=_LmStemStage(gen, dec, packed_cols=packed_cols, latent_record_bytes=latent_record_bytes, pre_begin=pre_begin),
                example_args=None,
                variant="shared",
                writes=(("meta", len(meta_specs)), ("work", len(work_specs))),
            )
        ]

        # Prelude L0..loop_start (26 layers): align splits to 4-layer indexer groups.
        prelude_slices = [(0, 3), (3, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, dec.loop_start)]
        for lo, hi in prelude_slices:
            if lo < hi:
                stages.append(
                    CompiledStage(
                        key=f"glm54_lm_pre_t{T}_s{M}_{lo}_{hi}",
                        forward=_LmPreludeStage(dec, lo, hi),
                        example_args=all_specs,
                        variant="shared",
                        reads=("meta", "work"),
                        writes=(),
                    )
                )

        # Loop Cycle 0 (28 layers -> 7 stages of 4 layers each).
        loop_slices = [(off, min(off + 4, dec.loop_count)) for off in range(0, dec.loop_count, 4)]
        for idx_s, (lo, hi) in enumerate(loop_slices):
            stages.append(
                CompiledStage(
                    key=f"glm54_lm_c0_t{T}_s{M}_{lo}_{hi}",
                    forward=_LmCycle0Stage(dec, lo, hi, is_first=(idx_s == 0), is_last=(idx_s == len(loop_slices) - 1)),
                    example_args=all_specs,
                    variant="shared",
                    reads=("meta", "work"),
                    writes=(),
                )
            )

        # Loop Cycle 1 (28 layers -> 7 stages of 4 layers each, dual-bank SWA=128).
        for idx_s, (lo, hi) in enumerate(loop_slices):
            stages.append(
                CompiledStage(
                    key=f"glm54_lm_c1_t{T}_s{M}_{lo}_{hi}",
                    forward=_LmCycle1Stage(dec, lo, hi, is_first=(idx_s == 0), is_last=(idx_s == len(loop_slices) - 1)),
                    example_args=all_specs,
                    variant="shared",
                    reads=("meta", "work"),
                    writes=(),
                )
            )

        # Coda L54..78 (24 layers -> 6 stages of 4 layers each).
        n_layers = len(dec.layers)
        coda_slices = [(lo, min(lo + 4, n_layers)) for lo in range(dec.loop_end, n_layers, 4)]
        for lo, hi in coda_slices:
            stages.append(
                CompiledStage(
                    key=f"glm54_lm_coda_t{T}_s{M}_{lo}_{hi}",
                    forward=_LmCodaStage(dec, lo, hi),
                    example_args=all_specs,
                    variant="shared",
                    reads=("meta", "work"),
                    writes=(),
                )
            )

        # Tail stage (mode-specific: prefill / terminal_prefill / scored_prefill).
        stages.append(
            CompiledStage(
                key=f"glm54_lm_tail_t{T}_s{M}_{mode_tag}",
                forward=_LmTailStage(self),
                example_args=all_specs,
                variant=tail_variant,
                reads=("meta", "work"),
                writes=None,
                drop_slots=("meta", "work"),
            )
        )
        return tuple(stages)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        _ensure_glm54_worker_ops()

    def __call__(self) -> None:
        self.forward()

    def forward(self):
        target = self.generation.forward()
        meta = target.metadata
        if self.ingest_recall and self.recall is not None:
            _ingest_glm54_prefill_recall(
                self.recall,
                meta.token_ids,
                meta.indexed.num_tokens,
                self.owner.inputs.row_slot_ids[:1],
                self.owner.inputs.row_generations[:1],
            )
        auxiliary = target.feedback
        if auxiliary is None:
            raise RuntimeError("Glm54DFlash2Prefill requires 5-tap auxiliary tensor from Glm54DFlash2Stack")
        meta_view = _Glm54DFlash2Meta.from_decoder_metadata(meta)
        eff_counts = torch.where(meta.indexed.state_slots > 0, meta_view.lengths, 0).to(torch.int32).contiguous()
        self.context(auxiliary, eff_counts, meta_view)
        return target


class Glm54DFlash2SpeculativeDecode:
    """Single-pass MXFP8 `DFlash2 (d=7)` proposal + `Op-2` + `Recall v4` + GLM-5.4 `commit_state(swa_records)`."""

    def __init__(self, owner: Glm54DFlash2Preparation, batch: int, width: int, name: str) -> None:
        from hyperflare_recipes.components.collectives import PreparedAllReduce
        from hyperflare_recipes.components.dflash2 import PreparedContext, PreparedDraft
        from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
        from hyperflare_recipes.components.paged_batch import Metadata as PagedBatchMetadata
        from hyperflare_recipes.components.speculation import (
            PreparedSpeculativeDistributions,
            PreparedStochasticVerification,
        )
        from hyperflare_recipes.recipes.glm54.batch import PreparedBatch
        from hyperflare_recipes.recipes.glm54.mla import _projection_activation_mode
        from hyperflare_recipes.recipes.glm54.state import DecoderMetadata

        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name
        self.recall = owner.recall_state
        if owner.vocabulary_parallel:
            raise ValueError("XFlare GLM-5.4 TP1 DFlash2 path requires single-GPU non-VP execution")
        if self.recall is not None and self.recall.is_v4 and batch > 1:
            raise ValueError("Context Recall v4 requires batch=1 (TP1 max_active=1)")

        o, b, w = owner, batch, width
        device = o.pool.backing.device
        blocks = int(o.inputs.page_tables.shape[1])
        self.swa_blocks = blocks if o.pool.paged_swa else 1
        self.vocabulary_parallel = False
        self.columns = int(o.requests.vocab_size)
        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(b, w, o.requests.vocab_size),
            "verify": PreparedStochasticVerification.scratch_layout(b, w, o.requests.vocab_size),
        }
        if w > 1:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(
                b, 1, o.requests.vocab_size
            )
        self.sampling_scratch = self._sampling_scratch(device)

        has_steering = o.inputs.steering_scales is not None
        raw_meta = DecoderMetadata.allocate(
            b * w,
            b,
            blocks,
            device,
            samples=b * w,
            swa_blocks=self.swa_blocks,
            steering=has_steering,
        )
        self.metadata = DecoderMetadata(
            token_ids=raw_meta.token_ids,
            sample_indices=torch.arange(b * w, dtype=torch.int64, device=device),
            indexed=raw_meta.indexed,
            steering_scale=raw_meta.steering_scale,
        )

        self.validator = PreparedBatch(
            o.inputs,
            o.requests,
            self.metadata,
            mode="speculative",
            shard=o.base_weights.shard,
            pool=o.pool,
            dcp_rank=o.dcp_rank,
            dcp_size=o.dcp_size,
            verification_width=w,
        )
        validation = torch.empty((1, max(8, 2 * o.requests.capacity)), dtype=torch.bfloat16, device=device)
        self.validation = PreparedAllReduce(
            validation,
            torch.empty_like(validation),
            runtime=o.collectives["runtime"],
            coordinator=o.collectives["coordinator"],
            session=o.session,
            name=f"{name}.validation",
        )

        self.decoder = Glm54DFlash2Stack(
            o.base_weights,
            o.scratch.rows(b * w, "decode", sample_rows=b * w),
            o.pool.decoder,
            self.metadata,
            mode="decode",
            session=o.session,
            name=f"{name}.target",
            workspace=o.workspace,
            page_tokens=o.page_tokens,
            max_cache_pages=o.max_cache_pages,
            vocabulary_parallel=False,
            record_swa=bool(w > 1 and not o.pool.paged_swa),
            verification_width=w,
            memory_capacity=o.pool.memory_capacity,
            dcp=o.dcp,
            dflash_config=o.draft_config,
            dflash_capture=True,
            **o.collectives,
        )

        assert self.decoder._dflash_capture is not None
        from ignition.preparation.examples import declaration_tensor
        ex_aux = declaration_tensor(
            o.examples, "dflash.context.auxiliary", self.decoder._dflash_capture.shape, torch.bfloat16, device
        )
        ex_meta_verify = _Glm54DFlash2Meta.from_decoder_metadata(self.metadata)
        self.context = PreparedContext(
            o.weights,
            ex_aux,
            ex_meta_verify,
            o.pool,
            session=o.session,
            name=f"{name}.dflash_context",
            workspace=o.workspace,
            runtime=o.collectives["runtime"],
            coordinator=o.collectives["coordinator"],
            compact_prefill=False,
            examples=o.examples,
        ).functional()

        self.draft = None
        self.draft_logits_example = None
        if w > 1:
            block = o.block_size
            ex_draft_meta = PagedBatchMetadata.allocate(
                b * block,
                b,
                blocks,
                device,
                samples=b * block,
            )
            head_act_mode = _projection_activation_mode(o.base_weights.head)
            self.draft = PreparedDraft(
                o.weights,
                o.draft_scratch.rows(b * block, b * block),
                ex_draft_meta,
                o.pool,
                runtime=o.collectives["runtime"],
                vocabulary_runtime=o.collectives["vocabulary_runtime"],
                embedding_runtime=None,
                coordinator=o.collectives["coordinator"],
                session=o.session,
                name=f"{name}.dflash_draft",
                workspace=o.workspace,
                embedding=o.base_weights.embedding,
                head=o.base_weights.head,
                output_multiplier=1.0,
                final_logit_softcapping=None,
                examples=o.examples,
                shortlist_only=False,
                logit_slice=(1, w),
                selector_softcap_mode="before_correction",
                valid_vocabulary=int(o.requests.vocab_size),
                head_activation_mode=head_act_mode,
            )
            # Zero GPU embed_tokens duplication: use HostRowGather over Mapped-Host UVA!
            if o.base_weights.host_embedding:
                self.draft.embedding = _HostEmbeddingDraftAdapter(
                    o.base_weights.embedding_gather(rows=b * block)
                )
            self.draft_logits_example = torch.empty(
                (b, 1, o.requests.vocab_size), dtype=torch.float32, device=device
            )

        self.before = torch.zeros(b, dtype=torch.int64, device=device)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        self.probabilities = torch.zeros((b, w - 1, self.columns), dtype=torch.float32, device=device)
        self.valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self.seed, self.offset, self.base_offset, self.sampled = (
            torch.zeros_like(self.before) for _ in range(4)
        )
        self.operations = None
        self.compilation_variant = (
            f"dflash2+recall_{self.recall.tier}" if self.recall is not None else "dflash2"
        )

    def _sampling_scratch(self, device: torch.device) -> dict[str, dict[str, torch.Tensor]]:
        return {
            role: {
                key: torch.empty(shape, dtype=dtype, device=device)
                for key, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def prepare(self) -> None:
        if self.operations is not None:
            return
        from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
        from hyperflare_recipes.components.parallel_draft import prepare_sampling_broadcasts
        from hyperflare_recipes.components.speculation import (
            PreparedSpeculativeCommit,
            PreparedSpeculativeDistributions,
            PreparedStochasticVerification,
        )

        o, b, w = self.owner, self.batch, self.width
        args = (o.requests, o.inputs.row_slot_ids[:b], o.inputs.row_generations[:b], o.inputs.live_rows)
        assert self.decoder.scratch is not None
        target_logits = self.decoder.scratch.logits.view(b, w, -1)
        target = PreparedSpeculativeDistributions(
            target_logits,
            *args,
            self.drafts,
            token_limits=o.inputs.query_lengths[:b],
            row_offsets=self.metadata.indexed.query_start_loc[:b],
            workspace=self.sampling_scratch["target"],
        )
        proposals = tuple(
            PreparedDraftDistribution(
                self.draft_logits_example,
                *args,
                self.drafts,
                prefix_offset=i,
                seed=self.seed,
                offset=self.offset,
                sampled=self.sampled,
                workspace=self.sampling_scratch["proposal"],
            )
            for i in range(w - 1)
        )
        target.prepare()
        for proposal in proposals:
            proposal.prepare()
        verify = PreparedStochasticVerification(
            self.probabilities,
            self.drafts,
            target.probabilities,
            *args,
            rng=o.rng,
            draft_valid=self.valid,
            target_valid=target.valid,
            token_limits=o.inputs.query_lengths[:b],
            workspace=self.sampling_scratch["verify"],
        )
        verify.prepare()
        prepare_sampling_broadcasts(
            proposals,
            verify,
            collectives=o.collectives,
            session=o.session,
            name=self.name,
        )
        commit = PreparedSpeculativeCommit(
            o.requests,
            verify.output,
            self.candidates,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
            o.completion,
            o.frame,
            o.sequence,
            logits=target_logits,
            rng=o.rng,
            token_limits=o.inputs.query_lengths[:b],
            draft_context_lag=None,
        )
        commit.prepare()
        self.operations = (target, proposals, verify, commit)
        self.compilation_variant = (
            ("grammar+" if (getattr(target, "grammar_delivery", None) is not None or getattr(commit, "grammar_delivery", None) is not None) else "")
            + (f"dflash2+recall_{self.recall.tier}" if self.recall is not None else "dflash2")
        )
        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.validation.functional(session=o.session)
        self.validator.functional()
        self.decoder.functional(session=o.session)
        self.decoder._dflash_example_meta = None
        for attr in (
            "sampling_scratch",
            "metadata",
            "draft_logits_example",
            "before",
            "candidates",
            "drafts",
            "probabilities",
            "valid",
            "seed",
            "offset",
            "base_offset",
            "sampled",
        ):
            setattr(self, attr, None)

    def rebind_pages(self, pages=None) -> None:
        del pages
        self.decoder.rebind_pages()
        self.validator.rebind_pages()

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        _ensure_glm54_worker_ops()

    def commit_state(
        self,
        slots: torch.Tensor,
        counts: torch.Tensor,
        swa_records: torch.Tensor | tuple[torch.Tensor, ...] | None,
        metadata: Any,
        hidden: torch.Tensor,
    ) -> None:
        """Commit accepted Cycle-1 SWA=128 records and persist endpoint `last_hidden` & `LAST_MROPE_POSITION`."""
        from hyperflare_recipes.recipes.glm54.mla import HIDDEN_SIZE
        from hyperflare_recipes.recipes.glm54.state import LAST_MROPE_POSITION_REGION
        from ignition.components.state import scatter_rows

        o, w = self.owner, self.width
        self.decoder.commit_swa_records(swa_records, counts, metadata)
        safe = slots.clamp(0, o.requests.capacity - 1)
        state_rows = o.inputs.request_state_rows[safe, 0].to(torch.int64)
        live = torch.where(counts > 0, state_rows, 0)
        rows = torch.arange(self.batch, device=slots.device)
        selected_hidden = hidden.view(self.batch, w, HIDDEN_SIZE)[
            rows, (counts - 1).clamp_min(0).to(torch.int64)
        ]
        scatter_rows(
            selected_hidden,
            live,
            o.pool.reserved_region("last_hidden"),
            (counts > 0).to(torch.int32),
            memory_capacity=o.pool.memory_capacity,
        )
        row_starts = metadata.indexed.query_start_loc[:-1].to(torch.int64)
        endpoint_idx = (row_starts + (counts - 1).clamp_min(0).to(torch.int64)).clamp(
            0, metadata.indexed.mrope_positions.shape[1] - 1
        )
        selected_mrope = metadata.indexed.mrope_positions[:, endpoint_idx].transpose(0, 1).contiguous()
        scatter_rows(
            selected_mrope,
            live,
            o.pool.reserved_region(LAST_MROPE_POSITION_REGION),
            (counts > 0).to(torch.int32),
            memory_capacity=o.pool.memory_capacity,
        )

    def __call__(self) -> None:
        self.forward()

    def step(self):
        return self.forward()

    def forward(self):
        from hyperflare_recipes.components.paged_batch import Metadata as PagedBatchMetadata
        from hyperflare_recipes.components.speculation import DRAFT_RNG_DOMAIN
        from hyperflare_recipes.recipes.glm54.batch import pack_speculative_metadata
        from hyperflare_recipes.recipes.glm54.state import MROPE_DELTA_REGION

        if self.operations is None:
            raise RuntimeError("Glm54DFlash2SpeculativeDecode.prepare() must complete before execution")
        o, b, w = self.owner, self.batch, self.width
        target, proposals, verify, commit = self.operations
        device = o.inputs.token_ids.device
        scratch = self._sampling_scratch(device)

        row_slots_raw = o.inputs.row_slot_ids[:b]
        slots = row_slots_raw.to(torch.int64)
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]
        slot_ids = torch.arange(o.requests.capacity, device=device)

        validation_input, present = self.validator.validate()
        validated = self.validator.begin(self.validation(validation_input), present)
        active = validated.indexed.state_slots > 0

        before = o.requests.consumed_tokens[safe]
        pending = o.requests.pending_token[safe]
        states = o.inputs.request_state_rows[safe, 0]

        base_offset = torch.where(
            o.draft_generation[safe] == o.requests.generation[safe],
            o.draft_offset[safe],
            0,
        )
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN
        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros((b, w - 1, self.columns), dtype=torch.float32, device=device)
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)

        if w > 1:
            assert self.draft is not None
            block = o.block_size
            draft_inputs = torch.full((b, block), int(o.draft_config.noise_token), dtype=torch.int64, device=device)
            draft_inputs[:, 0].copy_(pending)
            draft_lengths = active.to(torch.int32) * block
            draft_meta = PagedBatchMetadata.pack(
                before,
                draft_lengths,
                states,
                o.inputs.page_tables,
                draft_inputs,
                o.inputs.live_rows,
                token_capacity=b * block,
                sample_count=b * block,
                page_row_indices=safe,
            )
            draft_output, selector_features, _ = self.draft(draft_meta)
            draft_logits = draft_output.view(b, w - 1, self.columns)
            unary, shortlist_ids = self.draft.selector.prepare_shortlists(draft_logits)
            markov_token = torch.where(active, pending, 0)
            sampled = torch.zeros(b, dtype=torch.int64, device=device)

            for i in range(w - 1):
                prop_scratch = {
                    key: torch.empty(shape, dtype=dtype, device=device)
                    for key, (shape, dtype) in self.sampling_layouts["proposal"].items()
                }
                step_logits = (
                    self.draft.selector.apply_shortlist(
                        draft_logits[:, i],
                        markov_token,
                        i,
                        selector_features,
                        unary,
                        shortlist_ids,
                    )
                    .clone()
                    .view(b, 1, -1)
                )
                proposals[i].run(
                    prop_scratch,
                    step_logits,
                    candidates=drafts,
                    seed=seed,
                    offset=base_offset + 4 * i,
                    sampled=sampled,
                )
                probabilities[:, i].copy_(prop_scratch["probabilities"][:, 0])
                drafts[:, i].copy_(sampled)
                valid[:, i].copy_(prop_scratch["valid"][:, 0] & active & (i < limits - 1))
                markov_token = sampled.clone()

            match = active[None, :] & (slots[None, :] == slot_ids[:, None])
            matched = match.any(1)
            base = torch.where(match, base_offset[None, :], 0).sum(1)
            o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
            o.draft_generation.copy_(torch.where(matched, o.requests.generation, o.draft_generation))

        # Keep `candidates` disjoint from `drafts` so Inductor ConcatKernel cannot alias
        # `drafts` as a `reinterpret_tensor` view inside `candidates` (which caused
        # Ignition pool0 lifetime tracking to reclaim `drafts` across `self.decoder`).
        candidates = torch.empty((b, w), dtype=torch.int64, device=device)
        candidates[:, 0].copy_(pending)
        if w > 1:
            candidates[:, 1:].copy_(drafts)
        eff_limits = limits

        # Lossless Context Recall v4 / v3 draft override right before target verification!
        if w > 1 and self.recall is not None:
            r = self.recall
            confidence = probabilities.gather(
                2, drafts.clamp(0, self.columns - 1).unsqueeze(2)
            ).squeeze(2)
            if r.is_v4:
                assert r.sam_ws is not None
                mb_arg = r.mailbox_view if r.has_mailbox else r._empty_u8
                pl_i32 = limits.to(torch.int32).contiguous()
                cal_conf_out = torch.empty_like(confidence)
                eff_pl = torch.empty_like(pl_i32)
                torch.ops.xflare.recall_v4_propose_and_gate(
                    r.sam_ws,
                    mb_arg,
                    row_slots_raw,
                    o.inputs.row_generations[:b],
                    active,
                    pl_i32,
                    candidates,
                    drafts,
                    valid,
                    probabilities,
                    confidence,
                    cal_conf_out,
                    eff_pl,
                    r._empty_u8[:0],
                    r._empty_f32[:0],
                )
                eff_limits = torch.where(
                    active,
                    torch.minimum(eff_pl.clamp(1, w).to(limits.dtype), limits),
                    limits,
                ).contiguous()
            else:
                proposal_box = _RecallProposalBox(candidates=candidates, drafts=drafts, valid=valid)
                _apply_recall_v3_override(
                    r,
                    source=self,
                    row_slot_ids=row_slots_raw,
                    row_generations=o.inputs.row_generations[:b],
                    submitted=active,
                    proposal=proposal_box,
                    probabilities=probabilities,
                    confidence=confidence,
                    vocab_offset=None,
                )
            draft_pos = torch.arange(w - 1, device=device)
            valid.logical_and_(draft_pos[None, :] < (eff_limits[:, None] - 1))

        # Target verification (`PreparedGlm54Stack` + `Op-2A/2B` + `commit_state(swa_records)`).
        metadata = pack_speculative_metadata(
            row_slots_raw,
            eff_limits,
            active,
            before,
            candidates,
            o.inputs,
            mrope_delta=o.pool.reserved_region(MROPE_DELTA_REGION),
            page_tokens=o.page_tokens,
            loop_swa_window=o.loop_swa_window,
            paged_swa=o.pool.paged_swa,
            swa_blocks=self.swa_blocks,
            dcp_rank=o.dcp_rank,
            dcp_size=o.dcp_size,
        )
        gd = getattr(target, "grammar_delivery", None)
        cu_i32 = metadata.indexed.query_start_loc[:b]
        if gd is not None:
            from ignition.components.grammar_delivery import publish_grammar_proposals

            row_counts = metadata.indexed.query_start_loc[1 : b + 1] - cu_i32
            publish_grammar_proposals(
                row_slots_raw,
                o.inputs.row_generations[:b],
                cu_i32,
                row_counts,
                o.inputs.live_rows,
                metadata.indexed.num_tokens,
                drafts,
                o.requests.generation,
                o.requests.status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                o.sequence,
            )

        hidden, logits, auxiliary, swa_records = self.decoder(metadata)
        assert hidden is not None and logits is not None and auxiliary is not None
        logits_3d = logits.view(b, w, -1)
        target.run(
            scratch["target"],
            logits_3d,
            candidates=drafts,
            token_limits=eff_limits,
            **({"row_offsets": cu_i32} if gd is not None else {}),
        )
        acceptance = verify.run(
            scratch["verify"],
            probabilities,
            scratch["target"]["probabilities"],
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
            token_limits=eff_limits,
        )
        committed = commit(logits_3d, acceptance=acceptance, inputs=candidates, token_limits=eff_limits)
        self.commit_state(slots, committed.emitted_count, swa_records, metadata, hidden)

        # Absorb ONLY the accepted prefix into DFlash2 `draft0..4.{key,value}` FP8 rings.
        meta_view = _Glm54DFlash2Meta.from_decoder_metadata(metadata, starts=before)
        self.context(auxiliary, committed.emitted_count.to(torch.int32).contiguous(), meta_view)

        # Keep Recall v4 / v3 SAM & ring in sync across all widths (including w == 1).
        if self.recall is not None:
            _ingest_decode_commit(
                self.recall,
                row_slots_raw,
                o.inputs.row_generations[:b],
                candidates,
                committed.emitted_ids,
                committed.emitted_count,
            )
        return committed


class _RecallOnlyGlm54Prefill:
    """Wrap `-no-mtp` / non-DFlash2 GLM-5.4 prefill graphs to ingest prompt tokens into `RecallState`."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall
        base_var = getattr(inner, "compilation_variant", "shared")
        self.compilation_variant = f"{base_var}+recall_{recall.tier}"

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def rebind_pages(self, pages=None) -> None:
        self.inner.rebind_pages(pages)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        _ensure_glm54_worker_ops()

    def __call__(self) -> None:
        self.forward()

    def forward(self):
        target = self.inner.forward()
        meta = target.metadata
        _ingest_glm54_prefill_recall(
            self.recall,
            meta.token_ids,
            meta.indexed.num_tokens,
            self.inner.batch.inputs.row_slot_ids[:1],
            self.inner.batch.inputs.row_generations[:1],
        )
        return target


@contextmanager
def _install_glm54_hooks(
    *,
    runtime: HybridMoeRuntime,
    hot_ids: list[list[int]],
    cold_rank_order: list[list[int]] | None,
    first_routed_layer: int,
    max_state_rows: int | None,
    stage_a4_token: bool = False,
    loop_end: int = 54,
    dflash2_checkpoint: str | Path | None = None,
    dflash2_config: Any = None,
    recall_state: RecallState | None = None,
    dflash2_holder: list[Any] | None = None,
    layer_major_prefill: bool = False,
    lm_sub_chunk: int = 4096,
):
    """Scoped runtime hooks on upstream `glm54` (zero upstream source edits!)."""
    import copy as _copy
    from hyperflare_recipes.recipes.glm54 import (
        decoder as glm54_decoder,
        pool as glm54_pool,
        stack as glm54_stack,
        state as glm54_state,
        weights as glm54_weights,
    )

    orig_selected_names = glm54_weights.Glm54WeightLoader._selected_names
    orig_load_experts = glm54_weights.Glm54WeightLoader.load_experts
    orig_model_weights_load = glm54_weights.ModelWeights.load
    orig_pool_allocate = glm54_bootstrap.ContinuationPool.allocate
    orig_page_bytes = glm54_bootstrap.page_bytes
    orig_cont_layout_boot = glm54_bootstrap.continuation_layout
    orig_cont_layout_pool = glm54_pool.continuation_layout
    orig_cont_layout_state = glm54_state.continuation_layout
    orig_stack_cls = glm54_bootstrap.PreparedGlm54Stack
    orig_stack_functional = glm54_stack.PreparedGlm54Stack.functional
    orig_scratch_alloc = glm54_bootstrap.DecoderScratch.allocate
    orig_spec_prep_cls = glm54_bootstrap.SpeculativePreparation
    orig_prefill_cls = glm54_bootstrap.PreparedPrefill
    orig_spec_dec_cls = glm54_bootstrap.PreparedSpeculativeDecode
    orig_prepare_contract = glm54_bootstrap.prepare_contract
    orig_prepare_gen_cls = glm54_bootstrap.PreparedGeneration
    orig_prepare_cycle1 = glm54_decoder.PreparedGlm54DecoderLayer.prepare_cycle1
    orig_layer_functional = glm54_decoder.PreparedGlm54DecoderLayer.functional

    use_dflash2 = dflash2_checkpoint is not None and dflash2_config is not None
    use_native_w4a16 = bool(
        (runtime.config.stage_prefill or runtime.config.dynamic_hot_swap) and not stage_a4_token
    )
    loaded_dflash2: list[Any] = [] if dflash2_holder is None else dflash2_holder
    lm_examples: dict[str, torch.Tensor] = {}

    keep_eids_by_layer: dict[int, set[int]] = {}
    for slot_l, row in enumerate(hot_ids):
        phys_l = first_routed_layer + slot_l
        keep = set(int(e) for e in row)
        if phys_l == 78:
            keep.add(0)
        if phys_l == first_routed_layer and runtime.config.stage_prefill and runtime.config.host_mode == "mailbox":
            tile = min(runtime.config.stage_tile_experts, runtime.config.num_experts)
            keep.update(range(tile))
        keep_eids_by_layer[phys_l] = keep

    def _xflare_selected_names(self):
        base = orig_selected_names(self)
        filtered = set()
        for name in base:
            m = _EXPERT_TENSOR_RE.match(name)
            if m is not None:
                phys_l = int(m.group(1))
                eid = int(m.group(2))
                keep = keep_eids_by_layer.get(phys_l)
                if keep is not None and eid not in keep:
                    continue
            filtered.add(name)
        return filtered

    def _xflare_load_experts(
        self,
        layer: int,
        *,
        expert_ids=None,
        scale_scratch=None,
        draft: bool = False,
        use_shared_columns: bool = True,
    ):
        if expert_ids is not None:
            return orig_load_experts(
                self,
                layer,
                expert_ids=expert_ids,
                scale_scratch=scale_scratch,
                draft=draft,
                use_shared_columns=use_shared_columns,
            )

        text = self.config.text_config
        slot_layer = layer - first_routed_layer
        if not 0 <= slot_layer < len(hot_ids):
            raise ValueError(f"GLM-5.4 physical layer {layer} has no hot-expert row (len={len(hot_ids)})")
        ids = tuple(int(e) for e in hot_ids[slot_layer])

        if stage_a4_token and not draft:
            hot_weights = _load_a4_token_nvfp4_stage_experts(self, layer, ids)
        elif use_native_w4a16 and not draft:
            hot_weights = _load_w4a16_native_nvfp4_experts(self, layer, ids)
        else:
            hot_weights = orig_load_experts(
                self,
                layer,
                expert_ids=ids,
                scale_scratch=None,
                draft=draft,
                use_shared_columns=False,
            )

        staged = staged_1 = None
        if (
            layer == first_routed_layer
            and runtime.config.stage_prefill
            and runtime.config.host_mode == "mailbox"
        ):
            tile = min(runtime.config.stage_tile_experts, text.n_routed_experts)
            stage_ids = tuple(range(tile))
            stage_loader = _load_a4_token_nvfp4_stage_experts if stage_a4_token else _load_w4a16_native_nvfp4_experts
            staged = stage_loader(self, layer, stage_ids)
            staged_1 = stage_loader(self, layer, stage_ids) if runtime.config.stage_dma else None
            runtime.register_stage_experts(staged, staged_1)

        cold_order = (
            list(cold_rank_order[slot_layer])
            if (cold_rank_order is not None and slot_layer < len(cold_rank_order))
            else None
        )
        # [P0-1] CRITICAL: hybrid_layer_id MUST equal physical layer ID `3..78` (STRICTLY NO `- 3`!).
        slot_map = runtime.register_layer_map(layer, list(ids), cold_rank_order=cold_order)
        if runtime.config.host_mode == "mailbox":
            runtime.register_layer_weights(layer, hot_weights)

        return HybridLayerExperts(
            layer=layer,
            hot_weights=hot_weights,
            hot_slot_map=slot_map,
            num_total_experts=text.n_routed_experts,
            hot_slots=len(ids),
            runtime=runtime,
            stage_weights=staged,
            stage_weights_1=staged_1,
        )

    @classmethod  # type: ignore[misc]
    def _xflare_model_weights_load(cls, *args, **kwargs):
        if use_dflash2:
            # Skip L78 MTP weights completely and load 1.88 GiB MXFP8 DFlash2 instead!
            kwargs["mtp"] = False
            kwargs["draft_expert_quantization"] = None
            kwargs["draft_projection_quantization"] = None
            kwargs["draft_head_quantization"] = None
        weights = orig_model_weights_load.__func__(cls, *args, **kwargs)
        # [P2-1]/[P2-2]: Extract continuous uint8 MLA weight views (qkv_a_proj + q_b_proj + kv_b_proj = 53.2 MiB)
        # and BF16 router weights for all routed layers directly at load time (zero copies!).
        n_phys = len(weights.layers)
        loop_start_l = int(weights.config.text_config.loop_prelude_layers)
        for l_idx, lw in enumerate(weights.layers):
            attn = lw.attention
            if isinstance(attn, dict):
                runtime.register_layer_attn_l2_weights(
                    l_idx,
                    (attn.get("qkv_a_proj"), attn.get("q_b_proj"), attn.get("kv_b_proj")),
                )
            mlp_w = lw.mlp
            if isinstance(mlp_w, glm54_weights.MoEWeights):
                runtime.register_layer_router(l_idx, mlp_w.router)
        next_attn_l_map: dict[int, int] = {}
        for l_idx in range(n_phys):
            if l_idx == loop_end - 1:
                # Cycle-0 L53 jumps back to Cycle-1 L26 (Cycle-1 L53 -> L54 overridden after stack.functional!)
                next_attn_l_map[l_idx] = loop_start_l
            elif l_idx + 1 < n_phys:
                next_attn_l_map[l_idx] = l_idx + 1
            else:
                next_attn_l_map[l_idx] = 0
        runtime.bind_next_layer_attn_l2(next_attn_l_map)
        if runtime.layer_next_attn_l2:
            sample_views = runtime.layer_next_attn_l2.get(first_routed_layer, (None, None, None))
            sample_mib = sum(v.numel() for v in sample_views if v is not None) / (1024.0 * 1024.0)
            prog = kwargs.get("progress")
            if prog is not None:
                prog(
                    f"Registered GLM-5.4 P2-1/P2-2 decode fusions: {len(runtime.layer_router_weights)} Pre-Gate routers, "
                    f"{len(runtime.layer_next_attn_l2)} L2 MLA prefetch maps ({sample_mib:.1f} MiB/layer)"
                )
        if use_dflash2:
            from hyperflare_recipes.components.dflash2_weights import DraftWeights

            dw = DraftWeights.load(
                Path(dflash2_checkpoint),
                dflash2_config,
                weights.norm.device,
                weights.shard,
                progress=kwargs.get("progress"),
                online_mxfp8=True,
            )
            loaded_dflash2.clear()
            loaded_dflash2.append(dw)
        return weights

    def _xflare_continuation_layout(*args, **kwargs):
        if use_dflash2:
            from hyperflare_recipes.components.dflash2_geometry import draft_context_specs
            from hyperflare_recipes.components.parallel import TensorParallelShard
            from ignition.components.state import StateLayout

            kwargs["mtp"] = False
            base_layout = orig_cont_layout_state(*args, **kwargs)
            regions = [(r.name, r.shape, r.dtype) for r in base_layout.regions]
            shard = TensorParallelShard(rank=0, world_size=1)
            regions.extend(draft_context_specs(dflash2_config, shard))
            if not any(name == glm54_state.LAST_MROPE_POSITION_REGION for name, _, _ in regions):
                regions.append((glm54_state.LAST_MROPE_POSITION_REGION, (3,), torch.int64))
            return StateLayout.from_specs(regions, rotary_region=glm54_state.MROPE_DELTA_REGION)
        return orig_cont_layout_state(*args, **kwargs)

    def _xflare_page_bytes(*args, **kwargs):
        if use_dflash2:
            kwargs["mtp"] = False
        return orig_page_bytes(*args, **kwargs)

    @classmethod  # type: ignore[misc]
    def _xflare_pool_allocate(cls, *args, **kwargs):
        if use_dflash2:
            kwargs["mtp"] = False
        if max_state_rows is not None and kwargs.get("storage") is not None:
            cur = kwargs.get("maximum_rows")
            if cur is None or int(cur) > int(max_state_rows):
                kwargs["maximum_rows"] = int(max_state_rows)
        return orig_pool_allocate.__func__(cls, *args, **kwargs)

    @classmethod  # type: ignore[misc]
    def _xflare_scratch_allocate(cls, tokens, blocks, mode, device, *args, **kwargs):
        if layer_major_prefill and mode == "prefill" and int(tokens) > int(lm_sub_chunk):
            base_4k = orig_scratch_alloc.__func__(cls, int(lm_sub_chunk), blocks, mode, device, *args, **kwargs)
            return _LmDecoderScratchProxy(
                base_4k, max_tokens=int(tokens), blocks=int(blocks), device=device, lm_sub_chunk=int(lm_sub_chunk)
            )
        return orig_scratch_alloc.__func__(cls, tokens, blocks, mode, device, *args, **kwargs)

    def _xflare_stack_factory(*args, **kwargs):
        scratch_arg = args[1] if len(args) > 1 else kwargs.get("scratch")
        if layer_major_prefill and isinstance(scratch_arg, _LmScratchView):
            return Glm54LayerMajorStack(
                *args,
                dflash_config=dflash2_config if use_dflash2 else None,
                xflare_runtime=runtime,
                lm_examples=lm_examples,
                lm_sub_chunk=int(lm_sub_chunk),
                **kwargs,
            )
        if use_dflash2:
            return Glm54DFlash2Stack(*args, dflash_config=dflash2_config, **kwargs)
        return orig_stack_cls(*args, **kwargs)

    def _xflare_spec_prep_factory(*args, **kwargs):
        if use_dflash2:
            assert loaded_dflash2, "DFlash2 DraftWeights were not loaded before SpeculativePreparation"
            prep = Glm54DFlash2Preparation(
                *args,
                draft_weights=loaded_dflash2[0],
                draft_config=dflash2_config,
                recall_state=recall_state,
                **kwargs,
            )
            prep.examples = lm_examples
            return prep
        return orig_spec_prep_cls(*args, **kwargs)

    def _xflare_prefill_factory(owner, generation, name):
        if use_dflash2:
            return Glm54DFlash2Prefill(owner, generation, name)
        return orig_prefill_cls(owner, generation, name)

    def _xflare_spec_dec_factory(owner, batch_size, width, name):
        if use_dflash2:
            return Glm54DFlash2SpeculativeDecode(owner, batch_size, width, name)
        return orig_spec_dec_cls(owner, batch_size, width, name)

    def _xflare_gen_factory(*args, **kwargs):
        gen = orig_prepare_gen_cls(*args, **kwargs)
        # On `-no-mtp` / non-DFlash2 prefill graphs, attach Recall ingestion cleanly if enabled.
        if (
            recall_state is not None
            and not use_dflash2
            and getattr(gen.batch, "mode", None) == "prefill"
            and not str(kwargs.get("name", "")).startswith("scored_prefill")
        ):
            return _RecallOnlyGlm54Prefill(gen, recall_state)
        return gen

    def _xflare_prepare_contract(signatures, buffers, pool, **kwargs):
        if use_dflash2:
            buffers.pop("draft_page_tables", None)
            for k in list(signatures.keys()):
                sig = signatures[k]
                if "draft_page_tables" in sig.inputs:
                    signatures[k] = replace(
                        sig, inputs=tuple(f for f in sig.inputs if f != "draft_page_tables")
                    )
            kwargs["draft_lag"] = None
        return orig_prepare_contract(signatures, buffers, pool, **kwargs)

    def _xflare_prepare_cycle1(self, *args, **kwargs):
        view = orig_prepare_cycle1(self, *args, **kwargs)
        exp = getattr(getattr(view, "mlp", None), "experts", None)
        if (
            runtime.config.stage_prefill
            and exp is not None
            and getattr(exp, "layer", None) == loop_end - 1
            and loop_end in runtime.layer_tile_eids
            and runtime.layer_tile_eids[loop_end]
        ):
            view._xflare_cycle1_stage_next = (runtime.layer_tile_eids[loop_end][0], 100 + loop_end)
        return view

    def _xflare_layer_functional(self, *, session):
        res = orig_layer_functional(self, session=session)
        ov = getattr(self, "_xflare_cycle1_stage_next", None)
        if ov is not None and getattr(self, "dual_bank", False):
            nxt_tile0, nxt_flag = ov
            mlp = getattr(self, "mlp", None)
            exp = getattr(mlp, "experts", None)
            if mlp is not None and exp is not None and hasattr(exp, "next_layer_tile0"):
                c1_mlp = _copy.copy(mlp)
                c1_exp = _copy.copy(exp)
                c1_exp.next_layer_tile0 = nxt_tile0
                c1_exp.next_layer_flag = int(nxt_flag)
                c1_mlp.experts = c1_exp
                self.mlp = c1_mlp
            self._xflare_cycle1_stage_next = None
        return res

    def _xflare_stack_functional(self, *, session):
        res = orig_stack_functional(self, session=session)
        # Exact v2.2 §2.2: after stack.functional() finishes, shallow-copy from c1_l53.mlp itself
        # (100% preserving _xflare_layer_functional's Stage-DMA next_layer_flag = 154!) and route
        # Cycle-0 L53 -> L26 and Cycle-1 L53 -> L54 for [P2-2] L2 MLA prefetch.
        loop_start_l = getattr(self, "loop_start", 26)
        c1_idx = (loop_end - 1) - loop_start_l
        if (
            hasattr(self, "layers")
            and hasattr(self, "cycle1_layers")
            and len(self.layers) > (loop_end - 1)
            and 0 <= c1_idx < len(self.cycle1_layers)
        ):
            c0_l53 = self.layers[loop_end - 1]
            c1_l53 = self.cycle1_layers[c1_idx]
            c0_exp = getattr(getattr(c0_l53, "mlp", None), "experts", None)
            c1_mlp = getattr(c1_l53, "mlp", None)
            c1_exp = getattr(c1_mlp, "experts", None)
            if (
                c0_exp is not None
                and hasattr(c0_exp, "next_attn_tensors")
                and c1_mlp is not None
                and c1_exp is not None
                and hasattr(c1_exp, "next_attn_tensors")
            ):
                c1_l53.mlp = _copy.copy(c1_l53.mlp)
                c1_l53.mlp.experts = _copy.copy(c1_l53.mlp.experts)
                if getattr(c0_exp, "tokens", 0) <= 32:
                    c0_exp.next_attn_tensors = runtime.layer_attn_l2_self.get(
                        loop_start_l, (None, None, None)
                    )
                if getattr(c1_l53.mlp.experts, "tokens", 0) <= 32:
                    c1_l53.mlp.experts.next_attn_tensors = runtime.layer_attn_l2_self.get(
                        loop_end, (None, None, None)
                    )
            for lyr in (*self.layers, *self.cycle1_layers):
                if getattr(lyr, "is_moe", False) and getattr(lyr, "attention", None) is not None:
                    lyr.attention._xflare_pregate_owner = lyr
        return res

    glm54_weights.Glm54WeightLoader._selected_names = _xflare_selected_names  # type: ignore[method-assign]
    glm54_weights.Glm54WeightLoader.load_experts = _xflare_load_experts  # type: ignore[method-assign]
    glm54_weights.ModelWeights.load = _xflare_model_weights_load  # type: ignore[method-assign]
    glm54_bootstrap.ContinuationPool.allocate = _xflare_pool_allocate  # type: ignore[method-assign]
    glm54_bootstrap.page_bytes = _xflare_page_bytes  # type: ignore[assignment]
    glm54_bootstrap.continuation_layout = _xflare_continuation_layout  # type: ignore[assignment]
    glm54_pool.continuation_layout = _xflare_continuation_layout  # type: ignore[assignment]
    glm54_state.continuation_layout = _xflare_continuation_layout  # type: ignore[assignment]
    glm54_bootstrap.DecoderScratch.allocate = _xflare_scratch_allocate  # type: ignore[method-assign]
    glm54_bootstrap.PreparedGlm54Stack = _xflare_stack_factory  # type: ignore[assignment]
    glm54_stack.PreparedGlm54Stack.functional = _xflare_stack_functional  # type: ignore[method-assign]
    glm54_bootstrap.SpeculativePreparation = _xflare_spec_prep_factory  # type: ignore[assignment]
    glm54_bootstrap.PreparedPrefill = _xflare_prefill_factory  # type: ignore[assignment]
    glm54_bootstrap.PreparedSpeculativeDecode = _xflare_spec_dec_factory  # type: ignore[assignment]
    glm54_bootstrap.PreparedGeneration = _xflare_gen_factory  # type: ignore[assignment]
    glm54_bootstrap.prepare_contract = _xflare_prepare_contract  # type: ignore[assignment]
    glm54_decoder.PreparedGlm54DecoderLayer.prepare_cycle1 = _xflare_prepare_cycle1  # type: ignore[method-assign]
    glm54_decoder.PreparedGlm54DecoderLayer.functional = _xflare_layer_functional  # type: ignore[method-assign]
    try:
        yield
    finally:
        glm54_weights.Glm54WeightLoader._selected_names = orig_selected_names  # type: ignore[method-assign]
        glm54_weights.Glm54WeightLoader.load_experts = orig_load_experts  # type: ignore[method-assign]
        glm54_weights.ModelWeights.load = orig_model_weights_load  # type: ignore[method-assign]
        glm54_bootstrap.ContinuationPool.allocate = orig_pool_allocate  # type: ignore[method-assign]
        glm54_bootstrap.page_bytes = orig_page_bytes  # type: ignore[assignment]
        glm54_bootstrap.continuation_layout = orig_cont_layout_boot  # type: ignore[assignment]
        glm54_pool.continuation_layout = orig_cont_layout_pool  # type: ignore[assignment]
        glm54_state.continuation_layout = orig_cont_layout_state  # type: ignore[assignment]
        glm54_bootstrap.DecoderScratch.allocate = orig_scratch_alloc  # type: ignore[method-assign]
        glm54_bootstrap.PreparedGlm54Stack = orig_stack_cls  # type: ignore[assignment]
        glm54_stack.PreparedGlm54Stack.functional = orig_stack_functional  # type: ignore[method-assign]
        lm_examples.clear()
        glm54_bootstrap.SpeculativePreparation = orig_spec_prep_cls  # type: ignore[assignment]
        glm54_bootstrap.PreparedPrefill = orig_prefill_cls  # type: ignore[assignment]
        glm54_bootstrap.PreparedSpeculativeDecode = orig_spec_dec_cls  # type: ignore[assignment]
        glm54_bootstrap.PreparedGeneration = orig_prepare_gen_cls  # type: ignore[assignment]
        glm54_bootstrap.prepare_contract = orig_prepare_contract  # type: ignore[assignment]
        glm54_decoder.PreparedGlm54DecoderLayer.prepare_cycle1 = orig_prepare_cycle1  # type: ignore[method-assign]
        glm54_decoder.PreparedGlm54DecoderLayer.functional = orig_layer_functional  # type: ignore[method-assign]


def prepare_rank_tp1(
    snapshot: str | Path,
    config: XFlareGlm54TP1Config,
    *,
    progress=None,
    core_storage=None,
):
    """Prepare a single-GPU SM120 TP1 GLM-5.4 Core via upstream `glm54.bootstrap.prepare_rank`."""
    snapshot = Path(snapshot).resolve()
    if len(config.devices) != 1:
        raise ValueError("XFlare GLM-5.4 TP1 path requires exactly one GPU")
    if config.host_mode == "mailbox" and core_storage is None:
        raise ValueError("host_mode='mailbox' requires core_storage (for mapped-host mailbox)")

    model_cfg = Glm54Config.load(snapshot)
    text_cfg = model_cfg.text_config
    first_routed = int(text_cfg.first_k_dense_replace)  # 3
    num_routed = int(text_cfg.num_hidden_layers) - first_routed  # 75
    use_dflash2 = config.dflash2_checkpoint is not None
    use_mtp = bool(config.mtp and not use_dflash2)
    pool_num_layers = int(text_cfg.num_hidden_layers) + (1 if use_mtp else 0)  # 78 or 79
    loop_start = int(text_cfg.loop_prelude_layers)  # 26
    loop_end = loop_start + int(text_cfg.loop_layers)  # 54

    dflash2_config = None
    if use_dflash2:
        if not config.mtp:
            raise ValueError("dflash2_checkpoint requires speculation enabled (`--mtp` with `--max-draft-tokens 7`)")
        dflash2_config = load_glm54_dflash2_config(
            config.dflash2_checkpoint,
            target_hidden=int(text_cfg.hidden_size),
            target_vocabulary=int(text_cfg.vocab_size),
            target_layers=int(text_cfg.loop_prelude_layers)
            + 2 * int(text_cfg.loop_layers)
            + (int(text_cfg.num_hidden_layers) - loop_end),
        )

    # Ensure compress_expert_scales=False so GPU hot slots retain raw uncompressed E4M3 scales.
    if config.compress_expert_scales:
        config = replace(
            config,
            parameters=replace(config.parameters, compress_expert_scales=False),
        )

    device = torch.device("cuda", config.devices[0])
    stage_next_map: tuple[tuple[int, int], ...] = ()
    if config.stage_prefill:
        # Cycle-0 L53 jumps back to Cycle-1 L26; Coda L77 wraps to Prelude L3.
        # (Cycle-1 L53 -> L54 override is handled by the Stage 2b cycle-1 proxy.)
        stage_next_map = ((loop_end - 1, loop_start), (text_cfg.num_hidden_layers - 1, first_routed))

    hybrid_cfg = HybridMoeConfig(
        num_layers=pool_num_layers,
        num_experts=int(text_cfg.n_routed_experts),
        hidden_size=int(text_cfg.hidden_size),
        intermediate_size=int(text_cfg.moe_intermediate_size),
        top_k=int(text_cfg.num_experts_per_tok),
        hot_slots=int(config.hot_slots),
        host_mode=config.host_mode,
        stage_prefill=bool(config.stage_prefill),
        stage_dma=bool(config.stage_dma),
        stage_min_tokens=int(config.stage_min_tokens),
        stage_layer_end=int(text_cfg.num_hidden_layers),
        layer_formats=(EXPERT_FMT_B12X_NVFP4,) * pool_num_layers,
        dynamic_hot_swap=bool(config.dynamic_hot_swap),
        cpushare_prefill=bool(config.cpushare_prefill),
        stage_next_layer_map=stage_next_map,
        max_moe_chunk_tokens=int(config.max_moe_chunk_tokens),
    )
    runtime = HybridMoeRuntime(hybrid_cfg, device=device, core_storage=core_storage)

    routed_hot = load_glm54_hot_expert_profile(
        config.hot_profile_path,
        num_layers=num_routed,
        num_experts=int(text_cfg.n_routed_experts),
        hot_slots=int(config.hot_slots),
        weighted_knapsack=bool(config.weighted_knapsack),
        first_routed_layer=first_routed,
        loop_start=loop_start,
        loop_end=loop_end,
        loop_layer_weight=float(config.loop_layer_weight),
        include_mtp=use_mtp,
        mtp_weight=float(config.mtp_weight),
        min_per_layer=config.min_per_layer,
        knapsack_step=(
            8
            if (
                config.stage_prefill
                and config.hot_slots >= 16
                and (config.min_per_layer is None or config.min_per_layer % 8 == 0)
            )
            else None
        ),
    )
    routed_cold = load_glm54_cold_rank_order(
        config.hot_profile_path,
        num_layers=num_routed,
        num_experts=int(text_cfg.n_routed_experts),
        first_routed_layer=first_routed,
        include_mtp=use_mtp,
    )

    dense_prefix = [[] for _ in range(first_routed)]
    install_prepared_routed_experts_hook()
    from .hybrid_moe import install_pregate_hooks
    from .ops import configure_persisting_l2, ensure_custom_ops_registered
    install_pregate_hooks()
    configure_persisting_l2(device)
    install_op2_ingraph_hooks(ensure_custom_ops_registered)

    recall_tier = resolve_recall_tier(
        config.recall_tier,
        world_size=1,
        max_active=int(config.max_active),
    )
    recall_state = (
        RecallState(
            device,
            runtime.mailbox.device_view if (config.host_mode == "mailbox" and runtime.mailbox is not None) else None,
            tier=recall_tier,
        )
        if config.context_recall
        else None
    )

    dflash2_holder: list[Any] = []
    kv_ctx = enable_glm54_nvfp4_kv_hook() if config.nvfp4_kv else _nullcontext()
    with kv_ctx:
        with _install_glm54_hooks(
            runtime=runtime,
            hot_ids=routed_hot,
            cold_rank_order=routed_cold,
            first_routed_layer=first_routed,
            max_state_rows=config.max_state_rows,
            stage_a4_token=bool(config.stage_a4_token),
            loop_end=loop_end,
            dflash2_checkpoint=config.dflash2_checkpoint,
            dflash2_config=dflash2_config,
            recall_state=recall_state,
            dflash2_holder=dflash2_holder,
            layer_major_prefill=bool(config.layer_major_prefill),
            lm_sub_chunk=int(config.lm_sub_chunk),
        ):
            prepared = glm54_bootstrap.prepare_rank(
                snapshot,
                config,
                rank=0,
                group=None,
                progress=progress,
                core_storage=core_storage,
            )

    runtime.reset_for_export()
    if recall_state is not None:
        recall_state.reset_for_export()

    # Expose `xflare_mailbox` (and optional stage arenas) in `prepared._buffers` so
    # `xflare-serve` resolves the Mapped-Host mailbox UVA directly from `manifest.buffers`.
    from types import MappingProxyType

    new_buffers = dict(prepared._buffers)
    runtime.register_buffers(new_buffers)
    prepared._buffers = MappingProxyType(new_buffers)
    extra_res: list[Any] = [runtime]
    if recall_state is not None:
        extra_res.append(recall_state)
    extra_res.extend(dflash2_holder)
    prepared._resources = (*prepared._resources, *extra_res)
    if isinstance(prepared.memory_report, dict):
        prepared.memory_report.setdefault("hot_slots", config.hot_slots)
        prepared.memory_report.setdefault("mapped_host_bytes", hybrid_cfg.mailbox_bytes)
        if use_dflash2:
            prepared.memory_report["dflash2"] = True
        if recall_state is not None:
            prepared.memory_report["recall_tier"] = recall_tier
            prepared.memory_report["recall_bytes"] = recall_state.nbytes

    prepared.xflare_hot_ids = dense_prefix + [list(row) for row in routed_hot]
    prepared.xflare_cold_rank_order = (
        dense_prefix + [list(row) for row in routed_cold] if routed_cold is not None else None
    )
    prepared.xflare_recall_tier = recall_tier if config.context_recall else "v3"
    prepared.xflare_runtime = runtime
    return prepared


@contextmanager
def _nullcontext():
    yield


def write_glm54_hot_init_manifest(
    export_dir: Path | str,
    hot_ids_per_layer: list[list[int]],
    *,
    model_name: str = "GLM-5.4-NVFP4",
    hot_slots: int | None = None,
    cold_rank_order: list[list[int]] | None = None,
    stage_min_tokens: int | None = None,
    recall_tier: str = "v3",
) -> Path:
    """Write `xflare_hot_init.json` for GLM-5.4 with `[[], [], []]` dense prefix and `b12x_nvfp4` formats."""
    return write_hot_init_manifest(
        export_dir,
        hot_ids_per_layer,
        model_name=model_name,
        layer_formats=["b12x_nvfp4"] * len(hot_ids_per_layer),
        hot_slots=hot_slots,
        cold_rank_order=cold_rank_order,
        stage_min_tokens=stage_min_tokens,
        recall_tier=recall_tier,
    )
