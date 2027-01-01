# SPDX-License-Identifier: Apache-2.0
"""SM120 Single-GPU (TP1) DeepSeek-V4.1-Flash recipe for XFlare.

Reuses upstream `hyperflare_recipes.recipes.deepseek41` attention, MLA, compressed KV (`890 B/tok`),
mHC, Engram, DSpark, and `b12x` kernels verbatim while unlocking `world_size=1` on SM120 via
`HybridMoeRuntime` (`S` native MXFP4 hot slots/layer in VRAM + Node-0 Mapped-Host mailbox).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.dense_epilogues import should_pack_unpadded_k64
from hyperflare_recipes.components.deepseek_vision import (
    PrefillVisionInputs,
    PreparedVision,
    PreparedVisionGeneration,
    VisionInputs,
    VisionScratch,
    VisionState,
)
from hyperflare_recipes.components.dspark import PreparedContext, PreparedMarkov
from hyperflare_recipes.components.image_specs import DEEPSEEK41_IMAGE_SPEC
from hyperflare_recipes.components.markov_sampling import fp8_markov_head
from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.paged_resume import PreparedResume
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_graph_count,
    prefill_modes,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
from hyperflare_recipes.components.weights import MLPWeights
from hyperflare_recipes.recipes.deepseek41.attention import (
    HIERARCHICAL_INDEXER_QUERY_ROWS,
    INDEXER_QUERY_ROWS,
)
from hyperflare_recipes.recipes.deepseek41.bootstrap import (
    _CONTEXT,
    _forward_factories,
    _prepare_speculation_catalog,
)
from hyperflare_recipes.recipes.deepseek41.config import ModelConfig
from hyperflare_recipes.recipes.deepseek41.contract import (
    INPUT_VOCABULARY,
    PATCH_CAPACITIES,
    prepare as prepare_contract,
)
from hyperflare_recipes.recipes.deepseek41.decoder import DraftScratch, Scratch
from hyperflare_recipes.recipes.deepseek41.engram import LookaheadInputs, Tables
from hyperflare_recipes.recipes.deepseek41.pool import (
    ContinuationPool,
    PAGE_TOKENS,
    continuation_layout,
    page_bytes,
)
from hyperflare_recipes.recipes.deepseek41.recipe import DeepSeek41Parameters, RECIPE
from hyperflare_recipes.recipes.deepseek41.weights import (
    DSparkWeights,
    DeepSeekWeightLoader,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
)
from ignition.components.capacity import (
    batch_capacities,
    prefill_capacities,
    request_capacity,
    serving_modes,
    speculative_token_capacity,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.execution import GraphSignature
from ignition.preparation.frontend import PromptEncoder, prepare_frontend
from ignition.preparation.host_memory import release_unused, virtual_device_memory
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import allocated_tensor_bytes, persistent_copy
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .common import SelectiveExpertLoaderMixin, load_hot_expert_profile, write_hot_init_manifest
from .hybrid_moe import (
    HybridLayerExperts,
    HybridMoeConfig,
    HybridMoeRuntime,
    install_prepared_routed_experts_hook,
)
from .layer_major import LayerMajorPreparedDecoder, SUB_CHUNK_TOKENS
from .ops import (
    _install_b12x_sm110_split_lagged_fix,
    _install_side_stream_compile_guard,
    install_fast_ngram_copy_hook,
)
from .recall import (
    RecallState,
    resolve_recall_tier,
    wrap_recall_prefill,
    wrap_recall_speculative,
)


class XFlareDeepSeekWeightLoader(SelectiveExpertLoaderMixin, DeepSeekWeightLoader):
    """Selective TP1 checkpoint loader: reads only the `S` GPU-hot experts per layer."""

    def __init__(
        self,
        manifest,
        device,
        *,
        shard,
        hot_ids_per_layer: list[list[int]],
        cold_order_per_layer: list[list[int]] | None = None,
        hybrid_runtime: HybridMoeRuntime,
        progress=None,
        dspark: bool = False,
        include_vision: bool = True,
        weight_overlay_path: str | None = None,
        use_shared_arena: bool = False,
    ) -> None:
        self.hot_ids_per_layer = hot_ids_per_layer
        self.cold_order_per_layer = cold_order_per_layer
        self.hybrid_runtime = hybrid_runtime
        self.weight_overlay_path = weight_overlay_path
        self.use_shared_arena = bool(use_shared_arena)
        self._overlay_file: Any = None
        self._overlay_keys: set[str] = set()
        self._overlay_applied: int = 0
        if self.weight_overlay_path:
            from safetensors import safe_open

            ov_p = Path(self.weight_overlay_path)
            if not ov_p.is_file():
                raise FileNotFoundError(f"Weight overlay file not found: {ov_p}")
            self._overlay_file = safe_open(str(ov_p), framework="pt", device="cpu")
            self._overlay_keys = set(self._overlay_file.keys())
        self.init_selective_expert_filter(
            hot_ids_per_layer,
            include_vision=include_vision,
            vision_prefixes=("vision.", "aligner.", "image_"),
            split_layer_prefix="layers.",
            split_expert_marker=".ffn.experts.",
            split_prefix_parts=5,
            fused_expert_marker="",
        )
        super().__init__(
            manifest,
            device,
            shard=shard,
            progress=progress,
            dspark=dspark,
            expert_scale_compression=None,
            engram_full_projection=False,
            tiered_packer=None,
        )

    def __exit__(self, exc_type, exc, tb):
        try:
            return super().__exit__(exc_type, exc, tb)
        finally:
            if self._overlay_file is not None:
                self._overlay_file = None

    def load_attention_output(self, prefix, groups, *, pad=False, **kwargs):
        wo_b_name = prefix + ".wo_b.weight"
        if self._overlay_file is None or wo_b_name not in self._overlay_keys:
            return super().load_attention_output(prefix, groups, pad=pad, **kwargs)
        import inspect
        from dataclasses import replace as _dc_replace
        from b12x.gemm import wo_projection
        from ignition.preparation.persistent import persistent_empty

        tiled = bool(kwargs.get("tiled", True))
        retain_scale_rows = bool(kwargs.get("retain_scale_rows", True))
        res_a = self._dense_blocks(prefix + ".wo_a", rows=groups, pad=pad, temporary=False)
        res_b = self._dense_blocks(prefix + ".wo_b", columns=groups, pad=pad, temporary=False)
        if len(res_a) == 4:
            a, sa, ra, ca = res_a
            b, sb, rb, cb = res_b
        else:
            a, sa = res_a
            b, sb = res_b
            ra = ca = rb = cb = int(self.block_size)
        self._session.flush()
        ov = self._overlay_file.get_tensor(wo_b_name)
        c0, c1 = groups
        ov_slice = ov[:, c0:c1] if (c0 != 0 or c1 != ov.shape[1]) else ov
        if b.shape[0] < ov_slice.shape[0] or b.shape[1] < ov_slice.shape[1]:
            raise ValueError(f"Overlay tensor {wo_b_name} shape {tuple(ov_slice.shape)} exceeds {tuple(b.shape)}")
        b[: ov_slice.shape[0], : ov_slice.shape[1]].copy_(ov_slice.view(b.dtype).to(device=b.device))
        self._overlay_applied += 1
        wo_b_scale_name = prefix + ".wo_b.scale"
        if wo_b_scale_name in self._overlay_keys:
            ov_s = self._overlay_file.get_tensor(wo_b_scale_name)
            sc0, sc1 = c0 // int(cb), c1 // int(cb)
            ov_s_slice = ov_s[:, sc0:sc1] if (sc0 != 0 or sc1 != ov_s.shape[1]) else ov_s
            if sb.shape[0] < ov_s_slice.shape[0] or sb.shape[1] < ov_s_slice.shape[1]:
                raise ValueError(
                    f"Overlay scale {wo_b_scale_name} shape {tuple(ov_s_slice.shape)} exceeds {tuple(sb.shape)}"
                )
            # CRITICAL: bitwise `.view(sb.dtype)` preserves raw UE8M0 exponent bytes (never numeric cast!)
            sb[: ov_s_slice.shape[0], : ov_s_slice.shape[1]].copy_(ov_s_slice.view(sb.dtype).to(device=sb.device))
            self._overlay_applied += 1
        if (ra, ca) != (rb, cb):
            sa = sa.repeat_interleave(ra, dim=0).repeat_interleave(ca // 32, dim=1)
            sb = sb.repeat_interleave(rb, dim=0).repeat_interleave(cb // 32, dim=1)
            ra, ca = 1, 32
        c = self.config.text
        try:
            from hyperflare_recipes.components.block_fp8_weights import _wo_allocate
            alloc_fn = _wo_allocate(tiled=tiled, retain_scale_rows=retain_scale_rows)
        except Exception:
            alloc_fn = persistent_empty
        pack_kwargs = {
            "groups": (groups[1] - groups[0]) // c["o_lora_rank"],
            "group_width": c["num_attention_heads"] * c["head_dim"] // c["o_groups"],
            "rank": c["o_lora_rank"],
            "hidden": c["hidden_size"],
            "block_size": (ra, ca),
            "allocate": alloc_fn,
        }
        if not tiled and "include_tiled" in inspect.signature(wo_projection.pack_weights).parameters:
            pack_kwargs["include_tiled"] = False
        packed = wo_projection.pack_weights(
            a,
            sa.view(torch.float8_e8m0fnu),
            b,
            sb.view(torch.float8_e8m0fnu),
            **pack_kwargs,
        )
        if tiled and retain_scale_rows:
            return packed
        wo_a, wo_b = packed.wo_a, packed.wo_b
        if not tiled:
            wo_a = _dc_replace(wo_a, values_tiled=None)
            wo_b = _dc_replace(wo_b, values_tiled=None)
        if not retain_scale_rows:
            wo_a = _dc_replace(wo_a, scale_rows=None)
            wo_b = _dc_replace(wo_b, scale_rows=None)
        return _dc_replace(packed, wo_a=wo_a, wo_b=wo_b)

    def _load_hybrid_mxfp4_experts(self, prefixes, interval):
        """Load MXFP4 hot/stage experts in `standard` W4A8 layout matching Rust `swap.rs`/`stage.rs`."""
        import inspect
        text = self.config.text
        kw = {
            "hidden_size": text["hidden_size"],
            "intermediate_size": text["moe_intermediate_size"],
            "intermediate_range": interval,
            "swiglu_limit": text["swiglu_limit"],
            "scale_name": "scale",
            "projection_names": ("w3", "w1", "w2"),
            "scale_compression": None,
            "scale_scratch": self._expert_scale_scratch,
        }
        if "weight_pack" in inspect.signature(self.load_mxfp4_experts).parameters:
            kw["weight_pack"] = "standard"
        return self.load_mxfp4_experts(prefixes, **kw)

    def _selected_names(self):
        return self.filter_selected_tensor_names(super()._selected_names())

    def load_layer(self, layer, *, draft=False):
        if draft:
            return super().load_layer(layer, draft=True)
        prefix = f"layers.{layer}"
        text, shard = self.config.text, self.shard
        attn = prefix + ".attn"
        first, last = shard.padded_partition(8)
        heads = first * 8 * 512, last * 8 * 512
        groups = first * 1024, last * 1024
        wo_kw = {"pad": True}
        try:
            from hyperflare_recipes.recipes.deepseek41.weights import _retain_wo_scale_rows
            wo_kw["retain_scale_rows"] = _retain_wo_scale_rows()
        except ImportError:
            pass
        result = {
            "qkv_a": self.load_linear_group((attn + ".wq_a", attn + ".wkv")),
            "q_b": self.load_linear_group((attn + ".wq_b",), row_ranges=(heads,), pad=True),
            "output": self.load_attention_output(attn, groups, **wo_kw),
            "q_norm": self.load_tensor(attn + ".q_norm.weight"),
            "kv_norm": self.load_tensor(attn + ".kv_norm.weight"),
            "sink": self.load_padded_tensor(attn + ".attn_sink", rows=(first * 8, last * 8)),
        }
        if layer in text["kv_source_layer_ids"]:
            ratio = text["compress_ratios"][layer]
            result["compressor"] = {
                "values": self.load_tensor(attn + ".compressor.wkv.weight"),
                "norm": self.load_tensor(attn + ".compressor.norm.weight", dtype=torch.float32),
            }
            if ratio == 2:
                result["compressor"]["gates"] = self.load_tensor(attn + ".compressor.wgate.weight")
            result["index_k"] = self.load_tensor(attn + ".indexer.wk.weight")
            result["index_norm"] = self.load_tensor(attn + ".indexer.k_norm.weight")
        if layer in text["index_source_layer_ids"]:
            result["index_q"] = self.load_linear(attn + ".indexer.wq_b")
            result["index_weights"] = self.load_tensor(attn + ".indexer.weights_proj.weight")

        ffn = prefix + ".ffn"
        interval = shard.partition(text["moe_intermediate_size"], alignment=32)
        hot_eids = self.hot_ids_per_layer[layer]
        hot_weights = self._load_hybrid_mxfp4_experts(
            [f"{ffn}.experts.{eid}" for eid in hot_eids],
            interval,
        )
        self.hybrid_runtime.register_layer_weights(layer, hot_weights)
        stage_weights = None
        stage_weights_1 = None
        if (
            layer == 0
            and not self.use_shared_arena
            and self.hybrid_runtime.config.stage_prefill
            and self.hybrid_runtime.config.host_mode == "mailbox"
        ):
            tile_n = self.hybrid_runtime.config.stage_tile_experts
            stage_weights = self._load_hybrid_mxfp4_experts(
                [f"{ffn}.experts.{eid}" for eid in hot_eids[:tile_n]],
                interval,
            )
            if self.hybrid_runtime.config.stage_dma:
                stage_weights_1 = self._load_hybrid_mxfp4_experts(
                    [f"{ffn}.experts.{eid}" for eid in hot_eids[:tile_n]],
                    interval,
                )
            self.hybrid_runtime.register_stage_experts(stage_weights, stage_weights_1)
        cold_order = (
            self.cold_order_per_layer[layer]
            if (self.cold_order_per_layer is not None and layer < len(self.cold_order_per_layer))
            else None
        )
        hot_slot_map = self.hybrid_runtime.register_layer_map(layer, hot_eids, cold_rank_order=cold_order)
        experts = HybridLayerExperts(
            layer=layer,
            hot_weights=hot_weights,
            hot_slot_map=hot_slot_map,
            num_total_experts=text["n_routed_experts"],
            hot_slots=len(hot_eids),
            runtime=self.hybrid_runtime,
            stage_weights=stage_weights,
            stage_weights_1=stage_weights_1,
        )

        shared_down = (
            self.load_linear_group((ffn + ".shared_experts.w2",), column_range=interval, k_alignment=64)
            if should_pack_unpadded_k64(interval[1] - interval[0], self.device)
            else self.load_linear(ffn + ".shared_experts.w2", columns=interval)
        )
        shared = MLPWeights(
            self.load_linear_group(
                (ffn + ".shared_experts.w1", ffn + ".shared_experts.w3"),
                row_ranges=(interval, interval),
            ),
            shared_down,
        )
        gate_w = self.load_tensor(ffn + ".gate.weight")
        self.hybrid_runtime.register_layer_router(layer, gate_w)
        self.hybrid_runtime.register_layer_attn_l2_weights(
            layer, (result["qkv_a"], result["q_b"], result["output"])
        )
        routed = ExpertWeights(
            gate_w,
            self.load_tensor(ffn + ".gate.bias"),
            experts,
            shared,
            self.load_tensor(ffn + ".gate.bias_vl") if (self.include_vision and self.config.vision is not None) else None,
        )
        residual = {
            name: self.load_tensor(prefix + "." + name)
            for name in (
                "hc_attn_fn", "hc_attn_base", "hc_attn_scale",
                "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale",
                "attn_norm.weight", "ffn_norm.weight",
            )
        }
        engram = None
        if layer in text["engram_layer_ids"]:
            engram = {
                "projection": self.load_linear_columns(
                    prefix + ".engram.wkv",
                    ((head * 256, (head + 1) * 256) for head in range(0, 24)),
                ),
                "weight": persistent_copy(
                    self.load_tensor(prefix + ".engram.q_weight", dtype=torch.float32, temporary=True)
                    * self.load_tensor(prefix + ".engram.k_weight", dtype=torch.float32, temporary=True)
                ),
            }
        return LayerWeights(result, routed, residual, engram)


def load_tp1_model_weights(
    manifest,
    device: torch.device,
    *,
    shard: TensorParallelShard,
    hot_ids_per_layer: list[list[int]],
    cold_order_per_layer: list[list[int]] | None = None,
    hybrid_runtime: HybridMoeRuntime,
    progress=None,
    dspark: bool = False,
    confidence: bool = False,
    draft_head_quantization: str | None = None,
    markov_head_quantization: str | None = None,
    include_vision: bool = False,
    weight_overlay_path: str | None = None,
    use_shared_arena: bool = False,
) -> ModelWeights:
    config = ModelConfig.load(manifest.metadata_path)
    before = allocated_tensor_bytes(device)
    with XFlareDeepSeekWeightLoader(
        manifest,
        device,
        shard=shard,
        hot_ids_per_layer=hot_ids_per_layer,
        cold_order_per_layer=cold_order_per_layer,
        hybrid_runtime=hybrid_runtime,
        progress=progress,
        dspark=dspark,
        include_vision=include_vision,
        weight_overlay_path=weight_overlay_path,
        use_shared_arena=use_shared_arena,
    ) as loader:
        embedding, norm = loader.load_tensors(("embed.weight", "norm.weight"))
        head = loader.load_padded_tensor("head.weight", rows=shard.padded_partition(129280, alignment=64))
        layers = tuple(loader.load_layer(i) for i in range(config.layers))
        hybrid_runtime.bind_next_layer_attn_l2(
            {i: (i + 1) % config.layers for i in range(config.layers)}
        )
        if progress is not None and hybrid_runtime.layer_next_attn_l2:
            sample_views = hybrid_runtime.layer_next_attn_l2.get(0, (None, None, None))
            sample_mib = sum(v.numel() for v in sample_views if v is not None) / (1024.0 * 1024.0)
            progress(
                f"Registered P2-1/P2-2 decode fusions: {len(hybrid_runtime.layer_router_weights)} Pre-Gate routers, "
                f"{len(hybrid_runtime.layer_next_attn_l2)} L2 MLA prefetch maps ({sample_mib:.1f} MiB/layer)"
            )
        if weight_overlay_path is not None:
            if loader._overlay_applied != len(loader._overlay_keys):
                raise RuntimeError(
                    f"Weight overlay mismatch: applied {loader._overlay_applied} of {len(loader._overlay_keys)} tensors from {weight_overlay_path}"
                )
            if progress is not None:
                progress(
                    f"Applied bit-exact weight overlay: {loader._overlay_applied}/{len(loader._overlay_keys)} tensors from {Path(weight_overlay_path).name}"
                )
        draft = (
            DSparkWeights.load(
                loader,
                confidence=confidence,
                vocabulary_parallel_sampling=False,
                markov_head_quantization=markov_head_quantization,
            )
            if dspark
            else None
        )
        if draft is not None:
            if draft_head_quantization == "nvfp4":
                draft = replace(draft, draft_head=nvfp4_draft_head(head))
            elif draft_head_quantization == "mxfp8":
                draft = replace(draft, draft_head=mxfp8_draft_head(head))
            if markov_head_quantization == "nvfp4":
                draft = replace(draft, markov_head=nvfp4_draft_head(draft.markov_head))
            elif markov_head_quantization == "fp8":
                draft = replace(draft, markov_head=fp8_markov_head(draft.markov_head))
        vision = (
            {
                name: loader.load_tensor(name)
                for name in loader._sources
                if name.startswith(("vision.", "aligner.", "image_"))
            }
            if (include_vision and config.vision is not None)
            else None
        )
    return ModelWeights(
        config, shard, embedding, norm, head, layers, draft,
        allocated_tensor_bytes(device) - before, vision, None,
    )


@dataclass(frozen=True)
class XFlareTP1Config(BasePreparationConfig):
    """SM120 TP1 preparation config (no artificial SM103-only single-GPU block)."""

    parameters: DeepSeek41Parameters = field(default_factory=lambda: RECIPE.parameters)
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    context: int = 524288
    minimum_pages: int = 8
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    speculation_reference_graphs: bool = False
    sm103: Any = None
    hot_slots: int = 4
    elastic_hot_slots: int = 0
    weight_overlay_path: str | None = None
    hot_profile_path: str | None = None
    weighted_knapsack: bool = False
    host_mode: str = "stub"
    stage_prefill: bool = False
    stage_dma: bool = True
    stage_tile_experts: int = 32
    stage_min_tokens: int = 8192
    stage_ring_bufs: int = 2
    max_moe_chunk_tokens: int = 16384
    layer_major_prefill: bool = False
    lm_sub_chunk: int = SUB_CHUNK_TOKENS
    extra_mid_buckets: tuple[int, ...] = ()
    dynamic_hot_swap: bool = False
    cpushare_prefill: bool = False
    context_recall: bool = False
    recall_tier: str = "auto"
    include_vision: bool = False

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def dspark(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str | None:
        return None if self.parameters.speculation is None else self.parameters.speculation.method

    @property
    def is_dfly2(self) -> bool:
        return self.dspark and self.speculative_method == "dfly2"

    @property
    def draft_body_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_body_quantization

    @property
    def draft_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def vocabulary_parallel_sampling(self) -> bool:
        return False

    @property
    def stream_overlap(self) -> bool:
        return self.parameters.stream_overlap.enabled

    @property
    def expert_scale_compression(self) -> str | None:
        return None  # Native b12x MXFP4

    @property
    def mla_compute_mode(self) -> str:
        return self.parameters.mla_compute_mode

    @property
    def row_shard_prefill(self) -> bool:
        return False

    @property
    def row_shard_attention(self) -> bool:
        return False

    @property
    def packed_verification(self) -> bool:
        return bool(self.parameters.speculation and self.parameters.speculation.packed_verification)

    @property
    def draft_prefix_selection(self) -> str:
        if self.parameters.speculation is None:
            return "cpu"
        return self.parameters.speculation.draft_prefix_selection

    @property
    def request_capacity(self) -> int:
        return request_capacity(self.max_active)

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        if self.layer_major_prefill:
            sub_c = int(self.lm_sub_chunk)
            if sub_c <= 0:
                raise ValueError(f"lm_sub_chunk must be positive, got {sub_c}")
            if self.prefill_chunk_size > sub_c and self.prefill_chunk_size % sub_c != 0:
                raise ValueError(
                    f"layer_major_prefill requires prefill_chunk_size ({self.prefill_chunk_size}) "
                    f"to be divisible by lm_sub_chunk ({sub_c})"
                )
            if self.prefill_chunk_size > sub_c and sub_c > int(self.max_moe_chunk_tokens):
                raise ValueError(
                    f"layer_major_prefill requires lm_sub_chunk ({sub_c}) <= "
                    f"max_moe_chunk_tokens ({self.max_moe_chunk_tokens})"
                )
            if self.prefill_chunk_size >= 65536:
                # Compact graph ladder with 24576 midpoint (cuts 18K..24K prefill padding by 25% vs 32768 while
                # sharing the Layer-Major scratch pool cleanly), plus optional mid buckets (e.g. 1536).
                base_ladder = {128, 256, 512, 1024, 2048, 4096, 8192, 16384, 24576, 32768, 65536, 98304, 131072}
                for eb in self.extra_mid_buckets:
                    b = int(eb)
                    if b >= 128 and b % 128 == 0 and b <= self.prefill_chunk_size:
                        base_ladder.add(b)
                ladder = tuple(sorted(base_ladder))
                caps = [
                    c
                    for c in ladder
                    if c <= self.prefill_chunk_size and (c <= sub_c or c % sub_c == 0)
                ]
                if self.prefill_chunk_size not in caps:
                    caps.append(self.prefill_chunk_size)
                return tuple(caps)
        caps = prefill_capacities(self.prefill_chunk_size)
        if self.extra_mid_buckets:
            s = set(caps)
            for eb in self.extra_mid_buckets:
                b = int(eb)
                if b >= 128 and b % 128 == 0 and b <= self.prefill_chunk_size:
                    s.add(b)
            caps = tuple(sorted(s))
        if self.layer_major_prefill:
            sub_c = int(self.lm_sub_chunk)
            caps = tuple(c for c in caps if c <= sub_c or c % sub_c == 0)
        return caps

    @property
    def batch_capacities(self) -> tuple[int, ...]:
        return tuple(reversed(batch_capacities(self.max_active)))

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.dspark else 0

    @property
    def draft_block_size(self) -> int:
        return self.draft_tokens

    @property
    def speculative_shapes(self):
        from ignition.components.capacity import speculative_shapes

        return (
            tuple(
                (batch, width)
                for batch, width in speculative_shapes(
                    self.max_active, self.speculative_widths, self.speculative_token_capacity
                )
                if width == 1
            )
            if self.dspark
            else ()
        )

    @property
    def packed_speculative_shapes(self):
        from ignition.components.capacity import packed_speculative_shapes

        return (
            packed_speculative_shapes(
                self.max_active,
                max(self.speculative_widths),
                self.speculative_token_capacity,
                self.speculative_graph_budget,
            )
            if self.draft_tokens
            else ()
        )

    @property
    def decode_tokens(self) -> int:
        return max(
            self.request_capacity,
            max((tokens for _, tokens in self.packed_speculative_shapes), default=0),
        )

    @property
    def completion_token_capacity(self) -> int:
        return max(self.speculative_widths) if self.dspark else 1


def _install_upstream_attention_output_compat() -> None:
    """Shim upstream hyperflare-recipes merge regression (d9d1af0) where
    `attention_output.py` lost `candidate_inputs` and `_BenchmarkFixture`."""
    import hyperflare_recipes.components.attention_output as _ao

    if not hasattr(_ao, "candidate_inputs"):
        from hyperflare_recipes.fixtures.resources import candidate_inputs

        _ao.candidate_inputs = candidate_inputs
    if not hasattr(_ao, "_BenchmarkFixture"):
        class _BenchmarkFixture:
            def __init__(self, *items):
                self.items = items

        _ao._BenchmarkFixture = _BenchmarkFixture


@torch.no_grad()
@with_autotune_effort
def prepare_rank_tp1(snapshot, config: XFlareTP1Config, *, progress=None, core_storage=None) -> PreparedModel:
    """Prepare a single-GPU SM120 TP1 DeepSeek-V4.1-Flash Core using standard b12x + HybridMoE."""
    _install_upstream_attention_output_compat()
    _install_b12x_sm110_split_lagged_fix()
    _install_side_stream_compile_guard()
    install_prepared_routed_experts_hook()
    from .hybrid_moe import install_pregate_hooks
    from .ops import configure_persisting_l2
    install_pregate_hooks()
    install_fast_ngram_copy_hook()
    if core_storage is None:
        raise ValueError("XFlare TP1 preparation requires core_storage")
    if len(config.devices) != 1:
        raise ValueError(f"XFlare TP1 expects exactly 1 GPU, got {config.devices}")
    _ = config.prefill_capacities

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(0, 1)
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    configure_persisting_l2(device)
    cap = torch.cuda.get_device_capability(device)
    if cap == (10, 3):
        raise ValueError("XFlare SM120 TP1 path targets SM120/SM121 (b12x), not SM103")

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
    metadata_path = manifest.metadata_path
    from hyperflare_recipes.components.model import validate_max_position_embeddings
    validate_max_position_embeddings(metadata_path, config.context, recipe="DeepSeek V4.1")

    coordinator = None
    eff_elastic_slots = (
        max(0, int(config.elastic_hot_slots))
        if (config.hot_slots > 0 and config.dynamic_hot_swap and config.host_mode == "mailbox")
        else 0
    )
    eff_stage_ring_bufs = max(2, min(8, int(config.stage_ring_bufs)))
    # Allocate the contiguous Stage-DMA arena whenever elastic hot slots alias it (`eff_elastic_slots > 0`)
    # OR multi-slot Stage-Ring (`eff_stage_ring_bufs >= 3`, e.g. `ring3` = 1.68 GiB = +0.56 GiB over 2-buf)
    # is active. When `eff_elastic_slots == 0`, keep `lm_ws_bytes = 0` so Layer-Major scratch still shares
    # Ignition's `graph_pool` (saving ~1.76 GiB VRAM and preserving ~1.47M VRAM KV tokens!).
    use_shared_arena = bool(
        config.host_mode == "mailbox"
        and config.stage_prefill
        and config.stage_dma
        and (eff_elastic_slots > 0 or eff_stage_ring_bufs >= 3)
    )
    if config.layer_major_prefill and config.stage_prefill:
        from .hybrid_moe import MAX_BATCH_PREFILL_TOKENS
        lm_min_cap = min(
            (c for c in config.prefill_capacities if c > int(config.lm_sub_chunk) and c % int(config.lm_sub_chunk) == 0),
            default=int(config.lm_sub_chunk) * 2,
        )
        lm_stage_floor = min(
            (
                c
                for c in config.prefill_capacities
                if c > max(int(config.lm_sub_chunk), MAX_BATCH_PREFILL_TOKENS)
                and c % int(config.lm_sub_chunk) == 0
            ),
            default=max(lm_min_cap, MAX_BATCH_PREFILL_TOKENS * 2),
        )
        if int(config.stage_min_tokens) > lm_stage_floor:
            raise ValueError(
                f"stage_min_tokens ({config.stage_min_tokens}) exceeds smallest post-BatchPrefill Layer-Major capacity "
                f"({lm_stage_floor}); refusing to downgrade large-chunk Layer-Major Stage-DMA prefill"
            )
    hybrid_cfg = HybridMoeConfig(
        num_layers=40,
        num_experts=384,
        hidden_size=5120,
        intermediate_size=2304,
        top_k=6,
        hot_slots=config.hot_slots,
        host_mode=config.host_mode,
        stage_prefill=config.stage_prefill,
        stage_dma=config.stage_dma,
        stage_tile_experts=int(config.stage_tile_experts),
        stage_min_tokens=int(config.stage_min_tokens),
        max_moe_chunk_tokens=int(config.max_moe_chunk_tokens),
        dynamic_hot_swap=config.dynamic_hot_swap,
        cpushare_prefill=config.cpushare_prefill,
        elastic_hot_slots=eff_elastic_slots,
        stage_ring_bufs=eff_stage_ring_bufs,
    )
    hybrid_rt = HybridMoeRuntime(hybrid_cfg, device=device, core_storage=core_storage)
    eff_recall_tier = (
        resolve_recall_tier(config.recall_tier, world_size=1, max_active=config.max_active)
        if (config.context_recall and config.dspark and config.host_mode == "mailbox")
        else "v3"
    )
    recall_state = (
        RecallState(device, mailbox_view=hybrid_rt.mailbox.device_view, tier=eff_recall_tier)
        if (config.context_recall and config.dspark and config.host_mode == "mailbox")
        else None
    )
    has_hot_profile = bool(config.hot_profile_path and Path(config.hot_profile_path).is_file())
    hot_ids = load_hot_expert_profile(
        config.hot_profile_path,
        num_layers=40,
        num_experts=384,
        hot_slots=config.hot_slots,
        weighted_knapsack=config.weighted_knapsack,
    )
    cold_order = (
        load_hot_expert_profile(
            config.hot_profile_path,
            num_layers=40,
            num_experts=384,
            hot_slots=384,
            weighted_knapsack=False,
        )
        if has_hot_profile
        else None
    )

    with core_storage.transient():
        weights = load_tp1_model_weights(
            manifest,
            device,
            shard=shard,
            hot_ids_per_layer=hot_ids,
            cold_order_per_layer=cold_order,
            hybrid_runtime=hybrid_rt,
            progress=progress,
            dspark=config.dspark,
            confidence=config.draft_tokens > 0,
            draft_head_quantization=config.draft_head_quantization,
            markov_head_quantization=config.markov_head_quantization,
            include_vision=config.include_vision,
            weight_overlay_path=config.weight_overlay_path,
            use_shared_arena=use_shared_arena,
        )
        release_unused()

    lm_sub_chunk = int(config.lm_sub_chunk)
    lm_arena_pool = None
    shared_arena_bytes = 0
    if use_shared_arena:
        lm_ws_bytes = 0
        if (
            eff_elastic_slots > 0
            and config.layer_major_prefill
            and config.prefill_chunk_size > lm_sub_chunk
        ):
            eff_moe_chunk = min(config.prefill_chunk_size, int(config.max_moe_chunk_tokens))
            est_moe_ws = int(832 * 1024 * 1024 * eff_moe_chunk // 16384)
            lm_ws_bytes = LayerMajorPreparedDecoder.estimate_workspace_bytes(
                max_tokens=config.prefill_chunk_size,
                hidden=5120,
                top_k=6,
                sub_chunk=lm_sub_chunk,
                moe_chunk_tokens=eff_moe_chunk,
                max_moe_ws_bytes=est_moe_ws,
                engram_enabled=True,
            )
        if core_storage is not None and lm_ws_bytes > 0:
            lm_arena_pool = core_storage.scratch_pool()
        shared_arena_bytes = hybrid_rt.allocate_and_bind_b12x_shared_arena(
            lm_workspace_bytes=lm_ws_bytes,
            swiglu_limit=weights.config.text["swiglu_limit"],
            lm_pool=lm_arena_pool,
        )
        if lm_arena_pool is not None and hybrid_rt.lm_arena_u8 is None:
            lm_arena_pool = None
        if progress is not None and shared_arena_bytes > 0:
            lm_b = hybrid_rt.lm_arena_u8.nbytes if hybrid_rt.lm_arena_u8 is not None else lm_ws_bytes
            progress(
                f"Allocated split Stage-DMA / LM-Workspace / +{eff_elastic_slots} Elastic-Hot arena: "
                f"{shared_arena_bytes / (1 << 30):.3f} GiB (stage={hybrid_rt.stage_ring_bytes / (1 << 30):.3f} GiB, "
                f"lm_scratch_pool={lm_b / (1 << 30):.3f} GiB, pooled={lm_arena_pool is not None})"
            )

    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient(allow_pinned=True))
    if progress is not None:
        progress(f"Resident TP1 model tensors ({config.hot_slots} hot slots/layer): {weights.allocated_bytes / (1 << 30):.3f} GiB")

    sequence = torch.zeros(1, dtype=torch.int64, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    tables = Tables.prepare(
        manifest,
        weights.config,
        tokens=max(config.prefill_chunk_size, config.decode_tokens),
        device=device,
        sequence=sequence,
        frame=frame,
        host_allocator=core_storage.host_allocate,
        progress=progress,
        shard=shard,
    )

    with phase(progress, "Allocate model state"):
        layout = continuation_layout(weights.config, dspark=config.dspark, dfly2=False)
        snapshots = layout.snapshot_capacity(config.snapshot_budget_bytes)
        if snapshots < 1:
            raise ValueError("snapshot budget must hold a complete DeepSeek continuation")
        slots, blocks = config.request_capacity, config.context // PAGE_TOKENS
        execution_rows = slots * (max(config.speculative_widths) if config.dspark else 1)
        state_rows = snapshots + execution_rows
        pages = (config.prefill_chunk_size + PAGE_TOKENS - 1) // PAGE_TOKENS + 2 * slots
        if config.kv_pages is not None:
            pages = config.kv_pages
        bytes_per_page = page_bytes(weights.config)
        total_memory = virtual_device_memory(device, None, tuning_replica=config.tuning_replica)
        pool = ContinuationPool.allocate(
            weights.config,
            state_rows + 1,
            pages,
            device,
            storage=core_storage,
            maximum_pages=total_memory // bytes_per_page,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=min(state_rows + 1, 1 + execution_rows + slots),
            dspark=config.dspark,
            dfly2=False,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=129280, capacity=slots)
        inputs = BatchInputs.allocate(config.prefill_chunk_size, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=129280, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        completion = CompletionOutputs.allocate(
            (2, slots, VECTOR_TOKENS_FIELD + config.completion_token_capacity), device=device
        )
        verification_samples = (
            slots * max(config.speculative_widths)
            if config.packed_verification
            else config.decode_tokens
        )
        collective = prefill_collective = vocabulary_collective = result_collective = draft_vocabulary_collective = None
        tables = replace(tables, readiness_runtime=None)

        overlay_sha256 = None
        if config.weight_overlay_path:
            ov_h = hashlib.sha256()
            with open(config.weight_overlay_path, "rb") as ov_f:
                while True:
                    blk = ov_f.read(4 * 1024 * 1024)
                    if not blk:
                        break
                    ov_h.update(blk)
            overlay_sha256 = ov_h.hexdigest()

        identity_payload = {
            "config": json.loads((metadata_path / "config.json").read_text()),
            "headers": [s.header_sha256 for s in manifest.shards],
            "weight_overlay_sha256": overlay_sha256,
            "world_size": 1,
            "contract": "xflare.deepseek41.tp1.v1",
            "hot_slots": config.hot_slots,
            "elastic_hot_slots": eff_elastic_slots,
            "use_shared_arena": use_shared_arena,
            "draft_tokens": config.draft_tokens,
            "host_mode": config.host_mode,
            "stage_prefill": config.stage_prefill,
            "stage_dma": config.stage_dma,
            "stage_tile_experts": int(config.stage_tile_experts),
            "stage_ring_bufs": eff_stage_ring_bufs,
            "max_moe_chunk_tokens": int(config.max_moe_chunk_tokens),
            "layer_major_prefill": config.layer_major_prefill,
            "lm_sub_chunk": lm_sub_chunk,
            "xflare_r4_opt": 6 if use_shared_arena else 5,
            "dynamic_hot_swap": config.dynamic_hot_swap,
            "cpushare_prefill": config.cpushare_prefill,
            "context_recall": config.context_recall,
            "recall_tier": eff_recall_tier if recall_state is not None else "none",
            "xflare_dispatch_abi": (
                9
                if eff_elastic_slots > 0
                else (
                    7
                    if (config.stage_prefill and config.stage_dma) or config.cpushare_prefill or config.context_recall
                    else (5 if (config.dynamic_hot_swap and config.stage_prefill) else (4 if config.dynamic_hot_swap else 3))
                )
            ),
            "draft_head_quantization": config.draft_head_quantization,
            "markov_head_quantization": config.markov_head_quantization,
            "native_dense_activations": config.native_dense_activations,
            "mla_compute_mode": config.mla_compute_mode,
            "include_vision": config.include_vision,
        }
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            autotune_effort=config.autotune_effort,
            tuning_replica=config.tuning_replica,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            device=device,
            checkpoint=identity,
            workload_schema="deepseek41-text",
            numerical_policy="default",
            coordinator=coordinator,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
        )
        session.__enter__()
        session.register_benchmark_resource("continuations", pool, restore=pool.clear_for_preparation)
        arena = ScratchArena(device, overlap=config.stream_overlap)
        session.register_scratch(arena)
        examples = {}
        candidate_tokens = config.prefill_chunk_size
        if (
            weights.config.decoder_start is not None
            and weights.config.text["candidate_source_layer_id"] >= weights.config.decoder_start
        ):
            candidate_tokens = min(candidate_tokens, 128)
        if config.layer_major_prefill:
            non_lm_caps = [
                c
                for c in config.prefill_capacities
                if c <= lm_sub_chunk or c % lm_sub_chunk != 0
            ]
            standard_prefill_cap = max(non_lm_caps, default=min(config.prefill_chunk_size, lm_sub_chunk))
        else:
            standard_prefill_cap = config.prefill_chunk_size
        prefill_storage = Scratch.allocate(
            standard_prefill_cap, 1, 1, device, candidate_tokens=min(candidate_tokens, standard_prefill_cap)
        )
        scored_storage = (
            Scratch.allocate(config.prefill_chunk_size, 1, 1, device, candidate_tokens=config.prefill_chunk_size)
            if config.prompt_logprobs
            else None
        )
        decoder_storage = Scratch.allocate(config.decode_tokens, verification_samples, 1, device)
        vision_state = vision_inputs = vision_prefill = vision_max = vision_storage = feature_pool = None
        if weights.vision is not None:
            vision_inputs = VisionInputs.allocate(device, patches=max(PATCH_CAPACITIES))
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            feature_pool = core_storage.scratch_pool()
            with feature_pool:
                feature_arena = torch.zeros(
                    (config.image_concurrency, 4096, weights.vision["image_start"].numel()),
                    dtype=torch.bfloat16,
                    device=device,
                )
            vision_state = VisionState(
                weights.vision,
                inputs,
                vision_prefill,
                requests,
                features=4096,
                token_base=129280,
                sentinel_names=("image_start", "image_start", "image_newline", "image_end"),
                feature_type=1,
                image_slots=config.image_concurrency,
                arena=feature_arena,
            )
            vision_storage = {}

        decoder_factory, draft_factory = _forward_factories(
            config.mla_compute_mode,
            vision=vision_state,
            draft_vocabulary_runtime=None,
            kv_runtime=None,
            examples=examples,
            row_shard_prefill=False,
            row_shard_attention=False,
            dfly2=False,
        )
        buffers = dict(
            inputs.buffers(),
            **tables.buffers(),
            **commands.buffers(),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        hybrid_rt.register_buffers(buffers)
        lookahead_inputs = (
            LookaheadInputs.allocate(config.prefill_chunk_size, config.request_capacity, device)
            if tables.prefetch_mailboxes
            else None
        )
        if lookahead_inputs is not None:
            buffers.update(lookahead_inputs.buffers())
        if vision_state is not None:
            buffers.update(vision_inputs.buffers(), **vision_prefill.buffers())

        forwards, signatures, metadata, scratch = {}, {}, {}, {}
        speculation = None
        if config.dspark:
            from hyperflare_recipes.components.dspark import DSparkForwards, SpeculativePreparation

            speculation = SpeculativePreparation(
                weights,
                tables,
                pool,
                requests,
                inputs,
                decoder_storage,
                draft_tokens=config.draft_tokens,
                completion=completion,
                frame=frame,
                sequence=sequence,
                session=session,
                workspace=arena,
                runtime=None,
                vocabulary_runtime=None,
                markov_runtime=None,
                coordinator=coordinator,
                result_runtime=None,
                block_proposal_broadcast=True,
                vocabulary_parallel_sampling=False,
                sampling_runtime=None,
                logprob_runtime=None,
                forwards=DSparkForwards(
                    decoder_factory, DraftScratch, _CONTEXT, draft_factory, PreparedMarkov
                ),
                block_size=None,
                logit_offset=0,
            )

    scoring = PromptScoring.allocate(
        config, device, buffers, frame=frame, group=None, ipc=None, runtime=None, coordinator=coordinator
    )
    del manifest
    from ignition.preparation import runtime_core_pb2 as _pb2

    modes = serving_modes(config.dspark, config.mtp_only)
    has_terminal_prefill = hasattr(_pb2, "TERMINAL_PREFILL") and weights.config.decoder_start is not None
    terminal_capacities = frozenset(
        terminal_prefill_capacities(config.prefill_capacities, has_terminal_op=has_terminal_prefill)
    )
    count = (
        len(modes)
        * (
            prefill_graph_count(config.prefill_capacities, scoring)
            + len(terminal_capacities)
            + 4 * len(config.batch_capacities)
        )
        + len(config.speculative_shapes)
        + len(config.packed_speculative_shapes)
        + (len(config.batch_capacities) if False in modes else 0)
    )
    count += len(PATCH_CAPACITIES) if vision_state is not None else 0
    catalog_bytes: dict[str, int] = {}
    catalog_previous = torch.cuda.memory_allocated(device)

    with phase(progress, "Construct SM120 TP1 graph catalog", total=count) as stage:
        def add(name, forward, kind, rows, tokens, fields, *, enabled=None, packed_tokens=0, draft_tokens=None):
            nonlocal catalog_previous
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind,
                rows,
                tokens,
                tuple(fields),
                speculation_enabled=enabled,
                packed_token_capacity=packed_tokens,
                draft_tokens=draft_tokens,
                confidence_width=draft_tokens if "speculative_prefix_limits" in fields else 0,
            )
            allocated = torch.cuda.memory_allocated(device)
            catalog_bytes[kind] = catalog_bytes.get(kind, 0) + allocated - catalog_previous
            catalog_previous = allocated
            stage.update(advance=1)

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for kind, mode, capacities in prefill_modes(
                config.prefill_capacities, () if enabled else config.batch_capacities, scoring
            ):
                for capacity in capacities:
                    variants = (
                        (("prefill", True, False), ("terminal_prefill", False, True))
                        if kind == "prefill" and capacity in terminal_capacities
                        else ((kind, False, True),)
                    )
                    for graph_kind, encoder_only, sample in variants:
                        rows = 1 if mode == "prefill" else capacity
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        metadata[name] = Metadata.allocate(capacity, rows, blocks, device)
                        # Round 4: Keep Engram lookahead enabled on ALL prefill graphs (Round 3 CUPTI proved
                        # disabling lookahead saves 502 ms _copy_requests but incurs +4,258 ms synchronous
                        # Optane Engram stalls between 64K chunks -> 8.5x net win keeping lookahead on!).
                        use_lookahead = graph_kind == "prefill" and lookahead_inputs is not None
                        if (
                            mode == "prefill"
                            and config.layer_major_prefill
                            and capacity > lm_sub_chunk
                            and capacity % lm_sub_chunk == 0
                            and graph_kind != "scored_prefill"
                        ):
                            sub_scratch = prefill_storage.rows(lm_sub_chunk, 1)
                            decoder = LayerMajorPreparedDecoder(
                                mode_weights,
                                tables,
                                sub_scratch,
                                metadata[name],
                                pool,
                                session=session,
                                name=name,
                                workspace=arena,
                                mla_compute_mode=config.mla_compute_mode,
                                examples=examples,
                                encoder_only=encoder_only,
                                lookahead_inputs=lookahead_inputs if use_lookahead else None,
                                vision=vision_state,
                                sub_chunk=lm_sub_chunk,
                                max_capacity=max(config.prefill_capacities),
                            )
                        else:
                            storage = prefill_storage if mode == "prefill" else decoder_storage
                            if graph_kind == "scored_prefill":
                                storage = scored_storage
                            scratch[name] = storage.rows(capacity, rows)
                            decoder = decoder_factory(
                                mode_weights,
                                tables,
                                scratch[name],
                                metadata[name],
                                pool,
                                mode=mode,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                runtime=None,
                                suffix_runtime=None,
                                vocabulary_runtime=None,
                                coordinator=coordinator,
                                session=session,
                                name=name,
                                workspace=arena,
                                encoder_only=encoder_only,
                                lookahead_inputs=lookahead_inputs if use_lookahead else None,
                            )
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            metadata[name],
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            input_vocabulary=INPUT_VOCABULARY if vision_state is not None else None,
                            validate_prefill=(
                                vision_state.validate_prefill
                                if vision_state is not None and mode == "prefill"
                                else None
                            ),
                        )
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=None,
                            coordinator=coordinator,
                            session=session,
                            name=name + ".generation",
                            workspace=arena,
                            context_factory=PreparedContext if graph_kind == "scored_prefill" else _CONTEXT,
                            sample=sample,
                        )
                        forward = wrap_recall_prefill(forward, recall_state, graph_kind)
                        fields = (
                            (*forward_inputs, "vision_token_indices", "vision_feature_slot")
                            if mode == "prefill" and vision_state is not None
                            else forward_inputs
                        )
                        if use_lookahead:
                            fields = (*fields, "lookahead_token_ids", "lookahead_query_lengths")
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled=enabled)

        def add_spec(name, forward, kind, rows, tokens, fields, **kw):
            forward = wrap_recall_speculative(forward, recall_state, kind)
            add(name, forward, kind, rows, tokens, fields, **kw)

        confidence = _prepare_speculation_catalog(
            config,
            speculation,
            add=add_spec,
            buffers=buffers,
            forward_inputs=forward_inputs,
            host_allocate=core_storage.host_allocate,
            device=device,
        )
        if vision_state is not None:
            vision_max = VisionScratch.allocate(max(PATCH_CAPACITIES), device, hidden=5120)
            for capacity in reversed(PATCH_CAPACITIES):
                name = f"vision{capacity}"
                vision_storage[capacity] = vision_max.rows(capacity)
                encoder = PreparedVision(
                    weights.vision, vision_storage[capacity], vision_inputs,
                    session=session, workspace=arena, name=name
                )
                add(
                    name,
                    PreparedVisionGeneration(encoder, vision_state, completion, frame, sequence),
                    "vision",
                    1,
                    capacity,
                    (*vision_inputs.buffers(), "vision_feature_slot"),
                )
        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in modes:
            suffix = "-no-mtp" if config.dspark and not enabled else ""
            mode_weights = weights if enabled else replace(weights, draft=None)
            for capacity in config.batch_capacities:
                name = f"resume{capacity}" + suffix
                forward = PreparedResume(
                    mode_weights, requests, pool, inputs, completion, frame, sequence,
                    rows=capacity, runtime=None, vocabulary_runtime=None,
                    coordinator=coordinator, session=session, name=name,
                    logits_dtype=torch.float32, workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled=enabled)
                for mode in ("init", "restore", "snapshot"):
                    name = f"{mode}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        mode, requests, pool, commands, inputs, completion, frame, sequence,
                        runtime=None, coordinator=coordinator, session=session, name=name,
                        capacity=capacity, admission_buffers=admission, draft_state=enabled,
                    )
                    fields = (
                        row_inputs
                        if mode == "snapshot"
                        else ("request_state_rows", *admission.__dataclass_fields__)
                    )
                    add(name, forward, mode, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled=enabled)

    transient.close()
    release_unused()
    torch.cuda.empty_cache()

    def materialize():
        if feature_pool is not None:
            feature_pool.materialize()
        if lm_arena_pool is not None:
            lm_arena_pool.materialize()
        pool.clear_for_preparation()
        release_unused()
        torch.cuda.empty_cache()

    if feature_pool is not None:
        feature_pool.release_backing()
    if lm_arena_pool is not None:
        lm_arena_pool.release_backing()
    try:
        with phase(progress, "Prepare and tune SM120 kernels") as stage, core_storage.transient(allow_pinned=True):
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        if speculation is not None:
            speculation.release_examples()
        hybrid_rt.release_examples()
        freed_lm_disp = 0
        for _t in examples.pop("_lm_disposable_storages", ()):
            if _t.is_cuda and _t.untyped_storage().nbytes() > 0:
                freed_lm_disp += _t.untyped_storage().nbytes()
                _t.untyped_storage().resize_(0)
        metadata.clear()
        scratch.clear()
        examples.clear()
        vision_max = vision_storage = None
        prefill_storage = decoder_storage = scored_storage = storage = decoder = batch = None
        arena.release_preparation()
        release_unused()
        torch.cuda.empty_cache()
        if progress is not None and freed_lm_disp:
            progress(
                f"Released {freed_lm_disp / (1 << 20):.1f} MiB LM example storages "
                f"(PyTorch alloc={torch.cuda.memory_allocated(device) / (1 << 30):.2f} GiB)"
            )
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=None,
            coordinator=coordinator,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=materialize,
            warmup_storage=core_storage,
            compile_kinds=(
                ("decode", "resume", "speculative", "vision")
                if (config.layer_major_prefill or (config.stage_prefill and config.stage_dma))
                else ("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "speculative", "vision")
            ),
        )
        if core_storage is not None and config.retain_graphs:
            try:
                from ignition.preparation.execution import set_graph_instantiation_flags
                for g_name, graph in graphs.items():
                    if hasattr(graph, "raw_cuda_graph") and graph.raw_cuda_graph():
                        set_graph_instantiation_flags(graph, 9)
            except ImportError:
                pass
    except Exception:
        hybrid_rt.close()
        raise
    finally:
        if feature_pool is not None:
            feature_pool.materialize()
        if lm_arena_pool is not None:
            lm_arena_pool.materialize()

    session.freeze()
    pool.clear_for_preparation()
    hybrid_rt.reset_for_export()
    if recall_state is not None:
        recall_state.reset_for_export()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()
    free, total = torch.cuda.mem_get_info(device)

    assets = {role: {"path": str(path)} for role, path in (("tokenizer", metadata_path / "tokenizer.json"),)}
    buffers["request_pending_token"] = requests.pending_token
    server_config = {
        "identity": identity,
        "model_id": snapshot.name,
        "max_sequence_tokens": config.context,
        "prefill_chunk_size": config.prefill_chunk_size,
        "pages": pages,
        "state_rows": state_rows,
        "snapshots": snapshots,
        "page_tokens": PAGE_TOKENS,
        "frontend": prepare_frontend(
            metadata_path,
            eos_token_ids=[1],
            prompt_encoder=PromptEncoder.DEEPSEEK_V41,
            image_spec=DEEPSEEK41_IMAGE_SPEC if vision_state is not None else None,
        ),
        "sampling_defaults": RECIPE.sampling_defaults.as_dict(),
        "assets": assets,
        "model_contract": prepare_contract(
            signatures,
            buffers,
            pool,
            image_slots=config.image_concurrency,
            page_tokens=PAGE_TOKENS,
            draft_lag=0 if config.dspark else None,
            embedding_tables=range(len(tables.sources)),
        ),
    }
    memory = {
        "rank": 0,
        "world_size": 1,
        "device": config.devices[0],
        "sm_capability": list(cap),
        "hot_slots": config.hot_slots,
        "elastic_hot_slots": eff_elastic_slots,
        "stage_ring_bufs": eff_stage_ring_bufs,
        "shared_arena_bytes": int(shared_arena_bytes),
        "weight_overlay": config.weight_overlay_path,
        "draft_tokens": config.draft_tokens,
        "draft_head_quantization": config.draft_head_quantization,
        "markov_head_quantization": config.markov_head_quantization,
        "host_mode": config.host_mode,
        "catalog_operand_bytes": catalog_bytes,
        "weights_bytes": weights.allocated_bytes,
        "mapped_host_bytes": hybrid_cfg.mailbox_bytes,
        "expert_scale_compression": None,
        "mla_compute_mode": config.mla_compute_mode,
        "context_recall": recall_state is not None,
        "recall_tier": None if recall_state is None else recall_state.tier,
        "cpushare_prefill": config.cpushare_prefill,
        "vision": vision_state is not None,
        "recall_bytes": 0 if recall_state is None else recall_state.nbytes,
        "dspark": config.dspark,
        "target_logits_dtype": "float32",
        "draft_logits_dtype": "bfloat16" if config.dspark else None,
        "offloaded_bytes": sum(tables.partition(ordinal, 0).rows * 264 for ordinal in range(len(tables.sources))),
        "continuation_bytes": pool.backing.nbytes,
        "state_rows": state_rows,
        "pages": pages,
        "page_bytes": bytes_per_page,
        "page_tokens": PAGE_TOKENS,
        "kv_bytes": pages * bytes_per_page,
        "completion_output_bytes": completion.nbytes,
        "operator_scratch_bytes": arena.nbytes,
        "graphs": len(graphs),
        "graph_names": sorted(graphs.keys()),
        "prefill_capacities": list(config.prefill_capacities),
        "free_device_bytes": free,
        "total_device_bytes": total,
        "headroom_bytes": config.headroom_bytes,
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "compiled_decoder": config.compile_decoder,
    }
    if config.dspark:
        from ignition.components.capacity import speculative_token_capacity
        server_config.update(
            speculative_widths=config.speculative_widths,
            speculative_token_capacity=speculative_token_capacity(
                config.max_active, max(config.speculative_widths), config.speculative_token_capacity
            ),
            speculative_fixed_width=config.speculative_fixed_width,
        )
        memory.update(
            speculative_shapes=list(config.speculative_shapes),
            packed_speculative_shapes=list(config.packed_speculative_shapes),
        )

    disposable = [tables.buffers()]
    if vision_state is not None:
        disposable.append(vision_state.arena)
    for forward in forwards.values():
        if isinstance(forward, PreparedScoredPrefill):
            forward = forward.forward
        if hasattr(forward, "completion") and hasattr(forward.completion, "scratch_tensors"):
            disposable.append(forward.completion.scratch_tensors)

    weight_components = ("embedding", "norm", "head", "vision", "draft")
    model = PreparedModel(
        rebuild_weights=declare_weights(weights, components=weight_components),
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures=signatures,
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *storage_ranges(disposable),
            *completion.zero_ranges(),
            *hybrid_rt.zero_ranges(),
        ),
        export_events=tables.events(),
        embedding_catalog=tables.resident_catalog(),
        core_data=tables,
        resources=(
            scoring, weights, tables, pool, requests, inputs, admission, commands, forwards,
            compiled, stream, graph_pool, session, coordinator, speculation, confidence,
            vision_state, vision_inputs, vision_prefill, feature_pool, hybrid_rt, recall_state,
        ),
        close_resources=tuple(c for c in (scoring, hybrid_rt) if c is not None),
    )
    if confidence is not None:
        model.proposal_confidence = confidence.host_view
    model.xflare_hot_ids = hot_ids
    model.xflare_cold_rank_order = cold_order
    model.xflare_recall_tier = None if recall_state is None else recall_state.tier
    return model


def write_ds41_tp1_hot_init_manifest(
    export_dir: Path | str,
    hot_ids_per_layer: list[list[int]],
    *,
    model_name: str = "",
    layer_formats: list[str] | None = None,
    elastic_hot_slots: int = 0,
    hot_slots: int | None = None,
    cold_rank_order: list[list[int]] | None = None,
    cpushare_prefill: bool = False,
    stage_tile_experts: int = 32,
    stage_min_tokens: int | None = None,
    recall_tier: str = "v3",
) -> Path:
    """Write `xflare_hot_init.json` for DS4.1 TP1 with optional per-layer `cold_rank_order`."""
    return write_hot_init_manifest(
        export_dir,
        hot_ids_per_layer,
        model_name=model_name,
        layer_formats=layer_formats if layer_formats is not None else ["mxfp4"] * len(hot_ids_per_layer),
        elastic_hot_slots=elastic_hot_slots,
        hot_slots=hot_slots,
        cold_rank_order=cold_rank_order,
        cpushare_prefill=cpushare_prefill,
        stage_tile_experts=stage_tile_experts,
        stage_min_tokens=stage_min_tokens,
        recall_tier=recall_tier,
    )
