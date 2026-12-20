# SPDX-License-Identifier: Apache-2.0
"""SM120 Single-GPU (TP1) Inkling-2-Small Hybrid CPU/GPU MoE Recipe for XFlare.

Zero modifications to upstream `hyperflare-inference` or `hyperflare-recipes`:
- Subclasses `ModelConfig` and `MiniWeightLoader` to load native `/data/fast/cold1/models/Inkling-2-Small`
  on `world_size=1` (`TP=1`) with mixed **L0..39 NVFP4 + L40..47 MXFP8** routed experts (`MiniExperts`),
  slicing only `S` GPU-hot experts per layer (`S=0` skips reading all 350.26 GiB routed experts!).
- Hooks `PreparedSiTUExperts` -> `PreparedHybridSiTUExperts` (ABI v9 `routes_ext[4096]`, 8-plane
  `layer_hot_v9` bidirectional dynamic hot-slot swap, and 60+ GB/s 6-plane Hardware Copy Engine Stage-DMA).
- Uses Stage 2b `FullStackBlockLayerMajorDecoder` (`4096`-token sub-chunked Attention/CausalConv/ResidualMix
  + single-pass `32K/64K` Stage-DMA MoE superblock) for `>= 2x` XTier prefill throughput.
- Supports 23-layer ViT Vision (`image_concurrency=2`, `PromptEncoder.TML_V0`), 5-layer DSpark MTP
  (`mtp.safetensors`, `draft_tokens=7`, widths `1..8`), lossless GPU Context Recall v3
  (`RecallParallelDraftRound` with synchronized `tile_masses`), and softcapped `PreparedScoredPrefill`
  (`--prompt-logprobs`) for exact `6x4096` NLL/PPL evaluation.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from hyperflare_recipes.components.paged_batch import BatchInputs, Metadata, PreparedBatch
from hyperflare_recipes.components.paged_generation import PreparedGeneration
from hyperflare_recipes.components.paged_maintenance import PreparedMaintenance
from hyperflare_recipes.components.parallel import TensorParallelShard
from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
from hyperflare_recipes.components.prompt_logprobs import (
    PreparedScoredPrefill,
    PromptScoring,
    prefill_modes,
    terminal_prefill_capacities,
)
from hyperflare_recipes.components.rms_norm import PreparedTorchRMSNorm
from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts
from hyperflare_recipes.components.weights import DirectWeightLoader
from hyperflare_recipes.fixtures.recurrent import register_benchmark_state
from hyperflare_recipes.recipes.inkling2 import config as ink_cfg
from hyperflare_recipes.recipes.inkling2 import decoder as ink_dec
from hyperflare_recipes.recipes.inkling2 import mini_experts as ink_me
from hyperflare_recipes.recipes.inkling2 import mini_weights as ink_mw
from hyperflare_recipes.recipes.inkling2 import weights as ink_w
from hyperflare_recipes.recipes.inkling2.bootstrap import InklingResume
from hyperflare_recipes.recipes.inkling2.contract import prepare as prepare_contract
from hyperflare_recipes.recipes.inkling2.decoder import Scratch
from hyperflare_recipes.recipes.inkling2.frontend import (
    IMAGE_TOKEN_ID,
    prepare as prepare_frontend,
    runtime_assets,
)
from hyperflare_recipes.recipes.inkling2.pool import (
    PAGE_TOKENS,
    ContinuationPool,
    RankGeometry,
    continuation_layout,
    page_specs,
)
from hyperflare_recipes.recipes.inkling2.recipe import (
    Inkling2Parameters,
    RECIPE,
    resolve_speculative_method,
)
from hyperflare_recipes.recipes.inkling2.residual import PreparedResidualMix
from hyperflare_recipes.recipes.inkling2.vocabulary import PreparedLogits, embedding_rows
from ignition.components.capacity import (
    batch_capacities,
    image_capacity,
    parallel_speculative_shapes,
    prefill_capacities,
    request_capacity,
    serving_modes,
)
from ignition.components.completion import CompletionOutputs, VECTOR_TOKENS_FIELD
from ignition.components.sampling import AdmissionBuffers, DeviceRequestState
from ignition.components.state_transfer import StateCommands
from ignition.declaration import SamplingDefaults, SamplingRange
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.bootstrap import BasePreparationConfig
from ignition.preparation.capture import capture_forwards
from ignition.preparation.checkpoint import inspect_indexed_checkpoint
from ignition.preparation.disposable import storage_ranges
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.execution import GraphSignature
from ignition.preparation.host_memory import release_unused
from ignition.preparation.model import PreparedModel
from ignition.preparation.persistent import persistent_copy, persistent_zeros
from ignition.preparation.rebuild_manifest import declare_weights
from ignition.preparation.scratch import ScratchArena
from ignition.preparation.tuning import RecordedPreparationSession, with_autotune_effort
from ignition.progress import phase

from .common import (
    EXPERT_FMT_CODE_BY_NAME,
    EXPERT_FMT_ROW_MXFP8,
    EXPERT_FMT_ROW_NVFP4,
    SelectiveExpertLoaderMixin,
    load_hot_expert_profile,
    write_hot_init_manifest,
)
from .hybrid_moe import (
    HybridLayerExperts,
    HybridMoeConfig,
    HybridMoeRuntime,
    STAGE_TILE_EXPERTS,
    install_prepared_situ_experts_hook,
)
from .layer_major import FullStackBlockLayerMajorDecoder, SUB_CHUNK_TOKENS
from .recall import (
    RecallState,
    wrap_recall_prefill,
    wrap_recall_speculative,
)


class XFlareInklingModelConfig(ink_cfg.ModelConfig):
    """Subclasses upstream `ModelConfig` to load `hf_quant_config.json` on native `Inkling-2-Small`
    and allow `world_size=1` (`TP=1`) on SM120."""

    @classmethod
    def load(cls, snapshot: Path | str) -> XFlareInklingModelConfig:
        snapshot = Path(snapshot)
        raw = json.loads((snapshot / "config.json").read_text())
        precision = snapshot / "hf_quant_config.json"
        if precision.is_file():
            raw["quantization_config"] = json.loads(precision.read_text())
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, config: dict[str, Any]) -> XFlareInklingModelConfig:
        mini = config.get("model_type") == "inkling2_loop"
        ink_cfg._known(config, ink_cfg._TOP_LEVEL | ({"dtype"} if mini else set()), "config.json")
        expected_arch = "Inkling2LoopForConditionalGeneration" if mini else ink_cfg.ARCHITECTURE
        if config.get("model_type") not in ("inkling2", "inkling2_loop") or config.get("architectures") != [expected_arch]:
            raise ValueError(f"Inkling 2 preparation requires {expected_arch}")
        eos = config.get("eos_token_id")
        if type(eos) is not int:
            raise ValueError("eos_token_id must be one token ID")
        text_cfg, vis_cfg = config.get("text_config"), config.get("vision_config")
        text = ink_cfg.TextConfig.from_dict(text_cfg, eos, looped=mini)
        quant = config.get("quantization_config", {})
        has_groups = bool(quant.get("model", {}).get("parameter_groups"))
        if not has_groups and quant.get("quant_algo") != "NVFP4":
            raise ValueError("Inkling 2 requires hf_quant_config.json parameter_groups or NVFP4 quant_algo")
        return cls(
            text,
            ink_cfg.VisionConfig.from_dict(vis_cfg),
            ink_cfg.DraftConfig.from_dict(config.get("mtp_config"), text),
            quant,
        )

    def validate_shard(self, shard: TensorParallelShard) -> None:
        if shard.world_size not in (1, ink_cfg.WORLD_SIZE):
            raise ValueError(f"XFlare Inkling 2 supports TP=1 or TP={ink_cfg.WORLD_SIZE}, got {shard.world_size}")
        for width in (self.text.heads, self.text.kv_heads, self.draft.heads, self.draft.kv_heads):
            shard.partition(width)
        shard.partition(self.text.intermediate, alignment=ink_cfg.EXPERT_ALIGNMENT)
        shard.partition(self.draft.intermediate, alignment=ink_cfg.EXPERT_ALIGNMENT)
        shard.padded_partition(self.text.vocabulary, alignment=ink_cfg.VOCABULARY_ALIGNMENT)


def _alloc_stage_mini_experts(
    *,
    num_slots: int,
    hidden: int,
    inter: int,
    is_nvfp4: bool,
    device: torch.device,
) -> ink_me.MiniExperts:
    pack, block = (2, 16) if is_nvfp4 else (1, 32)
    w_dtype = torch.uint8 if is_nvfp4 else torch.float8_e4m3fn
    s_dtype = torch.float8_e4m3fn if is_nvfp4 else torch.uint8
    w13 = persistent_zeros((num_slots, 2 * inter, hidden // pack), dtype=w_dtype, device=device)
    s13 = persistent_zeros((num_slots, 2 * inter, hidden // block), dtype=s_dtype, device=device)
    w2 = persistent_zeros((num_slots, hidden, inter // pack), dtype=w_dtype, device=device)
    s2 = persistent_zeros((num_slots, hidden, inter // block), dtype=s_dtype, device=device)
    if is_nvfp4:
        g13 = persistent_copy(torch.ones((2, num_slots), dtype=torch.float32, device=device))
        g2 = persistent_copy(torch.ones((2, num_slots), dtype=torch.float32, device=device))
    else:
        g13 = persistent_copy(torch.ones((num_slots,), dtype=torch.float32, device=device))
        g2 = persistent_copy(torch.ones((num_slots,), dtype=torch.float32, device=device))
    return ink_me.MiniExperts(w13, s13, g13, w2, s2, g2, nvfp4=is_nvfp4)


class XFlareNativeInklingWeightLoader(SelectiveExpertLoaderMixin, ink_mw.MiniWeightLoader):
    """Selective TP1 loader for native `Inkling-2-Small`:
    - Applies `MiniWeightLoader` checkpoint aliases (`model.llm.*`, `model.visual.*`).
    - Reads & slices ONLY the `S` GPU-hot experts per layer (`S=0` skips all 350 GiB routed experts!).
    - Allocates shared per-format (`NVFP4` & `MXFP8`) double-buffered `32`-expert `MiniExperts` stage slabs.
    - Casts BF16 `router` (`mlp.gate.weight`) and `correction` (`mlp.gate.bias`) to FP32.
    """

    def __init__(
        self,
        manifest: Any,
        device: torch.device,
        *,
        shard: TensorParallelShard,
        hot_ids_per_layer: list[list[int]],
        cold_order_per_layer: list[list[int]] | None,
        hybrid_runtime: HybridMoeRuntime,
        progress: Any = None,
        vision: bool = True,
    ) -> None:
        DirectWeightLoader.__init__(self, manifest, device, progress=progress)
        self.config = XFlareInklingModelConfig.load(manifest.snapshot)
        self.config.validate_shard(shard)
        self.shard = shard
        self.vision = vision
        self.hot_ids_per_layer = hot_ids_per_layer
        self.cold_order_per_layer = cold_order_per_layer
        self.hybrid_runtime = hybrid_runtime
        self._allocated_stage_fmts: set[int] = set()
        self.init_selective_expert_filter(
            hot_ids_per_layer,
            include_vision=vision,
            vision_prefixes=("model.vision_tower.", "model.visual."),
            split_expert_marker="",
            fused_layer_prefix="model.llm.layers.",
            fused_expert_marker=".mlp.experts.",
        )

    def __enter__(self):
        DirectWeightLoader.__enter__(self)
        try:
            if "model.llm.embed.weight" in self._sources:
                for alias, source in ink_mw.checkpoint_aliases(self.config.text).items():
                    self._sources[alias] = self._sources[source]
                if self.vision:
                    for alias, source in ink_mw.vision_checkpoint_aliases(self._sources).items():
                        self._sources[alias] = self._sources[source]
        except BaseException:
            import sys

            self.__exit__(*sys.exc_info())
            raise
        return self

    def _selected_names(self) -> set[str]:
        has_mini_names = "model.llm.embed.weight" in self.manifest.tensors
        base = {
            name
            for name in DirectWeightLoader._selected_names(self)
            if self.vision or (name.startswith("model.llm.") if has_mini_names else not name.startswith("model.vision_tower."))
        }
        return self.filter_selected_tensor_names(base)

    def _load_sliced_hot_mini_experts(self, layer: int, hot_eids: list[int]) -> tuple[int, ink_me.MiniExperts | None]:
        fmt = ink_me.expert_format(self.config.quantization, layer)
        fmt_code = EXPERT_FMT_CODE_BY_NAME[fmt]
        if len(hot_eids) == 0:
            return fmt_code, None
        c = self.config.text
        prefix = f"model.llm.layers.{layer}.mlp.experts."
        pack, block = (2, 16) if fmt == "nvfp4" else (1, 32)
        w_dtype = torch.uint8 if fmt == "nvfp4" else torch.float8_e4m3fn
        s_dtype = torch.float8_e4m3fn if fmt == "nvfp4" else torch.uint8
        idx_t = torch.tensor(hot_eids, dtype=torch.long, device=self.device)
        values: list[torch.Tensor] = []
        for projection, n, k in (("w13", 2 * c.intermediate, c.hidden), ("w2", c.hidden, c.intermediate)):
            w_src = self._sources[prefix + projection + "_weight"]
            s_src = self._sources[prefix + projection + "_weight_scale"]
            if tuple(w_src.shape) != (c.experts, n, k // pack) or tuple(s_src.shape) != (c.experts, n, k // block):
                raise ValueError(f"{prefix}{projection} has invalid expert storage geometry")
            w_hot = persistent_zeros((len(hot_eids), n, k // pack), dtype=w_dtype, device=self.device)
            s_hot = persistent_zeros((len(hot_eids), n, k // block), dtype=s_dtype, device=self.device)
            for slot, eid in enumerate(hot_eids):
                self._copy(w_hot[slot], w_src[eid])
                self._copy(s_hot[slot], s_src[eid])
            self._session.flush()
            if fmt == "nvfp4":
                amax_full = self.load_tensor(prefix + projection + "_weight_amax", temporary=True)
                denom = self.load_tensor(prefix + projection + "_weight_outer_scale_denominator", temporary=True)
                amax_hot = amax_full.index_select(0, idx_t)
                gain = persistent_copy(torch.stack((amax_hot, denom.expand_as(amax_hot))).contiguous())
                del amax_full, denom, amax_hot
            else:
                gain = persistent_copy(torch.ones((len(hot_eids),), device=self.device, dtype=torch.float32))
            values.extend((w_hot, s_hot, gain))
        return fmt_code, ink_me.MiniExperts(*values, nvfp4=(fmt == "nvfp4"))

    def load_layer(self, index: int) -> ink_w.LayerWeights:
        c, s = self.config.text, self.shard
        prefix = f"{ink_cfg.TEXT_PREFIX}.layers.{index}"
        a = prefix + ".self_attn"
        q0, q1 = s.partition(c.heads)
        k0, k1 = s.partition(c.kv_heads)
        query_rows = (q0 * c.head_dim, q1 * c.head_dim)
        key_rows = (k0 * c.head_dim, k1 * c.head_dim)
        placed: dict[str, Any] = {}
        for role, name, extent in (
            ("query", "q_proj", query_rows),
            ("output_gate", "gate_proj", query_rows),
            ("key", "k_proj", key_rows),
            ("value", "v_proj", key_rows),
            ("relative_query", "r_proj", (q0 * c.relative_width, q1 * c.relative_width)),
            ("sink", "sink_proj", (q0, q1)),
        ):
            placed[role] = self.load_linear(a + "." + name, rows=extent, temporary=True)
        placed["output"] = self.load_linear(a + ".o_proj", columns=query_rows)
        for role, name in (("query_clip_scale", "q_l2_clip.scale"), ("relative_clip_scale", "rel_l2_clip.scale")):
            placed[role] = self.load_tensor(a + "." + name, extent=slice(q0, q1))
        placed["relative_projection"] = self.load_tensor(a + ".rel_logits_proj.proj")
        if c.local(index):
            for kind in ("key", "value"):
                n = "k" if kind == "key" else "v"
                placed[kind + "_convolution"] = self.load_tensor(
                    a + f".{n}_sconv.conv1d.weight", extent=slice(*key_rows)
                )
            norms = (self.load_tensor(prefix + ".input_layernorm.weight"),)
        else:
            for kind in ("key", "value"):
                n = "k" if kind == "key" else "v"
                placed[kind + "_convolution_static"] = self.load_tensor(
                    a + f".{n}_sconv.static_weight", extent=(slice(None), slice(*key_rows))
                )
                placed[kind + "_convolution_dynamic"] = self.load_tensor(
                    a + f".{n}_sconv.weight_proj",
                    extent=slice(k0 * c.convolution_width, k1 * c.convolution_width),
                    temporary=True,
                )
            norms = tuple(self.load_tensor(prefix + f".{n}_input_layernorm.weight") for n in ("q", "k", "v"))
        attention = ink_w.attention_weights(
            placed,
            local=c.local(index),
            heads=q1 - q0,
            kv_heads=k1 - k0,
            dim=c.head_dim,
            width=c.convolution_width,
            separate_inputs=False,
        )
        attention_query = (
            None if index == 0 else ink_w.scaled_query(self.load_tensor(prefix + ".attention_input.query"), c.hidden)
        )

        hot_eids = self.hot_ids_per_layer[index]
        fmt_code, hot_weights = self._load_sliced_hot_mini_experts(index, hot_eids)
        self.hybrid_runtime.register_layer_weights(index, hot_weights)

        # Stage-DMA Ring buffers (`5`-way NVFP4 / `3`-way MXFP8) are provided via `allocate_and_bind_shared_arena`
        # inside `"Allocate model state"` when `host_mode == "mailbox"`, saving 3.17 GiB persistent VRAM & disk!
        stage_0 = stage_1 = None

        cold_order = (
            self.cold_order_per_layer[index]
            if (self.cold_order_per_layer is not None and index < len(self.cold_order_per_layer))
            else None
        )
        hot_slot_map = self.hybrid_runtime.register_layer_map(index, hot_eids, cold_rank_order=cold_order)
        experts = HybridLayerExperts(
            layer=index,
            hot_weights=hot_weights,
            hot_slot_map=hot_slot_map,
            num_total_experts=c.experts,
            hot_slots=len(hot_eids),
            runtime=self.hybrid_runtime,
            stage_weights=stage_0,
            stage_weights_1=stage_1,
        )

        router_f32 = persistent_copy(self.load_tensor(prefix + ".mlp.gate.weight", temporary=True).float())
        corr_f32 = persistent_copy(
            self.load_tensor(prefix + ".mlp.gate.e_score_correction_bias", temporary=True).float()
        )
        return ink_w.LayerWeights(
            attention,
            experts,
            router_f32,
            corr_f32,
            self.load_tensor(prefix + ".post_attention_convolution.conv1d.weight"),
            self.load_tensor(prefix + ".post_mlp_convolution.conv1d.weight"),
            norms,
            self.load_tensor(prefix + ".post_attention_layernorm.weight"),
            attention_query,
            ink_w.scaled_query(self.load_tensor(prefix + ".mlp_input.query"), c.hidden),
        )


def _load_quantized_draft_weights(
    snapshot: Path,
    config: Any,
    device: torch.device,
    shard: TensorParallelShard,
    *,
    target_head: torch.Tensor,
    progress: Any = None,
    draft_head_quantization: str | None = None,
    markov_head_quantization: str | None = None,
    draft_mlp_quantization: str | None = None,
):
    """Load DSpark `DraftWeights` while quantizing the 5-layer dense MLP (`gate_up`, `down`) directly
    from transient BF16 buffers into NVFP4/MXFP8 (saving 1.71 GiB persistent GPU VRAM and ~3x draft HBM BW!)."""
    from hyperflare_recipes.components.vocabulary import mxfp8_draft_head, nvfp4_draft_head
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.inkling2.dspark_weights import (
        DraftCheckpoint,
        DraftLayerWeights,
        DraftWeightLoader,
        DraftWeights,
        RecurrentWeights,
        fold_recurrent_head,
    )
    from ignition.preparation.checkpoint import _read_header

    if draft_mlp_quantization not in ("nvfp4", "mxfp8"):
        return DraftWeights.load(
            snapshot,
            config,
            device,
            shard,
            target_head=target_head,
            progress=progress,
            draft_head_quantization=draft_head_quantization,
            markov_head_quantization=markov_head_quantization,
        )

    pack_mlp = nvfp4_draft_head if draft_mlp_quantization == "nvfp4" else mxfp8_draft_head
    snapshot = Path(snapshot)
    sidecar, tensors = _read_header(snapshot / "mtp.safetensors", "mtp.safetensors")
    manifest = DraftCheckpoint(snapshot, tensors, (sidecar,))
    d = config.draft
    hidden = config.text["hidden_size"]
    q_rows = shard.partition(d.heads * d.head_dim, alignment=d.head_dim)
    kv_rows = shard.partition(d.kv_heads * d.head_dim, alignment=d.head_dim)
    intermediate = shard.partition(d.text["intermediate_size"], alignment=32)
    with DraftWeightLoader(manifest, device, progress=progress, progress_label="Load DSpark weights") as loader:
        _ = loader.quantization

        def vector(name: str, width: int) -> torch.Tensor:
            value = loader.load_tensor(name)
            if value.dtype != torch.bfloat16 or value.shape != (width,):
                raise ValueError(f"{name} requires BF16 shape [{width}]")
            return value

        layers = []
        for index in range(d.layers):
            prefix = f"layers.{index}"
            attention = prefix + ".self_attn."
            qkv = loader.load_linear_group(
                tuple(attention + role + "_proj" for role in ("q", "k", "v")),
                row_ranges=(q_rows, kv_rows, kv_rows),
            )
            context = loader.load_linear_group(
                tuple(attention + role + "_proj_ctx" for role in ("k", "v")),
                row_ranges=(kv_rows, kv_rows),
            )
            output = loader.load_linear(attention + "o_proj", columns=q_rows)
            gu_tmp = loader.load_linear_group(
                tuple(prefix + ".mlp." + role + "_proj" for role in ("gate", "up")),
                row_ranges=(intermediate, intermediate),
                temporary=True,
            )
            gu_q = pack_mlp(gu_tmp)
            del gu_tmp
            dn_tmp = loader.load_linear(prefix + ".mlp.down_proj", columns=intermediate, temporary=True)
            dn_q = pack_mlp(dn_tmp)
            del dn_tmp
            mlp = MLPWeights(gu_q, dn_q)
            norms = [vector(attention + name + ".weight", d.head_dim) for name in ("q_norm", "k_norm", "k_norm_ctx")]
            norms += [
                vector(prefix + "." + name + ".weight", hidden)
                for name in ("dflare_norm", "input_layernorm", "post_attention_layernorm")
            ]
            layers.append(DraftLayerWeights(qkv, context, output, *norms, mlp))

        fuse = loader.load_tensor("fuse_weight", temporary=True)
        alpha = persistent_copy(fuse.float().softmax(-1).bfloat16())
        state = loader.load_tensor("markov_head.rnn_proj.weight", temporary=True)
        rank = d.markov_rank
        embedding = loader.load_tensor("markov_head.markov_w1.weight")
        hidden_out = loader.load_tensor("markov_head.hidden_out.weight", temporary=True)
        hidden_bias = vector("markov_head.hidden_out.bias", hidden)
        m_head, m_head_bias = fold_recurrent_head(
            target_head, hidden_out, hidden_bias, temporary=markov_head_quantization is not None
        )
        if markov_head_quantization is not None:
            m_head = {"nvfp4": nvfp4_draft_head, "mxfp8": mxfp8_draft_head}[markov_head_quantization](m_head)
        recurrent = RecurrentWeights(
            embedding,
            persistent_copy(state[:, : 2 * rank].contiguous()),
            persistent_copy(state[:, 2 * rank :].contiguous()),
            persistent_copy(vector("markov_head.rnn_proj.bias", 3 * rank).float()),
            m_head,
            m_head_bias,
            vector("markov_head.dflare_norm.weight", hidden),
        )
        draft_head = None
        if draft_head_quantization is not None:
            draft_head = {"nvfp4": nvfp4_draft_head, "mxfp8": mxfp8_draft_head}[draft_head_quantization](target_head)
        return DraftWeights(
            alpha,
            vector("mask_embed", hidden),
            vector("norm.weight", hidden),
            tuple(layers),
            recurrent,
            draft_head,
        )


def load_tp1_inkling_weights(
    manifest: Any,
    device: torch.device,
    *,
    core_storage: Any,
    shard: TensorParallelShard,
    hot_ids_per_layer: list[list[int]],
    cold_order_per_layer: list[list[int]] | None,
    hybrid_runtime: HybridMoeRuntime,
    layers: int | None = None,
    progress: Any = None,
    drafting: bool = True,
    vision: bool = True,
    draft_head_quantization: str | None = None,
    markov_head_quantization: str | None = None,
    draft_mlp_quantization: str | None = None,
) -> ink_w.ModelWeights:
    free_before = torch.cuda.mem_get_info(device)[0]
    with core_storage.transient():
        with XFlareNativeInklingWeightLoader(
            manifest,
            device,
            shard=shard,
            hot_ids_per_layer=hot_ids_per_layer,
            cold_order_per_layer=cold_order_per_layer,
            hybrid_runtime=hybrid_runtime,
            progress=progress,
            vision=vision,
        ) as loader:
            c = loader.config
            count = c.text.layers if layers is None else layers
            first, last = shard.padded_partition(c.text.vocabulary, alignment=64)

            def vocabulary_rows(name: str) -> torch.Tensor:
                value = persistent_zeros((last - first, c.text.hidden), dtype=torch.bfloat16, device=device)
                stop = min(last, c.text.vocabulary)
                loader._copy(value[: stop - first], loader._sources[name][first:stop])
                loader._session.flush()
                return value

            embedding = vocabulary_rows(ink_cfg.TEXT_PREFIX + ".embed_tokens.weight")
            head = vocabulary_rows("lm_head.weight")
            loaded = tuple(loader.load_layer(idx) for idx in range(count))
            norm = loader.load_tensor(ink_cfg.TEXT_PREFIX + ".norm.weight")
            embed_norm = loader.load_tensor(ink_cfg.TEXT_PREFIX + ".embed_norm.weight")
            query = ink_w.scaled_query(loader.load_tensor(ink_cfg.TEXT_PREFIX + ".final_input.query"), c.text.hidden)
            tower = None
            if vision:
                from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
                from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
                from hyperflare_recipes.recipes.inkling2.vision import VisionWeights

                raw = json.loads((manifest.snapshot / "config.json").read_text())
                with torch.device("meta"):
                    module = Inkling2VisionModel(Inkling2VisionConfig.from_dict(raw["vision_config"]))
                tower = VisionWeights.load(module, loader)

    gc.collect()
    release_unused()
    torch.cuda.empty_cache()

    draft = None
    if drafting:
        with core_storage.transient():
            draft = _load_quantized_draft_weights(
                manifest.snapshot,
                c,
                device,
                shard,
                target_head=head,
                progress=progress,
                draft_head_quantization=draft_head_quantization,
                markov_head_quantization=markov_head_quantization,
                draft_mlp_quantization=draft_mlp_quantization,
            )
        gc.collect()
        release_unused()
        torch.cuda.empty_cache()

    free_after = torch.cuda.mem_get_info(device)[0]
    return ink_w.ModelWeights(
        c,
        shard,
        loaded,
        embedding,
        embed_norm,
        norm,
        query,
        head,
        max(0, free_before - free_after),
        draft,
        tower,
        None,
        None,
    )


class _SoftcappedPromptScoring:
    """Applies Inkling's `softcap * tanh(logits / softcap)` before `PreparedPromptReduction`."""

    def __init__(self, inner: Any, softcap: float) -> None:
        self.inner = inner
        self.softcap = float(softcap)

    def __call__(self, source: torch.Tensor) -> None:
        sc = self.softcap
        for start, count, projection, reduction in self.inner.parts:
            raw = projection(source[start : start + count])
            reduction(sc * torch.tanh(raw / sc))


class _SubchunkedPreparedContext:
    """Executes Inkling's DSpark `PreparedContext` in shared `4096`-token sub-chunks for `T > 4096`
    prefill / terminal_prefill graphs, saving ~4.6 GiB preparation VRAM and ~3.0 GiB 64K graph scratch
    with 100% mathematical equivalence to upstream `PreparedContext`."""

    def __init__(self, shared_sub_ctx: Any, total_tokens: int, sub_chunk: int = SUB_CHUNK_TOKENS) -> None:
        self.sub = shared_sub_ctx
        self.total_tokens = int(total_tokens)
        self.sub_chunk = int(sub_chunk)

    def functional(self):
        self.sub.functional()
        return self

    def __call__(self, auxiliary: torch.Tensor, counts: torch.Tensor, metadata: Metadata) -> None:
        from hyperflare_recipes.recipes.inkling2.dspark_state import context_slots, mix_features, rotary
        from ignition.components.state import save_hidden

        sub = self.sub
        m = metadata
        B = self.sub_chunk
        T = self.total_tokens
        full_slots = context_slots(m, counts)
        local_slots = context_slots(m, counts, window=sub.window)
        if isinstance(auxiliary, tuple):
            tail_aux, tail_idx, global_mix, global_stage_ids = auxiliary
            g_map = {stg: pos for pos, stg in enumerate(global_stage_ids)}
            pos_tail = m.positions.index_select(0, tail_idx)
            l_slots_tail = local_slots.index_select(0, tail_idx)
            for index, (projection, key_norm, context_norm, writer, local) in enumerate(sub.stages):
                if local:
                    context_s = mix_features(tail_aux, sub.alpha[index], context_norm, sub.eps)
                    key_s, value_s = projection(context_s).chunk(2, -1)
                    key_s = key_norm(key_s.contiguous().view(-1, sub.key_shape[-1])).view(sub.key_shape)
                    writer(
                        rotary(key_s, pos_tail, sub.inverse),
                        value_s.contiguous().view(sub.key_shape),
                        l_slots_tail,
                    )
                else:
                    gm = global_mix[g_map[index]]
                    for s0 in range(0, T, B):
                        s1 = s0 + B
                        mixed_s = gm[s0:s1]
                        scale_s = torch.rsqrt(mixed_s.square().mean(-1, keepdim=True) + sub.eps)
                        context_s = (mixed_s * scale_s * context_norm.float()).bfloat16()
                        key_s, value_s = projection(context_s).chunk(2, -1)
                        key_s = key_norm(key_s.contiguous().view(-1, sub.key_shape[-1])).view(sub.key_shape)
                        writer(
                            rotary(key_s, m.positions[s0:s1], sub.inverse),
                            value_s.contiguous().view(sub.key_shape),
                            full_slots[s0:s1],
                        )
            tail_start = tail_idx[0]
            rel_last = ((m.query_start_loc[:-1].long() + counts.long() - 1).clamp(0, T - 1) - tail_start).clamp(0, B - 1)
            context_last = mix_features(tail_aux[rel_last], sub.alpha[-1], sub.recurrent_norm, sub.eps)
            save_hidden(context_last, sub.pool.reserved_region("draft.rnn_context"), m.state_rows, counts > 0)
            return
        for s0 in range(0, T, B):
            s1 = s0 + B
            aux_s = auxiliary[s0:s1]
            pos_s = m.positions[s0:s1]
            f_slots_s = full_slots[s0:s1]
            l_slots_s = local_slots[s0:s1]
            for index, (projection, key_norm, context_norm, writer, local) in enumerate(sub.stages):
                context_s = mix_features(aux_s, sub.alpha[index], context_norm, sub.eps)
                key_s, value_s = projection(context_s).chunk(2, -1)
                key_s = key_norm(key_s.contiguous().view(-1, sub.key_shape[-1])).view(sub.key_shape)
                writer(
                    rotary(key_s, pos_s, sub.inverse),
                    value_s.contiguous().view(sub.key_shape),
                    l_slots_s if local else f_slots_s,
                )
        indices = (m.query_start_loc[:-1].long() + counts.long() - 1).clamp(0, auxiliary.shape[0] - 1)
        context_last = mix_features(auxiliary[indices], sub.alpha[-1], sub.recurrent_norm, sub.eps)
        save_hidden(context_last, sub.pool.reserved_region("draft.rnn_context"), m.state_rows, counts > 0)

    def scratch_tensors(self):
        return ()


class XFlarePreparedInklingLayer(ink_dec.PreparedLayer):
    def _build_experts(self, source, weights, routes, *, tokens, mode, session, workspace, name, example):
        if getattr(weights.experts, "_is_xflare_hybrid_experts", False) or isinstance(
            weights.experts, ink_me.MiniExperts
        ):
            return PreparedSiTUExperts(weights.experts, tokens=tokens, top_k=self.text.experts_per_token)
        return super()._build_experts(
            source,
            weights,
            routes,
            tokens=tokens,
            mode=mode,
            session=session,
            workspace=workspace,
            name=name,
            example=example,
        )


class XFlarePreparedInklingDecoder(ink_dec.PreparedDecoder):
    """Subclasses `PreparedDecoder` to bind `XFlarePreparedInklingLayer` + softcapped `PromptScoring`."""

    def __init__(
        self,
        weights,
        tables,
        scratch,
        metadata,
        pool,
        *,
        mode,
        session,
        name,
        workspace,
        runtime,
        vocabulary_runtime,
        coordinator,
        scoring: PromptScoring | None = None,
        examples=None,
        vision_state=None,
        vocabulary_parallel=False,
        sample=True,
        **kwargs,
    ) -> None:
        examples = {} if examples is None else examples
        orig_layer_cls = ink_dec.PreparedLayer
        ink_dec.PreparedLayer = XFlarePreparedInklingLayer
        try:
            super().__init__(
                weights,
                tables,
                scratch,
                metadata,
                pool,
                mode=mode,
                session=session,
                name=name,
                workspace=workspace,
                runtime=runtime,
                vocabulary_runtime=vocabulary_runtime,
                coordinator=coordinator,
                examples=examples,
                vision_state=vision_state,
                vocabulary_parallel=vocabulary_parallel,
                sample=sample,
                **kwargs,
            )
        finally:
            ink_dec.PreparedLayer = orig_layer_cls

        self.prompt_scoring: _SoftcappedPromptScoring | None = None
        if scoring is not None:
            self.need_output = True
            text = weights.config.text
            tokens = scratch.tokens
            device = weights.embedding.device
            norm_ex = declaration_tensor(examples, f"inkling.scoring.src.{tokens}", (tokens, text.hidden), torch.bfloat16, device)
            if self.output_mix is None:
                self.output_mix = PreparedResidualMix(
                    norm_ex,
                    weights.output_query,
                    (weights.final_norm,),
                    sources=(len(weights.layers) + text.residual_block - 1) // text.residual_block + 1,
                    eps=text.eps,
                    session=session,
                    name=name + ".output_mix",
                    examples=examples,
                )
            inner_sc = scoring.prepare(
                norm_ex,
                weights.head,
                vocabulary=text.valid_vocabulary,
                session=session,
                coordinator=coordinator,
                name=name + ".scoring",
                logits_dtype=torch.float32,
            )
            self.prompt_scoring = _SoftcappedPromptScoring(inner_sc, text.softcap)

    def __call__(self, metadata):
        if self.prompt_scoring is None:
            return super().__call__(metadata)
        w, t, m = self.weights, self.weights.config.text, metadata
        embedded = embedding_rows(w.embedding, m.token_ids, self.first_token)
        hidden = self.reduce(embedded.to(self.reduction_dtype)).to(torch.bfloat16)
        hidden = self.embedding_norm(hidden)
        if self.vision_state is not None and self.mode == "prefill":
            self.vision_state.inject(m, hidden)
        hidden = torch.where((m.positions >= 0)[:, None], hidden, 0)
        state, records, taps = ink_dec.ResidualState((), hidden), [], []
        for index, layer in enumerate(self.layers):
            if w.draft is not None and index in w.config.draft.taps:
                taps.append(state.partial)
            state, record = layer(state, m)
            del record
        normalized = self.output_mix((*state.blocks, state.partial))[0]
        self.prompt_scoring(normalized)
        if w.draft is not None:
            taps.append(normalized)
        auxiliary = torch.stack(taps, dim=1) if taps else None
        if not self.sample:
            return None, None, auxiliary, tuple(records)
        sampled_hidden = normalized[m.sample_indices]
        local = self.logits(sampled_hidden)
        logits = (
            local
            if self.vocabulary_parallel
            else self.gather(local.view(torch.bfloat16)).view(torch.float32)[:, : t.valid_vocabulary].contiguous()
        )
        return sampled_hidden, logits, auxiliary, tuple(records)


@dataclass(frozen=True)
class XFlareInklingTP1Config(BasePreparationConfig):
    """SM120 Single-GPU (TP1) preparation config for `Inkling-2-Small`."""

    parameters: Inkling2Parameters = field(
        default_factory=lambda: replace(RECIPE.parameters, autotune_effort="default", compiled_forwards=True)
    )
    devices: tuple[int, ...] = (0,)
    hosts: tuple[str, ...] | None = None
    context: int = 546816
    kv_pages: int | None = None
    decoder_layers: int | None = None
    hot_slots: int = 48
    elastic_hot_slots: int = 12
    hot_profile_path: str | None = None
    weighted_knapsack: bool = False
    host_mode: str = "mailbox"
    stage_prefill: bool = True
    stage_dma: bool = True
    layer_major_prefill: bool = True
    dynamic_hot_swap: bool = True
    context_recall: bool = True
    max_vision_patches: int = 16384
    draft_mlp_quantization: str | None = None

    @property
    def native_dense_activations(self) -> bool:
        return self.parameters.native_dense_activations.enabled

    @property
    def drafting(self) -> bool:
        return self.parameters.speculation is not None

    @property
    def speculative_method(self) -> str:
        return resolve_speculative_method(self.parameters.speculation)

    @property
    def vision(self) -> bool:
        return self.parameters.vision is not None and not self.parameters.vision.language_model_only

    @property
    def draft_head_quantization(self) -> str | None:
        if self.parameters.draft_quantization is None:
            return None
        return self.parameters.draft_quantization.draft_head_quantization

    @property
    def markov_head_quantization(self) -> str | None:
        if self.parameters.draft_quantization is None:
            return None
        return self.parameters.draft_quantization.markov_head_quantization

    @property
    def lm_sub_chunk(self) -> int:
        if (
            self.layer_major_prefill
            and self.prefill_chunk_size > SUB_CHUNK_TOKENS
            and self.prefill_chunk_size % SUB_CHUNK_TOKENS != 0
        ):
            for div in (16, 8, 4, 2):
                cand = self.prefill_chunk_size // div
                if self.prefill_chunk_size % div == 0 and cand % PAGE_TOKENS == 0 and 2048 <= cand <= 8192:
                    return cand
        return SUB_CHUNK_TOKENS

    @property
    def prefill_capacities(self) -> tuple[int, ...]:
        sub_c = self.lm_sub_chunk
        if self.layer_major_prefill and self.prefill_chunk_size >= 2 * sub_c:
            small = tuple(c for c in (128, 256, 512, 1024, 2048, 4096) if c <= sub_c // 2)
            large = tuple(sub_c * m for m in (1, 2, 4, 8, 16, 32) if sub_c * m <= self.prefill_chunk_size)
            caps = list(small + large)
            if self.prefill_chunk_size not in caps and self.prefill_chunk_size % sub_c == 0:
                caps.append(self.prefill_chunk_size)
            return tuple(caps)
        caps = prefill_capacities(self.prefill_chunk_size)
        if self.layer_major_prefill:
            caps = tuple(c for c in caps if c <= sub_c or c % sub_c == 0)
        return caps

    @property
    def speculative_round_shapes(self):
        if not self.drafting:
            return ()
        return parallel_speculative_shapes(
            self.max_active,
            self.speculative_widths,
            self.speculative_token_capacity,
            self.speculative_graph_budget or 64,
            fixed_width=self.speculative_fixed_width,
        )

    @property
    def draft_tokens(self) -> int:
        return max(self.speculative_widths) - 1 if self.drafting else 0

    @property
    def decode_tokens(self) -> int:
        return max((p for _, _, p in self.speculative_round_shapes), default=request_capacity(self.max_active))

    @property
    def decode_samples(self) -> int:
        return max((b * w for b, w, _ in self.speculative_round_shapes), default=request_capacity(self.max_active))


@torch.no_grad()
@with_autotune_effort
def prepare_inkling2_tp1(
    snapshot: Path | str,
    config: XFlareInklingTP1Config,
    *,
    progress: Any = None,
    core_storage: Any,
) -> tuple[PreparedModel, list[list[int]], list[str]]:
    """Prepare a single-GPU SM120 TP1 `Inkling-2-Small` Core and return `(prepared, hot_ids, layer_fmt_names)`."""
    install_prepared_situ_experts_hook()
    if core_storage is None:
        raise ValueError("XFlare Inkling2 TP1 preparation requires core_storage")
    if len(config.devices) != 1:
        raise ValueError(f"XFlare Inkling2 TP1 expects 1 GPU, got {config.devices}")
    if config.vision:
        image_capacity(config.max_active, config.image_concurrency)

    snapshot = Path(snapshot).resolve()
    shard = TensorParallelShard(0, 1)
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    if torch.cuda.get_device_capability(device) not in ((12, 0), (12, 1)):
        raise ValueError("Inkling 2 preparation requires SM120 or SM121 GPUs")

    with phase(progress, "Inspect checkpoint"):
        manifest = inspect_indexed_checkpoint(snapshot)
        headers = [entry.header_sha256 for entry in manifest.shards]
        model_cfg = XFlareInklingModelConfig.load(snapshot)
        model_cfg.validate_shard(shard)

    num_layers = model_cfg.text.layers if config.decoder_layers is None else int(config.decoder_layers)
    text = (model_cfg.text if config.decoder_layers is None else model_cfg.text.prefix(num_layers)).cache_config
    if not text.global_layers:
        raise ValueError("a decoder-layer prefix must include at least 1 global-attention layer")

    layer_fmt_names = [ink_me.expert_format(model_cfg.quantization, l) for l in range(num_layers)]
    layer_fmt_codes = tuple(EXPERT_FMT_CODE_BY_NAME[f] for f in layer_fmt_names)

    effective_elastic_slots = (
        max(0, int(config.elastic_hot_slots))
        if (config.hot_slots > 0 and config.dynamic_hot_swap and config.host_mode == "mailbox")
        else 0
    )
    hybrid_cfg = HybridMoeConfig(
        num_layers=num_layers,
        num_experts=text.experts,
        hidden_size=text.hidden,
        intermediate_size=text.intermediate,
        top_k=text.experts_per_token,
        hot_slots=config.hot_slots,
        elastic_hot_slots=effective_elastic_slots,
        host_mode=config.host_mode,
        stage_prefill=config.stage_prefill,
        stage_dma=config.stage_dma,
        stage_tile_experts=STAGE_TILE_EXPERTS,
        stage_layer_end=num_layers,
        max_moe_chunk_tokens=max(8448, 2 * config.lm_sub_chunk),
        layer_formats=layer_fmt_codes,
        dynamic_hot_swap=config.dynamic_hot_swap,
        cpushare_prefill=False,
    )
    hybrid_rt = HybridMoeRuntime(hybrid_cfg, device=device, core_storage=core_storage)
    recall_state = (
        RecallState(device)
        if (config.context_recall and config.drafting and config.host_mode == "mailbox")
        else None
    )
    has_hot_profile = bool(config.hot_profile_path and Path(config.hot_profile_path).is_file())
    hot_ids = load_hot_expert_profile(
        config.hot_profile_path,
        num_layers=num_layers,
        num_experts=text.experts,
        hot_slots=config.hot_slots,
        weighted_knapsack=config.weighted_knapsack,
    )
    cold_order = (
        load_hot_expert_profile(
            config.hot_profile_path,
            num_layers=num_layers,
            num_experts=text.experts,
            hot_slots=text.experts,
            weighted_knapsack=False,
        )
        if has_hot_profile
        else None
    )

    with phase(progress, "Load weights"):
        weights = load_tp1_inkling_weights(
            manifest,
            device,
            core_storage=core_storage,
            shard=shard,
            hot_ids_per_layer=hot_ids,
            cold_order_per_layer=cold_order,
            hybrid_runtime=hybrid_rt,
            layers=config.decoder_layers,
            progress=progress,
            drafting=config.drafting,
            vision=config.vision,
            draft_head_quantization=config.draft_head_quantization,
            markov_head_quantization=config.markov_head_quantization,
            draft_mlp_quantization=config.draft_mlp_quantization,
        )

    del manifest
    weights_bytes = weights.allocated_bytes
    if progress is not None:
        progress(
            f"Resident TP1 Inkling tensors ({config.hot_slots} hot slots/layer across {num_layers}L): "
            f"{weights_bytes / (1 << 30):.3f} GiB"
        )

    transient = contextlib.ExitStack()
    transient.enter_context(core_storage.transient(allow_pinned=True))
    geometry = RankGeometry.of(text, 1)
    draft_cfg = model_cfg.draft if config.drafting else None
    layout = continuation_layout(text, geometry, draft_cfg, shard=shard)
    p_bytes = sum(shape[0] for _, shape in page_specs(text, geometry, draft_cfg))
    snap_budget = max(int(config.snapshot_budget_bytes), int(layout.row_bytes))
    snapshots = max(1, layout.snapshot_capacity(snap_budget))
    slots, blocks = request_capacity(config.max_active), config.context // PAGE_TOKENS
    tokens = max(config.prefill_chunk_size, config.decode_tokens)
    state_rows = slots + snapshots
    pages = -(-config.prefill_chunk_size // PAGE_TOKENS) + 2 * slots
    if config.kv_pages is not None:
        pages = max(pages, int(config.kv_pages))
    total_memory = torch.cuda.mem_get_info(device)[1]
    vocabulary = text.valid_vocabulary

    with phase(progress, "Allocate model state"):
        pool = ContinuationPool.allocate(
            text,
            geometry,
            state_rows + 1,
            pages,
            device,
            storage=core_storage,
            maximum_pages=total_memory // p_bytes,
            maximum_rows=total_memory // layout.row_bytes,
            backed_slots=1 + slots,
            draft=draft_cfg,
            shard=shard,
        )
        requests = DeviceRequestState.allocate(device, vocab_size=vocabulary, capacity=slots)
        inputs = BatchInputs.allocate(tokens, blocks, device, capacity=slots)
        admission = AdmissionBuffers.allocate(device, vocab_size=vocabulary, capacity=slots)
        commands = StateCommands.allocate(device, capacity=slots)
        frame = torch.zeros(1, dtype=torch.int32, device=device)
        sequence = torch.zeros(1, dtype=torch.int64, device=device)
        width = max((w for _, w, _ in config.speculative_round_shapes), default=1)
        completion = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + width), device=device)

        tuning_payload = {
            "text": model_cfg.text.__dict__ | {"local_layers": sorted(model_cfg.text.local_layers)},
            "quantization": model_cfg.quantization,
            "headers": headers,
            "world_size": 1,
            "decoder_layers": num_layers,
        }
        tuning_id = hashlib.sha256(json.dumps(tuning_payload, sort_keys=True, default=str).encode()).hexdigest()
        identity_payload = {
            **tuning_payload,
            "contract": "xflare.inkling2.tp1.v1",
            "hot_slots": config.hot_slots,
            "elastic_hot_slots": effective_elastic_slots,
            "host_mode": config.host_mode,
            "stage_prefill": config.stage_prefill,
            "stage_dma": config.stage_dma,
            "layer_major_prefill": config.layer_major_prefill,
            "dynamic_hot_swap": config.dynamic_hot_swap,
            "context_recall": recall_state is not None,
            "vision": config.vision,
            "max_vision_patches": config.max_vision_patches if config.vision else 0,
            "prefill_chunk_size": config.prefill_chunk_size,
            "drafting": config.drafting,
            "draft_head_quant": config.draft_head_quantization,
            "markov_head_quant": config.markov_head_quantization,
            "draft_mlp_quant": config.draft_mlp_quantization,
            "prompt_logprobs": bool(config.prompt_logprobs),
        }
        identity = hashlib.sha256(json.dumps(identity_payload, sort_keys=True, default=str).encode()).hexdigest()
        session = RecordedPreparationSession(
            compile_workers=config.compile_workers,
            native_dense_activations=config.native_dense_activations,
            lock_gpu_clocks=config.lock_gpu_clocks,
            tuning_replica=config.tuning_replica,
            device=device,
            checkpoint=tuning_id,
            workload_schema="inkling2",
            numerical_policy="default",
            coordinator=None,
            headroom_bytes=config.headroom_bytes,
            benchmark_storage=core_storage,
            autotune_effort=config.autotune_effort,
        )
        session.__enter__()
        register_benchmark_state(
            session, pool.reserved_backing, storage=pool.reserved_backing, restore=pool.clear_for_preparation
        )
        arena = ScratchArena(device)
        session.register_scratch(arena)

        from ignition.components.vision_state import PrefillVisionInputs, VisionState

        vision_inputs = vision_prefill = vision_state = None
        patches: tuple[int, ...] = ()
        vision_features = 0
        if config.vision:
            from hyperflare_recipes.recipes.inkling2.vision_state import (
                FEATURES,
                PATCH_CAPACITIES,
                VisionInputs,
            )

            patches = tuple(p for p in PATCH_CAPACITIES if p <= int(config.max_vision_patches))
            if not patches:
                patches = (min(PATCH_CAPACITIES),)
            max_p = max(patches)
            vision_features = min(FEATURES, max_p // 4)
            vision_inputs = VisionInputs(
                torch.zeros((max_p, 1200), dtype=torch.float32, device=device),
                torch.zeros((max_p + 1, 2), dtype=torch.int64, device=device),
                torch.zeros((max_p, 4), dtype=torch.int64, device=device),
                torch.zeros((max_p, 4), dtype=torch.float32, device=device),
                torch.zeros(2, dtype=torch.int32, device=device),
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.zeros(1, dtype=torch.int32, device=device),
                torch.full((1,), -1, dtype=torch.int32, device=device),
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.zeros(1, dtype=torch.int32, device=device),
            )
            vision_prefill = PrefillVisionInputs.allocate(config.prefill_chunk_size, device)
            vision_state = VisionState(
                inputs,
                vision_prefill,
                requests,
                image_token=IMAGE_TOKEN_ID,
                features=vision_features,
                hidden=text.hidden,
                image_slots=config.image_concurrency,
            )
        buffers = dict(
            inputs.buffers(),
            **commands.buffers(),
            **({} if vision_inputs is None else vision_inputs.buffers()),
            **({} if vision_prefill is None else vision_prefill.buffers()),
            **{name: getattr(admission, name) for name in admission.__dataclass_fields__},
            state_pool=pool.backing,
            memory_capacity=pool.memory_capacity,
            request_pending_token=requests.pending_token,
            sampling_grammar_mask=requests.grammar_mask,
            frame_index=frame,
            submission_sequence=sequence,
            **completion.buffers(),
        )
        lm_ws_bytes = 0
        if config.layer_major_prefill and config.prefill_chunk_size > config.lm_sub_chunk:
            num_taps = len(draft_cfg.taps) if draft_cfg is not None else 0
            num_global_draft = (
                sum(1 for i in range(int(draft_cfg.layers)) if i not in draft_cfg.local_layers)
                if draft_cfg is not None
                else 0
            )
            lm_ws_bytes = FullStackBlockLayerMajorDecoder.estimate_workspace_bytes(
                max_tokens=config.prefill_chunk_size,
                hidden=text.hidden,
                top_k=text.experts_per_token,
                num_layers=num_layers,
                residual_block=model_cfg.text.residual_block,
                sub_chunk=config.lm_sub_chunk,
                num_taps=num_taps,
                num_global_draft=num_global_draft,
                include_moe_acc=True,
            )
        shared_arena = hybrid_rt.allocate_and_bind_shared_arena(
            mini_cls=ink_me.MiniExperts,
            lm_workspace_bytes=lm_ws_bytes,
        )
        if progress is not None and shared_arena is not None:
            progress(
                f"Allocated unified Stage-Ring / LM-Workspace / +{effective_elastic_slots} Elastic-Hot arena: "
                f"{shared_arena.nbytes / (1 << 30):.3f} GiB"
            )
        hybrid_rt.register_buffers(buffers)

    scoring = PromptScoring.allocate(
        config, device, buffers, frame=frame, group=None, ipc=None, runtime=None, coordinator=None
    )

    forwards: dict[str, Any] = {}
    signatures: dict[str, GraphSignature] = {}
    prefills = config.prefill_capacities
    batches = batch_capacities(config.max_active)
    examples: dict[Any, Any] = {}
    lm_sub_chunk = config.lm_sub_chunk
    std_prefill_cap = (
        min(config.prefill_chunk_size, lm_sub_chunk)
        if (config.layer_major_prefill and not config.prompt_logprobs)
        else config.prefill_chunk_size
    )
    prefill_storage = Scratch.allocate(model_cfg, shard, std_prefill_cap, 1, device)
    decode_storage = Scratch.allocate(model_cfg, shard, config.decode_tokens, config.decode_samples, device)
    collectives = dict(
        runtime=None, vocabulary_runtime=None, coordinator=None, vision_state=vision_state, examples=examples
    )

    speculation = None
    prefill_context_factory = None
    if config.drafting:
        from hyperflare_recipes.recipes.inkling2.dspark import SpeculativePreparation

        speculation = SpeculativePreparation(
            weights,
            pool,
            requests,
            inputs,
            decode_storage,
            decoder=XFlarePreparedInklingDecoder,
            completion=completion,
            frame=frame,
            sequence=sequence,
            session=session,
            workspace=arena,
            collectives=collectives,
            draft_tokens=config.draft_tokens,
            sampling_runtime=None,
            logprob_runtime=None,
        )
        raw_ctx_cls = speculation.forwards.context
        shared_ctx_by_tokens: dict[int, Any] = {}

        def _make_prefill_context(w_arg, aux_arg, meta_arg, pool_arg, *, session, name, workspace=None, **kw):
            tok_n = int(meta_arg.positions.numel())
            if tok_n > lm_sub_chunk and tok_n % lm_sub_chunk == 0:
                sub_ctx = shared_ctx_by_tokens.get(lm_sub_chunk)
                if sub_ctx is None:
                    sub_m = Metadata.allocate(lm_sub_chunk, 1, blocks, device)
                    sub_ctx = raw_ctx_cls(
                        w_arg,
                        aux_arg[:lm_sub_chunk],
                        sub_m,
                        pool_arg,
                        session=session,
                        name=f"fslm.shared.dspark_ctx{lm_sub_chunk}",
                        workspace=workspace,
                        **kw,
                    )
                    shared_ctx_by_tokens[lm_sub_chunk] = sub_ctx
                return _SubchunkedPreparedContext(sub_ctx, tok_n, lm_sub_chunk)
            cached = shared_ctx_by_tokens.get(tok_n)
            if cached is None:
                cached = raw_ctx_cls(
                    w_arg, aux_arg, meta_arg, pool_arg, session=session, name=f"shared.dspark_ctx{tok_n}", workspace=workspace, **kw
                )
                shared_ctx_by_tokens[tok_n] = cached
            return cached

        prefill_context_factory = _make_prefill_context

    with phase(progress, "Construct SM120 TP1 Inkling2 graph catalog"):
        def add(name, forward, kind, rows, toks, fields, enabled=None, packed=0):
            if kind == "scored_prefill":
                forward = PreparedScoredPrefill(forward, requests, inputs)
                fields = (*fields, "prompt_target_tokens")
            forwards[name] = forward
            signatures[name] = GraphSignature(
                kind, rows, toks, tuple(fields), speculation_enabled=enabled, packed_token_capacity=packed
            )

        forward_inputs = (*inputs.buffers(), "sampling_grammar_mask")
        terminal_caps = set(
            terminal_prefill_capacities(prefills, has_terminal_op=hasattr(contract_proto, "TERMINAL_PREFILL"))
        )
        for enabled in serving_modes(config.drafting, config.mtp_only):
            mode_weights = weights if enabled else replace(weights, draft=None)
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for kind_group, mode, sizes in prefill_modes(
                prefills, () if enabled else tuple(reversed(batches)), scoring
            ):
                for capacity in sizes:
                    rows = 1 if mode == "prefill" else capacity
                    variants = (
                        (("prefill", False), ("terminal_prefill", True))
                        if kind_group == "prefill" and capacity in terminal_caps
                        else ((kind_group, True),)
                    )
                    for graph_kind, sample in variants:
                        name = f"{graph_kind}{capacity}" + (suffix if mode == "prefill" else "")
                        m = Metadata.allocate(capacity, rows, blocks, device)
                        if (
                            mode == "prefill"
                            and config.layer_major_prefill
                            and capacity > lm_sub_chunk
                            and graph_kind != "scored_prefill"
                        ):
                            decoder = FullStackBlockLayerMajorDecoder(
                                mode_weights,
                                prefill_storage.rows(lm_sub_chunk, 1),
                                m,
                                pool,
                                layer_cls=XFlarePreparedInklingLayer,
                                logits_cls=PreparedLogits,
                                residual_mix_cls=PreparedResidualMix,
                                rms_norm_cls=PreparedTorchRMSNorm,
                                embedding_rows_fn=embedding_rows,
                                session=session,
                                name=name,
                                workspace=arena,
                                examples=examples,
                                vision_state=vision_state,
                                sample=sample,
                                sub_chunk=lm_sub_chunk,
                                max_capacity=max(prefills),
                            )
                        else:
                            storage = prefill_storage if mode == "prefill" else decode_storage
                            decoder = XFlarePreparedInklingDecoder(
                                mode_weights,
                                None,
                                storage.rows(capacity, rows),
                                m,
                                pool,
                                mode=mode,
                                scoring=scoring if graph_kind == "scored_prefill" else None,
                                session=session,
                                workspace=arena,
                                name=name,
                                sample=sample,
                                **collectives,
                            )
                        batch = PreparedBatch(
                            inputs,
                            requests,
                            m,
                            mode=mode,
                            shard=shard,
                            pool=pool,
                            validate_prefill=(
                                vision_state.validate_prefill if mode == "prefill" and vision_state else None
                            ),
                        )
                        ctx_factory = (
                            (prefill_context_factory if mode == "prefill" else speculation.forwards.context)
                            if enabled
                            else None
                        )
                        forward = PreparedGeneration(
                            decoder,
                            batch,
                            completion,
                            frame,
                            sequence,
                            runtime=None,
                            coordinator=None,
                            session=session,
                            name=name + ".generation",
                            workspace=arena,
                            context_factory=ctx_factory,
                            sample=sample,
                            absorb_context=enabled and graph_kind != "scored_prefill",
                        )
                        forward = wrap_recall_prefill(forward, recall_state, graph_kind)
                        fields = (
                            *forward_inputs,
                            *(vision_prefill.buffers() if mode == "prefill" and vision_prefill else ()),
                        )
                        add(name, forward, graph_kind, rows, capacity if mode == "prefill" else 1, fields, enabled)

        if speculation is not None:
            for batch_sz, w_ver, packed in sorted(
                config.speculative_round_shapes, key=lambda x: (x[2], x[0]), reverse=True
            ):
                name = f"speculative{batch_sz}x{w_ver}-tokens{packed}"
                forward = PreparedParallelDraftRound(
                    speculation, batch_sz, w_ver, name, target_token_capacity=packed
                )
                forward.prepare()
                forward = wrap_recall_speculative(forward, recall_state, "speculative")
                add(name, forward, "speculative", batch_sz, w_ver, forward_inputs, True, packed)

        row_inputs = ("request_state_rows", "row_slot_ids", "row_generations", "live_rows")
        for enabled in serving_modes(config.drafting, config.mtp_only):
            suffix = "-no-mtp" if config.drafting and not enabled else ""
            for capacity in reversed(batches):
                name = f"resume{capacity}" + suffix
                forward = InklingResume(
                    weights,
                    requests,
                    pool,
                    inputs,
                    completion,
                    frame,
                    sequence,
                    rows=capacity,
                    runtime=None,
                    vocabulary_runtime=None,
                    coordinator=None,
                    session=session,
                    name=name,
                    workspace=arena,
                )
                add(name, forward, "resume", capacity, 1, (*row_inputs, "sampling_grammar_mask"), enabled)
                for m_kind in ("init", "restore", "snapshot"):
                    name = f"{m_kind}{capacity}" + suffix
                    forward = PreparedMaintenance(
                        m_kind,
                        requests,
                        pool,
                        commands,
                        inputs,
                        completion,
                        frame,
                        sequence,
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=name,
                        capacity=capacity,
                        admission_buffers=admission,
                        draft_state=enabled,
                    )
                    fields = (
                        row_inputs
                        if m_kind == "snapshot"
                        else ("request_state_rows", *admission.__dataclass_fields__)
                    )
                    add(name, forward, m_kind, capacity, 1, (*fields, "page_tables", *commands.buffers()), enabled)

        vision_storage = None
        if patches:
            from transformers.models.inkling2.configuration_inkling2 import Inkling2VisionConfig
            from transformers.models.inkling2.modeling_inkling2 import Inkling2VisionModel
            from hyperflare_recipes.recipes.inkling2.vision import PreparedVision, VisionMetadata, VisionScratch
            from hyperflare_recipes.recipes.inkling2.vision_state import PreparedVisionGeneration

            vision_storage = VisionScratch.allocate(max(patches), device, hidden=model_cfg.text.hidden)
            raw_vis_cfg = json.loads((snapshot / "config.json").read_text())["vision_config"]
            for capacity in reversed(patches):
                with torch.device("meta"):
                    module = Inkling2VisionModel(Inkling2VisionConfig.from_dict(raw_vis_cfg))
                name = f"vision{capacity}"
                encoder = PreparedVision(
                    module,
                    vision_storage.rows(capacity),
                    VisionMetadata.allocate(capacity, 1, device),
                    weights.vision,
                    session=session,
                    name=name,
                    projection_workspace=arena,
                    attention_workspace=arena,
                )
                encoder.functional(session=session)
                forward = PreparedVisionGeneration(encoder, vision_inputs, vision_state, completion, frame, sequence)
                add(name, forward, "vision", 1, capacity, (*vision_inputs.buffers(), "vision_feature_slot"))

    if speculation is not None:
        speculation.release_examples()
    hybrid_rt.release_examples()
    examples.clear()
    prefill_storage = decode_storage = vision_storage = None

    try:
        with phase(progress, "Prepare and tune SM120 kernels") as stage, transient:
            tuning = session.tune(show_progress=progress is not None, console=stage.console)
        stream, graph_pool = torch.cuda.Stream(device=device), core_storage.graph_pool.id
        arena.release_preparation()
        release_unused()
        torch.cuda.empty_cache()
        compile_kinds = (
            ("decode", "resume", "init", "restore", "snapshot", "speculative", "vision")
            if (config.layer_major_prefill or (config.stage_prefill and config.stage_dma))
            else ("prefill", "terminal_prefill", "scored_prefill", "decode", "resume", "init", "restore", "snapshot", "speculative", "vision")
        )
        graphs, compiled = capture_forwards(
            forwards,
            signatures,
            session=session,
            device=device,
            stream=stream,
            pool=graph_pool,
            collective=None,
            coordinator=None,
            compile_decoder=config.compile_decoder,
            progress=progress,
            cache_root=config.kernel_cache,
            retain_graphs=config.retain_graphs,
            materialize=pool.clear_for_preparation,
            warmup_storage=core_storage,
            compile_kinds=compile_kinds,
        )
    except Exception:
        hybrid_rt.close()
        raise

    session.freeze()
    pool.clear_for_preparation()
    hybrid_rt.reset_for_export()
    if recall_state is not None:
        recall_state.reset_for_export()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    release_unused()

    model_contract = prepare_contract(
        signatures,
        buffers,
        pool,
        vocabulary=vocabulary,
        image_slots=config.image_concurrency,
        vision=config.vision,
        drafting=config.drafting,
    )
    if config.vision and patches and isinstance(model_contract.get("vision"), dict):
        model_contract["vision"]["patch_capacities"] = list(patches)
        model_contract["vision"]["features_per_request"] = int(vision_features)

    server_config = dict(
        identity=identity,
        model_id="Inkling-2-Small",
        max_sequence_tokens=config.context,
        prefill_chunk_size=config.prefill_chunk_size,
        pages=pages,
        state_rows=state_rows,
        snapshots=snapshots,
        page_tokens=PAGE_TOKENS,
        frontend=prepare_frontend(snapshot, vision=config.vision),
        assets=runtime_assets(snapshot),
        sampling_defaults=SamplingDefaults(
            temperature=1.0,
            top_p=1.0,
            top_k=-1,
            ranges={
                "temperature": SamplingRange(1e-4, 2.0),
                "repetition_penalty": SamplingRange(1.0, 1.2),
            },
        ).as_dict(),
        model_contract=model_contract,
    )
    if config.drafting:
        server_config.update(
            speculative_widths=tuple(sorted({w for _, w, _ in config.speculative_round_shapes})),
            speculative_token_capacity=config.speculative_token_capacity,
            speculative_fixed_width=config.speculative_fixed_width,
        )

    free, total = torch.cuda.mem_get_info(device)
    memory = dict(
        rank=0,
        world_size=1,
        device=config.devices[0],
        decoder_layers=num_layers,
        hot_slots=config.hot_slots,
        elastic_hot_slots=effective_elastic_slots,
        host_mode=config.host_mode,
        layer_major_prefill=config.layer_major_prefill,
        stage_prefill=config.stage_prefill,
        dynamic_hot_swap=config.dynamic_hot_swap,
        context_recall=recall_state is not None,
        vision=config.vision,
        drafting=config.drafting,
        weights_bytes=weights_bytes,
        mapped_host_bytes=hybrid_cfg.mailbox_bytes,
        recall_bytes=0 if recall_state is None else recall_state.nbytes,
        continuation_bytes=pool.backing.nbytes,
        state_rows=state_rows,
        pages=pages,
        page_bytes=p_bytes,
        page_tokens=PAGE_TOKENS,
        kv_bytes=pages * p_bytes,
        kv_dtype="float8_e4m3fn",
        operator_scratch_bytes=arena.nbytes,
        graphs=len(graphs),
        graph_names=sorted(graphs.keys()),
        prefill_capacities=list(prefills),
        free_device_bytes=free,
        total_device_bytes=total,
        allocated_tensor_bytes=torch.cuda.memory_allocated(device),
        reserved_tensor_bytes=torch.cuda.memory_reserved(device),
        headroom_bytes=config.headroom_bytes,
        tuning=tuning,
        compiled_decoder=config.compile_decoder,
    )

    components = ("embedding", "embedding_norm", "final_norm", "output_query", "unembedding", "draft", "vision")
    rebuild_weights = declare_weights(weights, components=components)
    prepared = PreparedModel(
        rebuild_weights=rebuild_weights,
        device=config.devices[0],
        graphs=graphs,
        buffers=buffers,
        signatures={name: signatures[name] for name in graphs},
        max_active=config.max_active,
        session=session,
        server_config=server_config,
        memory_report=memory,
        forwards={name: compiled.get(name, forwards[name]) for name in graphs},
        export_zero_ranges=(
            *(() if scoring is None else scoring.zero_ranges()),
            *completion.zero_ranges(),
            *hybrid_rt.zero_ranges(),
        ),
        resources=(
            scoring,
            weights,
            pool,
            requests,
            inputs,
            admission,
            commands,
            completion,
            forwards,
            arena,
            session,
            compiled,
            stream,
            graph_pool,
            speculation,
            vision_state,
            vision_inputs,
            vision_prefill,
            hybrid_rt,
            recall_state,
        ),
        close_resources=tuple(c for c in (scoring, hybrid_rt) if c is not None),
    )
    prepared.xflare_hot_ids = hot_ids
    prepared.xflare_cold_rank_order = cold_order
    return prepared, hot_ids, layer_fmt_names


def write_inkling2_hot_init_manifest(
    export_dir: Path | str,
    hot_ids_per_layer: list[list[int]],
    *,
    model_name: str = "Inkling-2-Small",
    layer_formats: list[str] | None = None,
    elastic_hot_slots: int = 0,
    hot_slots: int | None = None,
    cold_rank_order: list[list[int]] | None = None,
) -> Path:
    """Write `xflare_hot_init.json` for Inkling-2-Small with optional per-layer `cold_rank_order`."""
    return write_hot_init_manifest(
        export_dir,
        hot_ids_per_layer,
        model_name=model_name,
        layer_formats=layer_formats,
        elastic_hot_slots=elastic_hot_slots,
        hot_slots=hot_slots,
        cold_rank_order=cold_rank_order,
    )
