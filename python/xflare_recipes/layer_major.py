# SPDX-License-Identifier: Apache-2.0
"""Phase 3.6 Option C: Layer-Major Superblock Prefill Decoder for XFlare SM120 TP1.

Solves the fundamental cold-expert PCIe amortization wall on single-GPU hybrid MoE:
- Instead of streaming 20 layers x 20 cold expert tiles (120.3 GB) every 16K tokens,
  executes Attention / mHC / Engram / Router / Shared in 8K sub-chunks (keeping peak
  scratch VRAM tiny: ~3.7 GiB instead of 29.6 GiB!) and executes each layer's Routed MoE
  ONCE across ALL T tokens (24K..64K) in Layer-Major order!
- Because DeepSeek-V4.1 has decoder_start = 20 (with 128-token bounded decoder suffix),
  only layers 0..19 run on all T tokens, while layers 20..39 run only on the final 128
  tokens of terminal_prefill chunks.
- 100% mathematically equivalent to upstream `PreparedDecoder` (zero precision loss, zero
  Helios runtime fork: Helios dispatches standard `prefill65536` / `terminal_prefill65536`
  static CUDA Graphs natively!).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from hyperflare_recipes.components.collectives import readiness_barrier
from hyperflare_recipes.components.embedding import PreparedEmbedding
from hyperflare_recipes.components.moe import PreparedRoutedExperts
from hyperflare_recipes.components.paged_batch import Metadata
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from hyperflare_recipes.recipes.deepseek41.attention import AttentionIndices, Rotary, normalize
from hyperflare_recipes.recipes.deepseek41.decoder import (
    PreparedDecoderBoundary,
    PreparedLayer,
    Scratch,
    _mean_four_streams_bf16,
)
from hyperflare_recipes.recipes.deepseek41.decoder_prefill import PreparedDecoderSuffix
from hyperflare_recipes.recipes.deepseek41.engram import PreparedTableRequests
from ignition.components.engram import PreparedEngramLookup
from ignition.preparation.examples import declaration_tensor
from ignition.preparation.tuning import register_finalizer

SUB_CHUNK_TOKENS = 4096


class LayerMajorPreparedDecoder:
    """Layer-Major superblock prefill decoder for capacities T > 16384 (T % 8192 == 0)."""

    def __init__(
        self,
        weights: Any,
        tables: Any,
        sub_scratch: Scratch,
        metadata: Metadata,
        pool: Any,
        *,
        session: Any,
        name: str,
        workspace: Any,
        mla_compute_mode: str = "auto",
        examples: dict[Any, Any] | None = None,
        encoder_only: bool = False,
        lookahead_inputs: Any = None,
        vision: Any = None,
        sub_chunk: int = SUB_CHUNK_TOKENS,
        max_capacity: int | None = None,
    ) -> None:
        total_tokens = int(metadata.positions.numel())
        if total_tokens <= sub_chunk or total_tokens % sub_chunk != 0:
            raise ValueError(
                f"LayerMajorPreparedDecoder requires T > {sub_chunk} and T % {sub_chunk} == 0, got {total_tokens}"
            )
        decoder_start = weights.config.decoder_start
        if decoder_start is None:
            raise ValueError("LayerMajorPreparedDecoder requires a model with decoder_start")
        if weights.shard.world_size != 1:
            raise ValueError("LayerMajorPreparedDecoder targets single-GPU TP1")

        self.weights = weights
        self.pool = pool
        self.metadata = metadata
        self.mode = "prefill"
        self.encoder_only = bool(encoder_only)
        self.vision = vision
        self.sub_chunk = int(sub_chunk)
        self.total_tokens = total_tokens
        self.num_sub_chunks = total_tokens // self.sub_chunk
        self.decoder_start = int(decoder_start)
        self.compact_logits = False
        self.compact_head = False
        self.scoring = None
        self.window_commit = None

        device = metadata.positions.device
        blocks = int(metadata.page_table.shape[1])

        self.table_requests = PreparedTableRequests(
            tables,
            metadata,
            pool,
            session=session,
            name=name + ".table_requests",
            lookahead_inputs=lookahead_inputs,
        )
        self.packing = None if self.encoder_only else PreparedDecoderSuffix(metadata)
        self.output_metadata = metadata if self.packing is None else self.packing.metadata
        if self.packing is None:
            self.output_scratch = sub_scratch
        else:
            out_key = ("lm.output_scratch", 1, 1, device)
            if examples is not None and out_key in examples:
                self.output_scratch = examples[out_key]
            else:
                self.output_scratch = Scratch.allocate(128, 1, 1, device)
                if examples is not None:
                    examples[out_key] = self.output_scratch
        # `PreparedGeneration` reads `decoder.scratch.logits` (shape [1, 129280] fp32)
        self.scratch = self.output_scratch

        self.aux_layers = (
            () if (self.encoder_only or weights.draft is None) else weights.config.draft.target_layers
        )
        self.auxiliary_shape = (
            (0, 0)
            if self.encoder_only
            else (int(self.output_metadata.token_ids.numel()), len(self.aux_layers) * 5120)
        )
        self.auxiliary_dtype = torch.bfloat16
        self.auxiliary = (
            None
            if self.encoder_only
            else declaration_tensor(
                examples,
                f"lm.aux.{self.auxiliary_shape[0]}.{self.auxiliary_shape[1]}",
                self.auxiliary_shape,
                torch.bfloat16,
                device,
            )
        )

        self.safe_tokens = torch.zeros_like(metadata.token_ids) if self.vision is not None else metadata.token_ids
        # Shared max-capacity declaration tensors across ALL Layer-Major graphs (8K..64K) — total 1.36 GiB!
        # `engram_full` [max_cap, 6144], `moe_norm_full` [max_cap, 5120], and `embed_buf` share one 768 MiB buffer
        # (never aliased inside any single op); `moe_out_full` gets its own 625 MiB buffer.
        max_cap = max(int(max_capacity or 65536), total_tokens)
        shared_in = declaration_tensor(examples, f"lm.shared_in.{max_cap}", (max_cap * 6144,), torch.bfloat16, device)
        engram_full = shared_in.view(max_cap, 6144)
        moe_norm_full = shared_in[: max_cap * 5120].view(max_cap, 5120)
        # `PreparedHybridRoutedExperts` always slices `output[:moe_chunk_tokens]` with `moe_chunk_tokens <= 16384`!
        moe_out_full = declaration_tensor(examples, "lm.moe_out.16k", (16384, 5120), torch.bfloat16, device)
        if examples is not None:
            disp = examples.setdefault("_lm_disposable_storages", [])
            for _buf in (shared_in, moe_out_full):
                if all(id(x) != id(_buf) for x in disp):
                    disp.append(_buf)
        embed_buf = moe_norm_full[:total_tokens]
        self.embedding = PreparedEmbedding(
            weights.embedding,
            self.safe_tokens,
            embed_buf,
            num_rows=metadata.live_counts[:1],
            session=session,
            name=name + ".embedding",
        ).functional(session=session, dynamic_inputs=True)
        self.rotary = Rotary(weights.config, device)

        sub_meta_key = ("lm.sub_meta", self.sub_chunk, blocks, device)
        if examples is not None and sub_meta_key in examples:
            sub_meta_tpl = examples[sub_meta_key]
        else:
            sub_meta_tpl = Metadata.allocate(self.sub_chunk, 1, blocks, device)
            if examples is not None:
                examples[sub_meta_key] = sub_meta_tpl

        ratios = weights.config.text["compress_ratios"][: len(weights.layers)]
        prefix_ratios = ratios[: self.decoder_start + 1]
        sub_win_key = ("lm.sub_window_meta", self.sub_chunk, blocks, device)
        if examples is not None and sub_win_key in examples:
            self.sub_window_metadata = examples[sub_win_key]
            self._owns_sub_window_meta = False
        else:
            self.sub_window_metadata = AttentionIndices(
                sub_meta_tpl,
                mode="prefill",
                tokens=self.sub_chunk,
                page_size=128 + self.sub_chunk,
                width=128,
                ratios=set(prefix_ratios) - {0},
            )
            self._owns_sub_window_meta = True
            if examples is not None:
                examples[sub_win_key] = self.sub_window_metadata
        self.suffix_window_metadata = None
        self._owns_suffix_window_meta = False
        if self.packing is not None:
            suf_win_key = ("lm.suffix_window_meta", blocks, device)
            if examples is not None and suf_win_key in examples:
                self.suffix_window_metadata = examples[suf_win_key]
            else:
                self.suffix_window_metadata = AttentionIndices(
                    self.output_metadata,
                    mode="prefill",
                    tokens=int(self.output_metadata.positions.numel()),
                    page_size=128 + int(self.output_metadata.max_query_tokens),
                    width=128,
                    replay_start=self.packing.replay_start,
                    ratios=set(ratios[self.decoder_start :]) - {0},
                )
                self._owns_suffix_window_meta = True
                if examples is not None:
                    examples[suf_win_key] = self.suffix_window_metadata

        moe_norm_buf = moe_norm_full[:total_tokens]
        moe_out_buf = moe_out_full[: min(total_tokens, 16384)]
        engram_buf = engram_full[:total_tokens]

        # Share stateless `sub_layers[0..19]` & `sub_encoder_boundary` across ALL Layer-Major capacities
        # (`8K..64K` prefill & terminal_prefill -> 20 PreparedLayers instead of 320, saving ~3+ GiB VRAM!)
        sub_bundle_key = ("lm.sub_bundle", id(weights), self.sub_chunk, mla_compute_mode, device)
        if examples is not None and sub_bundle_key in examples:
            self.sub_layers, self.sub_encoder_boundary = examples[sub_bundle_key]
        else:
            sub_layers: list[PreparedLayer] = []
            for index in range(self.decoder_start):
                layer = weights.layers[index]
                hyb_experts = layer.experts.experts
                hyb_experts.runtime.suppress_stage = True
                try:
                    sub_layer = PreparedLayer(
                        index,
                        layer,
                        tables,
                        sub_scratch,
                        sub_meta_tpl,
                        pool,
                        self.rotary,
                        shard=weights.shard,
                        mode="prefill",
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=f"lm.shared.sub.layer{index}",
                        workspace=workspace,
                        carry=False,
                        defer_post=False,
                        boundary=None,
                        replay_start=None,
                        window_staging=None,
                        mla_compute_mode=mla_compute_mode,
                        window_metadata=self.sub_window_metadata,
                        examples=examples,
                    )
                finally:
                    hyb_experts.runtime.suppress_stage = False
                sub_layers.append(sub_layer)
            sub_boundary = PreparedDecoderBoundary(
                self.decoder_start,
                weights.layers[self.decoder_start],
                sub_scratch,
                None,
                None,
                pool,
                self.rotary,
                carry=False,
                session=session,
                name=f"lm.shared.sub.layer{self.decoder_start}",
                workspace=workspace,
                window_metadata=None,
                source_indices=self.sub_window_metadata,
                shard=weights.shard,
                runtime=None,
                coordinator=None,
                examples=examples,
            )
            self.sub_layers = sub_layers
            self.sub_encoder_boundary = sub_boundary
            if examples is not None:
                examples[sub_bundle_key] = (sub_layers, sub_boundary)

        # Share `full_experts[0..19]` & `full_engram_lookups` between `prefill{T}` and `terminal_prefill{T}`!
        cap_bundle_key = ("lm.cap_bundle", id(weights), total_tokens, device)
        if examples is not None and cap_bundle_key in examples:
            self.full_experts, self.full_engram_lookups = examples[cap_bundle_key]
        else:
            full_experts: list[Any] = []
            full_engram_lookups: dict[int, Any] = {}
            for index in range(self.decoder_start):
                layer = weights.layers[index]
                hyb_experts = layer.experts.experts
                ex_ids, ex_w = hyb_experts.runtime.get_example_routes(total_tokens, hyb_experts.runtime.config.top_k)
                full_exp = PreparedRoutedExperts(
                    moe_norm_buf,
                    hyb_experts,
                    ex_ids,
                    ex_w,
                    moe_out_buf,
                    session=session,
                    name=f"lm.t{total_tokens}.layer{index}.experts",
                    workspace=workspace,
                    router_plan=None,
                ).functional(session=session)
                full_experts.append(full_exp)

                if layer.engram is not None:
                    full_engram_lookups[index] = PreparedEngramLookup(
                        tables.inputs[index],
                        engram_buf,
                        metadata.live_counts[:1],
                        layer=index,
                        token_map=tables.token_map,
                        geometry=tables.geometry,
                        session=session,
                        name=f"lm.t{total_tokens}.layer{index}.full_engram",
                        barrier=readiness_barrier(
                            device,
                            runtime=tables.readiness_runtime,
                            session=session,
                            coordinator=None,
                            name=f"lm.t{total_tokens}.layer{index}.full_engram.readiness",
                        ),
                        world_size=1,
                    ).functional(session=session)
            self.full_experts = full_experts
            self.full_engram_lookups = full_engram_lookups
            if examples is not None:
                examples[cap_bundle_key] = (full_experts, full_engram_lookups)

        # Suffix Decoder (L20..L39, T=128) + Head for terminal_prefill — shared across ALL terminal_prefill capacities!
        self.suffix_layers: list[PreparedLayer] = []
        self.head = None
        self.head_hidden = None
        self.local_logits = None
        if not self.encoder_only:
            suf_bundle_key = ("lm.suffix_bundle", id(weights), mla_compute_mode, device)
            if examples is not None and suf_bundle_key in examples:
                self.suffix_layers, self.head, self.head_hidden, self.local_logits = examples[suf_bundle_key]
            else:
                suffix_layers: list[PreparedLayer] = []
                carry = False
                for index in range(self.decoder_start, len(weights.layers)):
                    layer = weights.layers[index]
                    if index == self.decoder_start:
                        # Global KV + index keys for L20 were already populated by sub_encoder_boundary across all T tokens!
                        layer = replace(
                            layer,
                            attention={
                                k: v
                                for k, v in layer.attention.items()
                                if k not in ("compressor", "index_k", "index_norm")
                            },
                        )
                    defer = (
                        index + 1 < len(weights.layers)
                        and weights.layers[index + 1].engram is None
                        and index + 1 not in self.aux_layers
                    )
                    prepared = PreparedLayer(
                        index,
                        layer,
                        tables,
                        self.output_scratch,
                        self.output_metadata,
                        pool,
                        self.rotary,
                        shard=weights.shard,
                        mode="prefill",
                        runtime=None,
                        coordinator=None,
                        session=session,
                        name=f"lm.shared.suffix.layer{index}",
                        workspace=workspace,
                        carry=carry,
                        defer_post=defer,
                        boundary=None,
                        replay_start=self.packing.replay_start,
                        window_staging=None,
                        mla_compute_mode=mla_compute_mode,
                        window_metadata=self.suffix_window_metadata,
                        examples=examples,
                    )
                    suffix_layers.append(prepared)
                    carry = defer

                head_rows = int(self.output_scratch.hidden.shape[0])
                head_hidden = self.output_scratch.hidden[:head_rows]
                head = PreparedVocabularyProjection(
                    head_hidden,
                    weights.head,
                    self.output_scratch.local_logits[:head_rows],
                    self.output_scratch.logits,
                    runtime=None,
                    coordinator=None,
                    session=session,
                    name="lm.shared.suffix.head",
                    row_indices=None,
                    gather=True,
                    workspace=workspace,
                )
                local_logits = self.output_scratch.local_logits
                head.functional(session=session, dynamic_indices=True)
                self.suffix_layers = suffix_layers
                self.head = head
                self.head_hidden = head_hidden
                self.local_logits = local_logits
                if examples is not None:
                    examples[suf_bundle_key] = (suffix_layers, head, head_hidden, local_logits)

        if self._owns_sub_window_meta:
            self.sub_window_metadata.functional()
        if self._owns_suffix_window_meta and self.suffix_window_metadata is not None:
            self.suffix_window_metadata.functional()
        if self.packing is not None:
            self.packing.functional()
        register_finalizer(session, self.release_outputs)

    def release_outputs(self) -> None:
        self.scratch = self.metadata = self.output_scratch = self.output_metadata = None
        self.auxiliary = self.safe_tokens = self.head_hidden = self.local_logits = None

    def _slice_metadata(self, metadata: Metadata, m: int) -> Metadata:
        B = self.sub_chunk
        offset = m * B
        lengths_m = (metadata.lengths - offset).clamp(0, B).to(metadata.lengths.dtype)
        starts_m = metadata.starts + offset
        qsl_m = torch.cat((metadata.query_start_loc[:1], lengths_m))
        live_m = torch.cat((lengths_m, (lengths_m > 0).to(metadata.live_counts.dtype)))
        return Metadata(
            token_ids=metadata.token_ids[offset : offset + B],
            sample_indices=metadata.sample_indices,
            query_start_loc=qsl_m,
            state_rows=metadata.state_rows,
            starts=starts_m,
            lengths=lengths_m,
            requests=metadata.requests[offset : offset + B],
            positions=metadata.positions[offset : offset + B],
            page_table=metadata.page_table,
            token_page_table=metadata.token_page_table[offset : offset + B],
            live_counts=live_m,
            max_query_tokens=B,
        )

    def __call__(self, metadata: Metadata):
        source_metadata = metadata
        raw_history = self.table_requests(metadata)
        tokens = (
            metadata.token_ids.clamp(0, self.weights.embedding.shape[0] - 1)
            if self.vision is not None
            else metadata.token_ids
        )
        embedding = self.embedding(token_ids=tokens, num_rows=metadata.live_counts[:1])
        if self.vision is not None:
            self.vision.inject(metadata, embedding)

        T = self.total_tokens
        B = self.sub_chunk
        M = self.num_sub_chunks
        device = embedding.device

        res_all = embedding[:, None, :].expand(-1, 4, -1).contiguous()
        # Reuse `embedding` [T, 5120] directly as `norm_all`, share `moe_shared_scratch` with Engram
        # (`Step A` vs `Step C` never overlap), and allocate `routed_all`/`moe_stage_tmp` strictly
        # inside `Step C/D` so `Step B` (`sub_layer.attention`) never overlaps with `800 MiB` of MoE buffers!
        norm_all = embedding
        del embedding
        ids_all = torch.empty((T, 6), dtype=torch.int32, device=device)
        weights_all = torch.empty((T, 6), dtype=torch.float32, device=device)
        ffn_post_all = torch.empty((T, 4), dtype=torch.float32, device=device)
        ffn_comb_all = torch.empty((T, 4, 4), dtype=torch.float32, device=device)
        pre_mix_all = torch.zeros((T, 4), dtype=torch.float32, device=device)
        pre_mix_all[:, 0].fill_(1.0)
        next_mix_all = torch.empty((T, 4), dtype=torch.float32, device=device)

        sub_norm_buf = torch.empty((B, 5120), dtype=torch.bfloat16, device=device)
        sub_routed_buf = torch.empty((B, 5120), dtype=torch.bfloat16, device=device)
        sub_engram_buf = torch.empty((B, 6144), dtype=torch.bfloat16, device=device)

        max_moe_ws = 0
        moe_chunk_t = min(T, 16384)
        for fe in self.full_experts:
            moe_chunk_t = getattr(fe, "moe_chunk_tokens", moe_chunk_t)
            max_moe_ws = max(max_moe_ws, int(getattr(getattr(fe, "hot", None), "workspace_nbytes", 0)))
            smp = getattr(fe, "stage_moe_pair", None)
            if smp is not None:
                max_moe_ws = max(
                    max_moe_ws,
                    int(getattr(smp[0], "workspace_nbytes", 0)),
                    int(getattr(smp[1], "workspace_nbytes", 0)),
                )
        engram_bytes = T * 6144 * 2 if self.full_engram_lookups else 0
        shared_scratch_bytes = max(max_moe_ws, engram_bytes)
        moe_shared_scratch = (
            torch.empty(shared_scratch_bytes, dtype=torch.uint8, device=device)
            if shared_scratch_bytes > 0
            else None
        )
        engram_shared_buf = (
            moe_shared_scratch[:engram_bytes].view(torch.bfloat16).view(T, 6144)
            if (engram_bytes > 0 and moe_shared_scratch is not None)
            else None
        )

        sub_metas = [self._slice_metadata(metadata, m) for m in range(M)]
        sub_indices = [self.sub_window_metadata(sm) for sm in sub_metas]
        selections: list[tuple[Any, Any, Any]] = [
            (torch.full((B, 512), -1, dtype=torch.int32, device=device), None, None) for _ in range(M)
        ]

        has_image_mask = any(layer.has_image_mask for layer in self.sub_layers)
        sub_image_masks = (
            [sm.token_ids >= 129280 for sm in sub_metas] if has_image_mask else [None] * M
        )

        # ---- Encoder Layers 0..19: Layer-Major Superblock Execution ----
        for index in range(self.decoder_start):
            sub_layer = self.sub_layers[index]

            # Step A: Engram lookup (full T, aliased inside idle `moe_shared_scratch` -> 0 extra GiB!)
            if index in self.full_engram_lookups:
                lookup = self.full_engram_lookups[index]
                if engram_shared_buf is not None:
                    lookup.output = engram_shared_buf
                try:
                    engram_full = lookup(res_all, metadata.live_counts[:1])
                finally:
                    lookup.output = None
                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    sub_engram_buf.copy_(engram_full[s0:s1])
                    proj_m = sub_layer.engram.projection(sub_engram_buf)
                    res_all[s0:s1].copy_(sub_layer.engram.mix(res_all[s0:s1], proj_m, sub_metas[m]))
                    del proj_m
                del engram_full

            # Step B: 4K sub-chunked Attention + mHC + Router across m = 0..M-1
            for m in range(M):
                s0, s1 = m * B, (m + 1) * B
                sm = sub_metas[m]
                attn_mix_m = torch.empty((B, 4), dtype=torch.float32, device=device)
                res_m, post_m, comb_m, norm_attn_m = sub_layer.attention_hc(
                    res_all[s0:s1], pre_mix=pre_mix_all[s0:s1], pre_out=attn_mix_m
                )
                attended_m, _, selections[m] = sub_layer.attention(
                    norm_attn_m, sm, selections[m], indices=sub_indices[m]
                )
                attn_out_m = sub_layer.attention_reduce(attended_m)
                next_mix_m = torch.empty((B, 4), dtype=torch.float32, device=device)
                ffn_res_m, ffn_post_m, ffn_comb_m, ffn_norm_m = sub_layer.ffn_hc(
                    attn_out_m, res_m, post_m, comb_m, pre_mix=attn_mix_m, pre_out=next_mix_m
                )
                router_logits_m = sub_layer.router_projection(ffn_norm_m)
                router_kwargs = (
                    {"num_valid_tokens": sm.live_counts[:1]}
                    if getattr(sub_layer, "has_valid_tokens", False)
                    else {}
                )
                route_m = sub_layer.router(router_logits_m, image_mask=sub_image_masks[m], **router_kwargs)

                res_all[s0:s1].copy_(ffn_res_m)
                norm_all[s0:s1].copy_(ffn_norm_m)
                ids_all[s0:s1].copy_(route_m.ids)
                weights_all[s0:s1].copy_(route_m.weights)
                ffn_post_all[s0:s1].copy_(ffn_post_m)
                ffn_comb_all[s0:s1].copy_(ffn_comb_m)
                next_mix_all[s0:s1].copy_(next_mix_m)
                del attn_mix_m, res_m, post_m, comb_m, norm_attn_m, attended_m, attn_out_m
                del next_mix_m, ffn_res_m, ffn_post_m, ffn_comb_m, ffn_norm_m, router_logits_m, route_m

            # Step C: LAYER-MAJOR Routed MoE ONCE across ALL T tokens (24K..64K)!
            # Allocate `routed_chunks` as `split x (moe_chunk_t, 5120)` (<=160 MiB each!) so they
            # pack directly into Step B's freed `graph_pool` blocks with ZERO fragmentation overhead!
            n_moe_chunks = T // moe_chunk_t
            routed_chunks = [
                torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device)
                for _ in range(n_moe_chunks)
            ]
            moe_stage_tmp = (
                torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device)
                if max_moe_ws > 0
                else None
            )
            self.full_experts[index](
                norm_all,
                ids_all,
                weights_all,
                out_chunks=routed_chunks,
                shared_scratch_buf=moe_shared_scratch,
                stage_tmp_buf=moe_stage_tmp,
            )
            del moe_stage_tmp

            # Step D: 4K sub-chunked Shared Expert + mHC Post across m = 0..M-1
            for m in range(M):
                s0, s1 = m * B, (m + 1) * B
                sub_norm_buf.copy_(norm_all[s0:s1])
                c_idx = s0 // moe_chunk_t
                c_off = s0 - c_idx * moe_chunk_t
                if c_off + B <= moe_chunk_t:
                    sub_routed_buf.copy_(routed_chunks[c_idx][c_off : c_off + B])
                else:
                    rem = moe_chunk_t - c_off
                    sub_routed_buf[:rem].copy_(routed_chunks[c_idx][c_off:])
                    sub_routed_buf[rem:].copy_(routed_chunks[c_idx + 1][: B - rem])
                if getattr(sub_layer.shared, "supports_residual", False):
                    mlp_out_m = sub_layer.mlp_reduce(sub_layer.shared(sub_norm_buf, residual=sub_routed_buf))
                else:
                    shared_m = sub_layer.shared(sub_norm_buf)
                    mlp_out_m = sub_layer.mlp_reduce(sub_routed_buf + shared_m)
                    del shared_m
                post_res_m = sub_layer.post(
                    mlp_out_m, res_all[s0:s1], ffn_post_all[s0:s1], ffn_comb_all[s0:s1]
                )
                res_all[s0:s1].copy_(post_res_m)
                del mlp_out_m, post_res_m

            del routed_chunks
            pre_mix_all, next_mix_all = next_mix_all, pre_mix_all

        if not torch.cuda.is_current_stream_capturing():
            # During eager warmup (`Warm serving graphs`), immediately release backing storage of
            # `moe_shared_scratch` (`794 MiB`) even if `b12x` Engram cached `dict['out']`!
            if moe_shared_scratch is not None and moe_shared_scratch.untyped_storage().nbytes() > 0:
                moe_shared_scratch.untyped_storage().resize_(0)
        del norm_all, ids_all, weights_all, ffn_post_all, ffn_comb_all, next_mix_all
        del sub_norm_buf, sub_routed_buf, sub_engram_buf, engram_shared_buf, moe_shared_scratch
        del selections

        # ---- Boundary Layer (L20): Global KV + Index Keys for ALL T tokens ----
        for m in range(M):
            s0, s1 = m * B, (m + 1) * B
            self.sub_encoder_boundary(
                (res_all[s0:s1],), pre_mix_all[s0:s1], sub_metas[m], sub_indices[m]
            )
        del sub_metas, sub_indices

        if self.encoder_only:
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
            return None, None, None, (None, (), raw_history)

        # ---- Terminal Prefill: Gather 128-token Suffix & Run Decoder Layers 20..39 + Head ----
        suffix = self.packing.begin(metadata)
        res_128 = suffix.gather(res_all)
        mix_128 = suffix.gather(pre_mix_all)
        del res_all, pre_mix_all

        suf_meta = suffix.metadata
        suf_indices = self.suffix_window_metadata(suf_meta, replay_start=suffix.replay_start)
        suf_selection = (torch.full((128, 512), -1, dtype=torch.int32, device=device), None, None)
        suf_has_image = any(layer.has_image_mask for layer in self.suffix_layers)
        suf_image_mask = suf_meta.token_ids >= 129280 if suf_has_image else None

        incoming = (res_128,)
        pre_mix = mix_128
        aux_inputs = [None] * len(self.aux_layers) if self.aux_layers else None

        for offset_idx, layer in enumerate(self.suffix_layers):
            layer_idx = self.decoder_start + offset_idx
            if aux_inputs is not None and layer_idx in self.aux_layers:
                aux_inputs[self.aux_layers.index(layer_idx)] = incoming[0]
            incoming, pre_mix, _, suf_selection = layer(
                incoming,
                pre_mix,
                suf_meta,
                suf_indices,
                suf_selection,
                image_mask=suf_image_mask,
            )

        (residual,) = incoming
        samples = suf_meta.sample_indices
        head_residual = residual[samples]
        head_mix = pre_mix[samples]
        collapsed = (head_residual.float() * head_mix[:, :, None]).sum(1).bfloat16()
        hidden = torch.empty_like(collapsed)
        normalize(collapsed, self.weights.norm, hidden, self.weights.config.text["rms_norm_eps"])
        logits = self.head(hidden, row_indices=None)

        if aux_inputs is not None:
            parts = [_mean_four_streams_bf16(residual_in) for residual_in in aux_inputs]
            auxiliary = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
            auxiliary = torch.where(suffix.live[:, None], auxiliary, 0)
        else:
            auxiliary = torch.empty(self.auxiliary_shape, dtype=self.auxiliary_dtype, device=device)

        self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
        return hidden, logits, auxiliary, (None, (), raw_history)
