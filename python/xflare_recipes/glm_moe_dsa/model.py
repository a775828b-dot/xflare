# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 model stack: embedding, 78 decoder layers, final RMSNorm."""

from __future__ import annotations

import torch
from b12x.attention import sparse_mla
from b12x.attention._shared.mla.traits import ScaleFormat
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection

from .attention import ATTN_SUBCHUNK
from .config import ModelConfig
from .pool import KV_RECORD_BYTES_FP8, KV_RECORD_BYTES_NVFP4, PAGE_TOKENS
from .decoder import PreparedGlmDecoderLayer, Scratch, rms_norm


class PreparedGlmModel:
    """The whole text model of one graph: embeddings, the layer stack, and the final norm."""

    @staticmethod
    def attention_caps(config, metadata, pool, mode, capacity, device, context):
        """The sparse-MLA kernel's declared capacities for one graph."""
        geometry = config.attention(0)
        rec_bytes = int(getattr(pool, "kv_record_bytes", KV_RECORD_BYTES_FP8))
        kv_nvfp4 = rec_bytes == KV_RECORD_BYTES_NVFP4
        return sparse_mla.Caps(
            device=device,
            num_q_heads=geometry.heads,
            max_q_rows=min(int(metadata.token_ids.numel()), ATTN_SUBCHUNK),
            max_width=config.indexer_topk,
            softmax_scale=1.0 / (geometry.qk_nope_head_dim + geometry.qk_rope_head_dim) ** 0.5,
            dtype=torch.bfloat16,
            kv_dtype=torch.uint8,
            head_dim=config.kv_row_elements,
            v_head_dim=geometry.kv_lora_rank,
            model_type=sparse_mla.ModelType.GLM_NSA,
            scale_format=ScaleFormat.NVFP4_E4M3 if kv_nvfp4 else ScaleFormat.ARBITRARY_FP32,
            cache_record_bytes=rec_bytes,
            fp8_rope=kv_nvfp4,
            latent_scale_per_token=kv_nvfp4,
            mode="decode" if mode == "decode" else "extend",
            max_batch=int(metadata.lengths.numel()),
            max_page_table_width=int(metadata.page_table.shape[1]),
            page_size=PAGE_TOKENS,
        )

    def __init__(self, weights, scratch: Scratch, metadata, pool, *,
                 mode: str, session, name: str, workspace, buffers, caps, capacity=1, context: int,
                 vocabulary_runtime=None, feedback: torch.Tensor | None = None,
                 scoring=None):
        config = weights.config
        self.config, self.weights, self.scratch, self.metadata = config, weights, scratch, metadata
        self.feedback = feedback
        # The generation forward writes the continuation hidden state through the pool.
        self.pool = pool
        self.eps = float(config.text["rms_norm_eps"])
        self.embedding = weights.embedding
        self.norm = weights.norm

        device = self.embedding.device
        rope_dim = config.attention(0).qk_rope_head_dim
        theta = float(config.theta)
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device) / rope_dim)
        )
        self.rope_inv_freq = persistent_copy(inv_freq)
        record_numeric_tensor(self.rope_inv_freq)

        if buffers is not None:
            self.cache_seqlens = buffers.zeros(metadata.lengths.shape, metadata.lengths.dtype)
        else:
            self.cache_seqlens = torch.zeros_like(metadata.lengths)

        caps = caps or self.attention_caps(config, metadata, pool, mode, capacity,
                                          self.embedding.device, context)
        # The generation forward gathers the head's rows; a TP1 runtime makes that a pass-through.
        self.head = PreparedVocabularyProjection(
            scratch.sample_source, weights.head, scratch.local_logits, scratch.logits,
            runtime=vocabulary_runtime, session=session, coordinator=None,
            name=name + ".head", workspace=workspace, gather=True)
        # Prompt scoring reuses the final normalized buffer: every decoder layer has consumed it
        # by the time __call__ copies the last hidden state there.
        self.scoring = None
        if scoring is not None:
            self.scoring = scoring.prepare(
                scratch.normalized, weights.head, vocabulary=config.vocabulary,
                session=session, coordinator=None, name=name + ".prompt",
            )
        self.layers = tuple(
            PreparedGlmDecoderLayer(
                config, weights.layers[i], i, scratch, pool.cache(i),
                index_cache=pool.index_cache(i), session=session,
                name=f"{name}.layer{i}", workspace=workspace, buffers=buffers, mode=mode, caps=caps,
                positions=metadata.positions, page_table=metadata.page_table,
                lengths=self.cache_seqlens, starts=metadata.query_start_loc,
                token_page_table=metadata.token_page_table)
            for i in range(config.layers))

    def __call__(self, metadata) -> torch.Tensor:
        scratch = self.scratch
        tokens = scratch.normalized.shape[0]

        pos = metadata.positions[:tokens].to(torch.float32).clamp(min=0)
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        scratch.attention.cos.copy_(freqs.cos())
        scratch.attention.sin.copy_(freqs.sin())

        starts = metadata.starts if hasattr(metadata, "starts") else metadata.query_start_loc
        # ``_begin()`` hands us a fresh Metadata each call; derive the live lengths and thread them
        # (with the live metadata) through every layer instead of reading dead init-time tensors.
        cache_seqlens = torch.where(
            metadata.lengths > 0,
            starts.to(metadata.lengths.dtype) + metadata.lengths,
            0,
        )

        # Precompute the sparse-MLA row routing once per forward instead of once per layer.
        pos_i64 = metadata.positions[:tokens].long()
        local = pos_i64.clamp(min=0)
        block = (local // PAGE_TOKENS).clamp(0, metadata.token_page_table.shape[1] - 1)
        pages = metadata.token_page_table[:tokens].contiguous().gather(
            1, block[:, None]).squeeze(1).long()
        live = (pos_i64 >= 0) & (pages >= 0)
        slot_indices = torch.where(live, pages * PAGE_TOKENS + (local % PAGE_TOKENS), -1)
        row_cache_lengths = torch.where(pos_i64 >= 0, pos_i64 + 1, 0).to(torch.int32)
        row_selected_lengths = row_cache_lengths.clamp(max=self.config.indexer_topk)

        ids = metadata.token_ids[:tokens].long()
        if tokens <= ATTN_SUBCHUNK:
            scratch.hidden[:tokens].copy_(torch.nn.functional.embedding(ids, self.embedding))
        else:
            for s0 in range(0, tokens, ATTN_SUBCHUNK):
                s1 = min(s0 + ATTN_SUBCHUNK, tokens)
                scratch.hidden[s0:s1].copy_(torch.nn.functional.embedding(ids[s0:s1], self.embedding))
        hidden = scratch.hidden[:tokens]
        for layer in self.layers:
            hidden = layer(
                hidden, metadata, cache_seqlens,
                slot_indices=slot_indices,
                row_cache_lengths=row_cache_lengths,
                row_selected_lengths=row_selected_lengths,
            )
        final_out = self.feedback[:tokens] if self.feedback is not None else scratch.normalized[:tokens]
        hidden = rms_norm(hidden, self.norm, self.eps, out=final_out)
        if self.scoring is not None:
            if final_out is not scratch.normalized[:tokens]:
                scratch.normalized[:tokens].copy_(hidden)
            self.scoring(scratch.normalized[:tokens])
        # The generation forward samples from ``scratch.logits``; gather the rows it asks for.
        rows = metadata.sample_indices[:scratch.logits.shape[0]].long()
        scratch.sample_source.copy_(hidden.index_select(0, rows))
        self.head(scratch.sample_source)
        # The generation forward unpacks (hidden, logits, auxiliary, <scratch>).
        return scratch.sample_source, scratch.logits, None, None

    def release_outputs(self):
        """The generation forward binds the model's outputs, then drops its own references.

        The scratch stays alive: every prepared layer holds it and the traced forward reads it.
        """
        self.metadata = None

    def scratch_tensors(self):
        return ()
