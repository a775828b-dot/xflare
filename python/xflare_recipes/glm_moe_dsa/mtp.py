# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""MTP: the Layer 78 NextN predictor.

The predictor consumes the final hidden state of the main model plus the next token
embedding, projects them through ``eh_proj`` (BlockFP8), runs one full decoder layer
(FP8 DSA indexer + sparse MLA attention, then the hybrid MXFP4 MoE), and projects the
result through the shared vocabulary head.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any

import torch

from hyperflare_recipes.components.linear import prepare_projection
from hyperflare_recipes.components.vocabulary import PreparedVocabularyProjection
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .attention import (
    ATTN_SUBCHUNK,
    AttentionScratch,
    PreparedGlmAttention,
    triton_add_rms_norm,
    triton_rms_norm,
)
from .config import ModelConfig
from .decoder import PreparedMoe, Scratch
from .model import PreparedGlmModel
from .pool import PAGE_TOKENS
from .weights import NEXTN_LAYER


def _buffer_cursor(device, buffers=None):
    if buffers is not None:
        return buffers
    from ignition.preparation.scratch import GraphBufferPool

    return GraphBufferPool(device, chunk_bytes=2 << 20).cursor()


def _zeros(buffers, shape, dtype):
    return buffers.zeros(shape, dtype)


@dataclass(frozen=True)
class DraftMetadata:
    """Metadata for one MTP draft step.

    ``token_ids``/``positions``/``hidden`` are packed by :meth:`pack`.  The page
    tables describe the draft layer's KV cache (a single logical row for decode, or
    one row per request for extend/prefill).
    """

    token_ids: torch.Tensor
    positions: torch.Tensor
    hidden: torch.Tensor
    page_table: torch.Tensor
    token_page_table: torch.Tensor
    lengths: torch.Tensor
    starts: torch.Tensor
    query_start_loc: torch.Tensor
    output_indices: torch.Tensor

    @classmethod
    def allocate(cls, tokens: int, rows: int, blocks: int, hidden: int, device, *,
                 buffers=None, hidden_rows: int | None = None):
        buffers = _buffer_cursor(device, buffers)

        token_ids = _zeros(buffers, (tokens,), torch.int64)
        positions = _zeros(buffers, (tokens,), torch.int64)
        positions.fill_(-1)
        hidden_buf = _zeros(buffers, (tokens if hidden_rows is None else hidden_rows, hidden), torch.bfloat16)

        page_table = _zeros(buffers, (rows, blocks), torch.int32)
        page_table.fill_(-1)
        if rows == 1:
            token_page_table = page_table.expand(tokens, -1)
        else:
            token_page_table = _zeros(buffers, (tokens, blocks), torch.int32)
            token_page_table.fill_(-1)

        lengths = _zeros(buffers, (rows,), torch.int32)
        starts = _zeros(buffers, (rows,), torch.int64)
        query_start_loc = _zeros(buffers, (rows + 1,), torch.int32)
        output_indices = _zeros(buffers, (rows,), torch.int64)

        return cls(
            token_ids=token_ids,
            positions=positions,
            hidden=hidden_buf,
            page_table=page_table,
            token_page_table=token_page_table,
            lengths=lengths,
            starts=starts,
            query_start_loc=query_start_loc,
            output_indices=output_indices,
        )

    @classmethod
    def pack(cls, slots, lengths, start_pos, token_ids, hidden, draft_tables, *,
             capacity: int):
        """Pack per-row draft inputs into a flat, CUDA-graph-safe batch.

        No host synchronisation or data-dependent Python branching is performed:
        every row/column decision is expressed as a tensor operation.
        """
        rows = int(slots.shape[0])
        device = slots.device
        h = hidden.shape[-1]

        lengths_i64 = lengths.to(torch.int64)
        ends = lengths_i64.cumsum(0)
        begins = ends - lengths_i64

        offsets = torch.arange(capacity, device=device, dtype=torch.int64)
        row = (offsets[:, None] >= ends[None, :]).sum(1).clamp_max(rows - 1)
        col = offsets - begins[row]
        live = offsets < ends[-1]

        pos = start_pos.to(torch.int64)[row] + col
        positions = torch.where(live, pos, -1)

        safe_slots = slots.to(torch.int64).clamp(0, draft_tables.shape[0] - 1)
        page_table = draft_tables[safe_slots]
        if rows == 1:
            token_page_table = page_table.expand(capacity, -1)
        else:
            token_page_table = page_table[row]

        if token_ids.ndim == 2:
            width = token_ids.shape[1]
        elif rows == 1:
            width = token_ids.numel()
        else:
            width = 1

        src = (row * width + col).clamp(0, token_ids.numel() - 1)
        packed_ids = torch.where(
            live,
            token_ids.reshape(-1)[src].to(torch.int64),
            0,
        )
        packed_hidden = torch.where(
            live[:, None],
            hidden.reshape(-1, h)[src],
            0,
        )

        output_indices = (ends - 1).clamp(0, capacity - 1)
        query_start_loc = torch.cat(
            (
                torch.zeros(1, dtype=torch.int32, device=device),
                ends.to(torch.int32),
            )
        )

        return cls(
            token_ids=packed_ids,
            positions=positions,
            hidden=packed_hidden,
            page_table=page_table,
            token_page_table=token_page_table,
            lengths=lengths.to(torch.int32),
            starts=start_pos.to(torch.int64),
            query_start_loc=query_start_loc,
            output_indices=output_indices,
        )


def _template_attention_scratch(config: ModelConfig, device, buffers):
    """Allocate a one-row AttentionScratch used only to discover field dtypes."""
    rope_dim = config.attention(0).qk_rope_head_dim
    cos = _zeros(buffers, (1, rope_dim // 2), torch.float32)
    sin = _zeros(buffers, (1, rope_dim // 2), torch.float32)
    selected = _zeros(buffers, (1, 1), torch.int32)
    return AttentionScratch.allocate(
        config,
        1,
        device,
        buffers=buffers,
        cos=cos,
        sin=sin,
        selected=selected,
        topk=1,
    )


def _minimal_attention_scratch(config: ModelConfig, tokens: int, sub: int, device, *,
                               buffers=None):
    """Build the small subset of AttentionScratch needed by ``write_cache_only``.

    A full ``AttentionScratch.allocate`` at 32K tokens is several hundred MiB.  The
    cache-only path only touches ``input``, ``kv`` and ``idx_k``; every other field
    is a one-element placeholder.
    """
    buffers = _buffer_cursor(device, buffers)
    rope_dim = config.attention(0).qk_rope_head_dim
    h = config.hidden

    cos = _zeros(buffers, (tokens, rope_dim // 2), torch.float32)
    sin = _zeros(buffers, (tokens, rope_dim // 2), torch.float32)
    selected = _zeros(buffers, (1, 1), torch.int32)

    template = _template_attention_scratch(config, device, buffers)

    input_buf = _zeros(buffers, (sub, h), torch.bfloat16)
    kv_template = getattr(template, "kv")
    idx_k_template = getattr(template, "idx_k")
    kv = _zeros(buffers, (sub, config.kv_row_elements), kv_template.dtype)
    k_rope_rot = _zeros(buffers, (sub, rope_dim), torch.bfloat16)
    idx_k = _zeros(buffers, (sub, 128), idx_k_template.dtype)

    if not is_dataclass(AttentionScratch):
        # Extremely defensive fallback for a non-dataclass implementation.
        return AttentionScratch.allocate(
            config,
            sub,
            device,
            buffers=buffers,
            cos=cos,
            sin=sin,
            selected=selected,
            topk=1,
        )

    values: dict[str, Any] = {}
    for field in fields(AttentionScratch):
        name = field.name
        if name == "input":
            values[name] = input_buf
        elif name == "kv":
            values[name] = kv
        elif name == "k_rope_rot":
            values[name] = k_rope_rot
        elif name == "idx_k":
            values[name] = idx_k
        elif name == "cos":
            values[name] = cos
        elif name == "sin":
            values[name] = sin
        elif name == "selected":
            values[name] = selected
        else:
            template_value = getattr(template, name, None)
            if isinstance(template_value, torch.Tensor):
                values[name] = torch.zeros(
                    1, device=device, dtype=template_value.dtype
                )
            elif template_value is not None:
                values[name] = template_value
            else:
                values[name] = torch.zeros(1, device=device, dtype=torch.int32)

    return AttentionScratch(**values)


@dataclass(frozen=True)
class MTPScratch:
    joined: torch.Tensor
    residual: torch.Tensor
    normalized: torch.Tensor
    attention: AttentionScratch
    decoder: Scratch | None

    @classmethod
    def allocate_absorb(cls, config: ModelConfig, tokens: int, device, *, buffers=None):
        buffers = _buffer_cursor(device, buffers)
        sub = min(tokens, ATTN_SUBCHUNK)
        h = config.hidden

        joined = _zeros(buffers, (sub, 2 * h), torch.bfloat16)
        residual = _zeros(buffers, (sub, h), torch.bfloat16)
        normalized = _zeros(buffers, (sub, h), torch.bfloat16)
        attention = _minimal_attention_scratch(
            config, tokens, sub, device, buffers=buffers
        )
        return cls(
            joined=joined,
            residual=residual,
            normalized=normalized,
            attention=attention,
            decoder=None,
        )

    @classmethod
    def allocate_draft(cls, config: ModelConfig, tokens: int, device, *,
                       samples: int | None = None, buffers=None):
        buffers = _buffer_cursor(device, buffers)
        h = config.hidden

        joined = _zeros(buffers, (tokens, 2 * h), torch.bfloat16)
        residual = _zeros(buffers, (tokens, h), torch.bfloat16)
        decoder = Scratch.allocate(
            config,
            tokens,
            device,
            samples=tokens if samples is None else samples,
            buffers=buffers,
        )
        return cls(
            joined=joined,
            residual=residual,
            normalized=decoder.normalized,
            attention=decoder.attention,
            decoder=decoder,
        )

    def rows(self, tokens: int) -> "MTPScratch":
        sub = min(tokens, self.joined.shape[0])
        if self.decoder is not None:
            decoder = self.decoder.rows(tokens, samples=tokens)
            attention = decoder.attention
            normalized = decoder.normalized
        else:
            decoder = None
            attention = self.attention.rows(tokens)
            normalized = self.normalized[:sub]
        return type(self)(
            joined=self.joined[:sub],
            residual=self.residual[:sub],
            normalized=normalized,
            attention=attention,
            decoder=decoder,
        )


class PreparedGlmMTP:
    """The Layer 78 NextN predictor for one graph."""

    def __init__(self, weights, scratch: MTPScratch, metadata: DraftMetadata, pool, *,
                 mode: str, cache_only: bool = False, session, name: str, workspace,
                 buffers=None, capacity: int = 1, context: int = 524288,
                 vocabulary_runtime=None):
        if weights.mtp is None:
            raise ValueError("GLM MTP weights are not available")

        self.config = weights.config
        self.weights = weights
        self.mtp = weights.mtp
        self.scratch = scratch
        self.pool = pool
        self.cache_only = cache_only
        self.eps = float(self.config.text["rms_norm_eps"])

        device = weights.embedding.device
        rope_dim = self.config.attention(0).qk_rope_head_dim
        inv_freq = 1.0 / (
            float(self.config.theta)
            ** (
                torch.arange(0, rope_dim, 2, dtype=torch.float32, device=device)
                / rope_dim
            )
        )
        self.rope_inv_freq = persistent_copy(inv_freq)
        record_numeric_tensor(self.rope_inv_freq)

        self.eh_proj = prepare_projection(
            scratch.joined,
            self.mtp.eh_proj,
            scratch.residual,
            session=session,
            name=name + ".eh_proj",
            workspace=workspace,
        )
        if type(self.eh_proj).__name__ == "BlockFP8Projection":
            self.eh_proj = self.eh_proj.functional(session=session)

        caps = None
        if not cache_only:
            caps = PreparedGlmModel.attention_caps(
                self.config,
                metadata,
                pool,
                mode,
                capacity,
                device,
                context,
            )

        self.attention = PreparedGlmAttention(
            self.config,
            self.mtp.layer,
            NEXTN_LAYER,
            pool.draft_cache(),
            index_cache=pool.draft_index_cache(),
            session=session,
            name=name + ".attn",
            workspace=workspace,
            buffers=buffers,
            mode=mode,
            caps=caps,
            eps=self.eps,
            scratch=scratch.attention,
            positions=metadata.positions,
            page_table=metadata.page_table,
            lengths=metadata.lengths,
            starts=metadata.query_start_loc,
            token_page_table=metadata.token_page_table,
            cache_only=cache_only,
        )

        if cache_only:
            self.moe = None
            self.head = None
        else:
            self.moe = PreparedMoe(
                self.config,
                self.mtp.layer,
                scratch.decoder,
                session=session,
                name=name + ".moe",
                workspace=workspace,
                positions=metadata.positions,
            )
            self.head = PreparedVocabularyProjection(
                scratch.decoder.sample_source,
                weights.head,
                scratch.decoder.local_logits,
                scratch.decoder.logits,
                runtime=vocabulary_runtime,
                session=session,
                coordinator=None,
                name=name + ".head",
                workspace=workspace,
                gather=True,
            )

    def _slots(self, positions: torch.Tensor, token_page_table: torch.Tensor) -> torch.Tensor:
        local = positions.clamp(min=0)
        block = (local // PAGE_TOKENS).clamp(0, token_page_table.shape[1] - 1)
        pages = token_page_table.gather(1, block[:, None]).squeeze(1).long()
        live = (positions >= 0) & (pages >= 0)
        return torch.where(
            live,
            pages * PAGE_TOKENS + (local % PAGE_TOKENS),
            -1,
        )

    def _rope(self, positions: torch.Tensor):
        pos = positions.to(torch.float32).clamp(min=0)
        freqs = pos[:, None] * self.rope_inv_freq[None, :]
        return freqs.cos(), freqs.sin()

    def absorb_prefill(
        self,
        *,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        token_page_table: torch.Tensor,
        feedback: torch.Tensor,
        previous: torch.Tensor,
        before: torch.Tensor,
        skip: torch.Tensor,
        live: torch.Tensor,
    ) -> None:
        """Stream prefill target feedback into Layer 78 KV/index cache in ``sub``-token slices.

        Mathematically bit-for-bit identical to building a full ``(tokens, hidden)`` packed
        ``DraftMetadata.hidden`` tensor, while cutting transient graph-capture pool VRAM from
        ``3 x (tokens, hidden)`` (1.15–2.30 GiB) down to ``~48 MiB``!
        """
        if not self.cache_only:
            raise RuntimeError("absorb_prefill requires cache_only=True")
        tokens = int(token_ids.shape[0])
        pos = positions[:tokens]
        cos, sin = self._rope(pos)
        slot_indices = self._slots(pos, token_page_table)

        sub = int(self.scratch.joined.shape[0])
        h = self.config.hidden
        device = token_ids.device
        for start in range(0, tokens, sub):
            end = min(start + sub, tokens)
            n = end - start
            ids_c = token_ids[start:end].long()
            pos_c = pos[start:end]
            cos_c = cos[start:end]
            sin_c = sin[start:end]
            slots_c = slot_indices[start:end]

            rows_c = torch.arange(start, end, device=device)
            indices_c = (rows_c + skip[0]).clamp_max(tokens - 1)
            hid_c = feedback[(indices_c - 1).clamp_min(0)]
            if start == 0:
                hid_c = torch.where(((rows_c == 0) & (before[0] > 0))[:, None], previous, hid_c)
            hid_c = torch.where(live[start:end, None], hid_c, 0)

            joined_c = self.scratch.joined[:n]
            normalized_c = self.scratch.normalized[:n]

            emb = torch.nn.functional.embedding(ids_c, self.weights.embedding)
            emb = emb.masked_fill((pos_c == 0)[:, None], 0)
            triton_rms_norm(
                emb,
                self.mtp.enorm,
                self.eps,
                out=joined_c[:, :h],
            )
            triton_rms_norm(
                hid_c,
                self.mtp.hnorm,
                self.eps,
                out=joined_c[:, h:],
            )
            res_c = self.eh_proj(joined_c)
            norm_c = triton_rms_norm(
                res_c,
                self.mtp.layer.input_norm,
                self.eps,
                out=normalized_c,
            )
            self.attention.write_cache_only(
                norm_c,
                cos_c,
                sin_c,
                slots_c,
            )

    def __call__(self, metadata: DraftMetadata):
        tokens = int(metadata.token_ids.shape[0])
        pos = metadata.positions[:tokens]
        cos, sin = self._rope(pos)
        slot_indices = self._slots(pos, metadata.token_page_table)

        if self.cache_only:
            sub = int(self.scratch.joined.shape[0])
            h = self.config.hidden
            for start in range(0, tokens, sub):
                end = min(start + sub, tokens)
                n = end - start
                ids_c = metadata.token_ids[start:end].long()
                pos_c = pos[start:end]
                hid_c = metadata.hidden[start:end]
                cos_c = cos[start:end]
                sin_c = sin[start:end]
                slots_c = slot_indices[start:end]

                joined_c = self.scratch.joined[:n]
                residual_c = self.scratch.residual[:n]
                normalized_c = self.scratch.normalized[:n]

                emb = torch.nn.functional.embedding(ids_c, self.weights.embedding)
                emb = emb.masked_fill((pos_c == 0)[:, None], 0)
                triton_rms_norm(
                    emb,
                    self.mtp.enorm,
                    self.eps,
                    out=joined_c[:, :h],
                )
                triton_rms_norm(
                    hid_c,
                    self.mtp.hnorm,
                    self.eps,
                    out=joined_c[:, h:],
                )
                res_c = self.eh_proj(joined_c)
                norm_c = triton_rms_norm(
                    res_c,
                    self.mtp.layer.input_norm,
                    self.eps,
                    out=normalized_c,
                )
                self.attention.write_cache_only(
                    norm_c,
                    cos_c,
                    sin_c,
                    slots_c,
                )
            return None

        dec = self.scratch.decoder
        if dec is None:
            raise RuntimeError("draft MTP scratch was not allocated")
        h = self.config.hidden

        dec.attention.cos[:tokens].copy_(cos)
        dec.attention.sin[:tokens].copy_(sin)

        emb = torch.nn.functional.embedding(
            metadata.token_ids[:tokens].long(),
            self.weights.embedding,
        )
        emb = emb.masked_fill((pos == 0)[:, None], 0)

        triton_rms_norm(
            emb,
            self.mtp.enorm,
            self.eps,
            out=self.scratch.joined[:tokens, :h],
        )
        triton_rms_norm(
            metadata.hidden[:tokens],
            self.mtp.hnorm,
            self.eps,
            out=self.scratch.joined[:tokens, h:],
        )

        res = self.eh_proj(self.scratch.joined[:tokens])
        triton_rms_norm(
            res,
            self.mtp.layer.input_norm,
            self.eps,
            out=dec.normalized[:tokens],
        )

        cache_seqlens = torch.where(
            metadata.lengths > 0,
            metadata.starts.to(torch.int32) + metadata.lengths,
            0,
        )
        row_cache_lengths = torch.where(
            pos >= 0,
            pos + 1,
            0,
        ).to(torch.int32)
        row_selected_lengths = row_cache_lengths.clamp(max=self.config.indexer_topk)

        attended = self.attention.run(
            dec.normalized[:tokens],
            metadata,
            cache_seqlens,
            slot_indices=slot_indices,
            row_cache_lengths=row_cache_lengths,
            row_selected_lengths=row_selected_lengths,
        ).view_as(dec.hidden[:tokens])

        hidden, _ = triton_add_rms_norm(
            res.view_as(dec.hidden[:tokens]),
            attended,
            self.mtp.layer.post_attention_norm,
            self.eps,
            out_hidden=dec.hidden[:tokens],
            out_norm=dec.normalized[:tokens],
        )

        mlp_out = self.moe(dec.normalized[:tokens], positions=pos)

        _, normed_out = triton_add_rms_norm(
            hidden,
            mlp_out,
            self.mtp.shared_head_norm,
            self.eps,
            out_hidden=dec.hidden[:tokens],
            out_norm=dec.sample_source[:tokens],
        )

        self.head(dec.sample_source[:tokens])
        return dec.sample_source[:tokens], dec.logits[:tokens]
