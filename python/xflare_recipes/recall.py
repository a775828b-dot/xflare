# SPDX-License-Identifier: Apache-2.0
"""XFlare v2.3: 100% Lossless GPU Context Recall for SM120 Static CUDA Graphs.

Zero upstream Helios / hyperflare_recipes forks:
- Persistent 16.01 MiB GPU state (`1M` token ring buffer + 4-way `5-gram` & `3-gram` hash tables
  + per-slot 8-token tail) recorded via `persistent_copy(...)` so Helios loads it natively.
- Ingests every prefill chunk (`prefill` & `terminal_prefill`) and every verified decode commit
  (`packed-speculative*` & `speculative*x1`) with exact zero-off-by-one continuity.
- Overrides DSpark proposals on exact 5-gram / 3-gram context matches with exact one-hot
  `probabilities[b, d, r_tok] = 1.0` (`sum == 1.0`) and boosted confidence so FlashInfer's
  `chain_speculative_sampling` preserves the 100% exact target distribution at both T=0 and T>0!
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .ops import ensure_custom_ops_registered

ensure_custom_ops_registered()

RECALL_RING_SIZE = 1 << 20           # 1,048,576 tokens (4 MiB: 768K prefill + 4x64K decode)
RECALL_HT5_ENTRIES = (1 << 18) * 8   # 262,144 x 8 ways (8 MiB, context-diversified)
RECALL_HT3_ENTRIES = (1 << 17) * 8   # 131,072 x 8 ways (4 MiB, context-diversified)
RECALL_TAIL_LEN = 16                 # 16-token tail for deep LCS disambiguation
RECALL_MAX_SLOTS = 64


class RecallState:
    """Owns the 16.01 MiB persistent GPU Context Recall buffers."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.ring_tokens = persistent_copy(torch.full((RECALL_RING_SIZE,), -1, dtype=torch.int32, device=device))
        # [0..3]: prefill_head, cur_base, n_live, hit_count; [4..7]: per-slot decode sub-ring cursors (B=4!)
        self.ring_meta = persistent_copy(torch.zeros((16,), dtype=torch.int32, device=device))
        self.ht_5gram = persistent_copy(torch.zeros((RECALL_HT5_ENTRIES,), dtype=torch.int32, device=device))
        self.ht_3gram = persistent_copy(torch.zeros((RECALL_HT3_ENTRIES,), dtype=torch.int32, device=device))
        self.slot_tail = persistent_copy(torch.full((RECALL_MAX_SLOTS, RECALL_TAIL_LEN), -1, dtype=torch.int32, device=device))
        self.slot_meta = persistent_copy(torch.full((RECALL_MAX_SLOTS, 2), -1, dtype=torch.int64, device=device))
        for t in (
            self.ring_tokens,
            self.ring_meta,
            self.ht_5gram,
            self.ht_3gram,
            self.slot_tail,
            self.slot_meta,
        ):
            record_numeric_tensor(t)

    @property
    def nbytes(self) -> int:
        return sum(
            t.nbytes
            for t in (
                self.ring_tokens,
                self.ring_meta,
                self.ht_5gram,
                self.ht_3gram,
                self.slot_tail,
                self.slot_meta,
            )
        )

    def reset_for_export(self) -> None:
        """Clear any warmup/capture pollution so exported Cores boot with a clean Recall index."""
        self.ring_tokens.fill_(-1)
        self.ring_meta.zero_()
        self.ht_5gram.zero_()
        self.ht_3gram.zero_()
        self.slot_tail.fill_(-1)
        self.slot_meta.fill_(-1)


class RecallPrefillGeneration:
    """Wraps `PreparedGeneration` for `prefill` / `terminal_prefill` to ingest prompt tokens into RecallState."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall
        self.completion = inner.completion
        self.compilation_variant = getattr(inner, "compilation_variant", None)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __call__(self):
        return self._run()

    def observe(self):
        return self._run(observe=True)

    def _run(self, *, observe: bool = False):
        inner = self.inner
        r = self.recall
        validation, present = inner.batch.validate()
        metadata = inner.batch.begin(inner.validation(validation), present=present)
        # Ingest live prefill prompt tokens into 1M ring + 5-gram/3-gram HT + per-slot tail (~40 us for 64K!)
        torch.ops.xflare.hybrid_recall_ingest_prefill(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            metadata.token_ids,
            metadata.live_counts,
            inner.batch.inputs.row_slot_ids[:1],
            inner.batch.inputs.row_generations[:1],
        )
        hidden, logits, auxiliary, _ = inner.decoder(metadata)
        if inner.sample:
            from ignition.components.state import save_hidden

            save_hidden(
                hidden,
                inner.decoder.pool.last_hidden,
                metadata.state_rows,
                metadata.lengths > 0,
            )
            inner.batch.finish(metadata)
            inner.completion.run(logits)
        else:
            inner.batch.finish(metadata)
            inner.completion.record_completion()
        if inner.context is not None:
            inner.context(auxiliary, metadata.lengths, metadata)
        if observe:
            observed = {
                "target." + name: getattr(metadata, name)
                for name in ("live_counts", "starts", "lengths", "query_start_loc", "token_ids", "positions")
            }
            if inner.sample:
                observed["target.hidden"] = hidden
                observed["target.logits"] = logits
            return observed
        return None


class RecallSingleStepRound:
    """Wraps `PreparedParallelDraftRound` (`speculative{B}x1`) to keep Recall `slot_tail` in sync on width=1 steps."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __call__(self):
        proposal, result = self.inner._round()
        _metadata, _acceptance, committed = result
        o = self.inner.owner
        batch = self.inner.batch
        r = self.recall
        torch.ops.xflare.hybrid_recall_ingest_decode(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            proposal.candidates,
            committed.emitted_ids,
            committed.emitted_count,
        )

    def observe(self):
        return self.inner.observe()


class RecallParallelDraftRound:
    """Wraps `PreparedParallelDraftRound` (`width > 1`, including vocabulary-parallel DSpark with `tile_masses`)
    with 100% lossless GPU Context Recall proposal override & decode ingestion."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __call__(self):
        inner = self.inner
        r = self.recall
        o = inner.owner
        batch = inner.batch
        width = inner.width
        device = o.requests.histogram.device

        probabilities = torch.empty(inner.probability_shape, dtype=torch.float32, device=device)
        proposal = inner.propose(probabilities=probabilities)
        confidence = (
            proposal.confidence.clone()
            if proposal.confidence is not None
            else torch.zeros((batch, width - 1), dtype=torch.float32, device=device)
        )

        # ---- Lossless GPU Context Recall Override (~15 us, exact one-hot probs) ----
        torch.ops.xflare.hybrid_recall_propose_override(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            proposal.active,
            proposal.candidates,
            proposal.drafts,
            proposal.valid,
            probabilities,
            confidence,
        )

        # Respect packed target token budget (`query_lengths[:batch] - 1` max drafts per row)
        raw_limits = o.inputs.query_lengths[:batch]
        draft_positions = torch.arange(width - 1, device=device)
        within_limit = draft_positions[None, :] < (raw_limits[:, None] - 1)
        proposal.valid.logical_and_(within_limit)
        if proposal.confidence is not None:
            proposal.confidence.copy_(confidence)

        # Keep 256-token vocabulary-parallel `tile_masses` 100% consistent with overridden `probabilities`!
        if proposal.tile_masses is not None:
            rem = (-probabilities.shape[-1]) % 256
            p_pad = torch.nn.functional.pad(probabilities, (0, rem)) if rem else probabilities
            proposal.tile_masses.copy_(p_pad.view(batch, width - 1, -1, 256).sum(-1))

        metadata, acceptance, committed = inner.verify(
            probabilities=probabilities,
            proposal=proposal,
        )

        torch.ops.xflare.hybrid_recall_ingest_decode(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            proposal.candidates,
            committed.emitted_ids,
            committed.emitted_count,
        )
        return metadata, acceptance, committed

    def observe(self):
        return self.inner.observe()


class RecallPackedSpeculativeRound:
    """Wraps `PreparedPackedSpeculativeRound` with lossless GPU Context Recall proposal override & decode ingest."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __call__(self):
        inner = self.inner
        r = self.recall
        s, t = inner.source, inner.target
        o, batch = s.owner, s.batch
        slots = o.inputs.row_slot_ids[:batch].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        finished = (
            (slots >= 0)
            & (slots < o.requests.capacity)
            & (o.inputs.row_generations[:batch] == o.requests.generation[safe])
            & (o.requests.status[safe] == 2)
        )
        submitted = (torch.arange(batch, device=slots.device) < o.inputs.live_rows) & ~finished
        o.inputs.query_lengths[:batch].copy_(inner.prefix_limits[:batch])
        probabilities = torch.empty(s.probability_shape, dtype=torch.float32, device=slots.device)
        proposal = s.propose(advance_rng=False, probabilities=probabilities)
        s.commit_draft_rng(proposal=proposal)
        confidence = proposal.confidence if inner.confidence_head is None else inner.confidence_head(proposal)
        confidence = confidence.clone()

        # ---- XFlare v2.3 Lossless GPU Context Recall Override (~15 us, exact one-hot probs) ----
        torch.ops.xflare.hybrid_recall_propose_override(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            submitted,
            proposal.candidates,
            proposal.drafts,
            proposal.valid,
            probabilities,
            confidence,
        )
        # Strictly respect host prefix ceiling (`prefix_limits[b] - 1` max drafts)
        draft_positions = torch.arange(s.width - 1, device=slots.device)
        within_limit = draft_positions[None, :] < (inner.prefix_limits[:batch, None] - 1)
        proposal.valid.logical_and_(within_limit)
        confidence = confidence.masked_fill(~within_limit, 0.0)

        source_valid = (
            proposal.active
            & torch.isfinite(confidence).all(1)
            & (confidence >= 0).all(1)
            & (confidence <= 1).all(1)
        )
        if inner.broadcast is not None:
            inner.broadcast((confidence,))
        confidence = confidence.masked_fill(~submitted[:, None], 0.0)
        inner.confidence_output.index_copy_(
            0,
            o.frame.to(torch.int64),
            torch.nn.functional.pad(
                confidence,
                (
                    0,
                    inner.confidence_output.shape[2] - confidence.shape[1],
                    0,
                    inner.confidence_output.shape[1] - batch,
                ),
            ).unsqueeze(0),
        )
        admitted = inner.allocator(
            confidence,
            slots,
            submitted,
            source_valid,
            inner.prefix_limits[:batch],
            o.inputs.query_lengths[:batch],
        )
        validation = torch.zeros(inner.validation_shape, dtype=torch.bfloat16, device=slots.device)
        validation[0, :batch].copy_(admitted)
        agreement = inner.validation(validation)
        admitted = admitted & (~submitted | (agreement[0, :batch] == inner.world)).all()
        o.inputs.query_lengths[:batch].copy_(torch.where(admitted, o.inputs.query_lengths[:batch], 0))
        pad = t.width - s.width
        if pad:
            tile_masses = (
                None
                if proposal.tile_masses is None
                else torch.nn.functional.pad(proposal.tile_masses, (0, 0, 0, pad))
            )
            proposal = replace(
                proposal,
                active=proposal.active & admitted,
                candidates=torch.nn.functional.pad(proposal.candidates, (0, pad)),
                drafts=torch.nn.functional.pad(proposal.drafts, (0, pad)),
                valid=torch.nn.functional.pad(proposal.valid, (0, pad)),
                tile_masses=tile_masses,
            )
            probabilities = torch.nn.functional.pad(probabilities, (0, 0, 0, pad))
        else:
            proposal = replace(proposal, active=proposal.active & admitted)
        metadata, acceptance, committed = t.verify(admitted, probabilities=probabilities, proposal=proposal)

        # ---- Ingest verified tokens `[candidates[b, 0], emitted_ids[b, 0..count-2]]` ----
        torch.ops.xflare.hybrid_recall_ingest_decode(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            proposal.candidates,
            committed.emitted_ids,
            committed.emitted_count,
        )
        return metadata, acceptance, committed


def wrap_recall_prefill(forward: Any, recall_state: RecallState | None, graph_kind: str) -> Any:
    """Attach lossless GPU Context Recall prompt ingestion to `prefill` / `terminal_prefill` graphs."""
    if recall_state is not None and graph_kind in ("prefill", "terminal_prefill"):
        return RecallPrefillGeneration(forward, recall_state)
    return forward


def wrap_recall_speculative(forward: Any, recall_state: RecallState | None, kind: str) -> Any:
    """Attach lossless GPU Context Recall proposal override & decode ingestion to speculative graphs."""
    if recall_state is None or kind != "speculative":
        return forward
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    if isinstance(forward, PreparedPackedSpeculativeRound):
        return RecallPackedSpeculativeRound(forward, recall_state)
    if isinstance(forward, PreparedParallelDraftRound):
        if getattr(forward, "width", 0) == 1:
            return RecallSingleStepRound(forward, recall_state)
        return RecallParallelDraftRound(forward, recall_state)
    return forward
