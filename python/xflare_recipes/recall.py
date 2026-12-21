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

import copy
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
    """Owns the 16.01 MiB persistent GPU Context Recall buffers (shared identically across TP ranks)."""

    def __init__(self, device: torch.device, mailbox_view: torch.Tensor | None = None) -> None:
        self.device = device
        self.ring_tokens = persistent_copy(torch.full((RECALL_RING_SIZE,), -1, dtype=torch.int32, device=device))
        # [0..3]: prefill_head, cur_base, n_live, hit_count; [4..7]: per-slot decode sub-ring cursors (B=4!)
        self.ring_meta = persistent_copy(torch.zeros((16,), dtype=torch.int32, device=device))
        self.ht_5gram = persistent_copy(torch.zeros((RECALL_HT5_ENTRIES,), dtype=torch.int32, device=device))
        self.ht_3gram = persistent_copy(torch.zeros((RECALL_HT3_ENTRIES,), dtype=torch.int32, device=device))
        self.slot_tail = persistent_copy(torch.full((RECALL_MAX_SLOTS, RECALL_TAIL_LEN), -1, dtype=torch.int32, device=device))
        self.slot_meta = persistent_copy(torch.full((RECALL_MAX_SLOTS, 2), -1, dtype=torch.int64, device=device))
        self._empty_f32 = persistent_copy(torch.zeros((1,), dtype=torch.float32, device=device))
        self._empty_u8 = persistent_copy(torch.zeros((1,), dtype=torch.uint8, device=device))
        self.mailbox_view = mailbox_view if mailbox_view is not None else self._empty_u8
        self._vocab_offsets: dict[int, torch.Tensor] = {}
        for t in (
            self.ring_tokens,
            self.ring_meta,
            self.ht_5gram,
            self.ht_3gram,
            self.slot_tail,
            self.slot_meta,
            self._empty_f32,
            self._empty_u8,
        ):
            record_numeric_tensor(t)

    @property
    def has_mailbox(self) -> bool:
        return self.mailbox_view is not None and int(self.mailbox_view.numel()) > 1

    def vocab_offset_tensor(self, vocab_start: int) -> torch.Tensor:
        """Return a persistent 1-element int32 device binding for `vocab_start` (identical Dynamo guards across TP ranks)."""
        key = int(vocab_start)
        t = self._vocab_offsets.get(key)
        if t is None:
            t = persistent_copy(torch.tensor([key], dtype=torch.int32, device=self.device))
            record_numeric_tensor(t)
            self._vocab_offsets[key] = t
        return t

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
                *self._vocab_offsets.values(),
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


def _resolve_vocab_offset(recall: RecallState, source: Any, vocab_offset: torch.Tensor | None) -> torch.Tensor | None:
    if vocab_offset is not None:
        return vocab_offset
    if not bool(getattr(source, "vocabulary_parallel", False)):
        return None
    existing = getattr(source, "vocabulary_offset", None)
    if isinstance(existing, torch.Tensor):
        return existing
    owner = source.owner
    rank = int(owner.weights.shard.rank)
    local_vocab = int(source.probability_shape[-1])
    return recall.vocab_offset_tensor(rank * local_vocab)


def _apply_recall_override(
    r: RecallState,
    *,
    source: Any,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    submitted: torch.Tensor,
    proposal: Any,
    probabilities: torch.Tensor,
    confidence: torch.Tensor,
    vocab_offset: torch.Tensor | None,
    causal_confidence: torch.Tensor | None = None,
) -> None:
    """Invoke full-vocab or vocabulary-parallel (`tile_masses` / `deferred_vocab_norm`) Recall + Host SAM override."""
    is_vp = bool(getattr(source, "vocabulary_parallel", False)) or (vocab_offset is not None)
    cc_arg = causal_confidence if causal_confidence is not None else r._empty_f32
    if is_vp:
        v_off = _resolve_vocab_offset(r, source, vocab_offset)
        assert v_off is not None
        deferred_norm = bool(getattr(source, "deferred_vocab_norm", False))
        full_vocab = int(source.owner.requests.vocab_size)
        tm = getattr(proposal, "tile_masses", None)
        ns = getattr(proposal, "norm_stats", None)
        tm_arg = tm if (tm is not None and not deferred_norm) else r._empty_f32
        ns_arg = ns if (ns is not None and deferred_norm) else r._empty_f32
        if bool(getattr(r, "has_mailbox", False)):
            torch.ops.xflare.hybrid_recall_propose_override_vp_sam(
                r.mailbox_view,
                r.ring_tokens,
                r.ring_meta,
                r.ht_5gram,
                r.ht_3gram,
                r.slot_tail,
                r.slot_meta,
                row_slot_ids,
                row_generations,
                submitted,
                proposal.candidates,
                proposal.drafts,
                proposal.valid,
                probabilities,
                confidence,
                cc_arg,
                v_off,
                tm_arg,
                ns_arg,
                full_vocab,
                deferred_norm,
            )
        else:
            torch.ops.xflare.hybrid_recall_propose_override_vp(
                r.ring_tokens,
                r.ring_meta,
                r.ht_5gram,
                r.ht_3gram,
                r.slot_tail,
                r.slot_meta,
                row_slot_ids,
                row_generations,
                submitted,
                proposal.candidates,
                proposal.drafts,
                proposal.valid,
                probabilities,
                confidence,
                v_off,
                tm_arg,
                ns_arg,
                full_vocab,
                deferred_norm,
            )
    elif bool(getattr(r, "has_mailbox", False)):
        torch.ops.xflare.hybrid_recall_propose_override_sam(
            r.mailbox_view,
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            row_slot_ids,
            row_generations,
            submitted,
            proposal.candidates,
            proposal.drafts,
            proposal.valid,
            probabilities,
            confidence,
            cc_arg,
        )
    else:
        torch.ops.xflare.hybrid_recall_propose_override(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            row_slot_ids,
            row_generations,
            submitted,
            proposal.candidates,
            proposal.drafts,
            proposal.valid,
            probabilities,
            confidence,
        )
    if not bool(getattr(r, "has_mailbox", False)) and causal_confidence is not None:
        causal_confidence.copy_(confidence)


class RecallPrefillGeneration:
    """Wraps `PreparedGeneration` for `prefill` / `terminal_prefill` (single-row & packed multi-row) to ingest prompts."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall
        self.completion = inner.completion
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        self.compilation_variant = f"{base_var}+recall"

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
        rows = int(getattr(inner.batch, "rows", 1))
        if inner.sample and hasattr(inner, "sequence"):
            try:
                from ignition.components.grammar_delivery import publish_single_token_grammar_proposals
                b = inner.batch.inputs
                publish_single_token_grammar_proposals(
                    inner.batch.requests,
                    b.row_slot_ids[:rows],
                    b.row_generations[:rows],
                    b.live_rows,
                    inner.sequence,
                )
            except ImportError:
                pass
        if rows > 1:
            torch.ops.xflare.hybrid_recall_ingest_prefill_packed(
                r.ring_tokens,
                r.ring_meta,
                r.ht_5gram,
                r.ht_3gram,
                r.slot_tail,
                r.slot_meta,
                metadata.token_ids,
                metadata.query_start_loc,
                metadata.lengths,
                inner.batch.inputs.row_slot_ids[:rows],
                inner.batch.inputs.row_generations[:rows],
            )
        elif bool(getattr(r, "has_mailbox", False)):
            torch.ops.xflare.hybrid_recall_ingest_prefill_sam(
                r.mailbox_view,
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
        else:
            # Ingest live prefill prompt tokens into 1M ring + 5-gram/4-gram HT + per-slot tail (~40 us for 64K!)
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
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        self.compilation_variant = f"{base_var}+recall"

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
        if bool(getattr(r, "has_mailbox", False)):
            torch.ops.xflare.hybrid_recall_ingest_decode_sam(
                r.mailbox_view,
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
        else:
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
    """Wraps `PreparedParallelDraftRound` (`width > 1`, full-vocab OR vocabulary-parallel with `tile_masses`/`norm_stats`)
    with 100% lossless GPU Context Recall proposal override & decode ingestion."""

    def __init__(self, inner: Any, recall: RecallState, vocab_offset: torch.Tensor | None = None) -> None:
        self.inner = inner
        self.recall = recall
        self.vocab_offset = _resolve_vocab_offset(recall, inner, vocab_offset)
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        suffix = "recall_vp" if self.vocab_offset is not None else "recall"
        self.compilation_variant = f"{base_var}+{suffix}"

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

        # ---- Lossless GPU Context Recall Override (~15 us, exact one-hot probs / deferred log-scores) ----
        _apply_recall_override(
            r,
            source=inner,
            row_slot_ids=o.inputs.row_slot_ids[:batch],
            row_generations=o.inputs.row_generations[:batch],
            submitted=proposal.active,
            proposal=proposal,
            probabilities=probabilities,
            confidence=confidence,
            vocab_offset=self.vocab_offset,
        )

        # Respect packed target token budget (`query_lengths[:batch] - 1` max drafts per row)
        raw_limits = o.inputs.query_lengths[:batch]
        draft_positions = torch.arange(width - 1, device=device)
        within_limit = draft_positions[None, :] < (raw_limits[:, None] - 1)
        proposal.valid.logical_and_(within_limit)
        if proposal.confidence is not None:
            proposal.confidence.copy_(confidence)

        # Keep non-VP `tile_masses` consistent if present (VP path updates `tile_masses` directly inside kernel).
        if not bool(getattr(inner, "vocabulary_parallel", False)) and proposal.tile_masses is not None:
            rem = (-probabilities.shape[-1]) % 256
            p_pad = torch.nn.functional.pad(probabilities, (0, rem)) if rem else probabilities
            proposal.tile_masses.copy_(p_pad.view(batch, width - 1, -1, 256).sum(-1))

        metadata, acceptance, committed = inner.verify(
            probabilities=probabilities,
            proposal=proposal,
        )

        if bool(getattr(r, "has_mailbox", False)):
            torch.ops.xflare.hybrid_recall_ingest_decode_sam(
                r.mailbox_view,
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
        else:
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


class _RecallSourceProxy:
    """Captures `(probabilities, proposal)` from `source.propose()` without modifying upstream round logic."""

    def __init__(self, orig_source: Any, state_box: list[Any]) -> None:
        self._orig = orig_source
        self._box = state_box

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        orig = self.__dict__.get("_orig")
        if orig is None:
            raise AttributeError(name)
        return getattr(orig, name)

    def propose(self, *args: Any, **kwargs: Any) -> Any:
        proposal = self._orig.propose(*args, **kwargs)
        self._box[0] = kwargs["probabilities"] if "probabilities" in kwargs else (args[0] if args else None)
        self._box[1] = proposal
        return proposal


class _RecallAllocatorProxy:
    """Injects lossless Recall override right after rank-unified confidence and right before `allocator`."""

    def __init__(
        self,
        orig_allocator: Any,
        proxy_round: Any,
        recall: RecallState,
        state_box: list[Any],
        vocab_offset: torch.Tensor | None,
    ) -> None:
        self._orig = orig_allocator
        self._round = proxy_round
        self._recall = recall
        self._box = state_box
        self._vocab_offset = vocab_offset

    def __call__(
        self,
        confidence: torch.Tensor,
        slots: torch.Tensor,
        submitted: torch.Tensor,
        source_valid: torch.Tensor,
        prefix_limits: torch.Tensor,
        query_lengths: torch.Tensor,
    ) -> torch.Tensor:
        probabilities = self._box[0]
        proposal = self._box[1]
        inner = self._round
        s = inner.source._orig
        o = s.owner
        batch = s.batch
        r = self._recall
        # CRITICAL: Never mutate `confidence` in-place! Upstream `packed_speculation.py`
        # `_publish_confidence_eager` passes `confidence` as a `reinterpret_tensor` view of a
        # temporary `(cap, out_d)` `F.pad` buffer; mutating `confidence` in-place or adding a
        # second `F.pad + index_copy_` causes TorchInductor `memory_planning=True` to reuse
        # `pool0 + 0` for `source_valid`, corrupting `source_valid` when `confidence[0, 0] == 1.0f`!
        conf_work = confidence.clone()
        causal_conf = confidence.clone()
        _apply_recall_override(
            r,
            source=s,
            row_slot_ids=o.inputs.row_slot_ids[:batch],
            row_generations=o.inputs.row_generations[:batch],
            submitted=submitted,
            proposal=proposal,
            probabilities=probabilities,
            confidence=conf_work,
            vocab_offset=self._vocab_offset,
            causal_confidence=causal_conf,
        )
        mb_arg = (
            r.mailbox_view
            if bool(getattr(r, "has_mailbox", False))
            else getattr(r, "_empty_u8", r.ring_meta.view(torch.uint8)[:0])
        )
        pl_i32 = prefix_limits.to(torch.int32).contiguous()
        conf_for_alloc = torch.empty_like(causal_conf)
        eff_prefix_limits = torch.empty_like(pl_i32)
        torch.ops.xflare.hybrid_causal_draft_truncate_and_publish(
            mb_arg,
            causal_conf,
            submitted,
            pl_i32,
            o.frame,
            inner.confidence_output,
            proposal.valid,
            conf_for_alloc,
            eff_prefix_limits,
        )
        if (
            not bool(getattr(s, "vocabulary_parallel", False))
            and self._vocab_offset is None
            and getattr(proposal, "tile_masses", None) is not None
        ):
            rem = (-probabilities.shape[-1]) % 256
            p_pad = torch.nn.functional.pad(probabilities, (0, rem)) if rem else probabilities
            proposal.tile_masses.copy_(p_pad.view(batch, s.width - 1, -1, 256).sum(-1))
        return self._orig(
            conf_for_alloc,
            slots,
            submitted,
            source_valid,
            eff_prefix_limits,
            query_lengths,
        )


class _RecallTargetProxy:
    """Ingests verified tokens into `RecallState` immediately after `target.verify()` completes."""

    def __init__(self, orig_target: Any, recall: RecallState, state_box: list[Any]) -> None:
        self._orig = orig_target
        self._recall = recall
        self._box = state_box

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        orig = self.__dict__.get("_orig")
        if orig is None:
            raise AttributeError(name)
        return getattr(orig, name)

    def verify(self, *args: Any, **kwargs: Any) -> Any:
        metadata, acceptance, committed = self._orig.verify(*args, **kwargs)
        proposal = kwargs.get("proposal", self._box[1])
        o = self._orig.owner
        batch = self._orig.batch
        r = self._recall
        if bool(getattr(r, "has_mailbox", False)):
            torch.ops.xflare.hybrid_recall_ingest_decode_sam(
                r.mailbox_view,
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
        else:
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
        self._box[0] = None
        self._box[1] = None
        return metadata, acceptance, committed


class RecallPackedSpeculativeRound:
    """Wraps `PreparedPackedSpeculativeRound` (TP1 full-vocab AND TP2/TP4 vocabulary-parallel) by
    delegating through upstream `__call__()` so `fused_gather`, `broadcast`, `validation`,
    `early_engram_publish`, `deferred_early_embed_prefetch`, `tile_masses`, and `norm_stats`
    padding remain 100% intact with zero upstream code duplication."""

    def __init__(self, inner: Any, recall: RecallState, vocab_offset: torch.Tensor | None = None) -> None:
        self.inner = inner
        self.recall = recall
        self.vocab_offset = _resolve_vocab_offset(recall, inner.source, vocab_offset)
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        suffix = "recall_vp" if self.vocab_offset is not None else "recall"
        self.compilation_variant = f"{base_var}+{suffix}"
        self._box: list[Any] = [None, None]
        proxy = copy.copy(inner)
        proxy.source = _RecallSourceProxy(inner.source, self._box)
        proxy.allocator = _RecallAllocatorProxy(inner.allocator, proxy, recall, self._box, self.vocab_offset)
        proxy.target = _RecallTargetProxy(inner.target, recall, self._box)
        self._proxy = proxy

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        inner = self.__dict__.get("inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def __call__(self, *args: Any, **kwargs: Any):
        out = self._proxy(*args, **kwargs)
        self._box[0] = None
        self._box[1] = None
        return out

    def observe(self):
        try:
            return self._proxy.observe()
        finally:
            self._box[0] = None
            self._box[1] = None


def wrap_recall_prefill(forward: Any, recall_state: RecallState | None, graph_kind: str) -> Any:
    """Attach lossless GPU Context Recall prompt ingestion to `prefill` / `terminal_prefill` graphs."""
    if recall_state is not None and graph_kind in ("prefill", "terminal_prefill"):
        return RecallPrefillGeneration(forward, recall_state)
    return forward


def wrap_recall_speculative(
    forward: Any,
    recall_state: RecallState | None,
    kind: str,
    *,
    vocab_offset: torch.Tensor | None = None,
) -> Any:
    """Attach lossless GPU Context Recall proposal override & decode ingestion to speculative graphs."""
    if recall_state is None or kind != "speculative":
        return forward
    from hyperflare_recipes.components.packed_speculation import PreparedPackedSpeculativeRound
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound

    if isinstance(forward, PreparedPackedSpeculativeRound):
        return RecallPackedSpeculativeRound(forward, recall_state, vocab_offset=vocab_offset)
    if isinstance(forward, PreparedParallelDraftRound):
        if getattr(forward, "width", 0) == 1:
            return RecallSingleStepRound(forward, recall_state)
        return RecallParallelDraftRound(forward, recall_state, vocab_offset=vocab_offset)
    return forward
