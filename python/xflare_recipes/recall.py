# SPDX-License-Identifier: Apache-2.0
"""XFlare v0.8.0: Multi-Tier 100% Lossless GPU Context Recall (`v3` & `v4`) for SM120 Static CUDA Graphs.

Zero upstream Helios / hyperflare_recipes forks and zero external `.so` dependencies:
- **`v4` tier (`TP1 && max_active == 1`, `81.01 MiB` persistent GPU Full-1M SAM + 32 MiB 4-way `online_ht6`
  + Session Bigram/Trigram soft log-prior via `op2_hooks.register_draft_logit_bias_hook` + optional
  `274 MiB` `0-VmLck` static Host REST Dual-Corpus)**:
  - Allocates ONLY `self.sam_ws` (`v3` buffers are `None`, eliminating 1-element dummy tensor OOB hazards).
  - Handles single-row AND packed multi-row prefill (`recall_v4_ingest_prefill_packed`) natively with
    0% reachability of `v3.6` kernels, and asserts `not is_vp` (Fail-Closed).
- **`v3` tier (`max_active >= 2` or `world_size >= 2`, `16.01 MiB` multi-slot / VP-safe `Recall v3.6`
  + upgraded zero-jitter `sam.rs` + multi-slot read-only shared `274 MiB` `0-VmLck` REST)**:
  - Allocates full `16.01 MiB` real `v3.6` buffers across up to 64 concurrent slots and TP2/TP4 VP ranks.
"""

from __future__ import annotations

import copy
import os
from typing import Any

import torch

from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .op2_hooks import clear_draft_logit_bias_hook, register_draft_logit_bias_hook
from .ops import ensure_custom_ops_registered, load_hybrid_ops

ensure_custom_ops_registered()

RECALL_RING_SIZE = 1 << 20           # 1,048,576 tokens (4 MiB: 768K prefill + 4x64K decode)
RECALL_HT5_ENTRIES = (1 << 18) * 8   # 262,144 x 8 ways (8 MiB, context-diversified)
RECALL_HT3_ENTRIES = (1 << 17) * 8   # 131,072 x 8 ways (4 MiB, context-diversified)
RECALL_TAIL_LEN = 16                 # 16-token tail for deep LCS disambiguation
RECALL_MAX_SLOTS = 64


def resolve_recall_tier(
    requested: str | None = "auto",
    *,
    world_size: int = 1,
    max_active: int = 1,
) -> str:
    """Resolve `--recall-tier {auto,v3,v4}` with Fail-Closed geometry enforcement.

    - `auto` selects `v4` strictly when `world_size == 1` (TP1, non-VP) AND `max_active == 1` (`c=1`),
      and selects `v3` for `max_active >= 2` (`c=2..4`) or `world_size >= 2` (`TP2/TP4`).
    - Explicit `v4` on `world_size != 1` or `max_active != 1` raises `ValueError` (Fail-Closed).
    """
    req = (requested or "auto").strip().lower()
    if req not in ("auto", "v3", "v4"):
        raise ValueError(f"Unsupported recall_tier={requested!r}; expected one of 'auto', 'v3', 'v4'")
    ws = int(world_size)
    ma = int(max_active)
    if req == "auto":
        return "v4" if (ws == 1 and ma == 1) else "v3"
    if req == "v4":
        if ws != 1 or ma != 1:
            raise ValueError(
                f"recall_tier='v4' requires TP1 (world_size=1) and single-slot (max_active=1), "
                f"got world_size={ws}, max_active={ma}. Use --recall-tier auto or --recall-tier v3."
            )
        return "v4"
    return "v3"


def _install_v4_ngram_prior_hook(recall: RecallState) -> None:
    """Wire v4 Session Bigram/Trigram soft log-prior into `op2_hooks`'s decoupled extension slot."""

    def _prepare_fn(_pdd: Any) -> None:
        return None

    def _run_fn(
        pdd: Any,
        eff_candidates: torch.Tensor,
        eff_slots: torch.Tensor,
        ngram_target: torch.Tensor,
    ) -> None:
        if (
            recall.tier != "v4"
            or recall.sam_ws is None
            or os.environ.get("XFLARE_RECALL_V4_NGRAM_PRIOR", "1") == "0"
        ):
            return
        prefix_offset = int(getattr(pdd, "prefix_offset", 0))
        if prefix_offset <= 0:
            return
        pending = getattr(getattr(pdd, "state", None), "pending_token", None)
        if pending is None or not isinstance(pending, torch.Tensor):
            return
        prior_scale = float(os.environ.get("XFLARE_RECALL_V4_NGRAM_SCALE", "0.45"))
        if prior_scale <= 0.0:
            return
        mb_arg = recall.mailbox_view if recall.has_mailbox else recall._empty_u8
        torch.ops.xflare.recall_v4_apply_ngram_prior_step(
            recall.sam_ws,
            mb_arg,
            pending,
            eff_candidates,
            prefix_offset,
            eff_slots,
            ngram_target,
            prior_scale,
        )

    register_draft_logit_bias_hook(_prepare_fn, _run_fn)


class RecallState:
    """Owns persistent GPU Context Recall buffers for either `v4` (`81.01 MiB` TP1 c=1) or `v3` (`16.01 MiB` multi-slot/VP)."""

    def __init__(
        self,
        device: torch.device,
        mailbox_view: torch.Tensor | None = None,
        *,
        tier: str = "v3",
    ) -> None:
        norm_tier = tier.strip().lower()
        if norm_tier not in ("v3", "v4"):
            raise ValueError(f"RecallState tier must be 'v3' or 'v4', got {tier!r}")
        self.device = device
        self.tier = norm_tier
        self._empty_f32 = persistent_copy(torch.zeros((1,), dtype=torch.float32, device=device))
        self._empty_u8 = persistent_copy(torch.zeros((1,), dtype=torch.uint8, device=device))
        self.mailbox_view = mailbox_view if mailbox_view is not None else self._empty_u8
        self._vocab_offsets: dict[int, torch.Tensor] = {}

        if self.tier == "v4":
            ws_b = int(load_hybrid_ops().recall_v4_ws_bytes())
            self.sam_ws: torch.Tensor | None = persistent_copy(
                torch.zeros((ws_b,), dtype=torch.uint8, device=device)
            )
            load_hybrid_ops().recall_v4_init_ws(self.sam_ws)
            record_numeric_tensor(self.sam_ws)
            # Zero 1-element dummy tensors: v3.6 kernels are 0% reachable in v4 mode!
            self.ring_tokens: torch.Tensor | None = None
            self.ring_meta: torch.Tensor | None = None
            self.ht_5gram: torch.Tensor | None = None
            self.ht_3gram: torch.Tensor | None = None
            self.slot_tail: torch.Tensor | None = None
            self.slot_meta: torch.Tensor | None = None
            _install_v4_ngram_prior_hook(self)
        else:
            self.sam_ws = None
            self.ring_tokens = persistent_copy(torch.full((RECALL_RING_SIZE,), -1, dtype=torch.int32, device=device))
            self.ring_meta = persistent_copy(torch.zeros((16,), dtype=torch.int32, device=device))
            self.ht_5gram = persistent_copy(torch.zeros((RECALL_HT5_ENTRIES,), dtype=torch.int32, device=device))
            self.ht_3gram = persistent_copy(torch.zeros((RECALL_HT3_ENTRIES,), dtype=torch.int32, device=device))
            self.slot_tail = persistent_copy(torch.full((RECALL_MAX_SLOTS, RECALL_TAIL_LEN), -1, dtype=torch.int32, device=device))
            self.slot_meta = persistent_copy(torch.full((RECALL_MAX_SLOTS, 2), -1, dtype=torch.int64, device=device))
            clear_draft_logit_bias_hook()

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
            if t is not None:
                record_numeric_tensor(t)

    @property
    def is_v4(self) -> bool:
        return self.tier == "v4" and self.sam_ws is not None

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
        tensors = (
            self.sam_ws,
            self.ring_tokens,
            self.ring_meta,
            self.ht_5gram,
            self.ht_3gram,
            self.slot_tail,
            self.slot_meta,
            *self._vocab_offsets.values(),
        )
        return sum(t.nbytes for t in tensors if t is not None)

    def reset_for_export(self) -> None:
        """Clear any warmup/capture pollution so exported Cores boot with a clean Recall index."""
        if self.sam_ws is not None:
            load_hybrid_ops().recall_v4_init_ws(self.sam_ws)
        if self.ring_tokens is not None:
            self.ring_tokens.fill_(-1)
        if self.ring_meta is not None:
            self.ring_meta.zero_()
        if self.ht_5gram is not None:
            self.ht_5gram.zero_()
        if self.ht_3gram is not None:
            self.ht_3gram.zero_()
        if self.slot_tail is not None:
            self.slot_tail.fill_(-1)
        if self.slot_meta is not None:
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


def _apply_recall_v3_override(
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
    """Invoke v3 full-vocab or vocabulary-parallel (`tile_masses` / `deferred_vocab_norm`) Recall + Host SAM override."""
    assert not getattr(r, "is_v4", False), "v3 override is unreachable in Context Recall v4 tier"
    assert r.ring_tokens is not None and r.ring_meta is not None
    assert r.ht_5gram is not None and r.ht_3gram is not None
    assert r.slot_tail is not None and r.slot_meta is not None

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
        if r.has_mailbox:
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
    elif r.has_mailbox:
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
    if not r.has_mailbox and causal_confidence is not None:
        causal_confidence.copy_(confidence)


def _ingest_decode_commit(
    r: RecallState,
    row_slot_ids: torch.Tensor,
    row_generations: torch.Tensor,
    candidates: torch.Tensor,
    emitted_ids: torch.Tensor,
    emitted_count: torch.Tensor,
) -> None:
    if getattr(r, "is_v4", False):
        assert r.sam_ws is not None
        mb_arg = r.mailbox_view if r.has_mailbox else r._empty_u8
        torch.ops.xflare.recall_v4_ingest_decode(
            r.sam_ws,
            mb_arg,
            row_slot_ids,
            row_generations,
            candidates,
            emitted_ids,
            emitted_count,
        )
    elif r.has_mailbox:
        assert r.ring_tokens is not None and r.ring_meta is not None
        assert r.ht_5gram is not None and r.ht_3gram is not None
        assert r.slot_tail is not None and r.slot_meta is not None
        torch.ops.xflare.hybrid_recall_ingest_decode_sam(
            r.mailbox_view,
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            row_slot_ids,
            row_generations,
            candidates,
            emitted_ids,
            emitted_count,
        )
    else:
        assert r.ring_tokens is not None and r.ring_meta is not None
        assert r.ht_5gram is not None and r.ht_3gram is not None
        assert r.slot_tail is not None and r.slot_meta is not None
        torch.ops.xflare.hybrid_recall_ingest_decode(
            r.ring_tokens,
            r.ring_meta,
            r.ht_5gram,
            r.ht_3gram,
            r.slot_tail,
            r.slot_meta,
            row_slot_ids,
            row_generations,
            candidates,
            emitted_ids,
            emitted_count,
        )


class RecallPrefillGeneration:
    """Wraps `PreparedGeneration` for `prefill` / `terminal_prefill` (single-row & packed multi-row) to ingest prompts."""

    def __init__(self, inner: Any, recall: RecallState) -> None:
        self.inner = inner
        self.recall = recall
        self.completion = inner.completion
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        self.compilation_variant = f"{base_var}+recall_{getattr(recall, "tier", "v3")}"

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
        if getattr(r, "is_v4", False):
            assert r.sam_ws is not None
            mb_arg = r.mailbox_view if r.has_mailbox else r._empty_u8
            if rows > 1:
                torch.ops.xflare.recall_v4_ingest_prefill_packed(
                    r.sam_ws,
                    mb_arg,
                    metadata.token_ids,
                    metadata.query_start_loc,
                    metadata.lengths,
                    inner.batch.inputs.row_slot_ids[:rows],
                    inner.batch.inputs.row_generations[:rows],
                )
            else:
                torch.ops.xflare.recall_v4_ingest_prefill(
                    r.sam_ws,
                    mb_arg,
                    metadata.token_ids,
                    metadata.live_counts,
                    inner.batch.inputs.row_slot_ids[:1],
                    inner.batch.inputs.row_generations[:1],
                )
        elif rows > 1:
            assert r.ring_tokens is not None and r.ring_meta is not None
            assert r.ht_5gram is not None and r.ht_3gram is not None
            assert r.slot_tail is not None and r.slot_meta is not None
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
                metadata.token_ids,
                metadata.live_counts,
                inner.batch.inputs.row_slot_ids[:1],
                inner.batch.inputs.row_generations[:1],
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
        self.compilation_variant = f"{base_var}+recall_{getattr(recall, "tier", "v3")}"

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
        _ingest_decode_commit(
            self.recall,
            o.inputs.row_slot_ids[:batch],
            o.inputs.row_generations[:batch],
            proposal.candidates,
            committed.emitted_ids,
            committed.emitted_count,
        )

    def observe(self):
        return self.inner.observe()


class RecallParallelDraftRound:
    """Wraps `PreparedParallelDraftRound` (`width > 1`) with lossless Context Recall (`v4` or `v3`)."""

    def __init__(self, inner: Any, recall: RecallState, vocab_offset: torch.Tensor | None = None) -> None:
        self.inner = inner
        self.recall = recall
        self.vocab_offset = _resolve_vocab_offset(recall, inner, vocab_offset)
        is_vp = bool(getattr(inner, "vocabulary_parallel", False)) or (self.vocab_offset is not None)
        if getattr(recall, "is_v4", False):
            assert not is_vp, "Context Recall v4 is TP1 non-VP only; use --recall-tier auto or v3 for TP>1"
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        tier = getattr(recall, "tier", "v3")
        suffix = f"recall_{tier}_vp" if is_vp else f"recall_{tier}"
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

        is_vp = bool(getattr(inner, "vocabulary_parallel", False)) or (self.vocab_offset is not None)
        if getattr(r, "is_v4", False):
            assert not is_vp, "Context Recall v4 is TP1 non-VP only"
            assert r.sam_ws is not None
            mb_arg = r.mailbox_view if r.has_mailbox else r._empty_u8
            pl_i32 = o.inputs.query_lengths[:batch].to(torch.int32).contiguous()
            cal_conf_out = torch.empty_like(confidence)
            eff_pl = torch.empty_like(pl_i32)
            torch.ops.xflare.recall_v4_propose_and_gate(
                r.sam_ws,
                mb_arg,
                o.inputs.row_slot_ids[:batch],
                o.inputs.row_generations[:batch],
                proposal.active,
                pl_i32,
                proposal.candidates,
                proposal.drafts,
                proposal.valid,
                probabilities,
                confidence,
                cal_conf_out,
                eff_pl,
                r._empty_u8[:0],
                r._empty_f32[:0],
            )
            confidence = cal_conf_out
        else:
            _apply_recall_v3_override(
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

        raw_limits = o.inputs.query_lengths[:batch]
        draft_positions = torch.arange(width - 1, device=device)
        within_limit = draft_positions[None, :] < (raw_limits[:, None] - 1)
        proposal.valid.logical_and_(within_limit)
        if proposal.confidence is not None:
            proposal.confidence.copy_(confidence)

        if not bool(getattr(inner, "vocabulary_parallel", False)) and proposal.tile_masses is not None:
            rem = (-probabilities.shape[-1]) % 256
            p_pad = torch.nn.functional.pad(probabilities, (0, rem)) if rem else probabilities
            proposal.tile_masses.copy_(p_pad.view(batch, width - 1, -1, 256).sum(-1))

        metadata, acceptance, committed = inner.verify(
            probabilities=probabilities,
            proposal=proposal,
        )
        _ingest_decode_commit(
            r,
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

        mb_arg = r.mailbox_view if r.has_mailbox else r._empty_u8
        pl_i32 = prefix_limits.to(torch.int32).contiguous()
        is_vp = bool(getattr(s, "vocabulary_parallel", False)) or (self._vocab_offset is not None)
        if getattr(r, "is_v4", False):
            assert not is_vp, "Context Recall v4 is TP1 non-VP only"
            assert r.sam_ws is not None
            conf_for_alloc = torch.empty_like(confidence)
            eff_prefix_limits = torch.empty_like(pl_i32)
            torch.ops.xflare.recall_v4_propose_and_gate(
                r.sam_ws,
                mb_arg,
                o.inputs.row_slot_ids[:batch],
                o.inputs.row_generations[:batch],
                submitted,
                pl_i32,
                proposal.candidates,
                proposal.drafts,
                proposal.valid,
                probabilities,
                confidence,
                conf_for_alloc,
                eff_prefix_limits,
                o.frame,
                inner.confidence_output,
            )
        else:
            conf_work = confidence.clone()
            causal_conf = confidence.clone()
            _apply_recall_v3_override(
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
        _ingest_decode_commit(
            self._recall,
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
    """Wraps `PreparedPackedSpeculativeRound` (TP1 full-vocab AND TP2/TP4 VP) cleanly via proxy delegation."""

    def __init__(self, inner: Any, recall: RecallState, vocab_offset: torch.Tensor | None = None) -> None:
        self.inner = inner
        self.recall = recall
        self.vocab_offset = _resolve_vocab_offset(recall, inner.source, vocab_offset)
        is_vp = bool(getattr(inner.source, "vocabulary_parallel", False)) or (self.vocab_offset is not None)
        if getattr(recall, "is_v4", False):
            assert not is_vp, "Context Recall v4 is TP1 non-VP only; use --recall-tier auto or v3 for TP>1"
        base_var = getattr(inner, "compilation_variant", None) or "shared"
        suffix = f"recall_{getattr(recall, "tier", "v3")}_vp" if is_vp else f"recall_{getattr(recall, "tier", "v3")}"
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
