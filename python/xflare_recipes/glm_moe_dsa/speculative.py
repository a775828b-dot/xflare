# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""TP1 stateless speculative decoding for GLM-5.3 (glm_moe_dsa)."""

from __future__ import annotations

import torch

from hyperflare_recipes.components.collectives import PreparedAllReduce
from hyperflare_recipes.components.draft_sampling import PreparedDraftDistribution
from hyperflare_recipes.components.paged_batch import Metadata, PreparedBatch
from hyperflare_recipes.components.speculation import (
    DRAFT_RNG_DOMAIN,
    PreparedSpeculativeCommit,
    PreparedSpeculativeDistributions,
    PreparedStochasticVerification,
    SpeculativeRngState,
)
from ignition.components.state import gather_rows, save_hidden

from .model import PreparedGlmModel
from .mtp import DraftMetadata, MTPScratch, PreparedGlmMTP
from .pool import PAGE_TOKENS


class SpeculativePreparation:
    """Owns the per-request speculative state and the MTP scratch pools."""

    def __init__(
        self,
        weights,
        pool,
        requests,
        inputs,
        decode_scratch,
        *,
        session,
        workspace,
        completion,
        frame,
        sequence,
        context,
        graph_buffers,
        private_buffers,
        prefill_tokens=None,
        decode_tokens=None,
        recall_state=None,
    ):
        self.weights = weights
        self.pool = pool
        self.requests = requests
        self.inputs = inputs
        self.decode_scratch = decode_scratch
        self.session = session
        self.workspace = workspace
        self.completion = completion
        self.frame = frame
        self.sequence = sequence
        self.context = context
        self.graph_buffers = graph_buffers
        self.private_buffers = private_buffers
        self.recall_state = recall_state

        device = pool.backing.device
        self.rng = SpeculativeRngState.allocate(device, capacity=requests.capacity)
        self.draft_tables = torch.full_like(inputs.page_tables, -1)
        self.draft_generation = torch.zeros_like(requests.generation)
        self.draft_offset = torch.zeros_like(requests.generation)

        self.draft_scratch = {}
        if prefill_tokens:
            self.draft_scratch["prefill"] = MTPScratch.allocate_absorb(
                weights.config,
                prefill_tokens,
                device,
                buffers=graph_buffers.cursor(),
            )
        if decode_tokens:
            self.draft_scratch["decode"] = MTPScratch.allocate_draft(
                weights.config,
                decode_tokens,
                device,
                samples=decode_tokens,
                buffers=graph_buffers.cursor(),
            )
            self.draft_scratch["absorb"] = MTPScratch.allocate_absorb(
                weights.config,
                decode_tokens,
                device,
                buffers=graph_buffers.cursor(),
            )

    def draft(
        self,
        metadata: DraftMetadata,
        name: str,
        *,
        cache_only: bool = False,
        mode: str = "decode",
    ):
        key = "prefill" if mode == "prefill" else ("absorb" if cache_only else "decode")
        scratch = self.draft_scratch[key].rows(metadata.token_ids.numel())
        return PreparedGlmMTP(
            self.weights,
            scratch,
            metadata,
            self.pool,
            mode=mode,
            cache_only=cache_only,
            session=self.session,
            name=name,
            workspace=self.workspace,
            buffers=self.private_buffers.cursor(),
            capacity=metadata.lengths.numel(),
            context=self.context,
        )

    def scratch_tensors(self):
        return tuple(self.draft_scratch.values())


class PreparedPrefill:
    """Absorb the prompt's target feedback into the Layer 78 MTP state."""

    def __init__(self, owner: SpeculativePreparation, generation, name: str):
        self.owner = owner
        self.generation = generation
        self.compilation_variant = getattr(generation, "compilation_variant", "sample")
        self.tokens = generation.batch.tokens

        device = owner.inputs.token_ids.device
        blocks = owner.inputs.page_tables.shape[1]
        metadata = DraftMetadata.allocate(
            self.tokens,
            1,
            blocks,
            owner.weights.config.hidden,
            device,
            buffers=owner.private_buffers.cursor(),
            hidden_rows=1,
        )
        self.absorb = owner.draft(metadata, f"{name}.absorb", cache_only=True, mode="prefill")

    def __call__(self):
        o, g = self.owner, self.generation
        h = o.weights.config.hidden

        slot = o.inputs.row_slot_ids[:1].long().clamp(0, o.requests.capacity - 1)
        before = o.requests.consumed_tokens[slot]

        previous = torch.empty((1, h), dtype=torch.bfloat16, device=slot.device)
        gather_rows(o.pool.last_hidden, o.inputs.request_state_rows[slot, 0], previous)

        observed = g.observe()
        length = observed["target.lengths"].long()
        feedback = g.decoder.feedback

        skip = (before == 0).long()
        draft_length = (length - skip).clamp_min(0)
        start_pos = (before - 1).clamp_min(0)

        rows = torch.arange(self.tokens, device=slot.device)
        indices = (rows + skip[0]).clamp_max(self.tokens - 1)
        live = rows < draft_length[0]
        positions = torch.where(live, start_pos[0] + rows, -1)
        packed_ids = torch.where(
            live,
            observed["target.token_ids"][indices].to(torch.int64),
            0,
        )
        page_table = o.draft_tables[slot]
        token_page_table = page_table.expand(self.tokens, -1)

        self.absorb.absorb_prefill(
            token_ids=packed_ids,
            positions=positions,
            token_page_table=token_page_table,
            feedback=feedback,
            previous=previous,
            before=before,
            skip=skip,
            live=live,
        )


class PreparedRound:
    """One speculative decode round: draft, verify, commit, and absorb."""

    def __init__(self, owner: SpeculativePreparation, batch: int, width: int, name: str):
        o, b, w = owner, batch, width
        device = o.pool.backing.device
        blocks = o.inputs.page_tables.shape[1]
        h = o.weights.config.hidden

        self.owner = owner
        self.batch = batch
        self.width = width
        self.name = name
        self.operations = None

        self.sampling_layouts = {
            "target": PreparedSpeculativeDistributions.scratch_layout(
                b, w, o.requests.vocab_size
            ),
            "verify": PreparedStochasticVerification.scratch_layout(
                b, w, o.requests.vocab_size
            ),
        }
        if w > 1:
            self.sampling_layouts["proposal"] = PreparedDraftDistribution.scratch_layout(
                b, 1, o.requests.vocab_size
            )
        self.sampling_scratch = self._sampling_scratch(device)

        self.validator = PreparedBatch(
            o.inputs,
            o.requests,
            Metadata.allocate(b, b, blocks, device),
            mode="decode",
            shard=o.weights.shard,
            pool=o.pool,
            verification_width=w,
            page_tokens=PAGE_TOKENS,
        )
        self.validation = PreparedAllReduce(
            self.validator.validation_input,
            self.validator.validation_sum,
            runtime=None,
            coordinator=None,
            session=o.session,
            name=f"{name}.validation",
        )

        verify_meta = Metadata.allocate(
            b * w,
            b,
            blocks,
            device,
            samples=b * w,
            buffers=o.private_buffers.cursor(),
        )
        verify_scratch = o.decode_scratch.rows(b * w, samples=b * w)
        self.decoder = PreparedGlmModel(
            o.weights,
            verify_scratch,
            verify_meta,
            o.pool,
            mode="verify" if w > 1 else "decode",
            session=o.session,
            name=f"{name}.target",
            workspace=o.workspace,
            buffers=o.private_buffers.cursor(),
            caps=None,
            capacity=b,
            context=o.context,
        )

        if w > 1:
            draft_meta = DraftMetadata.allocate(
                b,
                b,
                blocks,
                h,
                device,
                buffers=o.private_buffers.cursor(),
            )
            self.draft = o.draft(draft_meta, f"{name}.draft", cache_only=False, mode="decode")
            self.draft_logits = torch.zeros(
                (b, o.requests.vocab_size), dtype=torch.bfloat16, device=device
            )
        else:
            self.draft = None
            self.draft_logits = None

        absorb_meta = DraftMetadata.allocate(
            b * w,
            b,
            blocks,
            h,
            device,
            buffers=o.private_buffers.cursor(),
        )
        self.absorb = o.draft(
            absorb_meta,
            f"{name}.absorb",
            cache_only=True,
            mode="verify" if w > 1 else "decode",
        )

        self.before = torch.zeros(b, dtype=torch.int64, device=device)
        self.candidates = torch.zeros((b, w), dtype=torch.int64, device=device)
        self.drafts = self._zero_safe_empty((b, w - 1), torch.int64, device)
        self.probabilities = self._zero_safe_empty(
            (b, w - 1, o.requests.vocab_size), torch.float32, device
        )
        self.valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        self.seed = torch.zeros(b, dtype=torch.int64, device=device)
        self.offset = torch.zeros(b, dtype=torch.int64, device=device)
        self.sampled = torch.zeros(b, dtype=torch.int64, device=device)

    def prepare(self):
        if self.operations is not None:
            return

        o, b, w = self.owner, self.batch, self.width
        args = (
            o.requests,
            o.inputs.row_slot_ids[:b],
            o.inputs.row_generations[:b],
            o.inputs.live_rows,
        )

        target = PreparedSpeculativeDistributions(
            self.decoder.scratch.logits.view(b, w, -1),
            *args,
            self.drafts,
            token_limits=o.inputs.query_lengths[:b],
            workspace=self.sampling_scratch["target"],
        )
        proposals = tuple(
            PreparedDraftDistribution(
                self.draft_logits.view(b, 1, -1),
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
        if b > 1 and w == 1:
            dev = self.drafts.device
            verify.safe_draft_probs = self._zero_safe_empty(
                (b, 0, o.requests.vocab_size), torch.float32, dev
            )
            verify.safe_ids = self._zero_safe_empty((b, 0), torch.int32, dev)
        verify.prepare()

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
            logits=self.decoder.scratch.logits.view(b, w, -1),
            rng=o.rng,
            token_limits=o.inputs.query_lengths[:b],
        )
        commit.prepare()

        self.operations = target, proposals, verify, commit

        target.functional(session=o.session)
        for proposal in proposals:
            proposal.functional(session=o.session)
        verify.functional(session=o.session)
        commit.functional(session=o.session)
        self.validation.functional(session=o.session)
        self.validator.functional()
        self.decoder.release_outputs()

        for field in (
            "sampling_scratch",
            "draft_logits",
            "before",
            "candidates",
            "drafts",
            "probabilities",
            "valid",
            "seed",
            "offset",
            "sampled",
        ):
            setattr(self, field, None)

    @staticmethod
    def _zero_safe_empty(shape, dtype, device):
        t = torch.zeros(shape, dtype=dtype, device=device)
        if t.numel() == 0 and len(shape) >= 2 and shape[0] > 1:
            return t.as_strided(shape, (0, *t.stride()[1:]))
        return t

    def _sampling_scratch(self, device):
        return {
            role: {
                name: self._zero_safe_empty(shape, dtype, device)
                for name, (shape, dtype) in layout.items()
            }
            for role, layout in self.sampling_layouts.items()
        }

    def __call__(self):
        o, b, w = self.owner, self.batch, self.width
        target, proposals, verify, commit = self.operations

        device = o.inputs.token_ids.device
        h = o.weights.config.hidden
        scratch = self._sampling_scratch(device)

        slots = o.inputs.row_slot_ids[:b].long()
        safe = slots.clamp(0, o.requests.capacity - 1)
        limits = o.inputs.query_lengths[:b]

        validation, present = self.validator.validate()
        validated = self.validator.begin(self.validation(validation), present=present)
        active = validated.lengths > 0

        before = o.requests.consumed_tokens[safe]
        pending = o.requests.pending_token[safe]

        previous = torch.empty((b, h), dtype=torch.bfloat16, device=device)
        gather_rows(o.pool.last_hidden, o.inputs.request_state_rows[safe, 0], previous)

        base_offset = torch.where(
            o.draft_generation[safe] == o.requests.generation[safe],
            o.draft_offset[safe],
            0,
        )
        seed = o.requests.seed.view(torch.int64)[safe] ^ DRAFT_RNG_DOMAIN

        drafts = torch.zeros((b, w - 1), dtype=torch.int64, device=device)
        probabilities = torch.zeros(
            (b, w - 1, o.requests.vocab_size), dtype=torch.float32, device=device
        )
        valid = torch.zeros((b, w - 1), dtype=torch.bool, device=device)
        sampled = torch.zeros_like(before)

        draft_hidden = previous
        for i, proposal in enumerate(proposals):
            token = pending if i == 0 else drafts[:, i - 1]
            proposing = active & (i < limits - 1)

            draft_meta = DraftMetadata.pack(
                slots,
                proposing.long(),
                before - 1 + i,
                token,
                draft_hidden,
                o.draft_tables,
                capacity=b,
            )
            draft_hidden, draft_logits = self.draft(draft_meta)
            draft_hidden = draft_hidden[draft_meta.output_indices]
            draft_logits = draft_logits[draft_meta.output_indices].view(b, 1, -1)

            proposal.run(
                scratch["proposal"],
                draft_logits,
                candidates=drafts,
                seed=seed,
                offset=base_offset + 4 * i,
                sampled=sampled,
            )
            probabilities[:, i].copy_(scratch["proposal"]["probabilities"][:, 0])
            drafts[:, i].copy_(sampled)
            valid[:, i].copy_(scratch["proposal"]["valid"][:, 0] & proposing)

        slot_ids = torch.arange(o.requests.capacity, device=device)
        match = active[None, :] & (slots[None, :] == slot_ids[:, None])
        matched = match.any(1)
        base = torch.where(match, base_offset[None, :], 0).sum(1)
        o.draft_offset.copy_(torch.where(matched, base + 4 * (w - 1), o.draft_offset))
        o.draft_generation.copy_(
            torch.where(matched, o.requests.generation, o.draft_generation)
        )

        candidates = torch.cat((pending[:, None], drafts), dim=1)
        r = o.recall_state
        if r is not None and w > 1:
            recall_conf = torch.zeros((b, w - 1), dtype=torch.float32, device=device)
            torch.ops.xflare.hybrid_recall_propose_override(
                r.ring_tokens,
                r.ring_meta,
                r.ht_5gram,
                r.ht_3gram,
                r.slot_tail,
                r.slot_meta,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                active,
                candidates,
                drafts,
                valid,
                probabilities,
                recall_conf,
            )
            draft_positions = torch.arange(w - 1, device=device)
            valid.logical_and_(draft_positions[None, :] < (limits[:, None] - 1))
        target_meta = Metadata.pack(
            before,
            torch.where(active, limits, 0),
            o.inputs.request_state_rows[safe, 0],
            o.inputs.page_tables[safe],
            candidates,
            o.inputs.live_rows,
            token_capacity=b * w,
            sample_count=b * w,
        )

        hidden, logits, _, _ = self.decoder(target_meta)
        logits = logits.view(b, w, -1)

        target.run(scratch["target"], logits, candidates=drafts)
        acceptance = verify.run(
            scratch["verify"],
            probabilities,
            scratch["target"]["probabilities"],
            scratch["target"]["valid"],
            drafts=drafts,
            draft_valid=valid,
        )
        committed = commit(logits, acceptance=acceptance, inputs=candidates)
        if r is not None:
            torch.ops.xflare.hybrid_recall_ingest_decode(
                r.ring_tokens,
                r.ring_meta,
                r.ht_5gram,
                r.ht_3gram,
                r.slot_tail,
                r.slot_meta,
                o.inputs.row_slot_ids[:b],
                o.inputs.row_generations[:b],
                candidates,
                committed.emitted_ids,
                committed.emitted_count,
            )

        starts_1d = target_meta.query_start_loc[:b].long()
        states = o.inputs.request_state_rows[safe, 0]
        live_state = torch.where(committed.emitted_count > 0, states, 0).long()
        selected_idx = (
            starts_1d + (committed.emitted_count - 1).clamp_min(0).long()
        ).clamp(0, b * w - 1)
        selected_hidden = hidden[selected_idx]
        save_hidden(
            selected_hidden,
            o.pool.last_hidden,
            live_state,
            (committed.emitted_count > 0).int(),
        )

        context_idx = (
            starts_1d[:, None] + torch.arange(w - 1, device=device)[None, :]
        ).clamp(0, b * w - 1)
        context = torch.cat((previous[:, None], hidden[context_idx]), dim=1)
        absorb_meta = DraftMetadata.pack(
            slots,
            committed.emitted_count.long(),
            before - 1,
            candidates,
            context,
            o.draft_tables,
            capacity=b * w,
        )
        self.absorb(absorb_meta)
