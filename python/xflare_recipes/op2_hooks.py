# SPDX-License-Identifier: Apache-2.0
"""XFlare v0.8.0 In-Graph Inter-Step Micro-Kernel Hooks (Phase 1 / P1).

Zero-upstream-source-modification runtime hooks (100% guarded by `tools/check_upstream.py --strict`):
1. `Op-2A`: Multi-CTA split-vocab fused TopK + Softmax + TopP + MinP + Renorm (TP1/TP2/TP4, c=1..24).
2. `Op-2B`: Multi-CTA fused distribution validation + Philox chain verify + full-width survival commit
   (TP1 default; TP2/TP4 opt-in via `XFLARE_OP2B_ALLOW_TP=1` with static-only fallback guard).
3. `Op-2C`: Multi-CTA fused Markov draft score (BF16/FP32) + Top-64 + Philox sample (TP1 non-VP only),
   with snapshot-dtype fallback alignment (`_xflare_prepared_{src,bias}_dtype`) immune to upstream
   `release_scratch()` clearing `self.source_logits`, plus an optional draft-logit bias extension slot
   (`register_draft_logit_bias_hook`) decoupled from Phase 3 (`recall.py`).
4. Zero-copy BF16 `PreparedMarkov` output (enabled strictly when `XFLARE_ZERO_COPY_BF16_MARKOV=1`,
   `XFLARE_OP2C_FUSION=1`, and `self.gather is None`).
5. Fused decode prologue (`PreparedPackedSpeculativeRound` / `PreparedParallelDraftRound`) and
   1-row `PreparedBatch.validate` Triton kernel.
6. Model-safe 128-expert DSpark tiny-decode opt-in (`XFLARE_DSPARK_TINY_DECODE`, strictly limited to
   `num_experts == 128`, defaulting to `0` when `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1`).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Callable

import torch
import triton
import triton.language as tl

_DRAFT_LOGIT_BIAS_HOOK: (
    tuple[
        Callable[[Any], None],
        Callable[[Any, torch.Tensor, torch.Tensor, torch.Tensor], None],
    ]
    | None
) = None


def register_draft_logit_bias_hook(
    prepare_fn: Callable[[Any], None],
    run_fn: Callable[[Any, torch.Tensor, torch.Tensor, torch.Tensor], None],
) -> None:
    """Register an optional Phase 3 draft-logit bias hook without creating reverse coupling."""
    global _DRAFT_LOGIT_BIAS_HOOK
    _DRAFT_LOGIT_BIAS_HOOK = (prepare_fn, run_fn)


def clear_draft_logit_bias_hook() -> None:
    global _DRAFT_LOGIT_BIAS_HOOK
    _DRAFT_LOGIT_BIAS_HOOK = None


def get_draft_logit_bias_hook():
    return _DRAFT_LOGIT_BIAS_HOOK


def _env_truthy(val: str | None) -> bool:
    return val is not None and val.strip() not in ("", "0", "false", "False", "FALSE", "off", "OFF")


def _op2_flag(sub: str) -> bool:
    default_all = os.environ.get("XFLARE_OP2_FUSION", "1")
    return _env_truthy(os.environ.get(f"XFLARE_OP2{sub}_FUSION", default_all))


def _dspark_tiny_decode_enabled() -> bool:
    raw = os.environ.get("XFLARE_DSPARK_TINY_DECODE")
    if raw is not None:
        return _env_truthy(raw)
    # Default OFF when deterministic W4A16TopKSum output is enabled, ON otherwise.
    return not _env_truthy(os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "0"))


def _install_dspark_tiny_decode_fix() -> None:
    """Strictly 128-expert-only DSpark tiny-decode hook (zero impact on non-128E models)."""
    try:
        import b12x.moe._shared.kernels.tiny_decode as _b12x_td

        if not getattr(_b12x_td, "_xflare_td_patched", False):
            _orig_td = _b12x_td.tiny_decode_max_tokens
            _b12x_td._xflare_orig_tiny_decode_max_tokens = _orig_td

            def _xflare_td_max(
                activation: str,
                num_experts: int | None = None,
                *args: Any,
                **kwargs: Any,
            ) -> int:
                if (
                    _dspark_tiny_decode_enabled()
                    and activation == "silu"
                    and num_experts is not None
                    and int(num_experts) == 128
                ):
                    return int(os.environ.get("XFLARE_DSPARK_TINY_DECODE_MAX_M", "7"))
                return _orig_td(activation, num_experts, *args, **kwargs)

            _b12x_td.tiny_decode_max_tokens = _xflare_td_max
            _b12x_td._xflare_td_patched = True
            for _mod in list(sys.modules.values()):
                _d = getattr(_mod, "__dict__", None)
                if isinstance(_d, dict) and _d.get("tiny_decode_max_tokens") is _orig_td:
                    try:
                        _d["tiny_decode_max_tokens"] = _xflare_td_max
                    except Exception:
                        pass
    except Exception:
        pass

    try:
        import hyperflare_recipes.components.moe as _hmoe

        if not getattr(_hmoe, "_xflare_prequant_patched", False):
            _orig_preq = _hmoe._supports_prequant_mxfp8_tuning
            _hmoe._xflare_orig_supports_prequant_mxfp8_tuning = _orig_preq

            def _patched_supports_prequant_mxfp8_tuning(
                experts: Any,
                source: torch.Tensor,
                *,
                activation_mode: str | None,
                has_route_inputs: bool,
                a4_prefill: bool,
                is_p8: bool,
            ) -> bool:
                if (
                    _dspark_tiny_decode_enabled()
                    and getattr(experts, "num_experts", 0) == 128
                    and getattr(source, "ndim", 0) == 2
                    and int(source.shape[0]) <= int(os.environ.get("XFLARE_DSPARK_TINY_DECODE_MAX_M", "7"))
                ):
                    return False
                return _orig_preq(
                    experts,
                    source,
                    activation_mode=activation_mode,
                    has_route_inputs=has_route_inputs,
                    a4_prefill=a4_prefill,
                    is_p8=is_p8,
                )

            _hmoe._supports_prequant_mxfp8_tuning = _patched_supports_prequant_mxfp8_tuning
            _hmoe._xflare_prequant_patched = True
    except Exception:
        pass


def _install_zero_copy_bf16_markov() -> None:
    """Keep NVFP4/BF16 PreparedMarkov output in BF16 strictly when OP2C=1, ZERO_COPY_BF16=1, and TP1."""
    try:
        import hyperflare_recipes.components.dspark as _dsp
        from hyperflare_recipes.components.markov_sampling import RowScaledFP8MarkovWeight

        if not getattr(_dsp.PreparedMarkov, "_xflare_bf16_patched", False):
            _orig_markov_init = _dsp.PreparedMarkov.__init__
            _orig_markov_call = _dsp.PreparedMarkov.__call__
            _dsp.PreparedMarkov._xflare_orig_init = _orig_markov_init
            _dsp.PreparedMarkov._xflare_orig_call = _orig_markov_call

            def _xflare_markov_init(
                self: Any,
                weights: Any,
                tokens: torch.Tensor,
                *,
                runtime: Any,
                coordinator: Any,
                session: Any,
                name: str,
            ) -> None:
                _orig_markov_init(
                    self,
                    weights,
                    tokens,
                    runtime=runtime,
                    coordinator=coordinator,
                    session=session,
                    name=name,
                )
                head = weights.draft.markov_head
                is_bf16_proj = not isinstance(head, (torch.Tensor, RowScaledFP8MarkovWeight))
                keep_bf16 = (
                    self.gather is None
                    and is_bf16_proj
                    and _env_truthy(os.environ.get("XFLARE_ZERO_COPY_BF16_MARKOV", "1"))
                    and _op2_flag("C")
                )
                if keep_bf16:
                    self.logit_dtype = torch.bfloat16
                    self._xflare_keep_bf16 = True
                else:
                    self._xflare_keep_bf16 = False

            def _xflare_markov_call(self: Any, tokens: torch.Tensor) -> torch.Tensor:
                if (
                    getattr(self, "_xflare_keep_bf16", False)
                    and self.gather is None
                    and _env_truthy(os.environ.get("XFLARE_ZERO_COPY_BF16_MARKOV", "1"))
                    and _op2_flag("C")
                ):
                    return self.projection(self.embed(token_ids=tokens))
                return _orig_markov_call(self, tokens)

            _dsp.PreparedMarkov.__init__ = _xflare_markov_init
            _dsp.PreparedMarkov.__call__ = _xflare_markov_call
            _dsp.PreparedMarkov._xflare_bf16_patched = True
    except Exception:
        pass


def _align_fallback_pdd_tensors(
    self: Any,
    source_logits: torch.Tensor | None,
    source_bias: torch.Tensor | None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Align runtime fallback tensors to AOT-compiled Triton pointer dtypes (immune to release_scratch)."""
    target_src_dt = getattr(self, "_xflare_prepared_src_dtype", None)
    if target_src_dt is None and self.source_logits is not None:
        target_src_dt = self.source_logits.dtype
    out_src = source_logits
    if out_src is not None and target_src_dt is not None and out_src.dtype != target_src_dt:
        out_src = out_src.to(target_src_dt)

    target_bias_dt = getattr(self, "_xflare_prepared_bias_dtype", None)
    if target_bias_dt is None:
        target_bias_dt = self.source_bias.dtype if self.source_bias is not None else target_src_dt
    out_bias = source_bias
    if out_bias is not None and target_bias_dt is not None and out_bias.dtype != target_bias_dt:
        out_bias = out_bias.to(target_bias_dt)
    return out_src, out_bias


def _install_multicta_op2_hooks() -> None:
    try:
        import hyperflare_recipes.components.draft_sampling as _ds
        import hyperflare_recipes.components.speculation as _sp
        from ignition.components.sampling import RUNNING
    except Exception:
        return

    # 1. Op-2A: Multi-CTA Split-Vocab Fused TopK + Softmax + TopP + MinP + Renorm (TP1/TP2/TP4 & c=1..24)
    if not getattr(_sp.PreparedSpeculativeDistributions, "_xflare_op2a_patched", False):
        _orig_psd_run = _sp.PreparedSpeculativeDistributions.run
        _sp.PreparedSpeculativeDistributions._xflare_orig_run = _orig_psd_run

        def _xflare_psd_run(
            self: Any,
            scratch: dict[str, torch.Tensor],
            logits: torch.Tensor,
            *,
            candidates: torch.Tensor | None = None,
            slots: torch.Tensor | None = None,
            generations: torch.Tensor | None = None,
            live_rows: torch.Tensor | None = None,
            token_limits: torch.Tensor | None = None,
            sample_indices: torch.Tensor | None = None,
            row_offsets: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if (
                not _op2_flag("A")
                or type(self) is not _sp.PreparedSpeculativeDistributions
                or logits.device.type != "cuda"
                or logits.shape[-1] > 262144
            ):
                return _orig_psd_run(
                    self,
                    scratch,
                    logits,
                    candidates=candidates,
                    slots=slots,
                    generations=generations,
                    live_rows=live_rows,
                    token_limits=token_limits,
                    sample_indices=sample_indices,
                    row_offsets=row_offsets,
                )
            if not self._prepared:
                raise RuntimeError("probability filtering requires prepare() before capture")
            eff_candidates = self.candidates if candidates is None else candidates
            eff_slots = self.slots if slots is None else slots
            eff_generations = self.generations if generations is None else generations
            eff_live_rows = self.live_rows if live_rows is None else live_rows
            eff_limits = self.token_limits if token_limits is None else token_limits
            eff_indices = self.sample_indices if sample_indices is None else sample_indices
            eff_row_offsets = self.row_offsets if row_offsets is None else row_offsets

            if eff_slots is None or eff_slots.dtype != torch.int32 or not eff_slots.is_contiguous():
                return _orig_psd_run(
                    self,
                    scratch,
                    logits,
                    candidates=candidates,
                    slots=slots,
                    generations=generations,
                    live_rows=live_rows,
                    token_limits=token_limits,
                    sample_indices=sample_indices,
                    row_offsets=row_offsets,
                )

            batch, width, vocab, packed_rows = self._validate_runtime_inputs(
                logits,
                candidates=eff_candidates,
                slots=eff_slots,
                generations=eff_generations,
                live_rows=eff_live_rows,
                token_limits=eff_limits,
                sample_indices=eff_indices,
                row_offsets=eff_row_offsets,
            )
            if self._grammar_wait is not None:
                self._grammar_wait(logits)

            state = self.state
            cw = scratch["scores"].shape[1]
            probabilities = scratch["probabilities"]
            valid_full = scratch["valid"]
            max_full = scratch["maximum"]
            blocks = triton.cdiv(vocab, _sp._SCORE_BLOCK)
            block_count = max(16, triton.next_power_of_2(blocks))
            has_3d = self.grammar_masks is not None
            gmask = self.grammar_masks if has_3d else state.grammar_mask
            gcount = self.grammar_mask_count if has_3d else eff_slots
            g_row_stride = gmask.stride(0)
            g_col_stride = gmask.stride(1) if has_3d else 0
            g_rows = gmask.shape[1] if has_3d else 0
            gd = self.grammar_delivery
            has_async = gd is not None
            has_offsets = has_async and eff_row_offsets is not None
            row_offsets_arg = eff_row_offsets if has_offsets else eff_slots
            rmi_arg = gd.row_mask_index if has_async else eff_slots
            compact_arg = gd.masks if has_async else state.grammar_mask
            max_packed_rows = gd.max_packed_rows if has_async else 1
            async_words = gd.masks.stride(0) if has_async else 1

            for c0 in range(0, width, cw):
                c1 = min(c0 + cw, width)
                cur_w = c1 - c0
                if cur_w == width:
                    logits_c = logits
                    idx_c = eff_indices
                    scores_c = scratch["scores"]
                    probs_c = probabilities
                    valid_c = valid_full
                    max_c = max_full
                    top_k_c = scratch["packed_top_k"]
                    top_p_c = scratch["packed_top_p"]
                    copy_back = False
                elif batch == 1:
                    logits_c = logits if eff_indices is not None else logits[:, c0:c1]
                    idx_c = None if eff_indices is None else eff_indices[c0:c1]
                    scores_c = scratch["scores"][:, :cur_w]
                    probs_c = probabilities[:, c0:c1]
                    valid_c = valid_full[:, c0:c1]
                    max_c = max_full[:, c0:c1]
                    top_k_c = scratch["packed_top_k"][:cur_w]
                    top_p_c = scratch["packed_top_p"][:cur_w]
                    copy_back = False
                else:
                    logits_c = logits if eff_indices is not None else logits[:, c0:c1].contiguous()
                    idx_c = (
                        None
                        if eff_indices is None
                        else eff_indices.view(batch, width)[:, c0:c1].reshape(-1).contiguous()
                    )
                    scores_c = scratch["scores"] if cur_w == cw else scratch["scores"][:, :cur_w].contiguous()
                    probs_c = torch.empty((batch, cur_w, vocab), dtype=torch.float32, device=logits.device)
                    valid_c = torch.empty((batch, cur_w), dtype=torch.bool, device=logits.device)
                    max_c = torch.empty((batch, cur_w), dtype=torch.float32, device=logits.device)
                    top_k_c = scratch["packed_top_k"][: batch * cur_w]
                    top_p_c = scratch["packed_top_p"][: batch * cur_w]
                    copy_back = True

                chunk_packed_rows = packed_rows if idx_c is not None else batch * cur_w
                eff_prefix_offset = self.prefix_offset + c0
                max_prefix = cur_w - 1 + eff_prefix_offset
                block_max = torch.empty((batch * cur_w, blocks), dtype=torch.float32, device=logits.device)
                torch.library.wrap_triton(_sp._target_scores_kernel)[(batch * cur_w, blocks)](
                    logits_c,
                    state.histogram,
                    eff_candidates,
                    eff_slots,
                    state.parameters,
                    gmask,
                    state.grammar_enabled,
                    eff_slots if eff_limits is None else eff_limits,
                    eff_slots if idx_c is None else idx_c,
                    row_offsets_arg,
                    rmi_arg,
                    compact_arg,
                    scores_c,
                    block_max,
                    state.histogram.stride(0),
                    g_row_stride,
                    g_col_stride,
                    eff_candidates.stride(0),
                    chunk_packed_rows,
                    CAPACITY=state.capacity,
                    WIDTH=cur_w,
                    V=vocab,
                    PREFIX_OFFSET=eff_prefix_offset,
                    MAX_PREFIX=max_prefix,
                    HAS_3D_GRAMMAR=has_3d,
                    HAS_TOKEN_LIMITS=eff_limits is not None,
                    HAS_SAMPLE_INDICES=idx_c is not None,
                    HAS_ASYNC_GRAMMAR=has_async,
                    HAS_ROW_OFFSETS=has_offsets,
                    MAX_PACKED_ROWS=max_packed_rows,
                    ASYNC_MASK_WORDS=async_words,
                    MAX_MASK_ROWS=max_packed_rows,
                    COL_OFFSET=c0,
                    TOTAL_WIDTH=width,
                    BLOCK=_sp._SCORE_BLOCK,
                    BLOCKS=blocks,
                    enable_fp_fusion=False,
                )
                torch.library.wrap_triton(_sp._target_scores_finish)[(batch * cur_w,)](
                    block_max,
                    eff_candidates,
                    eff_slots,
                    eff_generations,
                    eff_live_rows,
                    state.generation,
                    state.status,
                    state.top_k,
                    state.parameters,
                    state.grammar_enabled,
                    gcount,
                    eff_slots if eff_limits is None else eff_limits,
                    max_c,
                    valid_c,
                    top_k_c,
                    top_p_c,
                    eff_candidates.stride(0),
                    CAPACITY=state.capacity,
                    BATCH=batch,
                    WIDTH=cur_w,
                    V=vocab,
                    PREFIX_OFFSET=eff_prefix_offset,
                    MAX_PREFIX=max_prefix,
                    HAS_3D_GRAMMAR=has_3d,
                    GRAMMAR_ROWS=g_rows,
                    HAS_TOKEN_LIMITS=eff_limits is not None,
                    BLOCKS=blocks,
                    BLOCK_COUNT=block_count,
                    RUNNING_STATE=RUNNING,
                    COL_OFFSET=c0,
                    TOTAL_WIDTH=width,
                )
                torch.ops.xflare.op2a_filter_norm_probs(
                    scores_c.view(-1, vocab),
                    valid_c.view(-1).view(torch.uint8),
                    top_k_c,
                    top_p_c,
                    state.parameters,
                    eff_slots,
                    int(state.capacity),
                    int(state.parameters.stride(0)),
                    int(cur_w),
                    probs_c.view(-1, vocab),
                )
                if copy_back:
                    probabilities[:, c0:c1].copy_(probs_c)
                    valid_full[:, c0:c1].copy_(valid_c)
                    max_full[:, c0:c1].copy_(max_c)
            return probabilities

        _sp.PreparedSpeculativeDistributions.run = _xflare_psd_run
        _sp.PreparedSpeculativeDistributions._xflare_op2a_patched = True

    # 2. Op-2B: Multi-CTA Fused Distribution Validation + Philox ChainVerify + Full-Width Survival Commit
    if not getattr(_sp.PreparedStochasticVerification, "_xflare_op2b_patched", False):
        _orig_psv_run = _sp.PreparedStochasticVerification.run
        _sp.PreparedStochasticVerification._xflare_orig_run = _orig_psv_run

        def _xflare_psv_run(
            self: Any,
            scratch: dict[str, torch.Tensor],
            draft_probs: torch.Tensor,
            target_probs: torch.Tensor,
            target_valid: torch.Tensor,
            *,
            drafts: torch.Tensor | None = None,
            draft_valid: torch.Tensor | None = None,
            disjoint: bool = False,
            consume_inputs: bool = False,
            slots: torch.Tensor | None = None,
            generations: torch.Tensor | None = None,
            live_rows: torch.Tensor | None = None,
            token_limits: torch.Tensor | None = None,
        ) -> Any:
            is_tp_multi = self.broadcast is not None and not getattr(self.broadcast, "single", False)
            allow_tp = _env_truthy(os.environ.get("XFLARE_OP2B_ALLOW_TP", "0"))
            eff_drafts = self.drafts if drafts is None else drafts
            eff_draft_valid = self.draft_valid if draft_valid is None else draft_valid
            eff_slots = self.slots if slots is None else slots
            eff_limits = self.token_limits if token_limits is None else token_limits

            # Static geometry gate (100% identical across all TP ranks -> zero collective divergence)
            static_ok = (
                _op2_flag("B")
                and (not is_tp_multi or allow_tp)
                and target_probs.device.type == "cuda"
                and target_probs.ndim == 3
                and (2 <= target_probs.shape[1] <= 16)
                and target_probs.shape[2] <= 262144
                and draft_probs.ndim == 3
                and draft_probs.shape[0] == target_probs.shape[0]
                and draft_probs.shape[2] == target_probs.shape[2]
                and eff_drafts is not None
                and eff_draft_valid is not None
                and eff_drafts.shape[1] == draft_probs.shape[1]
                and 1 <= eff_drafts.shape[1] < target_probs.shape[1]
                and draft_probs.dtype == torch.float32
                and target_probs.dtype == torch.float32
                and eff_slots is not None
                and eff_slots.dtype == torch.int32
                and (eff_limits is None or eff_limits.dtype == torch.int32)
            )
            if not static_ok:
                return _orig_psv_run(
                    self,
                    scratch,
                    draft_probs,
                    target_probs,
                    target_valid,
                    drafts=drafts,
                    draft_valid=draft_valid,
                    disjoint=disjoint,
                    consume_inputs=consume_inputs,
                    slots=slots,
                    generations=generations,
                    live_rows=live_rows,
                    token_limits=token_limits,
                )
            if not self._prepared:
                raise RuntimeError("chain verification requires prepare() before capture")
            functional = getattr(self, "_functional", False)
            eff_generations = self.generations if generations is None else generations
            eff_live_rows = self.live_rows if live_rows is None else live_rows
            if (eff_limits is not None) != self._has_token_limits:
                raise ValueError("verification token limits must match the prepared mask contract")

            # In TP1, allow contiguity fallback; in TP>1, make contiguous deterministically to avoid rank divergence.
            if not is_tp_multi and (
                not draft_probs.is_contiguous()
                or not target_probs.is_contiguous()
                or not eff_drafts.is_contiguous()
                or not eff_draft_valid.is_contiguous()
                or not target_valid.is_contiguous()
                or not eff_slots.is_contiguous()
                or (eff_limits is not None and not eff_limits.is_contiguous())
            ):
                return _orig_psv_run(
                    self,
                    scratch,
                    draft_probs,
                    target_probs,
                    target_valid,
                    drafts=drafts,
                    draft_valid=draft_valid,
                    disjoint=disjoint,
                    consume_inputs=consume_inputs,
                    slots=slots,
                    generations=generations,
                    live_rows=live_rows,
                    token_limits=token_limits,
                )

            draft_probs_c = draft_probs.contiguous()
            target_probs_c = target_probs.contiguous()
            eff_drafts_c = eff_drafts.contiguous()
            eff_draft_valid_c = eff_draft_valid.contiguous()
            target_valid_c = target_valid.contiguous()
            eff_slots_c = eff_slots.contiguous()
            eff_limits_c = None if eff_limits is None else eff_limits.contiguous()

            out = (
                _sp.SpeculativeAcceptance.allocate_empty(
                    target_probs_c.shape[0], target_probs_c.shape[1], target_probs_c.device
                )
                if functional
                else self.output
            )
            draft_k = int(eff_drafts_c.shape[1])
            survival_cols = int(out.survival.shape[1])
            torch.ops.xflare.op2b_stochastic_verify(
                draft_probs_c,
                eff_drafts_c,
                eff_draft_valid_c.view(torch.uint8),
                target_probs_c,
                target_valid_c.view(torch.uint8),
                eff_slots_c,
                eff_generations,
                eff_live_rows,
                self.state.generation,
                self.state.status,
                self.state.seed.view(torch.int64),
                self.rng.generation,
                self.rng.target_offset,
                eff_limits_c,
                out.token_ids,
                out.proposed_count,
                out.accepted_drafts,
                out.offered_drafts,
                out.valid.view(torch.uint8),
                out.rng_increment,
                out.survival,
                int(self.state.capacity),
                int(self.draw_reservation),
                draft_k,
                survival_cols,
            )
            if self.broadcast is not None:
                if functional:
                    self.broadcast(tuple(vars(out).values()))
                else:
                    self.broadcast()
            return out

        _sp.PreparedStochasticVerification.run = _xflare_psv_run
        _sp.PreparedStochasticVerification._xflare_op2b_patched = True

    # 3. Op-2C: Multi-CTA Fused Markov Draft Score + Top-64 + Philox Sample (TP1 non-VP only)
    if not getattr(_ds.PreparedDraftDistribution, "_xflare_op2c_patched", False):
        _orig_pdd_prepare = _ds.PreparedDraftDistribution.prepare
        _orig_pdd_run = _ds.PreparedDraftDistribution.run
        _ds.PreparedDraftDistribution._xflare_orig_prepare = _orig_pdd_prepare
        _ds.PreparedDraftDistribution._xflare_orig_run = _orig_pdd_run

        def _xflare_pdd_prepare(self: Any) -> Any:
            # Snapshot AOT Triton pointer dtypes BEFORE release_scratch() clears `self.source_logits`!
            self._xflare_prepared_src_dtype = (
                self.source_logits.dtype if self.source_logits is not None else None
            )
            self._xflare_prepared_bias_dtype = (
                self.source_bias.dtype
                if self.source_bias is not None
                else self._xflare_prepared_src_dtype
            )
            hook = _DRAFT_LOGIT_BIAS_HOOK
            if hook is not None:
                hook[0](self)
            return _orig_pdd_prepare(self)

        def _xflare_pdd_run(
            self: Any,
            scratch: dict[str, torch.Tensor],
            logits: torch.Tensor | None = None,
            *,
            source_logits: torch.Tensor | None = None,
            source_bias: torch.Tensor | None = None,
            shortlist_scores: torch.Tensor | None = None,
            shortlist_ids: torch.Tensor | None = None,
            candidates: torch.Tensor | None = None,
            seed: torch.Tensor | None = None,
            offset: torch.Tensor | None = None,
            sampled: torch.Tensor | None = None,
            slots: torch.Tensor | None = None,
            generations: torch.Tensor | None = None,
            live_rows: torch.Tensor | None = None,
        ) -> torch.Tensor | None:
            functional = getattr(self, "_functional", False)
            eff_src_logits = self.source_logits if source_logits is None else source_logits
            eff_src_bias = self.source_bias if source_bias is None else source_bias
            has_support = getattr(self, "_has_support", self.proposal._support is not None)
            write_dense = bool(getattr(self, "_write_dense", self.proposal._write_dense))
            is_tp_multi = self.broadcast is not None and not getattr(self.broadcast, "single", False)

            if (
                not _op2_flag("C")
                or not self._prepared
                or not functional
                or is_tp_multi
                or shortlist_scores is not None
                or shortlist_ids is not None
                or getattr(self, "_runtime_shortlist", False)
                or eff_src_logits is None
                or eff_src_logits.device.type != "cuda"
                or eff_src_logits.shape[-1] > 131072
                or (has_support and write_dense)
            ):
                fb_src, fb_bias = _align_fallback_pdd_tensors(self, source_logits, source_bias)
                return _orig_pdd_run(
                    self,
                    scratch,
                    logits,
                    source_logits=fb_src,
                    source_bias=fb_bias,
                    shortlist_scores=shortlist_scores,
                    shortlist_ids=shortlist_ids,
                    candidates=candidates,
                    seed=seed,
                    offset=offset,
                    sampled=sampled,
                    slots=slots,
                    generations=generations,
                    live_rows=live_rows,
                )

            eff_slots = self.slots if slots is None else slots
            eff_generations = self.generations if generations is None else generations
            eff_live_rows = self.live_rows if live_rows is None else live_rows
            eff_candidates = self.candidates if candidates is None else candidates
            eff_sampled = self.sampled if sampled is None else sampled

            if (
                eff_slots is None
                or eff_slots.dtype != torch.int32
                or not eff_slots.is_contiguous()
                or eff_candidates is None
                or eff_candidates.stride(-1) != 1
                or eff_src_logits.stride(-1) != 1
                or (eff_src_bias is not None and eff_src_bias.stride(-1) != 1)
                or seed is None
                or offset is None
                or eff_sampled is None
            ):
                fb_src, fb_bias = _align_fallback_pdd_tensors(self, source_logits, source_bias)
                return _orig_pdd_run(
                    self,
                    scratch,
                    logits,
                    source_logits=fb_src,
                    source_bias=fb_bias,
                    shortlist_scores=shortlist_scores,
                    shortlist_ids=shortlist_ids,
                    candidates=candidates,
                    seed=seed,
                    offset=offset,
                    sampled=sampled,
                    slots=slots,
                    generations=generations,
                    live_rows=live_rows,
                )

            batch, vocab = int(eff_src_logits.shape[0]), int(eff_src_logits.shape[1])
            if has_support:
                scratch = dict(scratch)
                if "support_ids" not in scratch:
                    scratch["support_ids"] = torch.empty(
                        (batch, _ds.DRAFT_CANDIDATES), dtype=torch.int64, device=eff_src_logits.device
                    )
                if "support_probabilities" not in scratch:
                    scratch["support_probabilities"] = torch.empty(
                        (batch, _ds.DRAFT_CANDIDATES), dtype=torch.float32, device=eff_src_logits.device
                    )
                sup_ids = scratch["support_ids"]
                sup_probs = scratch["support_probabilities"]
            else:
                sup_ids = None
                sup_probs = None

            hook = _DRAFT_LOGIT_BIAS_HOOK
            if hook is not None:
                ngram_target = eff_src_bias if eff_src_bias is not None else eff_src_logits
                if ngram_target is not None:
                    hook[1](self, eff_candidates, eff_slots, ngram_target)

            state = self.state
            probs_t = scratch.get("probabilities") if write_dense else None
            torch.ops.xflare.op2c_draft_score_select_sample(
                eff_src_logits,
                int(eff_src_logits.stride(0)),
                eff_src_bias,
                0 if eff_src_bias is None else int(eff_src_bias.stride(0)),
                state.histogram,
                int(state.histogram.stride(0)),
                eff_candidates,
                int(eff_candidates.stride(0)),
                int(self.prefix_offset),
                eff_slots,
                eff_generations,
                eff_live_rows,
                state.generation,
                state.status,
                state.top_k,
                state.parameters,
                state.grammar_mask,
                int(state.grammar_mask.stride(0)),
                state.grammar_enabled,
                seed.view(torch.int64),
                offset,
                scratch["proposal_candidates"].view(-1),
                scratch["block_max"].view(-1),
                scratch["maximum"].view(-1),
                scratch["valid"].view(-1).view(torch.uint8),
                scratch["packed_top_k"].view(-1),
                scratch["packed_top_p"].view(-1),
                None if probs_t is None else probs_t.view(batch, vocab),
                eff_sampled,
                sup_ids,
                sup_probs,
                bool(write_dense),
                batch,
                vocab,
                int(state.capacity),
            )
            return scratch.get("probabilities")

        _ds.PreparedDraftDistribution.prepare = _xflare_pdd_prepare
        _ds.PreparedDraftDistribution.run = _xflare_pdd_run
        _ds.PreparedDraftDistribution._xflare_op2c_patched = True


@triton.jit
def _xflare_decode_validate_1row_kernel(
    row_slot_ids_ptr,
    live_rows_ptr,
    row_generations_ptr,
    query_lengths_ptr,
    page_tables_ptr,
    req_state_rows_ptr,
    req_generation_ptr,
    consumed_tokens_ptr,
    status_ptr,
    pending_token_ptr,
    mem_capacity_ptr,
    validation_ptr,
    present_slots_ptr,
    cap: tl.constexpr,
    out_cols: tl.constexpr,
    num_blocks: tl.constexpr,
    verif_w: tl.constexpr,
    target_tok_cap: tl.constexpr,
    page_toks: tl.constexpr,
    vocab_sz: tl.constexpr,
    pt_stride0,
    pt_stride1,
    rs_stride0,
    HAS_VERIF_GT1: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tid = tl.arange(0, BLOCK)
    mem_cap_0 = tl.load(mem_capacity_ptr + 0).to(tl.int64)
    mem_cap_1 = tl.load(mem_capacity_ptr + 1).to(tl.int64)
    slot = tl.load(row_slot_ids_ptr).to(tl.int64)
    live = tl.load(live_rows_ptr).to(tl.int64)
    safe = tl.maximum(tl.minimum(slot, cap - 1), 0)
    row_gen = tl.load(row_generations_ptr).to(tl.int64)
    req_gen = tl.load(req_generation_ptr + safe).to(tl.int64)
    submitted = 0 < live
    resident = submitted & (slot >= 0) & (slot < cap) & (row_gen == req_gen)
    if HAS_VERIF_GT1:
        length = tl.load(query_lengths_ptr).to(tl.int64)
    else:
        length = tl.full((), 1, tl.int64)
    nonneg_len = tl.maximum(length, 0)
    pos = tl.load(consumed_tokens_ptr + safe).to(tl.int64)
    end_pos = pos + length
    live_ok = (live >= 0) & (live <= 1)
    status_val = tl.load(status_ptr + safe).to(tl.int64)
    present = resident & (status_val == 1)
    offered = tl.where(present, nonneg_len, 0)
    num_ceil = end_pos + page_toks - 1
    pages_needed = tl.where(
        num_ceil >= 0,
        num_ceil // page_toks,
        -(((-num_ceil) + page_toks - 1) // page_toks),
    )
    bad_page_acc = tl.zeros([BLOCK], dtype=tl.int32)
    for base in range(0, num_blocks, BLOCK):
        blk = base + tid
        in_b = blk < num_blocks
        pg = tl.load(
            page_tables_ptr + safe * pt_stride0 + blk.to(tl.int64) * pt_stride1,
            mask=in_b,
            other=0,
        ).to(tl.int64)
        pg_ok = ((pg >= 0) & (pg < mem_cap_1)) | (blk.to(tl.int64) >= pages_needed)
        bad_page_acc = bad_page_acc | tl.where(in_b & (~pg_ok), 1, 0)
    any_bad_page = tl.sum(bad_page_acc, axis=0) > 0
    state_val = tl.load(req_state_rows_ptr + safe * rs_stride0).to(tl.int64)
    pending_val = tl.load(pending_token_ptr + safe).to(tl.int64)
    nb_i64 = num_blocks + tl.zeros((), dtype=tl.int64)
    valid = (
        live_ok
        & (length > 0)
        & (length <= verif_w)
        & (offered <= target_tok_cap)
        & (pos >= 0)
        & (end_pos <= nb_i64 * page_toks)
        & (~any_bad_page)
        & (state_val > 0)
        & (state_val < mem_cap_0)
        & (pending_val >= 0)
        & (pending_val < vocab_sz)
    )
    bad = present & (~valid)
    p_s = (tid.to(tl.int64) == slot) & present
    tl.store(present_slots_ptr + tid, p_s, mask=(tid < cap))
    is_bad_col = (tid < cap) & (tid.to(tl.int64) == slot) & bad
    is_pres_col = (tid >= cap) & (tid < 2 * cap) & ((tid - cap).to(tl.int64) == slot) & present
    val = tl.where(is_bad_col | is_pres_col, 1.0, 0.0).to(tl.bfloat16)
    tl.store(validation_ptr + tid, val, mask=(tid < out_cols))


def _install_fused_decode_prologue() -> None:
    try:
        import hyperflare_recipes.components.packed_speculation as _ps

        if not getattr(_ps.PreparedPackedSpeculativeRound, "_xflare_prol_patched", False):
            _orig_ppsr_init = _ps.PreparedPackedSpeculativeRound.__init__
            _ps.PreparedPackedSpeculativeRound._xflare_orig_init = _orig_ppsr_init

            def _xflare_ppsr_init(self: Any, source: Any, target: Any, *args: Any, **kwargs: Any) -> None:
                if _env_truthy(os.environ.get("XFLARE_FUSE_DECODE_PROLOGUE", "1")):
                    shard = getattr(getattr(getattr(source, "owner", None), "weights", None), "shard", None)
                    w_sz = int(getattr(shard, "world_size", 1)) if shard is not None else 1
                    if w_sz == 1:
                        kwargs["fuse_decode_prologue"] = True
                        if not kwargs.get("early_engram_publish"):
                            kwargs["early_engram_publish"] = True
                _orig_ppsr_init(self, source, target, *args, **kwargs)
                if (
                    _env_truthy(os.environ.get("XFLARE_FUSE_DECODE_PROLOGUE", "1"))
                    and int(getattr(self, "world", 1)) == 1
                    and getattr(self, "broadcast", None) is not None
                    and bool(getattr(self.broadcast, "single", False))
                ):
                    self.broadcast = None

            _ps.PreparedPackedSpeculativeRound.__init__ = _xflare_ppsr_init
            _ps.PreparedPackedSpeculativeRound._xflare_prol_patched = True
    except Exception:
        pass

    try:
        import hyperflare_recipes.components.parallel_draft as _pd

        if not getattr(_pd.PreparedParallelDraftRound, "_xflare_prol_patched", False):
            _orig_ppdr_init = _pd.PreparedParallelDraftRound.__init__
            _pd.PreparedParallelDraftRound._xflare_orig_init = _orig_ppdr_init

            def _xflare_ppdr_init(self: Any, owner: Any, *args: Any, **kwargs: Any) -> None:
                if _env_truthy(os.environ.get("XFLARE_FUSE_DECODE_PROLOGUE", "1")):
                    shard = getattr(getattr(owner, "weights", None), "shard", None)
                    w_sz = int(getattr(shard, "world_size", 1)) if shard is not None else 1
                    if w_sz == 1:
                        kwargs["fuse_decode_prologue"] = True
                _orig_ppdr_init(self, owner, *args, **kwargs)

            _pd.PreparedParallelDraftRound.__init__ = _xflare_ppdr_init
            _pd.PreparedParallelDraftRound._xflare_prol_patched = True
    except Exception:
        pass

    try:
        import hyperflare_recipes.components.paged_batch as _pb

        if not getattr(_pb.PreparedBatch, "_xflare_val_patched", False) and int(getattr(_pb, "RUNNING", 1)) == 1:
            _orig_pb_validate = _pb.PreparedBatch.validate
            _pb.PreparedBatch._xflare_orig_validate = _orig_pb_validate

            def _xflare_pb_validate(self: Any, inputs: Any = None) -> Any:
                b = self.inputs if inputs is None else inputs
                if (
                    b is not None
                    and _env_truthy(os.environ.get("XFLARE_FUSE_DECODE_VALIDATE", "1"))
                    and self.mode == "decode"
                    and int(self.rows) == 1
                    and not bool(getattr(self, "functional_validation", False))
                    and self.requests.generation.device.type == "cuda"
                    and int(self.requests.capacity) <= 128
                ):
                    r = self.requests
                    mc = self.pool.memory_capacity
                    if isinstance(mc, torch.Tensor) and mc.is_cuda and mc.numel() >= 2:
                        dev = r.generation.device
                        cap = int(r.capacity)
                        out_cols = max(8, 2 * cap)
                        validation = torch.empty((1, out_cols), dtype=torch.bfloat16, device=dev)
                        present_slots = torch.empty((cap,), dtype=torch.bool, device=dev)
                        _xflare_decode_validate_1row_kernel[(1,)](
                            b.row_slot_ids,
                            b.live_rows,
                            b.row_generations,
                            b.query_lengths,
                            b.page_tables,
                            b.request_state_rows,
                            r.generation,
                            r.consumed_tokens,
                            r.status,
                            r.pending_token,
                            mc,
                            validation,
                            present_slots,
                            cap=cap,
                            out_cols=out_cols,
                            num_blocks=int(b.page_tables.shape[1]),
                            verif_w=int(self.verification_width),
                            target_tok_cap=int(self.target_token_capacity),
                            page_toks=int(self.page_tokens),
                            vocab_sz=int(r.vocab_size),
                            pt_stride0=int(b.page_tables.stride(0)),
                            pt_stride1=int(b.page_tables.stride(1)),
                            rs_stride0=int(b.request_state_rows.stride(0)),
                            HAS_VERIF_GT1=(int(self.verification_width) > 1),
                            BLOCK=256,
                            num_warps=8,
                        )
                        return validation, present_slots
                return _orig_pb_validate(self, inputs)

            _pb.PreparedBatch.validate = _xflare_pb_validate
            _pb.PreparedBatch._xflare_val_patched = True
    except Exception:
        pass


_OP2_HOOKS_INSTALLED = False


def install_op2_ingraph_hooks(ensure_ops_fn: Callable[[], None]) -> None:
    global _OP2_HOOKS_INSTALLED
    if _OP2_HOOKS_INSTALLED:
        return
    _install_dspark_tiny_decode_fix()
    _install_zero_copy_bf16_markov()
    _install_fused_decode_prologue()
    ensure_ops_fn()
    _install_multicta_op2_hooks()
    _OP2_HOOKS_INSTALLED = True
