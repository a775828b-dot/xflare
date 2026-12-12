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
from types import SimpleNamespace
from typing import Any

import torch

from b12x.norm import mhc as b12x_mhc
from b12x.preparation.types import require_prepared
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
import triton
import triton.language as tl

SUB_CHUNK_TOKENS = 4096


@triton.jit
def _lm_add2_bf16_kernel(
    Dst,
    A,
    B,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    a = tl.load(A + offs, m, 0.0).to(tl.float32)
    b = tl.load(B + offs, m, 0.0).to(tl.float32)
    tl.store(Dst + offs, (a + b).to(tl.bfloat16), m)


@triton.jit
def _lm_add3_bf16_inplace_kernel(
    P,
    A,
    B,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    p = tl.load(P + offs, m, 0.0).to(tl.float32)
    a = tl.load(A + offs, m, 0.0).to(tl.float32)
    b = tl.load(B + offs, m, 0.0).to(tl.float32)
    tl.store(P + offs, ((p + a) + b).to(tl.bfloat16), m)


@triton.jit
def _lm_accum_global_mix1_kernel(
    Src,
    Dst0,
    AlphaPtr,
    alpha_idx0,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    s = tl.load(Src + offs, m, 0.0).to(tl.float32)
    a0 = tl.load(AlphaPtr + alpha_idx0).to(tl.float32)
    d0 = tl.load(Dst0 + offs, m, 0.0)
    tl.store(Dst0 + offs, d0 + s * a0, m)


@triton.jit
def _lm_accum_global_mix2_kernel(
    Src,
    Dst0,
    Dst1,
    AlphaPtr,
    alpha_idx0,
    alpha_idx1,
    n_elems,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elems
    s = tl.load(Src + offs, m, 0.0).to(tl.float32)
    a0 = tl.load(AlphaPtr + alpha_idx0).to(tl.float32)
    a1 = tl.load(AlphaPtr + alpha_idx1).to(tl.float32)
    d0 = tl.load(Dst0 + offs, m, 0.0)
    d1 = tl.load(Dst1 + offs, m, 0.0)
    tl.store(Dst0 + offs, d0 + s * a0, m)
    tl.store(Dst1 + offs, d1 + s * a1, m)


class PreparedFusedLayerMajorOps:
    """Ignition-prepared bit-exact fused FP32->BF16 residual & draft global-mix kernels (`6.5x` less GDDR7 traffic)."""

    BLOCK = 1024

    def __init__(self, *, alpha_dtype: torch.dtype = torch.float32) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        from triton.runtime.jit import MockTensor
        from ignition.preparation.triton import launch_triton, prepare_triton

        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dt: MockTensor(dt, (1,))
        mb = mock(torch.bfloat16)
        mf = mock(torch.float32)
        ma = mock(alpha_dtype)
        # Pass non-1, non-multiple-of-16 scalar indices (`3, 5`) during MockTensor pre-compilation so Triton
        # compiles `alpha_idx0` / `alpha_idx1` as general runtime `i32` kernel parameters (working for 0, 1, 16, etc.)!
        self._call("add2", _lm_add2_bf16_kernel, (mb, mb, mb, 1024), (1,), BLOCK=self.BLOCK, num_warps=4, enable_fp_fusion=False)
        self._call("add3", _lm_add3_bf16_inplace_kernel, (mb, mb, mb, 1024), (1,), BLOCK=self.BLOCK, num_warps=4, enable_fp_fusion=False)
        self._call("mix1", _lm_accum_global_mix1_kernel, (mb, mf, ma, 3, 1024), (1,), BLOCK=self.BLOCK, num_warps=4, enable_fp_fusion=False)
        self._call("mix2", _lm_accum_global_mix2_kernel, (mb, mf, mf, ma, 3, 5, 1024), (1,), BLOCK=self.BLOCK, num_warps=4, enable_fp_fusion=False)

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def add2_bf16(self, dst: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
        n = int(dst.numel())
        self._call(
            "add2",
            _lm_add2_bf16_kernel,
            (dst, a, b, n),
            (triton.cdiv(n, self.BLOCK),),
            BLOCK=self.BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def add3_bf16_inplace(self, p: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> None:
        n = int(p.numel())
        self._call(
            "add3",
            _lm_add3_bf16_inplace_kernel,
            (p, a, b, n),
            (triton.cdiv(n, self.BLOCK),),
            BLOCK=self.BLOCK,
            num_warps=4,
            enable_fp_fusion=False,
        )

    def accum_global_mix(
        self,
        src_bf16: torch.Tensor,
        global_mix_f32: torch.Tensor,
        alpha: torch.Tensor,
        global_stage_ids: tuple[int, ...],
        slot_idx: int,
    ) -> None:
        n = int(src_bf16.numel())
        n_taps = int(alpha.shape[1])
        col = slot_idx if slot_idx >= 0 else (n_taps + slot_idx)
        alpha_flat = alpha.contiguous().view(-1)
        g = len(global_stage_ids)
        idx = 0
        while idx + 2 <= g:
            i0 = int(global_stage_ids[idx]) * n_taps + col
            i1 = int(global_stage_ids[idx + 1]) * n_taps + col
            self._call(
                "mix2",
                _lm_accum_global_mix2_kernel,
                (src_bf16, global_mix_f32[idx], global_mix_f32[idx + 1], alpha_flat, i0, i1, n),
                (triton.cdiv(n, self.BLOCK),),
                BLOCK=self.BLOCK,
                num_warps=4,
                enable_fp_fusion=False,
            )
            idx += 2
        while idx < g:
            i0 = int(global_stage_ids[idx]) * n_taps + col
            self._call(
                "mix1",
                _lm_accum_global_mix1_kernel,
                (src_bf16, global_mix_f32[idx], alpha_flat, i0, n),
                (triton.cdiv(n, self.BLOCK),),
                BLOCK=self.BLOCK,
                num_warps=4,
                enable_fp_fusion=False,
            )
            idx += 1


def _run_mhc_into(
    prepared_mhc: Any,
    inputs: tuple[torch.Tensor, ...],
    *,
    pre_mix: torch.Tensor | None,
    pre_out: torch.Tensor | None,
    out_res: torch.Tensor,
    out_post: torch.Tensor,
    out_comb: torch.Tensor,
    out_norm: torch.Tensor,
) -> None:
    """Zero-copy invocation of `PreparedMHC` writing directly into disjoint slice buffers."""
    if prepared_mhc.composed is not None or prepared_mhc.row_calls is not None:
        r, p, c, n = prepared_mhc(*inputs, pre_mix=pre_mix, pre_out=pre_out)
        out_res.copy_(r)
        out_post.copy_(p)
        out_comb.copy_(c)
        out_norm.copy_(n)
        return
    residual = inputs[0 if prepared_mhc.operation == "pre" else 1]
    tokens = residual.shape[0]
    state = require_prepared(prepared_mhc.plan, "norm.mhc")
    partials = torch.empty((tokens, *state.partial_shape), dtype=torch.float32, device=residual.device)
    buffers = [partials, out_norm, out_post, out_comb, out_res]
    if pre_out is not None:
        buffers.append(pre_out)
    b12x_mhc.bound_op(
        [*inputs, prepared_mhc.weights.fn, prepared_mhc.weights.scale, prepared_mhc.weights.base],
        buffers,
        prepared_mhc.weights.norm,
        pre_mix,
        None,
        prepared_mhc.operation,
        prepared_mhc.plan.handle,
        None,
        prepared_mhc.options["rms_eps"],
        prepared_mhc.options["hc_eps"],
        prepared_mhc.options["sinkhorn_iters"],
        prepared_mhc.options["norm_eps"],
    )


class LayerMajorPreparedDecoder:
    """Layer-Major superblock prefill decoder for capacities T > 16384 (T % 8192 == 0)."""

    @staticmethod
    def estimate_workspace_bytes(
        max_tokens: int,
        *,
        hidden: int = 5120,
        top_k: int = 6,
        sub_chunk: int = SUB_CHUNK_TOKENS,
        moe_chunk_tokens: int = 16384,
        max_moe_ws_bytes: int = 832 * 1024 * 1024,
        engram_enabled: bool = True,
        world_size: int = 1,
    ) -> int:
        def _add(cur: int, nbytes: int) -> int:
            return ((cur + 255) & ~255) + int(nbytes)

        T = int(max_tokens)
        H = int(hidden)
        K = int(top_k)
        B = int(sub_chunk)
        mc = min(T, int(moe_chunk_tokens))
        cur = 0
        cur = _add(cur, T * H * 2)  # routed_flat bf16
        cur = _add(cur, T * 4 * H * 2)  # res_all bf16
        cur = _add(cur, T * K * 4)  # ids_all i32
        cur = _add(cur, T * K * 4)  # weights_all f32
        cur = _add(cur, T * 4 * 4)  # ffn_post_all f32
        cur = _add(cur, T * 4 * 4 * 4)  # ffn_comb_all f32
        cur = _add(cur, T * 4 * 4)  # pre_mix_all f32
        cur = _add(cur, T * 4 * 4)  # next_mix_all f32
        cur = _add(cur, T * H)  # a_fp8_all fp8
        cur = _add(cur, T * (H // 32))  # a_sc_all u8
        cur = _add(cur, B * H * 2)  # ffn_norm_tmp bf16
        engram_b = (T * (6144 // max(1, int(world_size))) * 2) if engram_enabled else 0
        work_b = max(engram_b, int(max_moe_ws_bytes))
        if work_b > 0:
            cur = _add(cur, work_b)  # shared_work_buf u8
        if max_moe_ws_bytes > 0:
            cur = _add(cur, mc * H * 2)  # moe_stage_tmp bf16
        return (cur + 4095) & ~4095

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
        runtime: Any = None,
        suffix_runtime: Any = None,
        vocabulary_runtime: Any = None,
        coordinator: Any = None,
    ) -> None:
        total_tokens = int(metadata.positions.numel())
        if total_tokens <= sub_chunk or total_tokens % sub_chunk != 0:
            raise ValueError(
                f"LayerMajorPreparedDecoder requires T > {sub_chunk} and T % {sub_chunk} == 0, got {total_tokens}"
            )
        decoder_start = weights.config.decoder_start
        if decoder_start is None:
            raise ValueError("LayerMajorPreparedDecoder requires a model with decoder_start")
        world_size = int(weights.shard.world_size)
        if world_size not in (1, 2):
            raise ValueError(f"LayerMajorPreparedDecoder supports TP=1 or TP=2, got world_size={world_size}")
        if world_size > 1:
            if runtime is None or coordinator is None:
                raise ValueError("LayerMajorPreparedDecoder TP>1 requires collective runtime and coordinator")
            if not encoder_only and vocabulary_runtime is None:
                raise ValueError("LayerMajorPreparedDecoder TP>1 terminal_prefill requires vocabulary_runtime")
        eff_suffix_runtime = runtime if suffix_runtime is None else suffix_runtime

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
            out_key = ("lm.output_scratch", 1, world_size, device)
            if examples is not None and out_key in examples:
                self.output_scratch = examples[out_key]
            else:
                self.output_scratch = Scratch.allocate(128, 1, world_size, device)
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
        engram_cols = 6144 // world_size
        for index in range(self.decoder_start):
            if weights.layers[index].engram is not None:
                hashes = getattr(tables.inputs[index], "hashes", None)
                if hashes is not None:
                    engram_cols = int(hashes.shape[1]) * 256
                    break
        self.engram_cols = engram_cols
        max_cap = max(int(max_capacity or 65536), total_tokens)
        shared_in = declaration_tensor(examples, f"lm.shared_in.{max_cap}", (max_cap * 6144,), torch.bfloat16, device)
        moe_norm_full = shared_in[: max_cap * 5120].view(max_cap, 5120)
        # Round 4: `PreparedHybridRoutedExperts` only benchmarks `ex_src = source[:<=16384]` (elements [0..83.9M)),
        # so alias `moe_out_full` onto the 100% disjoint slice [83.9M..167.8M) inside `shared_in` -> saves 160 MiB
        # during `session.tune()` (unlocks S=61 with ~1.98M VRAM KV cleanly!).
        moe_chunk_elems = 16384 * 5120
        if shared_in.numel() >= 2 * moe_chunk_elems:
            moe_out_full = shared_in[moe_chunk_elems : 2 * moe_chunk_elems].view(16384, 5120)
        else:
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
        engram_buf = shared_in[: total_tokens * engram_cols].view(total_tokens, engram_cols)

        # Share stateless `sub_layers[0..19]` & `sub_encoder_boundary` across ALL Layer-Major capacities
        # (`8K..64K` prefill & terminal_prefill -> 20 PreparedLayers instead of 320, saving ~3+ GiB VRAM!)
        sub_bundle_key = ("lm.sub_bundle", id(weights), self.sub_chunk, mla_compute_mode, world_size, id(runtime), device)
        if examples is not None and sub_bundle_key in examples:
            self.sub_layers, self.sub_encoder_boundary = examples[sub_bundle_key]
        else:
            sub_layers: list[PreparedLayer] = []
            for index in range(self.decoder_start):
                layer = weights.layers[index]
                hyb_experts = layer.experts.experts
                hyb_experts.runtime.suppress_stage = True
                hyb_experts.runtime.skip_prepare = True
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
                        runtime=runtime,
                        coordinator=coordinator,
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
                    hyb_experts.runtime.skip_prepare = False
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
                runtime=runtime,
                coordinator=coordinator,
                examples=examples,
            )
            self.sub_layers = sub_layers
            self.sub_encoder_boundary = sub_boundary
            if examples is not None:
                examples[sub_bundle_key] = (sub_layers, sub_boundary)

        # Share `full_experts[0..19]` & `full_engram_lookups` between `prefill{T}` and `terminal_prefill{T}`!
        cap_bundle_key = ("lm.cap_bundle", id(weights), total_tokens, world_size, device)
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
                            coordinator=coordinator,
                            name=f"lm.t{total_tokens}.layer{index}.full_engram.readiness",
                        ),
                        world_size=world_size,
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
            suf_bundle_key = (
                "lm.suffix_bundle",
                id(weights),
                mla_compute_mode,
                world_size,
                id(eff_suffix_runtime),
                id(vocabulary_runtime),
                device,
            )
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
                        runtime=eff_suffix_runtime,
                        coordinator=coordinator,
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
                    runtime=vocabulary_runtime,
                    coordinator=coordinator,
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

        T = self.total_tokens
        B = self.sub_chunk
        M = self.num_sub_chunks
        device = tokens.device

        prequant_stage_ok = all(
            bool(getattr(fe, "use_prequant_stage", False))
            and bool(getattr(getattr(fe, "hot", None), "prequantized_input", False))
            for fe in self.full_experts
        )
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
        n_moe_chunks = T // moe_chunk_t
        engram_bytes = (T * self.engram_cols * 2) if self.full_engram_lookups else 0
        work_bytes = max(engram_bytes, max_moe_ws)

        rt = getattr(self.full_experts[0], "runtime", None) if self.full_experts else None
        ws_u8 = getattr(rt, "lm_workspace_u8", None) if rt is not None else None
        elastic_invalidated = False
        if (
            rt is not None
            and rt.config.host_mode == "mailbox"
            and len(getattr(rt, "layer_elastic_weights", ())) > 0
        ):
            from .hybrid_moe import PREFILL_TIMEOUT_NS

            sh_arena = getattr(rt, "shared_arena_u8", None)
            if sh_arena is not None:
                ws_need = self.estimate_workspace_bytes(
                    max_tokens=T,
                    sub_chunk=B,
                    moe_chunk_tokens=moe_chunk_t,
                    max_moe_ws_bytes=max_moe_ws,
                    engram_enabled=bool(self.full_engram_lookups),
                    world_size=self.weights.shard.world_size,
                )
                enc_end = int(getattr(rt, "elastic_layer_end_bytes", {}).get(self.decoder_start - 1, 0))
                used_arena_b = max(int(getattr(rt, "stage_ring_bytes", 0)) + ws_need, enc_end)
                torch.ops.xflare.hybrid_elastic_invalidate_range_sync(
                    rt.mailbox.device_view,
                    rt.dev_seq_state,
                    sh_arena,
                    used_arena_b,
                    PREFILL_TIMEOUT_NS,
                )
            else:
                torch.ops.xflare.hybrid_elastic_invalidate_sync(
                    rt.mailbox.device_view, rt.dev_seq_state, PREFILL_TIMEOUT_NS
                )
            elastic_invalidated = True

        ws_cursor = 0

        def _carve(shape: tuple[int, ...], dtype: torch.dtype, *, zero: bool = False) -> torch.Tensor:
            nonlocal ws_cursor
            elem_b = torch.empty((), dtype=dtype).element_size()
            nbytes = elem_b
            for dim_sz in shape:
                nbytes *= int(dim_sz)
            aligned_cur = (ws_cursor + 255) & ~255
            if ws_u8 is not None and aligned_cur + nbytes <= int(ws_u8.numel()):
                view = ws_u8[aligned_cur : aligned_cur + nbytes].view(dtype).view(shape)
                ws_cursor = aligned_cur + nbytes
                if zero:
                    view.zero_()
                return view
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if zero
                else torch.empty(shape, dtype=dtype, device=device)
            )

        # Round 5 Zero-Churn `embedding -> routed_flat` Aliasing (-640 MiB graph_pool!):
        # Write `embedding` directly into `routed_flat` ([T, 5120] BF16), broadcast into `res_all`,
        # and then reuse `routed_flat` as `routed_chunks[0..n_moe_chunks-1]` across Layers 0..19
        # (100% disjoint lifetimes -> zero separate 640 MiB embedding buffer and zero allocator hole!).
        routed_flat = _carve((T, 5120), torch.bfloat16)
        self.embedding.output = routed_flat
        try:
            embedding = self.embedding(token_ids=tokens, num_rows=metadata.live_counts[:1])
        finally:
            self.embedding.output = None
        if self.vision is not None:
            # Sub-chunk bit-exact vision feature injection in `B=4096` slices so peak temp VRAM
            # stays 160 MiB instead of 2.56 GiB at T=65536 (unlocks +2.4 GiB graph_pool headroom!).
            v = self.vision
            slot = v.feature_slot.long().clamp(0, v.arena.shape[0] - 1)
            tok_all = metadata.token_ids
            idx_all = v.prefill.vision_token_indices[:T].long().clamp(0, v.arena.shape[1] - 1)
            for m in range(M):
                s0, s1 = m * B, (m + 1) * B
                tok_m = tok_all[s0:s1]
                idx_m = idx_all[s0:s1]
                emb_m = embedding[s0:s1]
                val_m = torch.where(
                    (tok_m == v.feature_token)[:, None],
                    v.arena[slot, idx_m],
                    v.sentinels[(tok_m - v.token_base).clamp(0, v.sentinels.shape[0] - 1)],
                )
                emb_m.copy_(torch.where((tok_m >= v.token_base)[:, None], val_m, emb_m))
                del val_m

        res_all = _carve((T, 4, 5120), torch.bfloat16)
        res_all.copy_(embedding[:, None, :].expand(-1, 4, -1))
        if prequant_stage_ok:
            norm_all = None
            routed_chunks = [
                routed_flat[p * moe_chunk_t : (p + 1) * moe_chunk_t]
                for p in range(n_moe_chunks)
            ]
        else:
            norm_all = embedding
            routed_chunks = [
                torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device)
                for _ in range(n_moe_chunks)
            ]
        del embedding

        ids_all = _carve((T, 6), torch.int32)
        weights_all = _carve((T, 6), torch.float32)
        ffn_post_all = _carve((T, 4), torch.float32)
        ffn_comb_all = _carve((T, 4, 4), torch.float32)
        pre_mix_all = _carve((T, 4), torch.float32, zero=True)
        pre_mix_all[:, 0].fill_(1.0)
        next_mix_all = _carve((T, 4), torch.float32)
        if prequant_stage_ok:
            a_fp8_all = _carve((T, 5120), torch.float8_e4m3fn)
            a_sc_all = _carve((T, 160), torch.uint8)
            ffn_norm_tmp = _carve((B, 5120), torch.bfloat16)
        else:
            a_fp8_all = a_sc_all = ffn_norm_tmp = None

        sub_metas = [self._slice_metadata(metadata, m) for m in range(M)]
        sub_indices = [self.sub_window_metadata(sm) for sm in sub_metas]
        selections: list[tuple[Any, Any, Any]] = [
            (torch.full((B, 512), -1, dtype=torch.int32, device=device), None, None) for _ in range(M)
        ]

        has_image_mask = any(layer.has_image_mask for layer in self.sub_layers)
        sub_image_masks = (
            [sm.token_ids >= 129280 for sm in sub_metas] if has_image_mask else [None] * M
        )

        # Pre-allocate `shared_work_buf` (max(768 MiB engram, 792 MiB moe_ws)) and `moe_stage_tmp`
        # (160 MiB) ONCE before the 20-layer loop (carved from `lm_workspace_u8` when shared arena is active!).
        shared_work_buf = _carve((work_bytes,), torch.uint8) if work_bytes > 0 else None
        engram_step_view = (
            shared_work_buf[:engram_bytes].view(torch.bfloat16).view(T, self.engram_cols)
            if engram_bytes > 0 and shared_work_buf is not None
            else None
        )
        moe_shared_scratch = (
            shared_work_buf[:max_moe_ws]
            if max_moe_ws > 0 and shared_work_buf is not None
            else None
        )
        moe_stage_tmp = (
            _carve((moe_chunk_t, 5120), torch.bfloat16)
            if max_moe_ws > 0
            else None
        )

        # ---- Encoder Layers 0..19: Layer-Major Superblock Execution ----
        for index in range(self.decoder_start):
            sub_layer = self.sub_layers[index]

            # Step A: Engram lookup reusing `engram_step_view` inside `shared_work_buf` (zero extra VRAM!)
            if index in self.full_engram_lookups:
                lookup = self.full_engram_lookups[index]
                lookup.output = engram_step_view
                try:
                    engram_full = lookup(res_all, metadata.live_counts[:1])
                finally:
                    lookup.output = None
                eng = sub_layer.engram
                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    local_m = engram_full[s0:s1]
                    if eng.sharded and not getattr(eng, "compact_lookup", False):
                        local_m = torch.index_select(local_m, 1, eng.columns)
                    if getattr(eng, "use_all_gather", False):
                        chunks = [
                            part(eng.slice_exchange_chunk(local_m, begin, end))
                            for (begin, end), part in zip(eng.gather_bounds, eng.gather_parts, strict=True)
                        ]
                        proj_m = eng.project_gathered(chunks)
                        del chunks
                    else:
                        proj_m = eng.projection(local_m)
                        if eng.sharded:
                            proj_m = eng.reduce(proj_m.view(-1, 5120)).view(B, 25600)
                    res_all[s0:s1].copy_(eng.mix(res_all[s0:s1], proj_m, sub_metas[m]))
                    del proj_m
                del engram_full

            if prequant_stage_ok:
                # Step B (Zero-Copy + Eliminated `norm_all`): Attention + direct-write `ffn_hc` +
                # L2-hot MXFP8 quant -> `a_fp8_all` + L2-hot `shared` -> `routed_chunks`!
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
                    _run_mhc_into(
                        sub_layer.ffn_hc,
                        (attn_out_m, res_m, post_m, comb_m),
                        pre_mix=attn_mix_m,
                        pre_out=next_mix_all[s0:s1],
                        out_res=res_all[s0:s1],
                        out_post=ffn_post_all[s0:s1],
                        out_comb=ffn_comb_all[s0:s1],
                        out_norm=ffn_norm_tmp,
                    )
                    router_logits_m = sub_layer.router_projection(ffn_norm_tmp)
                    router_kwargs = (
                        {"num_valid_tokens": sm.live_counts[:1]}
                        if getattr(sub_layer, "has_valid_tokens", False)
                        else {}
                    )
                    route_m = sub_layer.router(router_logits_m, image_mask=sub_image_masks[m], **router_kwargs)
                    ids_all[s0:s1].copy_(route_m.ids)
                    weights_all[s0:s1].copy_(route_m.weights)
                    # Quantize while `ffn_norm_tmp` is hot in L2 cache!
                    torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8(
                        ffn_norm_tmp, a_fp8_all[s0:s1], a_sc_all[s0:s1]
                    )
                    # Compute shared expert while `ffn_norm_tmp` is hot in L2 cache & seed `routed_chunks`!
                    shared_m = sub_layer.shared(ffn_norm_tmp)
                    c_idx = s0 // moe_chunk_t
                    c_off = s0 - c_idx * moe_chunk_t
                    if c_off + B <= moe_chunk_t:
                        routed_chunks[c_idx][c_off : c_off + B].copy_(shared_m)
                    else:
                        rem = moe_chunk_t - c_off
                        routed_chunks[c_idx][c_off:].copy_(shared_m[:rem])
                        routed_chunks[c_idx + 1][: B - rem].copy_(shared_m[rem:])
                    del attn_mix_m, res_m, post_m, comb_m, norm_attn_m, attended_m, attn_out_m
                    del router_logits_m, route_m, shared_m

                # Step C: LAYER-MAJOR Routed MoE directly on pre-quantized `a_fp8_all`, accumulating onto `shared`!
                self.full_experts[index](
                    a_fp8_all,
                    ids_all,
                    weights_all,
                    prequant_a_values=a_fp8_all,
                    prequant_a_scales=a_sc_all,
                    out_chunks=routed_chunks,
                    accumulate_into_chunks=True,
                    shared_scratch_buf=moe_shared_scratch,
                    stage_tmp_buf=moe_stage_tmp,
                    elastic_invalidated=elastic_invalidated,
                )

                # Step D: Pure zero-copy IN-PLACE mHC Post (`bit_diffs=0` verified -> 0 D2D memcpy!)
                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    c_idx = s0 // moe_chunk_t
                    c_off = s0 - c_idx * moe_chunk_t
                    if c_off + B <= moe_chunk_t:
                        mlp_in_m = routed_chunks[c_idx][c_off : c_off + B]
                    else:
                        rem = moe_chunk_t - c_off
                        mlp_in_m = torch.cat(
                            (routed_chunks[c_idx][c_off:], routed_chunks[c_idx + 1][: B - rem]), dim=0
                        )
                    mlp_out_m = sub_layer.mlp_reduce(mlp_in_m)
                    sub_layer.post(
                        mlp_out_m, res_all[s0:s1], ffn_post_all[s0:s1], ffn_comb_all[s0:s1], out=res_all[s0:s1]
                    )
                    del mlp_out_m
            else:
                # Fallback path when `use_prequant_stage` is False (zero-copy Step B/D still active!)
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
                    _run_mhc_into(
                        sub_layer.ffn_hc,
                        (attn_out_m, res_m, post_m, comb_m),
                        pre_mix=attn_mix_m,
                        pre_out=next_mix_all[s0:s1],
                        out_res=res_all[s0:s1],
                        out_post=ffn_post_all[s0:s1],
                        out_comb=ffn_comb_all[s0:s1],
                        out_norm=norm_all[s0:s1],
                    )
                    router_logits_m = sub_layer.router_projection(norm_all[s0:s1])
                    router_kwargs = (
                        {"num_valid_tokens": sm.live_counts[:1]}
                        if getattr(sub_layer, "has_valid_tokens", False)
                        else {}
                    )
                    route_m = sub_layer.router(router_logits_m, image_mask=sub_image_masks[m], **router_kwargs)
                    ids_all[s0:s1].copy_(route_m.ids)
                    weights_all[s0:s1].copy_(route_m.weights)
                    del attn_mix_m, res_m, post_m, comb_m, norm_attn_m, attended_m, attn_out_m
                    del router_logits_m, route_m

                self.full_experts[index](
                    norm_all,
                    ids_all,
                    weights_all,
                    out_chunks=routed_chunks,
                    shared_scratch_buf=moe_shared_scratch,
                    stage_tmp_buf=moe_stage_tmp,
                    elastic_invalidated=elastic_invalidated,
                )

                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    c_idx = s0 // moe_chunk_t
                    c_off = s0 - c_idx * moe_chunk_t
                    if c_off + B <= moe_chunk_t:
                        routed_m = routed_chunks[c_idx][c_off : c_off + B]
                    else:
                        rem = moe_chunk_t - c_off
                        routed_m = torch.cat(
                            (routed_chunks[c_idx][c_off:], routed_chunks[c_idx + 1][: B - rem]), dim=0
                        )
                    if getattr(sub_layer.shared, "supports_residual", False):
                        mlp_out_m = sub_layer.mlp_reduce(sub_layer.shared(norm_all[s0:s1], residual=routed_m))
                    else:
                        shared_m = sub_layer.shared(norm_all[s0:s1])
                        mlp_out_m = sub_layer.mlp_reduce(routed_m + shared_m)
                        del shared_m
                    sub_layer.post(
                        mlp_out_m, res_all[s0:s1], ffn_post_all[s0:s1], ffn_comb_all[s0:s1], out=res_all[s0:s1]
                    )
                    del mlp_out_m

            pre_mix_all, next_mix_all = next_mix_all, pre_mix_all

        del shared_work_buf, engram_step_view, moe_shared_scratch, moe_stage_tmp
        del routed_chunks, routed_flat
        del a_fp8_all, a_sc_all, ffn_norm_tmp
        del norm_all, ids_all, weights_all, ffn_post_all, ffn_comb_all, next_mix_all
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


class FullStackBlockLayerMajorDecoder:
    """Stage 2b Model-Agnostic Full-Stack Block-Residual Layer-Major Prefill Decoder.

    Designed for full-stack hybrid MoE architectures with cross-layer block attention residuals
    (e.g., Inkling-2's 48-layer `ResidualState(blocks, partial)` with `residual_block = 6` + SWA/Global
    FP8 KV + causal short convolutions + DSpark target-tap `auxiliary` output):
    - Shares stateless `sub_layers[0..L-1]` (`tokens = sub_chunk = 4096`) across ALL Layer-Major prefill
      capacities (`8K..64K`), cutting Attention/Projection/CausalConv scratch by up to 16x (`6.5 GiB -> 0.4 GiB`)
      and compiling Triton/FlashInfer prefill kernels only ONCE!
    - Executes each layer's Routed MoE (`full_experts[l]`) ONCE across ALL `T` tokens in Layer-Major order,
      streaming each 32-expert PCIe 5.0 Stage-DMA v9 tile only ONCE per layer (`~9,100 tok/s` at 64K)!
    - Preserves 100% exact causal convolution history, SWA ring staging/retention, paged global FP8 KV,
      6-layer `attn_res` block checkpoints, Vision feature injection, and DSpark target-layer taps.
    """

    @staticmethod
    def estimate_workspace_bytes(
        max_tokens: int,
        hidden: int,
        top_k: int,
        num_layers: int,
        residual_block: int,
        sub_chunk: int,
        num_taps: int = 0,
        num_global_draft: int = 0,
        include_moe_acc: bool = True,
    ) -> int:
        def _add(cur: int, nbytes: int) -> int:
            return ((cur + 255) & ~255) + nbytes

        T = int(max_tokens)
        H = int(hidden)
        K = int(top_k)
        B = int(sub_chunk)
        num_blocks = (int(num_layers) + int(residual_block) - 1) // int(residual_block)
        cur = 0
        cur = _add(cur, T * H * 2)  # partial_all bf16
        cur = _add(cur, num_blocks * T * H * 2)  # blocks_buf bf16
        if num_global_draft > 0:
            cur = _add(cur, int(num_global_draft) * T * H * 4)  # global_mix fp32
        if num_taps > 0:
            cur = _add(cur, B * int(num_taps) * H * 2)  # tail_aux bf16
        cur = _add(cur, T * H * 2)  # attn_all bf16
        cur = _add(cur, T * H * 2)  # mlp_in_all bf16
        cur = _add(cur, T * K * 4)  # ids_all int32
        cur = _add(cur, T * K * 4)  # weights_all fp32
        if include_moe_acc:
            cur = _add(cur, T * H * 4)  # moe_acc_f32 fp32
        return (cur + 4095) & ~4095

    def __init__(
        self,
        weights: Any,
        sub_scratch: Any,
        metadata: Metadata,
        pool: Any,
        *,
        layer_cls: Any,
        logits_cls: Any,
        residual_mix_cls: Any,
        rms_norm_cls: Any,
        embedding_rows_fn: Any,
        session: Any,
        name: str,
        workspace: Any,
        examples: dict[Any, Any] | None = None,
        vision_state: Any = None,
        sample: bool = True,
        sub_chunk: int = SUB_CHUNK_TOKENS,
        max_capacity: int | None = None,
    ) -> None:
        total_tokens = int(metadata.positions.numel())
        if total_tokens <= sub_chunk or total_tokens % sub_chunk != 0:
            raise ValueError(
                f"FullStackBlockLayerMajorDecoder requires T > {sub_chunk} and T % {sub_chunk} == 0, got {total_tokens}"
            )
        if weights.shard.world_size != 1:
            raise ValueError("FullStackBlockLayerMajorDecoder targets single-GPU TP1")

        self.weights = weights
        self.pool = pool
        self.mode = "prefill"
        self.sample = bool(sample)
        self.need_output = self.sample or (weights.draft is not None)
        self.vision_state = vision_state
        self.sub_chunk = int(sub_chunk)
        self.total_tokens = total_tokens
        self.num_sub_chunks = total_tokens // self.sub_chunk
        self._embedding_rows_fn = embedding_rows_fn
        self._hybrid_runtime = (
            getattr(weights.layers[0].experts, "runtime", None) if len(weights.layers) > 0 else None
        )

        text = weights.config.text
        hidden_size = int(text.hidden)
        num_layers = len(weights.layers)
        samples = int(sub_scratch.logits.shape[0])
        device = weights.embedding.device
        blocks = int(metadata.page_table.shape[1])
        examples = {} if examples is None else examples

        self.scratch = sub_scratch
        self.local_logits = sub_scratch.local_logits
        self.first_token = torch.full(
            (1,), weights.rank * weights.embedding.shape[0], dtype=torch.int64, device=device
        )

        self.taps_cfg: tuple[int, ...] = (
            tuple(weights.config.draft.taps) if weights.draft is not None else ()
        )
        self.tap_set: frozenset[int] = frozenset(self.taps_cfg)
        aux_ex_rows = min(total_tokens, self.sub_chunk)
        self.auxiliary = (
            declaration_tensor(
                examples,
                f"fslm.aux_sub.{aux_ex_rows}.{len(self.taps_cfg)}",
                (aux_ex_rows, len(self.taps_cfg), hidden_size),
                torch.bfloat16,
                device,
            )
            if weights.draft is not None
            else None
        )

        sub_meta_key = ("fslm.sub_meta", self.sub_chunk, blocks, device)
        if sub_meta_key in examples:
            sub_meta_tpl = examples[sub_meta_key]
        else:
            sub_meta_tpl = Metadata.allocate(self.sub_chunk, 1, blocks, device)
            examples[sub_meta_key] = sub_meta_tpl

        # Share `embedding_norm`, `sub_layers[0..L-1]`, and `sub_output_mix` across ALL Layer-Major capacities!
        sub_bundle_key = ("fslm.sub_bundle", id(weights.layers), self.sub_chunk, device)
        if sub_bundle_key in examples:
            self.embedding_norm, self.sub_layers, self.sub_output_mix = examples[sub_bundle_key]
        else:
            sub_emb = declaration_tensor(
                examples, f"fslm.sub_emb.{self.sub_chunk}", (self.sub_chunk, hidden_size), torch.bfloat16, device
            )
            sub_emb_out = declaration_tensor(
                examples, f"fslm.sub_emb_out.{self.sub_chunk}", (self.sub_chunk, hidden_size), torch.bfloat16, device
            )
            emb_norm = rms_norm_cls(
                sub_emb,
                weights.embedding_norm,
                sub_emb_out,
                eps=text.eps,
                session=session,
                name="fslm.shared.embedding_norm",
            ).functional(session=session)

            identity_reduce = lambda x: x
            sub_layers = []
            for idx, lw in enumerate(weights.layers):
                hyb_exp = lw.experts
                has_rt = hasattr(hyb_exp, "runtime")
                if has_rt:
                    hyb_exp.runtime.suppress_stage = True
                    hyb_exp.runtime.skip_prepare = True
                try:
                    sl = layer_cls(
                        idx,
                        lw,
                        text,
                        pool,
                        sub_meta_tpl,
                        identity_reduce,
                        torch.float32,
                        mode="prefill",
                        tokens=self.sub_chunk,
                        session=session,
                        workspace=workspace,
                        name=f"fslm.shared.sub.layer{idx}",
                        examples=examples,
                    )
                finally:
                    if has_rt:
                        hyb_exp.runtime.suppress_stage = False
                        hyb_exp.runtime.skip_prepare = False
                sub_layers.append(sl)

            sub_out_mix = residual_mix_cls(
                sub_emb,
                weights.output_query,
                (weights.final_norm,),
                sources=(num_layers + text.residual_block - 1) // text.residual_block + 1,
                eps=text.eps,
                session=session,
                name="fslm.shared.output_mix",
                examples=examples,
            )
            self.embedding_norm = emb_norm
            self.sub_layers = sub_layers
            self.sub_output_mix = sub_out_mix
            examples[sub_bundle_key] = (emb_norm, sub_layers, sub_out_mix)

        # Share full-capacity `full_experts[0..L-1]` between `prefill{T}` and `terminal_prefill{T}`!
        cap_bundle_key = ("fslm.cap_experts", id(weights.layers), total_tokens, device)
        if cap_bundle_key in examples:
            self.full_experts = examples[cap_bundle_key]
        else:
            from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

            full_experts = [
                PreparedSiTUExperts(lw.experts, tokens=total_tokens, top_k=text.experts_per_token)
                for lw in weights.layers
            ]
            self.full_experts = full_experts
            examples[cap_bundle_key] = full_experts

        alpha_dt = (
            weights.draft.alpha.dtype
            if (weights.draft is not None and hasattr(weights.draft, "alpha"))
            else torch.float32
        )
        fused_ops_key = ("fslm.fused_ops", alpha_dt)
        if fused_ops_key in examples:
            self.fused_ops = examples[fused_ops_key]
        else:
            self.fused_ops = PreparedFusedLayerMajorOps(alpha_dtype=alpha_dt)
            examples[fused_ops_key] = self.fused_ops

        if self.sample:
            self.logits = logits_cls(
                weights.head,
                text,
                weights.rank,
                tokens=samples,
                session=session,
                name=name + ".logits",
                examples=examples,
            )
            self.head = SimpleNamespace(gather=SimpleNamespace(runtime=None))
        else:
            self.logits = None
            self.head = None
        register_finalizer(session, self.release_outputs)

    def release_outputs(self) -> None:
        self.scratch = self.local_logits = self.auxiliary = None

    def __call__(self, metadata: Metadata):
        w = self.weights
        t = w.config.text
        B = self.sub_chunk
        M = self.num_sub_chunks
        T = self.total_tokens
        H = int(t.hidden)
        K = int(t.experts_per_token)
        res_blk = int(t.residual_block)
        device = metadata.positions.device
        rt = self._hybrid_runtime
        ws_u8 = getattr(rt, "lm_workspace_u8", None) if rt is not None else None
        if (
            rt is not None
            and rt.config.host_mode == "mailbox"
            and len(getattr(rt, "layer_elastic_weights", ())) > 0
        ):
            from .hybrid_moe import PREFILL_TIMEOUT_NS

            sh_arena = getattr(rt, "shared_arena_u8", None)
            if sh_arena is not None:
                n_g_draft = (
                    sum(1 for i in range(int(w.config.draft.layers)) if i not in w.config.draft.local_layers)
                    if (
                        w.draft is not None
                        and self.need_output
                        and hasattr(w.draft, "alpha")
                        and hasattr(w.config.draft, "local_layers")
                    )
                    else 0
                )
                ws_need = self.estimate_workspace_bytes(
                    max_tokens=T,
                    hidden=H,
                    top_k=K,
                    num_layers=len(self.sub_layers),
                    residual_block=res_blk,
                    sub_chunk=B,
                    num_taps=len(self.taps_cfg) if (w.draft is not None and self.need_output) else 0,
                    num_global_draft=n_g_draft,
                    include_moe_acc=(ws_u8 is not None),
                )
                used_arena_b = int(getattr(rt, "stage_ring_bytes", 0)) + ws_need
                torch.ops.xflare.hybrid_elastic_invalidate_range_sync(
                    rt.mailbox.device_view,
                    rt.dev_seq_state,
                    sh_arena,
                    used_arena_b,
                    PREFILL_TIMEOUT_NS,
                )
            else:
                torch.ops.xflare.hybrid_elastic_invalidate_sync(
                    rt.mailbox.device_view, rt.dev_seq_state, PREFILL_TIMEOUT_NS
                )

        ws_cursor = 0

        def _carve(shape: tuple[int, ...], dtype: torch.dtype, *, zero: bool = False) -> torch.Tensor:
            nonlocal ws_cursor
            elem_b = torch.empty((), dtype=dtype).element_size()
            nbytes = elem_b
            for dim_sz in shape:
                nbytes *= int(dim_sz)
            aligned_cur = (ws_cursor + 255) & ~255
            if ws_u8 is not None and aligned_cur + nbytes <= int(ws_u8.numel()):
                view = ws_u8[aligned_cur : aligned_cur + nbytes].view(dtype).view(shape)
                ws_cursor = aligned_cur + nbytes
                if zero:
                    view.zero_()
                return view
            return (
                torch.zeros(shape, dtype=dtype, device=device)
                if zero
                else torch.empty(shape, dtype=dtype, device=device)
            )

        # Pre-slice per-subchunk `Metadata` views once per forward (~20 us)
        sub_metas: list[Metadata] = []
        zero_1 = torch.zeros_like(metadata.lengths)
        for s in range(M):
            s0 = s * B
            s1 = s0 + B
            sub_len = (metadata.lengths - s0).clamp(0, B).to(metadata.lengths.dtype)
            sub_starts = torch.where(sub_len > 0, metadata.starts + s0, metadata.starts)
            sub_live = sub_len.to(metadata.live_counts.dtype)
            sub_qsl = torch.cat((zero_1, sub_len)).to(metadata.query_start_loc.dtype)
            sub_metas.append(
                replace(
                    metadata,
                    token_ids=metadata.token_ids[s0:s1],
                    positions=metadata.positions[s0:s1],
                    requests=metadata.requests[s0:s1],
                    starts=sub_starts,
                    lengths=sub_len,
                    live_counts=sub_live,
                    query_start_loc=sub_qsl,
                    token_page_table=metadata.token_page_table[s0:s1],
                    max_query_tokens=B,
                )
            )

        # 1. Sub-chunked Embedding + RMSNorm + optional Vision Feature Injection
        partial_all = _carve((T, H), torch.bfloat16)
        for s in range(M):
            s0, s1 = s * B, (s + 1) * B
            emb_s = self._embedding_rows_fn(w.embedding, metadata.token_ids[s0:s1], self.first_token)
            partial_all[s0:s1].copy_(self.embedding_norm(emb_s))
            del emb_s
        if self.vision_state is not None:
            self.vision_state.inject(metadata, partial_all)
        partial_all.masked_fill_((metadata.positions < 0)[:, None], 0)

        num_blocks = (len(self.sub_layers) + res_blk - 1) // res_blk
        blocks_buf = _carve((num_blocks, T, H), torch.bfloat16)
        blocks_all: list[torch.Tensor] = []
        tap_map: dict[int, int] = {
            layer_idx: slot
            for slot, layer_idx in enumerate(self.taps_cfg)
            if layer_idx < len(self.sub_layers)
        }
        want_aux = bool(w.draft is not None and self.need_output and len(self.taps_cfg) > 0)
        compact_aux = bool(
            want_aux
            and hasattr(w.draft, "alpha")
            and hasattr(w.config.draft, "local_layers")
            and hasattr(w.config.draft, "window")
            and int(w.config.draft.window) <= B
        )
        global_stage_ids: tuple[int, ...] = ()
        global_mix: torch.Tensor | None = None
        tail_aux: torch.Tensor | None = None
        tail_idx: torch.Tensor | None = None
        aux_buf: torch.Tensor | None = None
        if compact_aux:
            global_stage_ids = tuple(
                i for i in range(int(w.config.draft.layers)) if i not in w.config.draft.local_layers
            )
            global_mix = _carve((len(global_stage_ids), T, H), torch.float32, zero=True)
            tail_aux = _carve((B, len(self.taps_cfg), H), torch.bfloat16)
            tail_start = (metadata.lengths[0].long() - B).clamp(min=0)
            tail_idx = (tail_start + torch.arange(B, device=device, dtype=torch.long)).clamp(0, T - 1)
        elif want_aux:
            aux_buf = torch.empty((T, len(self.taps_cfg), H), dtype=torch.bfloat16, device=device)

        # Reusable per-layer full-token buffers (shared across all 48 layers!)
        attn_all = _carve((T, H), torch.bfloat16)
        mlp_in_all = _carve((T, H), torch.bfloat16)
        ids_all = _carve((T, K), torch.int32)
        weights_all = _carve((T, K), torch.float32)
        moe_acc_f32 = _carve((T, H), torch.float32) if ws_u8 is not None else None

        # 2. Layer-Major loop across all 48 layers
        for idx, sub_layer in enumerate(self.sub_layers):
            is_blk_start = (idx % res_blk) == 0
            if idx in tap_map:
                slot = tap_map[idx]
                if compact_aux and tail_aux is not None and tail_idx is not None and global_mix is not None:
                    tail_aux[:, slot].copy_(partial_all.index_select(0, tail_idx))
                    if global_stage_ids:
                        self.fused_ops.accum_global_mix(
                            partial_all, global_mix, w.draft.alpha, global_stage_ids, slot
                        )
                elif aux_buf is not None:
                    aux_buf[:, slot].copy_(partial_all)

            # Overlap Phase-A Attention (~225 ms) with PCIe 5.0 H2D Stage-DMA Ring prefetch (`Tiles 0..4` / `0..2`)
            # + background 8-NUMA CPU repacking & NVMe cold-tail lookahead for remaining tiles!
            fe_layer = self.full_experts[idx]
            has_ring_pref = hasattr(fe_layer, "launch_stage_ring_prefetch")
            prefetched_n = fe_layer.launch_stage_ring_prefetch() if has_ring_pref else 0

            # Phase A (4K sub-chunks): ResidualMix -> Attention -> CausalConv(+commit) -> MLPMix -> Router
            for s in range(M):
                s0, s1 = s * B, (s + 1) * B
                sm = sub_metas[s]
                if sub_layer.input_mix is None:
                    streams = tuple(norm(partial_all[s0:s1]) for norm in sub_layer.input_norms)
                else:
                    src_tuple = tuple(b[s0:s1].contiguous() for b in blocks_all) + (partial_all[s0:s1],)
                    streams = sub_layer.input_mix(src_tuple)
                _, attn_part, _ = sub_layer.attention.attend(streams, sm)
                attn_raw = attn_part.to(torch.bfloat16)
                del streams, attn_part
                attn_s, attn_prev = sub_layer.attention_convolution(attn_raw, sm, out=attn_all[s0:s1])
                sub_layer.attention_convolution.commit(attn_prev, attn_raw, sm)
                del attn_prev, attn_raw

                base_srcs = tuple(b[s0:s1] for b in blocks_all) + (partial_all[s0:s1],)
                if is_blk_start:
                    mlp_in_s = sub_layer.mlp_mix((*base_srcs, attn_s))[0]
                else:
                    mlp_in_s = sub_layer.mlp_mix(base_srcs, addend=attn_s)[0]
                del attn_s, base_srcs
                mlp_in_all[s0:s1].copy_(mlp_in_s)
                rtr_w = getattr(getattr(sub_layer, "weights", None), "router", None)
                if rtr_w is not None and rtr_w.dtype == torch.float32:
                    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        rtr_logits = torch.nn.functional.linear(mlp_in_s.float(), rtr_w)
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                else:
                    rtr_logits = sub_layer.router_projection(mlp_in_s.float())
                routes_s = sub_layer.router(
                    rtr_logits,
                    num_valid_tokens=sm.live_counts[:1],
                )
                ids_all[s0:s1].copy_(routes_s.ids)
                weights_all[s0:s1].copy_(routes_s.weights)
                del mlp_in_s, rtr_logits, routes_s

            # Phase B (FULL T tokens): ONE single PCIe 5.0 Stage-DMA Ring pass across all T tokens!
            # Reuse `mlp_in_all` in-place for the MoE output after `first_quant(mlp_in_all)` finishes (saves 1.0 GiB at 64K!).
            if has_ring_pref:
                expert_full = fe_layer(
                    mlp_in_all,
                    ids_all,
                    weights_all,
                    out_chunks=[mlp_in_all],
                    accumulate_into_chunks=False,
                    prefetched_tiles=prefetched_n,
                    acc_f32_buf=moe_acc_f32,
                )
            else:
                expert_full = fe_layer(
                    mlp_in_all, ids_all, weights_all, out_chunks=[mlp_in_all], accumulate_into_chunks=False
                )

            # Phase C (4K sub-chunks): MLP CausalConv(+commit) + fused bit-exact FP32->BF16 ResidualState update
            if is_blk_start:
                blk_slot = len(blocks_all)
                blocks_buf[blk_slot].copy_(partial_all)
                blocks_all.append(blocks_buf[blk_slot])
                for s in range(M):
                    s0, s1 = s * B, (s + 1) * B
                    sm = sub_metas[s]
                    mlp_raw = expert_full[s0:s1]
                    mlp_s, mlp_prev = sub_layer.mlp_convolution(mlp_raw, sm)
                    sub_layer.mlp_convolution.commit(mlp_prev, mlp_raw, sm)
                    self.fused_ops.add2_bf16(partial_all[s0:s1], attn_all[s0:s1], mlp_s.contiguous())
                    del mlp_s, mlp_prev
            else:
                for s in range(M):
                    s0, s1 = s * B, (s + 1) * B
                    sm = sub_metas[s]
                    mlp_raw = expert_full[s0:s1]
                    mlp_s, mlp_prev = sub_layer.mlp_convolution(mlp_raw, sm)
                    sub_layer.mlp_convolution.commit(mlp_prev, mlp_raw, sm)
                    self.fused_ops.add3_bf16_inplace(partial_all[s0:s1], attn_all[s0:s1], mlp_s.contiguous())
                    del mlp_s, mlp_prev
            del expert_full

        del attn_all, ids_all, weights_all, moe_acc_f32
        if not self.need_output:
            del mlp_in_all, blocks_all, blocks_buf, partial_all, sub_metas, aux_buf, global_mix, tail_aux, tail_idx
            return None, None, None, ()

        if compact_aux and tail_aux is not None and tail_idx is not None and global_mix is not None:
            norm_all = mlp_in_all
            for s in range(M):
                s0, s1 = s * B, (s + 1) * B
                srcs_s = tuple(b[s0:s1].contiguous() for b in blocks_all) + (partial_all[s0:s1],)
                norm_all[s0:s1].copy_(self.sub_output_mix(srcs_s)[0])
                del srcs_s
            del blocks_all, blocks_buf, partial_all, sub_metas
            tail_aux[:, -1].copy_(norm_all.index_select(0, tail_idx))
            if global_stage_ids:
                self.fused_ops.accum_global_mix(
                    norm_all, global_mix, w.draft.alpha, global_stage_ids, -1
                )
            compact_ret = (tail_aux, tail_idx, global_mix, global_stage_ids)
            if not self.sample:
                del norm_all
                return None, None, compact_ret, ()
            sampled_hidden = norm_all[metadata.sample_indices].contiguous()
            del norm_all
            logits = self.logits(sampled_hidden)[:, : t.valid_vocabulary].contiguous()
            return sampled_hidden, logits, compact_ret, ()

        if aux_buf is not None:
            del mlp_in_all
            for s in range(M):
                s0, s1 = s * B, (s + 1) * B
                srcs_s = tuple(b[s0:s1].contiguous() for b in blocks_all) + (partial_all[s0:s1],)
                aux_buf[s0:s1, -1].copy_(self.sub_output_mix(srcs_s)[0])
                del srcs_s
            del blocks_all, blocks_buf, partial_all, sub_metas
            if not self.sample:
                return None, None, aux_buf, ()
            sampled_hidden = aux_buf[metadata.sample_indices, -1].contiguous()
            logits = self.logits(sampled_hidden)[:, : t.valid_vocabulary].contiguous()
            return sampled_hidden, logits, aux_buf, ()

        # Draft-disabled path: reuse `mlp_in_all` as `normalized` `[T, H]` output buffer
        norm_all = mlp_in_all
        for s in range(M):
            s0, s1 = s * B, (s + 1) * B
            srcs_s = tuple(b[s0:s1] for b in blocks_all) + (partial_all[s0:s1],)
            norm_all[s0:s1].copy_(self.sub_output_mix(srcs_s)[0])
        del blocks_all, blocks_buf, partial_all, sub_metas

        if not self.sample:
            del norm_all
            return None, None, None, ()

        sampled_hidden = norm_all[metadata.sample_indices]
        logits = self.logits(sampled_hidden)[:, : t.valid_vocabulary].contiguous()
        del norm_all
        return sampled_hidden, logits, None, ()
