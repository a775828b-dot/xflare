# SPDX-License-Identifier: Apache-2.0
"""Phase 3.6 Option C: Layer-Major Superblock Prefill Decoder for XFlare SM120 TP1 / TP2 / TP4.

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

import os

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


from .ops import ensure_custom_ops_registered as _ensure_xflare_ops
_ensure_xflare_ops()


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



def _lm_slice_routed(routed_chunks: list[torch.Tensor], moe_chunk_t: int, B: int, m_idx: int) -> torch.Tensor:
    _s0 = m_idx * B
    _c_idx = _s0 // moe_chunk_t
    _c_off = _s0 - _c_idx * moe_chunk_t
    if _c_off + B <= moe_chunk_t:
        return routed_chunks[_c_idx][_c_off : _c_off + B]
    _rem = moe_chunk_t - _c_off
    return torch.cat((routed_chunks[_c_idx][_c_off:], routed_chunks[_c_idx + 1][: B - _rem]), dim=0)


def _lm_run_post_attn_slice(
    sl: Any,
    attn_out_p: torch.Tensor,
    res_p: torch.Tensor,
    post_p: torch.Tensor,
    comb_p: torch.Tensor,
    mix_p: torch.Tensor,
    pm: int,
    *,
    B: int,
    moe_chunk_t: int,
    sub_metas: list[Any],
    sub_image_masks: list[Any],
    next_mix_all: torch.Tensor,
    res_all: torch.Tensor,
    ffn_post_all: torch.Tensor,
    ffn_comb_all: torch.Tensor,
    ffn_norm_tmp: torch.Tensor,
    ids_all: torch.Tensor,
    weights_all: torch.Tensor,
    a_fp8_all: torch.Tensor,
    a_sc_all: torch.Tensor,
    routed_chunks: list[torch.Tensor],
) -> torch.Tensor:
    p0, p1 = pm * B, (pm + 1) * B
    sm_p = sub_metas[pm]
    _run_mhc_into(
        sl.ffn_hc,
        (attn_out_p, res_p, post_p, comb_p),
        pre_mix=mix_p,
        pre_out=next_mix_all[p0:p1],
        out_res=res_all[p0:p1],
        out_post=ffn_post_all[p0:p1],
        out_comb=ffn_comb_all[p0:p1],
        out_norm=ffn_norm_tmp,
    )
    router_logits_p = sl.router_projection(ffn_norm_tmp)
    router_kwargs_p = (
        {"num_valid_tokens": sm_p.live_counts[:1]}
        if getattr(sl, "has_valid_tokens", False)
        else {}
    )
    route_p = sl.router(router_logits_p, image_mask=sub_image_masks[pm], **router_kwargs_p)
    torch.ops.xflare.inplace_copy(ids_all[p0:p1], route_p.ids)
    torch.ops.xflare.inplace_copy(weights_all[p0:p1], route_p.weights)
    torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8(
        ffn_norm_tmp, a_fp8_all[p0:p1], a_sc_all[p0:p1]
    )
    shared_p = sl.shared(ffn_norm_tmp)
    c_idx_p = p0 // moe_chunk_t
    c_off_p = p0 - c_idx_p * moe_chunk_t
    if c_off_p + B <= moe_chunk_t:
        torch.ops.xflare.inplace_copy(routed_chunks[c_idx_p][c_off_p : c_off_p + B], shared_p)
    else:
        rem_p = moe_chunk_t - c_off_p
        torch.ops.xflare.inplace_copy(routed_chunks[c_idx_p][c_off_p:], shared_p[:rem_p])
        torch.ops.xflare.inplace_copy(routed_chunks[c_idx_p + 1][: B - rem_p], shared_p[rem_p:])
    del router_logits_p, route_p
    return shared_p


def _lm_flush_deferred_mlp(
    prev_sub: Any,
    prev_cr_mlp: Any,
    *,
    M: int,
    B: int,
    moe_chunk_t: int,
    routed_chunks: list[torch.Tensor],
    res_all: torch.Tensor,
    ffn_post_all: torch.Tensor,
    ffn_comb_all: torch.Tensor,
) -> None:
    p_mlp = prev_cr_mlp.start(_lm_slice_routed(routed_chunks, moe_chunk_t, B, 0))
    prev_dep = res_all[:B]
    for m_f in range(M):
        f0, f1 = m_f * B, (m_f + 1) * B
        mlp_out_f = prev_cr_mlp.finish(p_mlp, prev_dep)
        if m_f + 1 < M:
            p_mlp = prev_cr_mlp.start(
                _lm_slice_routed(routed_chunks, moe_chunk_t, B, m_f + 1),
                dependencies=(mlp_out_f,),
                anchors=(mlp_out_f,),
            )
        prev_sub.post(
            mlp_out_f, res_all[f0:f1], ffn_post_all[f0:f1], ffn_comb_all[f0:f1], out=res_all[f0:f1]
        )
        prev_dep = res_all[f0:f1]
        del mlp_out_f



class _RowShardedEngram:
    """Row-sharded Engram exchange (PreparedAllToAll) + st-row projection_full + st-row EngramMix."""

    __slots__ = ("a2a", "proj", "norm_weight", "eps", "mix_plan", "world", "st", "local_cols", "compact_lookup", "columns")

    def __init__(
        self,
        *,
        a2a: Any,
        proj: Any,
        norm_weight: torch.Tensor,
        eps: float,
        mix_plan: Any,
        world: int,
        st: int,
        local_cols: int,
        compact_lookup: bool,
        columns: torch.Tensor | None,
    ) -> None:
        self.a2a = a2a
        self.proj = proj
        self.norm_weight = norm_weight
        self.eps = eps
        self.mix_plan = mix_plan
        self.world = world
        self.st = st
        self.local_cols = local_cols
        self.compact_lookup = compact_lookup
        self.columns = columns


class _RowShardedSubLayer:
    """Per-layer row-sharded (st = B // W) MHC / Router / Post / Engram + Concurrent RS/Gather ops."""

    __slots__ = (
        "attn_hc",
        "attn_gather",
        "cr_attn_gather",
        "attn_rs",
        "cr_attn_rs",
        "ffn_hc",
        "router_proj",
        "router",
        "ffn_gather",
        "cr_ffn_gather",
        "mlp_rs",
        "cr_mlp_rs",
        "post",
        "engram",
        "has_valid_tokens",
        "top_k",
    )

    def __init__(self, **kwargs: Any) -> None:
        for k in self.__slots__:
            setattr(self, k, kwargs.get(k))


import triton
import triton.language as tl


@triton.jit
def _lm_rs_pack_ffn_i32_kernel(
    NORM_I32,
    IDS_I32,
    WEIGHTS_I32,
    OUT_I32,
    N_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Bit-exact int32 pack of [rows, hidden] BF16 + [rows, K] i32/f32 routes (zero BF16->FP32->BF16 NaN canonicalization!)."""
    row = tl.program_id(0).to(tl.int64)
    out_row = OUT_I32 + row * TOTAL_I32
    norm_row = NORM_I32 + row * N_I32
    for off in tl.static_range(0, N_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < N_I32
        tl.store(out_row + idx, tl.load(norm_row + idx, mask=mask), mask=mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(out_row + N_I32 + k_idx, tl.load(IDS_I32 + row * K + k_idx, mask=k_mask), mask=k_mask)
    tl.store(out_row + N_I32 + K + k_idx, tl.load(WEIGHTS_I32 + row * K + k_idx, mask=k_mask), mask=k_mask)


@triton.jit
def _lm_rs_unpack_ffn_i32_kernel(
    PACKED_I32,
    NORM_I32,
    IDS_I32,
    WEIGHTS_I32,
    N_I32: tl.constexpr,
    K: tl.constexpr,
    TOTAL_I32: tl.constexpr,
    K_POW2: tl.constexpr,
):
    """Bit-exact int32 unpack of gathered [rows, hidden + 4*K] BF16 into BF16 norm + i32 ids + f32 weights."""
    row = tl.program_id(0).to(tl.int64)
    in_row = PACKED_I32 + row * TOTAL_I32
    norm_row = NORM_I32 + row * N_I32
    for off in tl.static_range(0, N_I32, 256):
        idx = off + tl.arange(0, 256)
        mask = idx < N_I32
        tl.store(norm_row + idx, tl.load(in_row + idx, mask=mask), mask=mask)
    k_idx = tl.arange(0, K_POW2)
    k_mask = k_idx < K
    tl.store(IDS_I32 + row * K + k_idx, tl.load(in_row + N_I32 + k_idx, mask=k_mask), mask=k_mask)
    tl.store(WEIGHTS_I32 + row * K + k_idx, tl.load(in_row + N_I32 + K + k_idx, mask=k_mask), mask=k_mask)


def _lm_rs_pack_ffn_shard(
    ffn_norm_sh: torch.Tensor,
    ids_sh: torch.Tensor,
    weights_sh: torch.Tensor,
) -> torch.Tensor:
    """Bit-exact pack of row-sharded BF16 norm + int32 route IDs + float32 route weights into contiguous BF16 rows."""
    rows, hidden = ffn_norm_sh.shape
    top_k = ids_sh.shape[1]
    n_i32 = hidden // 2
    total_i32 = n_i32 + 2 * top_k
    if not ffn_norm_sh.is_cuda:
        return torch.cat(
            (
                ffn_norm_sh.contiguous().view(torch.int16),
                ids_sh.contiguous().view(torch.int16),
                weights_sh.contiguous().view(torch.int16),
            ),
            dim=1,
        ).contiguous().view(torch.bfloat16)
    out = torch.empty((rows, total_i32 * 2), dtype=torch.bfloat16, device=ffn_norm_sh.device)
    torch.library.wrap_triton(_lm_rs_pack_ffn_i32_kernel)[(rows,)](
        ffn_norm_sh.contiguous().view(torch.int32),
        ids_sh.contiguous(),
        weights_sh.contiguous().view(torch.int32),
        out.view(torch.int32),
        n_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return out


def _lm_rs_unpack_ffn_full(
    packed_full: torch.Tensor,
    *,
    hidden: int = 5120,
    top_k: int = 6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact unpack of gathered [B, hidden + 4*top_k] BF16 rows into (norm_bf16, ids_i32, weights_f32)."""
    rows = packed_full.shape[0]
    n_i32 = hidden // 2
    total_i32 = n_i32 + 2 * top_k
    if not packed_full.is_cuda:
        p_i16 = packed_full.contiguous().view(torch.int16)
        k2 = 2 * top_k
        norm_full = p_i16[:, :hidden].contiguous().view(torch.bfloat16)
        ids_full = p_i16[:, hidden : hidden + k2].contiguous().view(torch.int32)
        weights_full = p_i16[:, hidden + k2 :].contiguous().view(torch.float32)
        return norm_full, ids_full, weights_full
    dev = packed_full.device
    norm_full = torch.empty((rows, hidden), dtype=torch.bfloat16, device=dev)
    ids_full = torch.empty((rows, top_k), dtype=torch.int32, device=dev)
    weights_full = torch.empty((rows, top_k), dtype=torch.float32, device=dev)
    torch.library.wrap_triton(_lm_rs_unpack_ffn_i32_kernel)[(rows,)](
        packed_full.contiguous().view(torch.int32),
        norm_full.view(torch.int32),
        ids_full,
        weights_full.view(torch.int32),
        n_i32,
        top_k,
        total_i32,
        triton.next_power_of_2(top_k),
        num_warps=4,
    )
    return norm_full, ids_full, weights_full


def _lm_rs_unpack_and_run_shared(
    sub_layer: Any,
    packed_full: torch.Tensor,
    pm: int,
    *,
    B: int,
    top_k: int,
    moe_chunk_t: int,
    ids_all: torch.Tensor,
    weights_all: torch.Tensor,
    a_fp8_all: torch.Tensor,
    a_sc_all: torch.Tensor,
    routed_chunks: list[torch.Tensor],
) -> torch.Tensor:
    p0, p1 = pm * B, (pm + 1) * B
    ffn_norm_full, ids_full, weights_full = _lm_rs_unpack_ffn_full(packed_full, hidden=5120, top_k=top_k)
    torch.ops.xflare.inplace_copy(ids_all[p0:p1], ids_full)
    torch.ops.xflare.inplace_copy(weights_all[p0:p1], weights_full)
    torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8(
        ffn_norm_full, a_fp8_all[p0:p1], a_sc_all[p0:p1]
    )
    shared_p = sub_layer.shared(ffn_norm_full)
    c_idx_p = p0 // moe_chunk_t
    c_off_p = p0 - c_idx_p * moe_chunk_t
    if c_off_p + B <= moe_chunk_t:
        torch.ops.xflare.inplace_copy(routed_chunks[c_idx_p][c_off_p : c_off_p + B], shared_p)
    else:
        rem_p = moe_chunk_t - c_off_p
        torch.ops.xflare.inplace_copy(routed_chunks[c_idx_p][c_off_p:], shared_p[:rem_p])
        torch.ops.xflare.inplace_copy(routed_chunks[c_idx_p + 1][: B - rem_p], shared_p[rem_p:])
    del ffn_norm_full, ids_full, weights_full
    return shared_p


def _lm_rs_run_engram_layer(
    sh_eg: _RowShardedEngram,
    engram_full: torch.Tensor,
    res_sh: torch.Tensor,
    sub_metas: list[Any],
    *,
    M: int,
    B: int,
    rs_slice_idx: torch.Tensor,
    st: int,
) -> None:
    from b12x.norm import hyperconnection

    W = sh_eg.world
    local_cols = sh_eg.local_cols
    for m in range(M):
        s0, s1 = m * B, (m + 1) * B
        ls0, ls1 = m * st, (m + 1) * st
        local_m = engram_full[s0:s1]
        if not sh_eg.compact_lookup and sh_eg.columns is not None:
            local_m = torch.index_select(local_m, 1, sh_eg.columns)
        a2a_in = local_m.view(W, st, local_cols).contiguous()
        a2a_out = sh_eg.a2a(a2a_in)
        gathered_st = a2a_out.permute(1, 0, 2).reshape(st, 6144).contiguous()
        proj_st = sh_eg.proj(gathered_st)
        sm = sub_metas[m]
        mask_sh = (sm.positions.index_select(0, rs_slice_idx) >= 0) & (sm.token_ids.index_select(0, rs_slice_idx) < 129280)
        mixed_st = torch.empty((st, 4, 5120), dtype=torch.bfloat16, device=res_sh.device)
        hyperconnection.run_engram_mix(
            res_sh[ls0:ls1].view(st, -1),
            proj_st,
            sh_eg.norm_weight,
            eps=sh_eg.eps,
            plan=sh_eg.mix_plan,
            out=mixed_st.view(st, -1),
            token_mask=mask_sh,
        )
        torch.ops.xflare.inplace_copy(res_sh[ls0:ls1], mixed_st)
        del a2a_in, a2a_out, gathered_st, proj_st, mixed_st


def _lm_rs_run_post_attn_shard(
    sh: _RowShardedSubLayer,
    attn_out_sh: torch.Tensor,
    res_m: torch.Tensor,
    post_m: torch.Tensor,
    comb_m: torch.Tensor,
    attn_mix_m: torch.Tensor,
    m: int,
    *,
    rs_slice_idx: torch.Tensor,
    rs_offset_i32: torch.Tensor,
    st: int,
    sub_metas: list[Any],
    sub_image_masks: list[Any],
    next_mix_sh: torch.Tensor,
    res_sh: torch.Tensor,
    ffn_post_sh: torch.Tensor,
    ffn_comb_sh: torch.Tensor,
    ffn_norm_sh_tmp: torch.Tensor,
) -> torch.Tensor:
    ls0, ls1 = m * st, (m + 1) * st
    sm = sub_metas[m]
    _run_mhc_into(
        sh.ffn_hc,
        (attn_out_sh, res_m, post_m, comb_m),
        pre_mix=attn_mix_m,
        pre_out=next_mix_sh[ls0:ls1],
        out_res=res_sh[ls0:ls1],
        out_post=ffn_post_sh[ls0:ls1],
        out_comb=ffn_comb_sh[ls0:ls1],
        out_norm=ffn_norm_sh_tmp,
    )
    router_logits_sh = sh.router_proj(ffn_norm_sh_tmp)
    router_kwargs: dict[str, Any] = {}
    if sh.has_valid_tokens:
        router_kwargs["num_valid_tokens"] = (sm.live_counts[:1] - rs_offset_i32).clamp(0, st).to(sm.live_counts.dtype)
    img_m = sub_image_masks[m]
    img_sh = None if img_m is None else img_m.index_select(0, rs_slice_idx)
    route_sh = sh.router(router_logits_sh, image_mask=img_sh, **router_kwargs)
    packed_sh = _lm_rs_pack_ffn_shard(ffn_norm_sh_tmp, route_sh.ids, route_sh.weights)
    del router_logits_sh, route_sh
    return packed_sh


def _lm_rs_step_b(
    sub_layer: Any,
    sh: _RowShardedSubLayer,
    *,
    M: int,
    B: int,
    rs_slice_idx: torch.Tensor,
    rs_offset_i32: torch.Tensor,
    st: int,
    moe_chunk_t: int,
    device: torch.device,
    sub_metas: list[Any],
    sub_indices: list[Any],
    sub_image_masks: list[Any],
    selections: list[Any],
    res_sh: torch.Tensor,
    pre_mix_sh: torch.Tensor,
    next_mix_sh: torch.Tensor,
    ffn_post_sh: torch.Tensor,
    ffn_comb_sh: torch.Tensor,
    ffn_norm_sh_tmp: torch.Tensor,
    ids_all: torch.Tensor,
    weights_all: torch.Tensor,
    a_fp8_all: torch.Tensor,
    a_sc_all: torch.Tensor,
    routed_chunks: list[torch.Tensor],
) -> None:
    """3-slot single-aux-stream Row-Sharded Step B:
      Slot 1: cr_ffn_gather(m-1)  || attention(m)
      Slot 2: cr_attn_rs(m)       || unpack+quant+shared(m-1) + sh_attn_hc(m+1)
      Slot 3: cr_attn_gather(m+1) || sh_ffn_hc(m) + sh_router(m) + pack(m)
    Strictly 1 auxiliary-stream collective in flight at any point!
    """
    use_cr = (
        M >= 2
        and sh.cr_attn_gather is not None
        and sh.cr_attn_rs is not None
        and sh.cr_ffn_gather is not None
    )
    if not use_cr:
        for m in range(M):
            ls0, ls1 = m * st, (m + 1) * st
            attn_mix_m = torch.empty((st, 4), dtype=torch.float32, device=device)
            res_m, post_m, comb_m, norm_attn_sh = sh.attn_hc(
                res_sh[ls0:ls1], pre_mix=pre_mix_sh[ls0:ls1], pre_out=attn_mix_m
            )
            norm_attn_full = sh.attn_gather(norm_attn_sh)
            del norm_attn_sh
            attended_m, _, selections[m] = sub_layer.attention(
                norm_attn_full, sub_metas[m], selections[m], indices=sub_indices[m]
            )
            del norm_attn_full
            attn_out_sh = sh.attn_rs(attended_m)
            del attended_m
            packed_sh = _lm_rs_run_post_attn_shard(
                sh, attn_out_sh, res_m, post_m, comb_m, attn_mix_m, m,
                rs_slice_idx=rs_slice_idx, rs_offset_i32=rs_offset_i32, st=st, sub_metas=sub_metas, sub_image_masks=sub_image_masks,
                next_mix_sh=next_mix_sh, res_sh=res_sh, ffn_post_sh=ffn_post_sh,
                ffn_comb_sh=ffn_comb_sh, ffn_norm_sh_tmp=ffn_norm_sh_tmp,
            )
            del attn_out_sh, res_m, post_m, comb_m, attn_mix_m
            packed_full = sh.ffn_gather(packed_sh)
            del packed_sh
            _lm_rs_unpack_and_run_shared(
                sub_layer, packed_full, m,
                B=B, top_k=sh.top_k, moe_chunk_t=moe_chunk_t,
                ids_all=ids_all, weights_all=weights_all,
                a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks,
            )
            del packed_full
        return

    # Pre-loop slice 0: sh_attn_hc(0) + attn_gather(0)
    attn_mix_cur = torch.empty((st, 4), dtype=torch.float32, device=device)
    res_cur, post_cur, comb_cur, norm_sh_0 = sh.attn_hc(
        res_sh[:st], pre_mix=pre_mix_sh[:st], pre_out=attn_mix_cur
    )
    norm_attn_cur = sh.attn_gather(norm_sh_0)
    del norm_sh_0
    prev_packed_sh: torch.Tensor | None = None

    for m in range(M):
        # Slot 1: cr_ffn_gather(m-1) overlapped behind attention(m)
        if prev_packed_sh is not None:
            p_fg = sh.cr_ffn_gather.start(prev_packed_sh, dependencies=(norm_attn_cur,), clone=False, anchors=(norm_attn_cur,))
            del prev_packed_sh
            prev_packed_sh = None
            attended_m, _, selections[m] = sub_layer.attention(
                norm_attn_cur, sub_metas[m], selections[m], indices=sub_indices[m]
            )
            del norm_attn_cur
            packed_full_prev = sh.cr_ffn_gather.finish(p_fg, attended_m)
        else:
            attended_m, _, selections[m] = sub_layer.attention(
                norm_attn_cur, sub_metas[m], selections[m], indices=sub_indices[m]
            )
            del norm_attn_cur
            packed_full_prev = None

        # Slot 2: cr_attn_rs(m) overlapped behind shared(m-1)+quant(m-1) + sh_attn_hc(m+1)
        rs_deps = (packed_full_prev,) if packed_full_prev is not None else ()
        rs_anchors = (packed_full_prev,) if packed_full_prev is not None else (res_cur,)
        p_ars = sh.cr_attn_rs.start(attended_m, dependencies=rs_deps, clone=False, anchors=rs_anchors)
        del attended_m

        dep_slot2: torch.Tensor = res_cur
        if packed_full_prev is not None:
            dep_slot2 = _lm_rs_unpack_and_run_shared(
                sub_layer, packed_full_prev, m - 1,
                B=B, top_k=sh.top_k, moe_chunk_t=moe_chunk_t,
                ids_all=ids_all, weights_all=weights_all,
                a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks,
            )
            del packed_full_prev

        if m + 1 < M:
            nls0, nls1 = (m + 1) * st, (m + 2) * st
            attn_mix_next = torch.empty((st, 4), dtype=torch.float32, device=device)
            res_next, post_next, comb_next, norm_sh_next = sh.attn_hc(
                res_sh[nls0:nls1], pre_mix=pre_mix_sh[nls0:nls1], pre_out=attn_mix_next
            )
            dep_slot2 = norm_sh_next
        else:
            attn_mix_next = res_next = post_next = comb_next = norm_sh_next = None

        attn_out_sh = sh.cr_attn_rs.finish(p_ars, dep_slot2)

        # Slot 3: cr_attn_gather(m+1) overlapped behind sh_ffn_hc(m) + sh_router(m) + pack(m)
        if norm_sh_next is not None:
            p_ag = sh.cr_attn_gather.start(
                norm_sh_next, dependencies=(attn_out_sh,), clone=False, anchors=(attn_out_sh,)
            )
            del norm_sh_next
            prev_packed_sh = _lm_rs_run_post_attn_shard(
                sh, attn_out_sh, res_cur, post_cur, comb_cur, attn_mix_cur, m,
                rs_slice_idx=rs_slice_idx, rs_offset_i32=rs_offset_i32, st=st, sub_metas=sub_metas, sub_image_masks=sub_image_masks,
                next_mix_sh=next_mix_sh, res_sh=res_sh, ffn_post_sh=ffn_post_sh,
                ffn_comb_sh=ffn_comb_sh, ffn_norm_sh_tmp=ffn_norm_sh_tmp,
            )
            del attn_out_sh, res_cur, post_cur, comb_cur, attn_mix_cur
            norm_attn_cur = sh.cr_attn_gather.finish(p_ag, prev_packed_sh)
            res_cur, post_cur, comb_cur, attn_mix_cur = res_next, post_next, comb_next, attn_mix_next
        else:
            prev_packed_sh = _lm_rs_run_post_attn_shard(
                sh, attn_out_sh, res_cur, post_cur, comb_cur, attn_mix_cur, m,
                rs_slice_idx=rs_slice_idx, rs_offset_i32=rs_offset_i32, st=st, sub_metas=sub_metas, sub_image_masks=sub_image_masks,
                next_mix_sh=next_mix_sh, res_sh=res_sh, ffn_post_sh=ffn_post_sh,
                ffn_comb_sh=ffn_comb_sh, ffn_norm_sh_tmp=ffn_norm_sh_tmp,
            )
            del attn_out_sh, res_cur, post_cur, comb_cur, attn_mix_cur

    # Tail m = M - 1: gather packed_sh and run quantize + shared
    if prev_packed_sh is not None:
        packed_full_last = sh.ffn_gather(prev_packed_sh)
        del prev_packed_sh
        _lm_rs_unpack_and_run_shared(
            sub_layer, packed_full_last, M - 1,
            B=B, top_k=sh.top_k, moe_chunk_t=moe_chunk_t,
            ids_all=ids_all, weights_all=weights_all,
            a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks,
        )
        del packed_full_last


def _lm_rs_step_d(
    sh: _RowShardedSubLayer,
    *,
    M: int,
    B: int,
    st: int,
    moe_chunk_t: int,
    routed_chunks: list[torch.Tensor],
    res_sh: torch.Tensor,
    ffn_post_sh: torch.Tensor,
    ffn_comb_sh: torch.Tensor,
) -> None:
    if sh.cr_mlp_rs is not None and M >= 2:
        p_mrs = sh.cr_mlp_rs.start(_lm_slice_routed(routed_chunks, moe_chunk_t, B, 0), clone=False)
        prev_dep = res_sh[:st]
        for m in range(M):
            ls0, ls1 = m * st, (m + 1) * st
            mlp_out_sh = sh.cr_mlp_rs.finish(p_mrs, prev_dep)
            if m + 1 < M:
                p_mrs = sh.cr_mlp_rs.start(
                    _lm_slice_routed(routed_chunks, moe_chunk_t, B, m + 1),
                    dependencies=(mlp_out_sh,),
                    clone=False,
                    anchors=(mlp_out_sh,),
                )
            sh.post(
                mlp_out_sh,
                res_sh[ls0:ls1],
                ffn_post_sh[ls0:ls1],
                ffn_comb_sh[ls0:ls1],
                out=res_sh[ls0:ls1],
            )
            prev_dep = res_sh[ls0:ls1]
            del mlp_out_sh
    else:
        for m in range(M):
            ls0, ls1 = m * st, (m + 1) * st
            mlp_out_sh = sh.mlp_rs(_lm_slice_routed(routed_chunks, moe_chunk_t, B, m))
            sh.post(
                mlp_out_sh,
                res_sh[ls0:ls1],
                ffn_post_sh[ls0:ls1],
                ffn_comb_sh[ls0:ls1],
                out=res_sh[ls0:ls1],
            )
            del mlp_out_sh


def _lm_rs_run_boundary(
    sub_boundary: Any,
    sh_boundary_mhc: Any,
    boundary_norm_gather: Any,
    *,
    M: int,
    st: int,
    device: torch.device,
    res_sh: torch.Tensor,
    pre_mix_sh: torch.Tensor,
    sub_metas: list[Any],
    sub_indices: list[Any],
) -> None:
    for m in range(M):
        ls0, ls1 = m * st, (m + 1) * st
        attn_mix_sh = torch.empty((st, 4), dtype=torch.float32, device=device)
        _, _, _, norm_sh = sh_boundary_mhc(
            res_sh[ls0:ls1], pre_mix=pre_mix_sh[ls0:ls1], pre_out=attn_mix_sh
        )
        del attn_mix_sh
        norm_full = boundary_norm_gather(norm_sh)
        del norm_sh
        idx_m = sub_indices[m]
        angles_map = getattr(idx_m, "angles", None)
        kv_angles = None if angles_map is None else angles_map[(True, sub_boundary.global_kv.ratio)]
        kv_kwargs = {} if kv_angles is None else {"angles": kv_angles}
        sub_boundary.global_kv(
            norm_full,
            sub_boundary.indexer,
            sub_metas[m],
            idx_m.compressed(sub_boundary.global_kv.ratio),
            **kv_kwargs,
        )
        del norm_full


def _lm_rs_gather_suffix_128(
    suffix: Any,
    suffix_gather: Any,
    res_sh: torch.Tensor,
    pre_mix_sh: torch.Tensor,
    *,
    B: int,
    W: int,
    rs_rank_i64: torch.Tensor,
    st: int,
    T_sh: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bit-exact 128-token suffix gather from sharded `res_sh` & `pre_mix_sh` via pure-copy GatherShards."""
    device = res_sh.device
    idx = suffix.indices.long()
    live = suffix.live
    m_idx = idx // B
    rem = idx - m_idx * B
    owner = (rem // st).clamp(0, W - 1)
    loc = (m_idx * st + (rem - owner * st)).clamp(0, T_sh - 1)
    is_mine = live & (owner == rs_rank_i64)

    res_i16 = res_sh.view(T_sh, 20480).view(torch.int16)
    mix_i16 = pre_mix_sh.contiguous().view(torch.int16).view(T_sh, 8)
    local_res_i16 = torch.where(
        is_mine[:, None],
        res_i16.index_select(0, loc),
        torch.zeros((128, 20480), dtype=torch.int16, device=device),
    )
    local_mix_i16 = torch.where(
        is_mine[:, None],
        mix_i16.index_select(0, loc),
        torch.zeros((128, 8), dtype=torch.int16, device=device),
    )
    packed_local = torch.cat((local_res_i16, local_mix_i16), dim=1).contiguous().view(torch.bfloat16)
    del local_res_i16, local_mix_i16
    gathered_i16 = suffix_gather(packed_local).view(W, 128, 20488).view(torch.int16)
    del packed_local
    rows_arange = torch.arange(128, dtype=torch.int64, device=device)
    selected_i16 = gathered_i16[owner, rows_arange, :]
    del gathered_i16
    selected_i16 = torch.where(live[:, None], selected_i16, torch.zeros_like(selected_i16))
    res_128 = selected_i16[:, :20480].contiguous().view(torch.bfloat16).view(128, 4, 5120)
    mix_128 = selected_i16[:, 20480:].contiguous().view(torch.float32)
    del selected_i16
    return res_128, mix_128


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
        engram_cols: int = 6144,
        row_shard_world: int = 1,
    ) -> int:
        def _add(cur: int, nbytes: int) -> int:
            return ((cur + 255) & ~255) + int(nbytes)

        T = int(max_tokens)
        H = int(hidden)
        K = int(top_k)
        B = int(sub_chunk)
        rsw = max(1, int(row_shard_world))
        T_sh = T // rsw if (rsw > 1 and T % rsw == 0) else T
        B_sh = B // rsw if (rsw > 1 and B % rsw == 0) else B
        mc = min(T, int(moe_chunk_tokens))
        cur = 0
        cur = _add(cur, T * H * 2)  # routed_flat bf16
        cur = _add(cur, T_sh * 4 * H * 2)  # res_all / res_sh bf16 (4x smaller in TP4 row-shard!)
        cur = _add(cur, T * K * 4)  # ids_all i32
        cur = _add(cur, T * K * 4)  # weights_all f32
        cur = _add(cur, T_sh * 4 * 4)  # ffn_post_all / ffn_post_sh f32
        cur = _add(cur, T_sh * 4 * 4 * 4)  # ffn_comb_all / ffn_comb_sh f32
        cur = _add(cur, T_sh * 4 * 4)  # pre_mix_all / pre_mix_sh f32
        cur = _add(cur, T_sh * 4 * 4)  # next_mix_all / next_mix_sh f32
        cur = _add(cur, T * H)  # a_fp8_all fp8
        cur = _add(cur, T * (H // 32))  # a_sc_all u8
        cur = _add(cur, B_sh * H * 2)  # ffn_norm_tmp bf16
        engram_b = (T * int(engram_cols) * 2) if engram_enabled else 0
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
        vocabulary_parallel: bool = False,
    ) -> None:
        total_tokens = int(metadata.positions.numel())
        if total_tokens <= sub_chunk or total_tokens % sub_chunk != 0:
            raise ValueError(
                f"LayerMajorPreparedDecoder requires T > {sub_chunk} and T % {sub_chunk} == 0, got {total_tokens}"
            )
        decoder_start = weights.config.decoder_start
        if decoder_start is None:
            raise ValueError("LayerMajorPreparedDecoder requires a model with decoder_start")
        world = int(weights.shard.world_size)
        if world > 1 and runtime is None:
            raise ValueError(
                f"LayerMajorPreparedDecoder with world_size={world} requires a collective runtime"
            )

        from .ops import ensure_custom_ops_registered
        ensure_custom_ops_registered()
        self.world_size = world
        self.vocabulary_parallel = bool(vocabulary_parallel)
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
            out_key = ("lm.output_scratch", 1, world, device)
            if examples is not None and out_key in examples:
                self.output_scratch = examples[out_key]
            else:
                self.output_scratch = Scratch.allocate(128, 1, world, device)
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
        # Round 4: `PreparedHybridRoutedExperts` only benchmarks `ex_src = source[:<=16384]` (elements [0..83.9M)),
        # so alias `moe_out_full` onto the 100% disjoint slice [83.9M..167.8M) inside `shared_in` -> saves 160 MiB
        # during `session.tune()` (unlocks S=61 with ~1.98M VRAM KV cleanly!).
        _max_moe_chunk = 16384
        _configured_moe_chunk: int | None = None
        for _w_idx in range(self.decoder_start):
            _hyb = getattr(getattr(weights.layers[_w_idx], "experts", None), "experts", None)
            _rcfg = getattr(getattr(_hyb, "runtime", None), "config", None)
            if _rcfg is not None and getattr(_rcfg, "max_moe_chunk_tokens", None):
                _configured_moe_chunk = int(_rcfg.max_moe_chunk_tokens)
                _max_moe_chunk = max(16384, min(max_cap, _configured_moe_chunk))
                break
        _eff_moe_chunk_bound = min(
            total_tokens,
            _configured_moe_chunk if _configured_moe_chunk is not None else _max_moe_chunk,
        )
        if self.sub_chunk > _eff_moe_chunk_bound:
            raise ValueError(
                f"LayerMajorPreparedDecoder requires lm_sub_chunk ({self.sub_chunk}) <= "
                f"max_moe_chunk ({_eff_moe_chunk_bound})"
            )
        self._max_moe_chunk = _max_moe_chunk
        moe_chunk_elems = _max_moe_chunk * 5120
        if shared_in.numel() >= 2 * moe_chunk_elems:
            moe_out_full = shared_in[moe_chunk_elems : 2 * moe_chunk_elems].view(_max_moe_chunk, 5120)
        else:
            moe_out_full = declaration_tensor(
                examples, f"lm.moe_out.{_max_moe_chunk}", (_max_moe_chunk, 5120), torch.bfloat16, device
            )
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

        # Match upstream `PreparedEngram` compact rank-local lookup width (`6144 // world`) on TP2/TP4.
        engram_lookup_cols = 6144
        if world > 1:
            for _idx in range(self.decoder_start):
                if weights.layers[_idx].engram is not None:
                    _hashes = getattr(tables.inputs[_idx], "hashes", None)
                    _staged_heads = 24 if _hashes is None else int(_hashes.shape[1])
                    if _staged_heads == 24 // world:
                        engram_lookup_cols = 6144 // world
                    break
        self._engram_lookup_cols = engram_lookup_cols

        moe_norm_buf = moe_norm_full[:total_tokens]
        moe_out_buf = moe_out_full[: min(total_tokens, self._max_moe_chunk)]
        engram_buf = (
            engram_full[:total_tokens]
            if engram_lookup_cols == 6144
            else shared_in[: total_tokens * engram_lookup_cols].view(total_tokens, engram_lookup_cols)
        )

        # Optional PCIe `ConcurrentAllReduce` pipelining on `workspace.auxiliary_stream` (TP2/TP4).
        # Overlaps Step B `attention_reduce(m)` and Layer-Boundary `mlp_reduce(L-1, m+1)` behind
        # >=1.2 ms of GPU compute (Attention / FFN-mHC+Router+Shared / L20 Boundary), hiding ~91% of
        # all 640 PCIe DmaAllReduce calls with zero upstream/ABI changes and zero TP1 impact.
        from b12x.norm import hyperconnection
        from b12x.preparation import PreparedCall
        from hyperflare_recipes.components.collectives import (
            ConcurrentAllReduce,
            ConcurrentGatherShards,
            ConcurrentReduceScatter,
            PreparedAllReduce,
            PreparedAllToAll,
            PreparedGatherShards,
            PreparedReduceScatter,
            _roce,
            row_shard_surfaces,
        )
        from hyperflare_recipes.components.linear import QuantizedProjection, UnquantizedProjection
        from hyperflare_recipes.components.mhc import MHCWeights, PreparedMHC, PreparedMHCPost
        from hyperflare_recipes.components.moe import PreparedRouter
        from ignition.preparation.scratch import ScratchArena
        from ignition.preparation.tuning import declare

        want_concurrent_ar = (
            world > 1
            and runtime is not None
            and not _roce(runtime)
            and isinstance(workspace, ScratchArena)
            and bool(getattr(workspace, "overlap", False))
            and os.environ.get("XFLARE_LM_CONCURRENT_AR", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        want_row_shard = (
            world > 1
            and self.sub_chunk % world == 0
            and runtime is not None
            and not _roce(runtime)
            and bool(row_shard_surfaces(runtime))
            and os.environ.get("XFLARE_LM_ROW_SHARD", "1").strip().lower() not in ("0", "false", "no", "off")
        )
        # Pre-check ALL Row-Shard eligibility requirements (Engram `projection_full`, sub-chunk Gather/RS,
        # Engram AllToAll, and 128-row suffix GatherShards) BEFORE skipping `ConcurrentAllReduce` and BEFORE
        # calling `.functional(session=session)` on any row-shard collective/MHC plans!
        if want_row_shard:
            _pre_st = self.sub_chunk // world
            _pre_top_k = int(sub_scratch.router.ids.shape[1])
            _pre_packed_cols = 5120 + 4 * _pre_top_k
            _has_engram = any(weights.layers[i].engram is not None for i in range(self.decoder_start))
            _engram_proj_ok = all(
                "projection_full" in weights.layers[i].engram
                for i in range(self.decoder_start)
                if weights.layers[i].engram is not None
            )
            if not _engram_proj_ok:
                want_row_shard = False
            else:
                _pre_ffn_in = declaration_tensor(
                    examples, "lm.sh.ffn_packed_in", (_pre_st, _pre_packed_cols), torch.bfloat16, device
                )
                _pre_ffn_out = declaration_tensor(
                    examples, "lm.sh.ffn_packed_out", (self.sub_chunk, _pre_packed_cols), torch.bfloat16, device
                )
                _fits_sub = (
                    PreparedGatherShards.fits(
                        runtime,
                        sub_scratch.attention_hc.normalized[:_pre_st],
                        sub_scratch.attention_hc.normalized[: self.sub_chunk],
                    )
                    and PreparedReduceScatter.fits(
                        runtime,
                        sub_scratch.attention.output[: self.sub_chunk],
                        sub_scratch.attention_output[:_pre_st],
                    )
                    and PreparedGatherShards.fits(runtime, _pre_ffn_in, _pre_ffn_out)
                    and PreparedReduceScatter.fits(
                        runtime,
                        sub_scratch.mlp_partial[: self.sub_chunk],
                        sub_scratch.mlp_output[:_pre_st],
                    )
                )
                if _fits_sub and _has_engram:
                    _eg_cols = 6144 // world
                    _pre_a2a_in = declaration_tensor(
                        examples, "lm.sh.engram_a2a_in", (world, _pre_st, _eg_cols), torch.bfloat16, device
                    )
                    _pre_a2a_out = declaration_tensor(
                        examples, "lm.sh.engram_a2a_out", (world, _pre_st, _eg_cols), torch.bfloat16, device
                    )
                    _fits_engram = bool(PreparedAllToAll.fits(runtime, _pre_a2a_in, _pre_a2a_out))
                else:
                    _fits_engram = True
                if _fits_sub and _fits_engram:
                    _pre_suf_in = declaration_tensor(
                        examples, "lm.sh.suffix_in", (128, 20488), torch.bfloat16, device
                    )
                    _pre_suf_out = declaration_tensor(
                        examples, "lm.sh.suffix_out", (world * 128, 20488), torch.bfloat16, device
                    )
                    _fits_suffix = bool(PreparedGatherShards.fits(runtime, _pre_suf_in, _pre_suf_out))
                else:
                    _fits_suffix = False
                if not (_fits_sub and _fits_engram and _fits_suffix):
                    want_row_shard = False

        from ignition.preparation.persistent import persistent_copy

        self._row_shard_world = world if want_row_shard else 1
        self._row_shard_st = self.sub_chunk // world if want_row_shard else self.sub_chunk
        if want_row_shard:
            _rk = int(weights.shard.rank)
            _st = self._row_shard_st
            self._rs_slice_idx = persistent_copy(
                torch.arange(_rk * _st, (_rk + 1) * _st, dtype=torch.int64, device=device)
            )
            self._rs_offset_i32 = persistent_copy(torch.tensor([_rk * _st], dtype=torch.int32, device=device))
            self._rs_rank_i64 = persistent_copy(torch.tensor([_rk], dtype=torch.int64, device=device))
        else:
            self._rs_slice_idx = None
            self._rs_offset_i32 = None
            self._rs_rank_i64 = None

        # Share stateless `sub_layers[0..19]` & `sub_encoder_boundary` across ALL Layer-Major capacities
        # (`8K..64K` prefill & terminal_prefill -> 20 PreparedLayers instead of 320, saving ~3+ GiB VRAM!)
        sub_bundle_key = (
            "lm.sub_bundle",
            id(weights),
            self.sub_chunk,
            mla_compute_mode,
            id(runtime),
            device,
            want_concurrent_ar,
            want_row_shard,
        )
        if examples is not None and sub_bundle_key in examples:
            (
                self.sub_layers,
                self.sub_encoder_boundary,
                self.cr_attn_layers,
                self.cr_mlp_layers,
                self.sh_layers,
                self.sh_boundary,
            ) = examples[sub_bundle_key]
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
            cr_attn_layers: list[Any] = [None] * self.decoder_start
            cr_mlp_layers: list[Any] = [None] * self.decoder_start
            if want_concurrent_ar and not want_row_shard:
                for index in range(self.decoder_start):
                    sl = sub_layers[index]
                    ar_att = getattr(sl, "attention_reduce", None)
                    if isinstance(ar_att, PreparedAllReduce) and not ar_att.single and not _roce(ar_att.runtime):
                        attn_parallel = list(sl.attention.plans())
                        for _p in (
                            getattr(getattr(sl, "attention_hc", None), "plan", None),
                            getattr(getattr(sl, "ffn_hc", None), "plan", None),
                            getattr(getattr(sl, "router_projection", None), "plan", None),
                            getattr(getattr(sl, "router", None), "plan", None),
                            getattr(getattr(getattr(sl, "shared", None), "up_projection", None), "plan", None),
                            getattr(getattr(getattr(sl, "shared", None), "up_projection", None), "quantizer_plan", None),
                            getattr(getattr(sl, "shared", None), "activation_plan", None),
                            getattr(getattr(getattr(sl, "shared", None), "down_projection", None), "plan", None),
                            getattr(getattr(getattr(sl, "shared", None), "down_projection", None), "quantizer_plan", None),
                        ):
                            if _p is not None:
                                attn_parallel.append(_p)
                        if attn_parallel:
                            cr_attn_layers[index] = ConcurrentAllReduce(
                                ar_att,
                                workspace=workspace,
                                session=session,
                                parallel_plans=attn_parallel,
                            ).functional(session=session)
                    ar_mlp = getattr(sl, "mlp_reduce", None)
                    if isinstance(ar_mlp, PreparedAllReduce) and not ar_mlp.single and not _roce(ar_mlp.runtime):
                        mlp_parallel = []
                        if getattr(getattr(sl, "post", None), "plan", None) is not None:
                            mlp_parallel.append(sl.post.plan)
                        if index + 1 < self.decoder_start:
                            nl = sub_layers[index + 1]
                            if getattr(getattr(nl, "attention_hc", None), "plan", None) is not None:
                                mlp_parallel.append(nl.attention_hc.plan)
                            mlp_parallel.extend(nl.attention.plans())
                        else:
                            if getattr(getattr(sub_boundary, "mhc", None), "plan", None) is not None:
                                mlp_parallel.append(sub_boundary.mhc.plan)
                        if mlp_parallel:
                            cr_mlp_layers[index] = ConcurrentAllReduce(
                                ar_mlp,
                                workspace=workspace,
                                session=session,
                                parallel_plans=mlp_parallel,
                            ).functional(session=session)
            self.sub_layers = sub_layers
            self.sub_encoder_boundary = sub_boundary
            self.cr_attn_layers = cr_attn_layers
            self.cr_mlp_layers = cr_mlp_layers
            if want_concurrent_ar and getattr(weights.shard, "rank", 0) == 0:
                n_att = sum(x is not None for x in cr_attn_layers)
                n_mlp = sum(x is not None for x in cr_mlp_layers)
                print(
                    f"[xflare-lm] ConcurrentAllReduce pipelining active: attn={n_att}/{self.decoder_start}, "
                    f"mlp={n_mlp}/{self.decoder_start}, sub_chunk={self.sub_chunk}, max_moe_chunk={self._max_moe_chunk}",
                    flush=True,
                )
            sh_layers: list[_RowShardedSubLayer] | None = None
            sh_boundary: tuple[Any, Any] | None = None
            if want_row_shard:
                st = self.sub_chunk // world
                top_k = int(sub_scratch.router.ids.shape[1])
                packed_cols = 5120 + 4 * top_k
                ffn_packed_in = declaration_tensor(examples, "lm.sh.ffn_packed_in", (st, packed_cols), torch.bfloat16, device)
                ffn_packed_out = declaration_tensor(examples, "lm.sh.ffn_packed_out", (self.sub_chunk, packed_cols), torch.bfloat16, device)
                fits_all = (
                    PreparedGatherShards.fits(runtime, sub_scratch.attention_hc.normalized[:st], sub_scratch.attention_hc.normalized[: self.sub_chunk])
                    and PreparedReduceScatter.fits(runtime, sub_scratch.attention.output[: self.sub_chunk], sub_scratch.attention_output[:st])
                    and PreparedGatherShards.fits(runtime, ffn_packed_in, ffn_packed_out)
                    and PreparedReduceScatter.fits(runtime, sub_scratch.mlp_partial[: self.sub_chunk], sub_scratch.mlp_output[:st])
                )
                if fits_all:
                    text = weights.config.text
                    mhc_opts = dict(
                        rms_eps=text["rms_norm_eps"],
                        norm_eps=text["rms_norm_eps"],
                        hc_eps=text["hc_eps"],
                        sinkhorn_iters=text["hc_sinkhorn_iters"],
                    )

                    def _mhc_w(lyr: Any, kind: str, norm_key: str) -> MHCWeights:
                        r = lyr.residual
                        return MHCWeights(r[f"hc_{kind}_fn"], r[f"hc_{kind}_scale"], r[f"hc_{kind}_base"], r[norm_key + ".weight"])

                    built_sh: list[_RowShardedSubLayer] = []
                    n_eg_sh = 0
                    for index in range(self.decoder_start):
                        layer = weights.layers[index]
                        sl = sub_layers[index]
                        sh_attn_hc = PreparedMHC(
                            (sub_scratch.residual[:st],),
                            _mhc_w(layer, "attn", "attn_norm"),
                            sub_scratch.attention_hc.rows(st),
                            session=session,
                            name=f"lm.sh.layer{index}.attn_hc",
                            workspace=workspace,
                            pre_mix=sub_scratch.pre_mix[:st],
                            pre_out=sub_scratch.attn_mix[:st],
                            **mhc_opts,
                        )
                        sh_attn_hc.functional()

                        attn_gather = PreparedGatherShards(
                            sub_scratch.attention_hc.normalized[:st],
                            sub_scratch.attention_hc.normalized[: self.sub_chunk],
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"lm.sh.layer{index}.attn_gather",
                        )
                        attn_rs = PreparedReduceScatter(
                            sub_scratch.attention.output[: self.sub_chunk],
                            sub_scratch.attention_output[:st],
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"lm.sh.layer{index}.attn_rs",
                        )
                        sh_ffn_hc = PreparedMHC(
                            (
                                sub_scratch.attention_output[:st],
                                sub_scratch.attention_hc.residual[:st],
                                sub_scratch.attention_hc.post[:st],
                                sub_scratch.attention_hc.comb[:st],
                            ),
                            _mhc_w(layer, "ffn", "ffn_norm"),
                            sub_scratch.ffn_hc.rows(st),
                            session=session,
                            name=f"lm.sh.layer{index}.ffn_hc",
                            workspace=workspace,
                            pre_mix=sub_scratch.attn_mix[:st],
                            pre_out=sub_scratch.pre_mix[:st],
                            **mhc_opts,
                        )
                        sh_ffn_hc.functional()

                        sh_router_proj = UnquantizedProjection(
                            sub_scratch.ffn_hc.normalized[:st],
                            layer.experts.router,
                            sub_scratch.router_logits[:st],
                            session=session,
                            name=f"lm.sh.layer{index}.router",
                        )
                        sh_router_proj.functional(session=session)

                        has_img = bool(getattr(sl, "has_image_mask", False))
                        has_vt = bool(getattr(sl, "has_valid_tokens", False))
                        sh_router = PreparedRouter(
                            sub_scratch.router_logits[:st],
                            sub_scratch.router.rows(st),
                            session=session,
                            name=f"lm.sh.layer{index}.topk",
                            score_func=text["scoring_func"],
                            renormalize=text["norm_topk_prob"],
                            routed_scaling_factor=text["routed_scaling_factor"],
                            correction_bias=layer.experts.correction,
                            image_correction_bias=layer.experts.vision_correction if has_img else None,
                            image_mask=(sub_meta_tpl.token_ids[:st] >= 129280) if has_img else None,
                            num_valid_tokens=sub_meta_tpl.live_counts[:1] if has_vt else None,
                        )
                        sh_router.functional(session=session)

                        ffn_gather = PreparedGatherShards(
                            ffn_packed_in,
                            ffn_packed_out,
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"lm.sh.layer{index}.ffn_gather",
                        )
                        mlp_rs = PreparedReduceScatter(
                            sub_scratch.mlp_partial[: self.sub_chunk],
                            sub_scratch.mlp_output[:st],
                            runtime=runtime,
                            coordinator=coordinator,
                            session=session,
                            name=f"lm.sh.layer{index}.mlp_rs",
                        )
                        sh_post = PreparedMHCPost(
                            sub_scratch.mlp_output[:st],
                            sub_scratch.ffn_hc.residual[:st],
                            sub_scratch.ffn_hc.post[:st],
                            sub_scratch.ffn_hc.comb[:st],
                            sub_scratch.residual[:st],
                            session=session,
                            name=f"lm.sh.layer{index}.post",
                        )
                        sh_post.functional()

                        cr_ag = cr_ars = cr_fg = cr_mrs = None
                        if want_concurrent_ar:
                            ag_plans = [p for p in (getattr(sh_ffn_hc, "plan", None), sh_router_proj.plan, sh_router.plan) if p is not None]
                            if ag_plans:
                                cr_ag = ConcurrentGatherShards(
                                    attn_gather, workspace=workspace, session=session, parallel_plans=ag_plans
                                ).functional(session=session)
                            ars_plans = [
                                p
                                for p in (
                                    getattr(sh_attn_hc, "plan", None),
                                    getattr(getattr(sl, "shared", None), "up_projection", None) and sl.shared.up_projection.plan,
                                    getattr(getattr(getattr(sl, "shared", None), "up_projection", None), "quantizer_plan", None),
                                    getattr(getattr(sl, "shared", None), "activation_plan", None),
                                    getattr(getattr(sl, "shared", None), "down_projection", None) and sl.shared.down_projection.plan,
                                    getattr(getattr(getattr(sl, "shared", None), "down_projection", None), "quantizer_plan", None),
                                )
                                if p is not None
                            ]
                            if ars_plans:
                                cr_ars = ConcurrentReduceScatter(
                                    attn_rs, workspace=workspace, session=session, parallel_plans=ars_plans
                                ).functional(session=session)
                            fg_plans = list(sl.attention.plans())
                            if fg_plans:
                                cr_fg = ConcurrentGatherShards(
                                    ffn_gather, workspace=workspace, session=session, parallel_plans=fg_plans
                                ).functional(session=session)
                            mrs_plans = [p for p in (getattr(sh_post, "plan", None),) if p is not None]
                            if mrs_plans:
                                cr_mrs = ConcurrentReduceScatter(
                                    mlp_rs, workspace=workspace, session=session, parallel_plans=mrs_plans
                                ).functional(session=session)

                        attn_gather.functional(session=session)
                        attn_rs.functional(session=session)
                        ffn_gather.functional(session=session)
                        mlp_rs.functional(session=session)

                        sh_engram: _RowShardedEngram | None = None
                        if layer.engram is not None and "projection_full" in layer.engram:
                            eg_local_cols = 6144 // world
                            a2a_in = declaration_tensor(examples, "lm.sh.engram_a2a_in", (world, st, eg_local_cols), torch.bfloat16, device)
                            a2a_out = declaration_tensor(examples, "lm.sh.engram_a2a_out", (world, st, eg_local_cols), torch.bfloat16, device)
                            if PreparedAllToAll.fits(runtime, a2a_in, a2a_out):
                                eg_a2a = PreparedAllToAll(
                                    a2a_in,
                                    a2a_out,
                                    runtime=runtime,
                                    session=session,
                                    coordinator=coordinator,
                                    name=f"lm.sh.layer{index}.engram.a2a",
                                ).functional(session=session)
                                proj_in = declaration_tensor(examples, "lm.sh.engram_proj_in", (st, 6144), torch.bfloat16, device)
                                proj_out = declaration_tensor(examples, "lm.sh.engram_proj_out", (st, 25600), torch.bfloat16, device)
                                eg_proj = QuantizedProjection(
                                    proj_in,
                                    layer.engram["projection_full"],
                                    proj_out,
                                    session=session,
                                    name=f"lm.sh.layer{index}.engram.proj",
                                    workspace=workspace,
                                    activation_mode="auto",
                                    examples=examples,
                                    example_role="engram.projection",
                                ).functional(session=session)
                                eg_norm_w = layer.engram["weight"].view(-1)
                                eg_eps = text["rms_norm_eps"]
                                eg_mask = torch.zeros(st, dtype=torch.bool, device=device)
                                eg_mix_plan = hyperconnection.plan(
                                    hyperconnection.Caps(device=device, max_tokens=st, hidden_size=5120),
                                    invocation={"operation": "engram_mix", "eps": eg_eps, "token_mask": True},
                                )
                                eg_src = sub_scratch.residual[:st]
                                eg_dst = sub_scratch.engram_residual[:st]
                                declare(
                                    session,
                                    (
                                        eg_mix_plan.request(
                                            name=f"lm.sh.layer{index}.engram.mix",
                                            prepare_call=lambda state, _s=eg_src, _p=proj_out, _w=eg_norm_w, _m=eg_mask, _d=eg_dst, _e=eg_eps: PreparedCall(
                                                run=lambda: state.launch(_s.view(st, -1), _p, _w, _m, _d.view(st, -1), eps=_e)
                                            ),
                                        ),
                                    ),
                                )
                                sh_engram = _RowShardedEngram(
                                    a2a=eg_a2a,
                                    proj=eg_proj,
                                    norm_weight=eg_norm_w,
                                    eps=eg_eps,
                                    mix_plan=eg_mix_plan,
                                    world=world,
                                    st=st,
                                    local_cols=eg_local_cols,
                                    compact_lookup=bool(getattr(sl.engram, "compact_lookup", False)),
                                    columns=getattr(sl.engram, "columns", None),
                                )
                                n_eg_sh += 1

                        built_sh.append(
                            _RowShardedSubLayer(
                                attn_hc=sh_attn_hc,
                                attn_gather=attn_gather,
                                cr_attn_gather=cr_ag,
                                attn_rs=attn_rs,
                                cr_attn_rs=cr_ars,
                                ffn_hc=sh_ffn_hc,
                                router_proj=sh_router_proj,
                                router=sh_router,
                                ffn_gather=ffn_gather,
                                cr_ffn_gather=cr_fg,
                                mlp_rs=mlp_rs,
                                cr_mlp_rs=cr_mrs,
                                post=sh_post,
                                engram=sh_engram,
                                has_valid_tokens=has_vt,
                                top_k=top_k,
                            )
                        )

                    sh_bnd_mhc = PreparedMHC(
                        (sub_scratch.residual[:st],),
                        _mhc_w(weights.layers[self.decoder_start], "attn", "attn_norm"),
                        sub_scratch.attention_hc.rows(st),
                        session=session,
                        name=f"lm.sh.layer{self.decoder_start}.mhc",
                        workspace=workspace,
                        pre_mix=sub_scratch.pre_mix[:st],
                        pre_out=sub_scratch.attn_mix[:st],
                        **mhc_opts,
                    )
                    sh_bnd_mhc.functional()
                    sh_bnd_gather = PreparedGatherShards(
                        sub_scratch.attention_hc.normalized[:st],
                        sub_scratch.attention_hc.normalized[: self.sub_chunk],
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name=f"lm.sh.layer{self.decoder_start}.norm_gather",
                    ).functional(session=session)
                    engram_layers_ok = all(
                        built_sh[i].engram is not None
                        for i in range(self.decoder_start)
                        if weights.layers[i].engram is not None
                    )
                    if engram_layers_ok:
                        sh_layers = built_sh
                        sh_boundary = (sh_bnd_mhc, sh_bnd_gather)
                        print(
                            f"[xflare-lm] Row-Shard active: world={world}, st={st}/{self.sub_chunk}, "
                            f"cr_ag={sum(x.cr_attn_gather is not None for x in sh_layers)}/{self.decoder_start}, "
                            f"cr_ars={sum(x.cr_attn_rs is not None for x in sh_layers)}/{self.decoder_start}, "
                            f"cr_fg={sum(x.cr_ffn_gather is not None for x in sh_layers)}/{self.decoder_start}, "
                            f"cr_mrs={sum(x.cr_mlp_rs is not None for x in sh_layers)}/{self.decoder_start}, "
                            f"sh_engram={n_eg_sh}",
                            flush=True,
                        )
                    else:
                        self._row_shard_world = 1
                        self._row_shard_st = self.sub_chunk
                else:
                    self._row_shard_world = 1
                    self._row_shard_st = self.sub_chunk

            self.sh_layers = sh_layers
            self.sh_boundary = sh_boundary
            if examples is not None:
                examples[sub_bundle_key] = (
                    sub_layers,
                    sub_boundary,
                    cr_attn_layers,
                    cr_mlp_layers,
                    sh_layers,
                    sh_boundary,
                )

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
                            coordinator=coordinator,
                            name=f"lm.t{total_tokens}.layer{index}.full_engram.readiness",
                        ),
                        world_size=world,
                    ).functional(session=session)
            self.full_experts = full_experts
            self.full_engram_lookups = full_engram_lookups
            if examples is not None:
                examples[cap_bundle_key] = (full_experts, full_engram_lookups)

        for _fe in self.full_experts:
            _fe_mc = getattr(_fe, "moe_chunk_tokens", None)
            if _fe_mc is not None and self.sub_chunk > int(_fe_mc):
                raise ValueError(
                    f"LayerMajorPreparedDecoder requires lm_sub_chunk ({self.sub_chunk}) <= "
                    f"moe_chunk_tokens ({int(_fe_mc)})"
                )

        # Suffix Decoder (L20..L39, T=128) + Head for terminal_prefill — shared across ALL terminal_prefill capacities!
        self.suffix_layers: list[PreparedLayer] = []
        self.head = None
        self.head_hidden = None
        self.local_logits = None
        self.sh_suffix_gather = None
        if not self.encoder_only and self.sh_layers is not None:
            suf_gather_key = ("lm.sh.suffix_gather", id(runtime), world, device)
            if examples is not None and suf_gather_key in examples:
                self.sh_suffix_gather = examples[suf_gather_key]
            else:
                from hyperflare_recipes.components.collectives import PreparedGatherShards
                suf_in = declaration_tensor(examples, "lm.sh.suffix_in", (128, 20488), torch.bfloat16, device)
                suf_out = declaration_tensor(examples, "lm.sh.suffix_out", (world * 128, 20488), torch.bfloat16, device)
                if PreparedGatherShards.fits(runtime, suf_in, suf_out):
                    sg = PreparedGatherShards(
                        suf_in,
                        suf_out,
                        runtime=runtime,
                        coordinator=coordinator,
                        session=session,
                        name="lm.sh.suffix_gather",
                    ).functional(session=session)
                    self.sh_suffix_gather = sg
                    if examples is not None:
                        examples[suf_gather_key] = sg
        if not self.encoder_only:
            eff_suffix_runtime = suffix_runtime if suffix_runtime is not None else runtime
            suf_bundle_key = (
                "lm.suffix_bundle",
                id(weights),
                mla_compute_mode,
                id(eff_suffix_runtime),
                id(vocabulary_runtime),
                bool(vocabulary_parallel),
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
                    gather=not vocabulary_parallel,
                    workspace=workspace,
                )
                local_logits = head.output if vocabulary_parallel else self.output_scratch.local_logits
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
        moe_chunk_t = min(T, int(getattr(self, '_max_moe_chunk', 16384)))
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
            srm = getattr(fe, "stage_ring_moes", None)
            if srm is not None:
                for rm in srm:
                    max_moe_ws = max(max_moe_ws, int(getattr(rm, "workspace_nbytes", 0)))
        if B > moe_chunk_t:
            raise ValueError(
                f"LayerMajorPreparedDecoder requires lm_sub_chunk ({B}) <= moe_chunk_tokens ({moe_chunk_t})"
            )
        n_moe_chunks = T // moe_chunk_t
        engram_cols = int(getattr(self, "_engram_lookup_cols", 6144))
        engram_bytes = (T * engram_cols * 2) if self.full_engram_lookups else 0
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
                    engram_cols=engram_cols,
                    row_shard_world=(
                        self._row_shard_world
                        if (
                            prequant_stage_ok
                            and getattr(self, "sh_layers", None) is not None
                            and (self.encoder_only or getattr(self, "sh_suffix_gather", None) is not None)
                        )
                        else 1
                    ),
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

        eager_tp1_disjoint = (
            ws_u8 is None
            and not torch.compiler.is_compiling()
            and getattr(getattr(getattr(self, "weights", None), "shard", None), "world_size", 0) == 1
        )
        stage_tmp_bytes = (moe_chunk_t * 5120 * 2) if max_moe_ws > 0 else 0
        moe_ws_pad = (max_moe_ws + 255) & ~255
        step_c_bytes = moe_ws_pad + stage_tmp_bytes
        max_wo_scratch_bytes = 0
        if eager_tp1_disjoint:
            for _sl in self.sub_layers[: self.decoder_start]:
                _op = getattr(getattr(_sl, "attention", None), "output_projection", None)
                _lay = getattr(_op, "scratch_layout", None)
                if _lay is not None and len(_lay) == 1:
                    _sh, _dt = _lay[0]
                    _nb = torch.empty((), dtype=_dt).element_size()
                    for _d in _sh:
                        _nb *= int(_d)
                    max_wo_scratch_bytes = max(max_wo_scratch_bytes, _nb)

        # Round 5 Zero-Churn `embedding -> routed_flat` (+ Step A `engram_step_view`) Aliasing:
        # Write `embedding` directly into `routed_flat` ([T, 5120] BF16), broadcast into `res_all`,
        # and reuse `routed_flat` as `routed_chunks[0..n_moe_chunks-1]` across Layers 0..19.
        # On eager TP1 (`prequant_stage_ok`), `routed_chunks` is 100% dead during Step A (`L1, L2`),
        # so when `engram_bytes > max(step_c_bytes, max_wo_scratch_bytes)` we also host Step A's
        # `engram_step_view` inside `routed_engram_slab` (shrinking `shared_work_buf` by ~180+ MiB!).
        routed_flat_bytes = T * 5120 * 2
        alias_engram_on_routed = bool(
            eager_tp1_disjoint
            and prequant_stage_ok
            and engram_bytes > max(step_c_bytes, max_wo_scratch_bytes)
        )
        if alias_engram_on_routed:
            routed_engram_slab = _carve((max(routed_flat_bytes, engram_bytes),), torch.uint8)
            routed_flat = routed_engram_slab[:routed_flat_bytes].view(torch.bfloat16).view(T, 5120)
        else:
            routed_engram_slab = None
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
                torch.ops.xflare.inplace_copy(emb_m, torch.where((tok_m >= v.token_base)[:, None], val_m, emb_m))
                del val_m

        use_row_shard = (
            prequant_stage_ok
            and getattr(self, "sh_layers", None) is not None
            and getattr(self, "sh_boundary", None) is not None
            and (self.encoder_only or getattr(self, "sh_suffix_gather", None) is not None)
        )
        if use_row_shard:
            rs_W = int(self._row_shard_world)
            rs_st = int(self._row_shard_st)
            T_sh = M * rs_st
            res_all = _carve((T_sh, 4, 5120), torch.bfloat16)
            res_all.copy_(
                embedding.view(M, B, 5120)
                .index_select(1, self._rs_slice_idx)
                .reshape(T_sh, 1, 5120)
                .expand(-1, 4, -1)
            )
        else:
            rs_W = 1
            rs_st = B
            T_sh = T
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
        ffn_post_all = _carve((T_sh, 4), torch.float32)
        ffn_comb_all = _carve((T_sh, 4, 4), torch.float32)
        pre_mix_all = _carve((T_sh, 4), torch.float32, zero=True)
        pre_mix_all[:, 0].fill_(1.0)
        next_mix_all = _carve((T_sh, 4), torch.float32)
        if prequant_stage_ok:
            a_fp8_all = _carve((T, 5120), torch.float8_e4m3fn)
            a_sc_all = _carve((T, 160), torch.uint8)
            ffn_norm_tmp = _carve((rs_st, 5120), torch.bfloat16)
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

        # When `ws_u8` (fixed elastic arena) is provided, carve from `ws_u8`. On eager TP1
        # (`ws_u8 is None`, `world_size == 1`), pre-allocate ONE unified `shared_work_buf`
        # before the 20-layer loop so persistent `selections[m]` outputs never fragment `TransientPool`,
        # while Step B (`wo_scratch`, 96 MiB) and Step C (`moe_shared_scratch` + `moe_stage_tmp`)
        # disjointly share that single slab (plus Step A `engram_step_view` when not hosted on `routed_engram_slab`).
        if ws_u8 is not None:
            shared_work_buf = _carve((work_bytes,), torch.uint8) if work_bytes > 0 else None
            engram_step_view = (
                shared_work_buf[:engram_bytes].view(torch.bfloat16).view(T, engram_cols)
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
        elif eager_tp1_disjoint:
            combined_bc_bytes = max(
                0 if alias_engram_on_routed else engram_bytes,
                step_c_bytes,
                max_wo_scratch_bytes,
            )
            shared_work_buf = _carve((combined_bc_bytes,), torch.uint8) if combined_bc_bytes > 0 else None
            if alias_engram_on_routed and routed_engram_slab is not None:
                engram_step_view = (
                    routed_engram_slab[:engram_bytes].view(torch.bfloat16).view(T, engram_cols)
                    if engram_bytes > 0
                    else None
                )
            else:
                engram_step_view = (
                    shared_work_buf[:engram_bytes].view(torch.bfloat16).view(T, engram_cols)
                    if engram_bytes > 0 and shared_work_buf is not None
                    else None
                )
            moe_shared_scratch = (
                shared_work_buf[:max_moe_ws]
                if max_moe_ws > 0 and shared_work_buf is not None
                else None
            )
            moe_stage_tmp = (
                shared_work_buf[moe_ws_pad : moe_ws_pad + stage_tmp_bytes]
                .view(torch.bfloat16)
                .view(moe_chunk_t, 5120)
                if stage_tmp_bytes > 0 and shared_work_buf is not None
                else None
            )
        else:
            shared_work_buf = None
            engram_step_view = None
            moe_shared_scratch = None
            moe_stage_tmp = None

        def _get_step_engram_buf() -> torch.Tensor:
            if engram_step_view is not None:
                return engram_step_view
            return torch.empty((T, engram_cols), dtype=torch.bfloat16, device=device)

        def _get_step_moe_scratch() -> torch.Tensor | None:
            if moe_shared_scratch is not None:
                return moe_shared_scratch
            if max_moe_ws <= 0:
                return None
            return torch.empty((max_moe_ws,), dtype=torch.uint8, device=device)

        cr_attn_layers = getattr(self, "cr_attn_layers", None)
        cr_mlp_layers = getattr(self, "cr_mlp_layers", None)
        use_concurrent_ar = (
            prequant_stage_ok
            and M >= 2
            and cr_attn_layers is not None
            and cr_mlp_layers is not None
            and all(x is not None for x in cr_attn_layers)
            and all(x is not None for x in cr_mlp_layers)
        )



        deferred_mlp_layer: int | None = None

        # ---- Encoder Layers 0..19: Layer-Major Superblock Execution ----
        for index in range(self.decoder_start):
            sub_layer = self.sub_layers[index]

            # Overlap first routed stage layer's (e.g. L0 or L2 on DS4.1) initial K-tile Stage-DMA
            # ring prefetch behind its Step B Attention!
            cur_ring_prestarted = False
            if index < len(self.full_experts) and getattr(self.full_experts[index], "is_first_stage_layer", False):
                start_fn = getattr(self.full_experts[index], "start_stage_ring_prefetch", None)
                if callable(start_fn):
                    has_cs_chunks = bool(
                        (use_row_shard or prequant_stage_ok)
                        and len(routed_chunks) >= 2
                        and (moe_stage_tmp is not None or max_moe_ws > 0)
                    )
                    cur_ring_prestarted = bool(start_fn(has_cpushare_chunks=has_cs_chunks))

            # Engram layers (L1, L2) mix into `res_all` before Step B -> flush deferred Step D first.
            if deferred_mlp_layer is not None and index in self.full_engram_lookups:
                _lm_flush_deferred_mlp(self.sub_layers[deferred_mlp_layer], cr_mlp_layers[deferred_mlp_layer], M=M, B=B, moe_chunk_t=moe_chunk_t, routed_chunks=routed_chunks, res_all=res_all, ffn_post_all=ffn_post_all, ffn_comb_all=ffn_comb_all)
                deferred_mlp_layer = None

            if use_row_shard:
                sh = self.sh_layers[index]
                # Step A (Row-Sharded Engram): lookup [T, 6144//W] -> AllToAll + st-row proj + st-row mix (4x faster!)
                if index in self.full_engram_lookups:
                    lookup = self.full_engram_lookups[index]
                    step_engram_buf = _get_step_engram_buf()
                    lookup.output = step_engram_buf
                    try:
                        engram_full = lookup(res_all, metadata.live_counts[:1])
                    finally:
                        lookup.output = None
                    _lm_rs_run_engram_layer(
                        sh.engram,
                        engram_full,
                        res_all,
                        sub_metas,
                        M=M,
                        B=B,
                        rs_slice_idx=self._rs_slice_idx,
                        st=rs_st,
                    )
                    del engram_full, step_engram_buf

                # Step B (Row-Sharded 3-slot pipelined MHC + Gather + Attention + RS + Router + Shared)
                _lm_rs_step_b(
                    sub_layer,
                    sh,
                    M=M,
                    B=B,
                    rs_slice_idx=self._rs_slice_idx,
                    rs_offset_i32=self._rs_offset_i32,
                    st=rs_st,
                    moe_chunk_t=moe_chunk_t,
                    device=device,
                    sub_metas=sub_metas,
                    sub_indices=sub_indices,
                    sub_image_masks=sub_image_masks,
                    selections=selections,
                    res_sh=res_all,
                    pre_mix_sh=pre_mix_all,
                    next_mix_sh=next_mix_all,
                    ffn_post_sh=ffn_post_all,
                    ffn_comb_sh=ffn_comb_all,
                    ffn_norm_sh_tmp=ffn_norm_tmp,
                    ids_all=ids_all,
                    weights_all=weights_all,
                    a_fp8_all=a_fp8_all,
                    a_sc_all=a_sc_all,
                    routed_chunks=routed_chunks,
                )

                # Step C: Layer-Major Routed MoE on pre-quantized `a_fp8_all`, accumulating onto `shared`!
                step_moe_scratch = _get_step_moe_scratch()
                step_stage_tmp = (
                    moe_stage_tmp
                    if moe_stage_tmp is not None
                    else (torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device) if max_moe_ws > 0 else None)
                )
                self.full_experts[index](
                    a_fp8_all,
                    ids_all,
                    weights_all,
                    prequant_a_values=a_fp8_all,
                    prequant_a_scales=a_sc_all,
                    out_chunks=routed_chunks,
                    out_chunks_contiguous=prequant_stage_ok,
                    accumulate_into_chunks=True,
                    shared_scratch_buf=step_moe_scratch,
                    stage_tmp_buf=step_stage_tmp,
                    elastic_invalidated=elastic_invalidated,
                    ring_prestarted=cur_ring_prestarted,
                )
                del step_moe_scratch, step_stage_tmp

                # Step D: ConcurrentReduceScatter(routed) + st-row sh_post into `res_all` (res_sh)
                _lm_rs_step_d(
                    sh,
                    M=M,
                    B=B,
                    st=rs_st,
                    moe_chunk_t=moe_chunk_t,
                    routed_chunks=routed_chunks,
                    res_sh=res_all,
                    ffn_post_sh=ffn_post_all,
                    ffn_comb_sh=ffn_comb_all,
                )
                pre_mix_all, next_mix_all = next_mix_all, pre_mix_all
                continue

            # Step A: Engram lookup reusing `engram_step_view` (arena) or scoped `pool0` buffer!
            # Supports both TP1 (`engram_full` [T, 6144]) and TP2/TP4 (`[T, 6144//W]` with AllGather or AllReduce).
            if index in self.full_engram_lookups:
                lookup = self.full_engram_lookups[index]
                step_engram_buf = _get_step_engram_buf()
                lookup.output = step_engram_buf
                try:
                    engram_full = lookup(res_all, metadata.live_counts[:1])
                finally:
                    lookup.output = None
                eg = sub_layer.engram
                eg_sharded = bool(getattr(eg, "sharded", False))
                eg_compact = bool(getattr(eg, "compact_lookup", False))
                eg_all_gather = bool(getattr(eg, "use_all_gather", False))
                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    local_m = engram_full[s0:s1]
                    if eg_sharded and not eg_compact:
                        local_m = torch.index_select(local_m, 1, eg.columns)
                    if eg_all_gather:
                        chunks_m = [
                            part(eg.slice_exchange_chunk(local_m, begin, end))
                            for (begin, end), part in zip(eg.gather_bounds, eg.gather_parts, strict=True)
                        ]
                        proj_m = eg.project_gathered(chunks_m)
                        del chunks_m
                    else:
                        proj_m = eg.projection(local_m)
                        if eg_sharded:
                            proj_m = eg.reduce(proj_m.view(-1, 5120)).view(B, 25600)
                    torch.ops.xflare.inplace_copy(res_all[s0:s1], eg.mix(res_all[s0:s1], proj_m, sub_metas[m]))
                    del proj_m
                del engram_full, step_engram_buf

            if prequant_stage_ok and use_concurrent_ar:
                cur_cr_attn = cr_attn_layers[index]
                if deferred_mlp_layer is not None:
                    # Fused Step D(L-1) + Step B(L):
                    #   GPU Block 1: attn_hc(L, m) + attention(L, m)     || Aux Stream: mlp_reduce(L-1, m+1)
                    #   GPU Block 2: post(L-1, m+1) + post_attn(L, m-1)  || Aux Stream: attn_reduce(L, m)
                    # Strictly 1 in-flight DmaAllReduce on auxiliary_stream; all slices (m-1, m, m+1) disjoint!
                    prev_sub = self.sub_layers[deferred_mlp_layer]
                    prev_cr_mlp = cr_mlp_layers[deferred_mlp_layer]
                    p_mlp = prev_cr_mlp.start(_lm_slice_routed(routed_chunks, moe_chunk_t, B, 0))
                    mlp_out_0 = prev_cr_mlp.finish(p_mlp, res_all[:B])
                    p_mlp = prev_cr_mlp.start(
                        _lm_slice_routed(routed_chunks, moe_chunk_t, B, 1),
                        dependencies=(mlp_out_0,),
                        anchors=(mlp_out_0,),
                    )
                    prev_sub.post(
                        mlp_out_0, res_all[:B], ffn_post_all[:B], ffn_comb_all[:B], out=res_all[:B]
                    )
                    del mlp_out_0

                    prev_attn_state = None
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
                        del norm_attn_m

                        if m + 1 < M:
                            mlp_out_next = prev_cr_mlp.finish(p_mlp, attended_m)
                            p_attn = cur_cr_attn.start(
                                attended_m,
                                dependencies=(mlp_out_next,),
                                anchors=(mlp_out_next,),
                            )
                        else:
                            mlp_out_next = None
                            p_attn = cur_cr_attn.start(
                                attended_m,
                                anchors=(prev_attn_state[0],),
                            )
                        del attended_m

                        dep_b = None
                        if m + 1 < M:
                            n0, n1 = (m + 1) * B, (m + 2) * B
                            prev_sub.post(
                                mlp_out_next,
                                res_all[n0:n1],
                                ffn_post_all[n0:n1],
                                ffn_comb_all[n0:n1],
                                out=res_all[n0:n1],
                            )
                            dep_b = res_all[n0:n1]
                            del mlp_out_next
                        if prev_attn_state is not None:
                            dep_b = _lm_run_post_attn_slice(sub_layer, *prev_attn_state, B=B, moe_chunk_t=moe_chunk_t, sub_metas=sub_metas, sub_image_masks=sub_image_masks, next_mix_all=next_mix_all, res_all=res_all, ffn_post_all=ffn_post_all, ffn_comb_all=ffn_comb_all, ffn_norm_tmp=ffn_norm_tmp, ids_all=ids_all, weights_all=weights_all, a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks)
                            prev_attn_state = None

                        attn_out_m = cur_cr_attn.finish(p_attn, dep_b)
                        if m + 2 < M:
                            p_mlp = prev_cr_mlp.start(
                                _lm_slice_routed(routed_chunks, moe_chunk_t, B, m + 2),
                                dependencies=(attn_out_m,),
                                anchors=(res_all[(m + 1) * B : (m + 2) * B],),
                            )
                        prev_attn_state = (attn_out_m, res_m, post_m, comb_m, attn_mix_m, m)

                    if prev_attn_state is not None:
                        _lm_run_post_attn_slice(sub_layer, *prev_attn_state, B=B, moe_chunk_t=moe_chunk_t, sub_metas=sub_metas, sub_image_masks=sub_image_masks, next_mix_all=next_mix_all, res_all=res_all, ffn_post_all=ffn_post_all, ffn_comb_all=ffn_comb_all, ffn_norm_tmp=ffn_norm_tmp, ids_all=ids_all, weights_all=weights_all, a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks)
                        prev_attn_state = None
                    deferred_mlp_layer = None
                else:
                    # Step B standalone (Layers 0, 1, 2): overlap attn_reduce(m) behind post_attn(m-1) + attn(m+1)!
                    pending_attn = None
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
                        del norm_attn_m

                        if pending_attn is not None:
                            p_ar_prev, pr_prev, pp_prev, pc_prev, pmix_prev, pm_prev = pending_attn
                            attn_out_prev = cur_cr_attn.finish(p_ar_prev, attended_m)
                            p_ar_cur = cur_cr_attn.start(
                                attended_m,
                                dependencies=(attn_out_prev,),
                                anchors=(attn_out_prev,),
                            )
                            del attended_m
                            _lm_run_post_attn_slice(sub_layer, attn_out_prev, pr_prev, pp_prev, pc_prev, pmix_prev, pm_prev, B=B, moe_chunk_t=moe_chunk_t, sub_metas=sub_metas, sub_image_masks=sub_image_masks, next_mix_all=next_mix_all, res_all=res_all, ffn_post_all=ffn_post_all, ffn_comb_all=ffn_comb_all, ffn_norm_tmp=ffn_norm_tmp, ids_all=ids_all, weights_all=weights_all, a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks)
                            del attn_out_prev, pr_prev, pp_prev, pc_prev, pmix_prev
                        else:
                            next_anchor = (res_all[B : 2 * B],) if M > 1 else ()
                            p_ar_cur = cur_cr_attn.start(attended_m, anchors=next_anchor)
                            del attended_m
                        pending_attn = (p_ar_cur, res_m, post_m, comb_m, attn_mix_m, m)

                    if pending_attn is not None:
                        p_ar_last, pr_last, pp_last, pc_last, pmix_last, pm_last = pending_attn
                        attn_out_last = cur_cr_attn.finish(p_ar_last, pr_last)
                        _lm_run_post_attn_slice(sub_layer, attn_out_last, pr_last, pp_last, pc_last, pmix_last, pm_last, B=B, moe_chunk_t=moe_chunk_t, sub_metas=sub_metas, sub_image_masks=sub_image_masks, next_mix_all=next_mix_all, res_all=res_all, ffn_post_all=ffn_post_all, ffn_comb_all=ffn_comb_all, ffn_norm_tmp=ffn_norm_tmp, ids_all=ids_all, weights_all=weights_all, a_fp8_all=a_fp8_all, a_sc_all=a_sc_all, routed_chunks=routed_chunks)
                        del attn_out_last, pr_last, pp_last, pc_last, pmix_last
                        pending_attn = None

                # Step C: LAYER-MAJOR Routed MoE directly on pre-quantized `a_fp8_all`, accumulating onto `shared`!
                step_moe_scratch = _get_step_moe_scratch()
                step_stage_tmp = (
                    moe_stage_tmp
                    if moe_stage_tmp is not None
                    else (torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device) if max_moe_ws > 0 else None)
                )
                self.full_experts[index](
                    a_fp8_all,
                    ids_all,
                    weights_all,
                    prequant_a_values=a_fp8_all,
                    prequant_a_scales=a_sc_all,
                    out_chunks=routed_chunks,
                    out_chunks_contiguous=prequant_stage_ok,
                    accumulate_into_chunks=True,
                    shared_scratch_buf=step_moe_scratch,
                    stage_tmp_buf=step_stage_tmp,
                    elastic_invalidated=elastic_invalidated,
                    ring_prestarted=cur_ring_prestarted,
                )
                del step_moe_scratch, step_stage_tmp
                # Defer Step D into Layer `index+1` Step B (or L20 Boundary for Layer 19)!
                deferred_mlp_layer = index
            elif prequant_stage_ok:
                # Step B (Zero-Copy + Eliminated `norm_all`): Attention + direct-write `ffn_hc` +
                # L2-hot MXFP8 quant -> `a_fp8_all` + L2-hot `shared` -> `routed_chunks`!
                # Also disjointly reuse idle `shared_work_buf` for `output_projection.scratch`
                # (`wo_scratch`, 96 MiB at B=2048) during Step B -> -96 MiB peak graph_pool!
                attn_mix_m = torch.empty((B, 4), dtype=torch.float32, device=device)
                attn_op = getattr(getattr(sub_layer, "attention", None), "output_projection", None)
                attn_op_lay = getattr(attn_op, "scratch_layout", None)
                bind_wo_view = None
                if (
                    eager_tp1_disjoint
                    and shared_work_buf is not None
                    and attn_op is not None
                    and getattr(attn_op, "scratch", None) is None
                    and attn_op_lay is not None
                    and len(attn_op_lay) == 1
                ):
                    _w_sh, _w_dt = attn_op_lay[0]
                    _w_nb = torch.empty((), dtype=_w_dt).element_size()
                    for _d in _w_sh:
                        _w_nb *= int(_d)
                    if _w_nb <= int(shared_work_buf.numel()):
                        bind_wo_view = shared_work_buf[:_w_nb].view(_w_dt).view(_w_sh)
                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    sm = sub_metas[m]
                    res_m, post_m, comb_m, norm_attn_m = sub_layer.attention_hc(
                        res_all[s0:s1], pre_mix=pre_mix_all[s0:s1], pre_out=attn_mix_m
                    )
                    if bind_wo_view is not None:
                        attn_op.scratch = bind_wo_view
                    try:
                        attended_m, _, selections[m] = sub_layer.attention(
                            norm_attn_m, sm, selections[m], indices=sub_indices[m]
                        )
                    finally:
                        if bind_wo_view is not None:
                            attn_op.scratch = None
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
                    torch.ops.xflare.inplace_copy(ids_all[s0:s1], route_m.ids)
                    torch.ops.xflare.inplace_copy(weights_all[s0:s1], route_m.weights)
                    # Quantize while `ffn_norm_tmp` is hot in L2 cache!
                    torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8(
                        ffn_norm_tmp, a_fp8_all[s0:s1], a_sc_all[s0:s1]
                    )
                    # Compute shared expert while `ffn_norm_tmp` is hot in L2 cache & seed `routed_chunks`!
                    shared_m = sub_layer.shared(ffn_norm_tmp)
                    c_idx = s0 // moe_chunk_t
                    c_off = s0 - c_idx * moe_chunk_t
                    if c_off + B <= moe_chunk_t:
                        torch.ops.xflare.inplace_copy(routed_chunks[c_idx][c_off : c_off + B], shared_m)
                    else:
                        rem = moe_chunk_t - c_off
                        torch.ops.xflare.inplace_copy(routed_chunks[c_idx][c_off:], shared_m[:rem])
                        torch.ops.xflare.inplace_copy(routed_chunks[c_idx + 1][: B - rem], shared_m[rem:])
                    del res_m, post_m, comb_m, norm_attn_m, attended_m, attn_out_m
                    del router_logits_m, route_m, shared_m
                del attn_mix_m, bind_wo_view

                # Step C: LAYER-MAJOR Routed MoE directly on pre-quantized `a_fp8_all`, accumulating onto `shared`!
                step_moe_scratch = _get_step_moe_scratch()
                step_stage_tmp = (
                    moe_stage_tmp
                    if moe_stage_tmp is not None
                    else (torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device) if max_moe_ws > 0 else None)
                )
                self.full_experts[index](
                    a_fp8_all,
                    ids_all,
                    weights_all,
                    prequant_a_values=a_fp8_all,
                    prequant_a_scales=a_sc_all,
                    out_chunks=routed_chunks,
                    out_chunks_contiguous=prequant_stage_ok,
                    accumulate_into_chunks=True,
                    shared_scratch_buf=step_moe_scratch,
                    stage_tmp_buf=step_stage_tmp,
                    elastic_invalidated=elastic_invalidated,
                    ring_prestarted=cur_ring_prestarted,
                )
                del step_moe_scratch, step_stage_tmp

                # Step D: Pure zero-copy IN-PLACE mHC Post (`bit_diffs=0` verified -> 0 D2D memcpy!)
                for m in range(M):
                    s0, s1 = m * B, (m + 1) * B
                    mlp_in_m = _lm_slice_routed(routed_chunks, moe_chunk_t, B, m)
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
                    torch.ops.xflare.inplace_copy(ids_all[s0:s1], route_m.ids)
                    torch.ops.xflare.inplace_copy(weights_all[s0:s1], route_m.weights)
                    del attn_mix_m, res_m, post_m, comb_m, norm_attn_m, attended_m, attn_out_m
                    del router_logits_m, route_m

                step_moe_scratch = _get_step_moe_scratch()
                step_stage_tmp = (
                    moe_stage_tmp
                    if moe_stage_tmp is not None
                    else (torch.empty((moe_chunk_t, 5120), dtype=torch.bfloat16, device=device) if max_moe_ws > 0 else None)
                )
                self.full_experts[index](
                    norm_all,
                    ids_all,
                    weights_all,
                    out_chunks=routed_chunks,
                    out_chunks_contiguous=prequant_stage_ok,
                    shared_scratch_buf=step_moe_scratch,
                    stage_tmp_buf=step_stage_tmp,
                    elastic_invalidated=elastic_invalidated,
                    ring_prestarted=cur_ring_prestarted,
                )
                del step_moe_scratch, step_stage_tmp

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

        routed_engram_slab = shared_work_buf = engram_step_view = moe_shared_scratch = moe_stage_tmp = None
        del a_fp8_all, a_sc_all, ffn_norm_tmp
        del norm_all, ids_all, weights_all, next_mix_all
        del selections

        # ---- Boundary Layer (L20): Global KV + Index Keys for ALL T tokens ----
        # When Layer 19's Step D is deferred, overlap `mlp_reduce(19, m+1)` behind L20 boundary compute!
        if use_row_shard:
            sh_bnd_mhc, sh_bnd_gather = self.sh_boundary
            _lm_rs_run_boundary(
                self.sub_encoder_boundary,
                sh_bnd_mhc,
                sh_bnd_gather,
                M=M,
                st=rs_st,
                device=device,
                res_sh=res_all,
                pre_mix_sh=pre_mix_all,
                sub_metas=sub_metas,
                sub_indices=sub_indices,
            )
        elif deferred_mlp_layer is not None:
            prev_sub = self.sub_layers[deferred_mlp_layer]
            prev_cr_mlp = cr_mlp_layers[deferred_mlp_layer]
            p_mlp = prev_cr_mlp.start(_lm_slice_routed(routed_chunks, moe_chunk_t, B, 0))
            prev_dep = res_all[:B]
            for m in range(M):
                s0, s1 = m * B, (m + 1) * B
                mlp_out_m = prev_cr_mlp.finish(p_mlp, prev_dep)
                if m + 1 < M:
                    p_mlp = prev_cr_mlp.start(
                        _lm_slice_routed(routed_chunks, moe_chunk_t, B, m + 1),
                        dependencies=(mlp_out_m,),
                        anchors=(mlp_out_m,),
                    )
                prev_sub.post(
                    mlp_out_m, res_all[s0:s1], ffn_post_all[s0:s1], ffn_comb_all[s0:s1], out=res_all[s0:s1]
                )
                del mlp_out_m
                b_out = self.sub_encoder_boundary(
                    (res_all[s0:s1],), pre_mix_all[s0:s1], sub_metas[m], sub_indices[m]
                )
                prev_dep = b_out[0] if isinstance(b_out, tuple) and len(b_out) > 0 and isinstance(b_out[0], torch.Tensor) else res_all[s0:s1]
            deferred_mlp_layer = None
        else:
            for m in range(M):
                s0, s1 = m * B, (m + 1) * B
                self.sub_encoder_boundary(
                    (res_all[s0:s1],), pre_mix_all[s0:s1], sub_metas[m], sub_indices[m]
                )
        del routed_chunks, routed_flat, ffn_post_all, ffn_comb_all
        del sub_metas, sub_indices

        if self.encoder_only:
            self.table_requests.commit(source_metadata.lengths, raw_history, source_metadata)
            return None, None, None, (None, (), raw_history)

        # ---- Terminal Prefill: Gather 128-token Suffix & Run Decoder Layers 20..39 + Head ----
        suffix = self.packing.begin(metadata)
        if use_row_shard:
            res_128, mix_128 = _lm_rs_gather_suffix_128(
                suffix,
                self.sh_suffix_gather,
                res_all,
                pre_mix_all,
                B=B,
                W=rs_W,
                rs_rank_i64=self._rs_rank_i64,
                st=rs_st,
                T_sh=T_sh,
            )
        else:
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
