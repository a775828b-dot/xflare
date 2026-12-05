# SPDX-License-Identifier: Apache-2.0
"""Lazy-compiled SM120 Hybrid MoE CUDA custom ops registered with `torch.library`.

IMPORTANT: `load_hybrid_ops()` MUST be invoked inside Ignition's `with ModuleImages():`
context so CUPTI captures the loaded SM120 cubins for pure-Rust Helios Core export!
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load as load_cpp_ext

_EXT: Any = None
_OPS_REGISTERED = False

_DEFAULT_EXT_BUILD = Path(os.environ.get("XFLARE_EXT_BUILD_DIR", "/data/fast/nvme1/xflare-env/ext/hybrid_moe"))
_CU_SOURCE = Path(__file__).resolve().parent.parent.parent / "csrc" / "hybrid_moe" / "xflare_hybrid_ops.cu"


def load_hybrid_ops() -> Any:
    """Compile (once, cached) and load the `xflare_hybrid_ops` SM120 CUDA extension."""
    global _EXT
    if _EXT is not None:
        return _EXT
    _DEFAULT_EXT_BUILD.mkdir(parents=True, exist_ok=True)
    _EXT = load_cpp_ext(
        name="xflare_hybrid_ops",
        sources=[str(_CU_SOURCE)],
        build_directory=str(_DEFAULT_EXT_BUILD),
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_120,code=sm_120",
            "-gencode=arch=compute_120,code=compute_120",
        ],
        verbose=False,
    )
    ensure_custom_ops_registered()
    return _EXT


def ensure_custom_ops_registered() -> None:
    """Register `xflare::*` custom ops + FakeTensor meta implementations for `torch.compile`."""
    global _OPS_REGISTERED
    if _OPS_REGISTERED:
        return

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights"),
    )
    def _hybrid_moe_dispatch(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            local_ids,
            local_weights,
            int(layer_id),
        )

    @_hybrid_moe_dispatch.register_fake
    def _hybrid_moe_dispatch_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch_v4",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights"),
    )
    def _hybrid_moe_dispatch_v4(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1_fp4: torch.Tensor,
        w1_bs: torch.Tensor,
        w2_fp4: torch.Tensor,
        w2_bs: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch_v4(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            w1_fp4,
            w1_bs,
            w2_fp4,
            w2_bs,
            local_ids,
            local_weights,
            int(layer_id),
            int(hot_slots),
        )

    @_hybrid_moe_dispatch_v4.register_fake
    def _hybrid_moe_dispatch_v4_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1_fp4: torch.Tensor,
        w1_bs: torch.Tensor,
        w2_fp4: torch.Tensor,
        w2_bs: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch_v5",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights"),
    )
    def _hybrid_moe_dispatch_v5(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1_fp4: torch.Tensor,
        w1_bs: torch.Tensor,
        w2_fp4: torch.Tensor,
        w2_bs: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch_v5(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            w1_fp4,
            w1_bs,
            w2_fp4,
            w2_bs,
            tile_eids_2d,
            tile_maps_2d,
            local_ids,
            local_weights,
            int(layer_id),
            int(hot_slots),
        )

    @_hybrid_moe_dispatch_v5.register_fake
    def _hybrid_moe_dispatch_v5_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1_fp4: torch.Tensor,
        w1_bs: torch.Tensor,
        w2_fp4: torch.Tensor,
        w2_bs: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_combine",
        mutates_args=("mailbox_u8", "out_bf16"),
    )
    def _hybrid_moe_combine(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_combine(mailbox_u8, dev_seq_state, out_bf16, int(timeout_ns))

    @_hybrid_moe_combine.register_fake
    def _hybrid_moe_combine_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_chunked_cpu",
        mutates_args=("mailbox_u8", "dev_seq_state", "out_bf16"),
    )
    def _hybrid_moe_chunked_cpu(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        out_bf16: torch.Tensor,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_chunked_cpu(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            out_bf16,
            int(layer_id),
            int(timeout_ns),
        )

    @_hybrid_moe_chunked_cpu.register_fake
    def _hybrid_moe_chunked_cpu_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        out_bf16: torch.Tensor,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_request",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_stage_request(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        layer_id: int,
        slab_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_request(mailbox_u8, dev_seq_state, tile_expert_ids, int(layer_id), int(slab_id))

    @_hybrid_stage_request.register_fake
    def _hybrid_stage_request_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        layer_id: int,
        slab_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_dma_request",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_stage_dma_request(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        next_tile_expert_ids: torch.Tensor,
        s0_w1: torch.Tensor,
        s0_s1: torch.Tensor,
        s0_w2: torch.Tensor,
        s0_s2: torch.Tensor,
        s1_w1: torch.Tensor,
        s1_s1: torch.Tensor,
        s1_w2: torch.Tensor,
        s1_s2: torch.Tensor,
        has_next: int,
        layer_id: int,
        buf_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_dma_request(
            mailbox_u8,
            dev_seq_state,
            tile_expert_ids,
            next_tile_expert_ids,
            s0_w1,
            s0_s1,
            s0_w2,
            s0_s2,
            s1_w1,
            s1_s1,
            s1_w2,
            s1_s2,
            int(has_next),
            int(layer_id),
            int(buf_id),
        )

    @_hybrid_stage_dma_request.register_fake
    def _hybrid_stage_dma_request_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        next_tile_expert_ids: torch.Tensor,
        s0_w1: torch.Tensor,
        s0_s1: torch.Tensor,
        s0_w2: torch.Tensor,
        s0_s2: torch.Tensor,
        s1_w1: torch.Tensor,
        s1_s1: torch.Tensor,
        s1_w2: torch.Tensor,
        s1_s2: torch.Tensor,
        has_next: int,
        layer_id: int,
        buf_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_wait",
        mutates_args=("mailbox_u8",),
    )
    def _hybrid_stage_wait(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_wait(mailbox_u8, dev_seq_state, int(timeout_ns))

    @_hybrid_stage_wait.register_fake
    def _hybrid_stage_wait_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_copy_to_gpu",
        mutates_args=("dst_w1", "dst_s1", "dst_w2", "dst_s2"),
    )
    def _hybrid_stage_copy_to_gpu(
        stage_slab_u8: torch.Tensor,
        slab_id: int,
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_copy_to_gpu(stage_slab_u8, int(slab_id), dst_w1, dst_s1, dst_w2, dst_s2)

    @_hybrid_stage_copy_to_gpu.register_fake
    def _hybrid_stage_copy_to_gpu_fake(
        stage_slab_u8: torch.Tensor,
        slab_id: int,
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_remap",
        mutates_args=("local_ids", "local_weights"),
    )
    def _hybrid_stage_remap(
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        tile_slot_map: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_remap(
            route_ids.contiguous(),
            route_weights.contiguous(),
            tile_slot_map,
            local_ids,
            local_weights,
        )

    @_hybrid_stage_remap.register_fake
    def _hybrid_stage_remap_fake(
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        tile_slot_map: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_quantize_bf16_to_mxfp8",
        mutates_args=("out_fp8", "out_scales"),
    )
    def _hybrid_quantize_bf16_to_mxfp8(
        x_bf16: torch.Tensor,
        out_fp8: torch.Tensor,
        out_scales: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_quantize_bf16_to_mxfp8(x_bf16.contiguous(), out_fp8, out_scales)

    @_hybrid_quantize_bf16_to_mxfp8.register_fake
    def _hybrid_quantize_bf16_to_mxfp8_fake(
        x_bf16: torch.Tensor,
        out_fp8: torch.Tensor,
        out_scales: torch.Tensor,
    ) -> None:
        return None

    _OPS_REGISTERED = True
