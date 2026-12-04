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

    _OPS_REGISTERED = True
