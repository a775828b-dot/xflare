# SPDX-License-Identifier: Apache-2.0
"""Lazy-compiled SM120 Hybrid MoE CUDA custom ops registered with `torch.library`.

IMPORTANT: `load_hybrid_ops()` MUST be invoked inside Ignition's `with ModuleImages():`
context so CUPTI captures the loaded SM120 cubins for pure-Rust Helios Core export!
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

try:
    import torch
    from torch.utils.cpp_extension import load as load_cpp_ext
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    load_cpp_ext = None  # type: ignore[assignment]

_EXT: Any = None
_OPS_REGISTERED = False
_ELASTIC_STREAMS: dict[int, torch.cuda.Stream] = {}
_PREGATE_STREAMS: dict[int, torch.cuda.Stream] = {}
_PERSISTING_L2_CONFIGURED: set[int] = set()


def get_elastic_stream(device: torch.device | int = 0) -> torch.cuda.Stream:
    """Return a pre-created per-device auxiliary CUDA stream (capture-safe, never created during graph capture)."""
    if isinstance(device, int):
        idx = device
        dev = torch.device("cuda", idx)
    else:
        idx = int(device.index if device.index is not None else torch.cuda.current_device())
        dev = device
    st = _ELASTIC_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device=dev)
        _ELASTIC_STREAMS[idx] = st
    return st


def get_pregate_stream(device: torch.device | int = 0) -> torch.cuda.Stream:
    """Return a pre-created high-priority per-device Pre-Gate CUDA stream (capture-safe)."""
    idx = device if isinstance(device, int) else int(device.index if device.index is not None else torch.cuda.current_device())
    st = _PREGATE_STREAMS.get(idx)
    if st is None:
        st = torch.cuda.Stream(device=torch.device("cuda", idx), priority=-1)
        _PREGATE_STREAMS[idx] = st
    return st


def _ensure_sm120_cuda_home() -> None:
    """Locate bundled `nvidia/cu13` toolkit when default `/usr` nvcc predates SM120a."""
    import site
    import torch.utils.cpp_extension as ce

    cur = os.environ.get("CUDA_HOME") or getattr(ce, "CUDA_HOME", None) or ""
    if not cur or cur == "/usr":
        for sp in site.getsitepackages():
            cu13 = Path(sp) / "nvidia" / "cu13"
            if (cu13 / "bin" / "nvcc").is_file():
                os.environ["CUDA_HOME"] = str(cu13)
                ce.CUDA_HOME = str(cu13)
                os.environ["PATH"] = f"{cu13 / 'bin'}:{os.environ.get('PATH', '')}"
                break


def configure_persisting_l2(device: torch.device | int | None = None) -> int:
    """Idempotently reserve SM120 hardware Persisting L2 cache (`XFLARE_PERSISTING_L2_MIB=auto`).

    Queries `cudaDevAttrMaxPersistingL2CacheSize (108)` and configures
    `cudaLimitPersistingL2CacheSize (0x06)` directly via `libcudart` (zero `libds41_asm.so`
    dependency). Auto-clamps to device hardware limit (60.0 MiB on RTX PRO 5000, 80+ MiB on PRO 6000).
    """
    if torch is None or not torch.cuda.is_available():
        return 0
    if device is None:
        idx = int(torch.cuda.current_device())
    elif isinstance(device, int):
        idx = device
    else:
        idx = int(device.index if device.index is not None else torch.cuda.current_device())
    if idx in _PERSISTING_L2_CONFIGURED:
        return 0
    raw = os.environ.get("XFLARE_PERSISTING_L2_MIB", "auto").strip().lower()
    if raw in ("0", "off", "false", "none"):
        _PERSISTING_L2_CONFIGURED.add(idx)
        return 0
    import ctypes

    try:
        cudart = None
        for libname in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
            try:
                cudart = ctypes.CDLL(libname)
                break
            except OSError:
                continue
        if cudart is None:
            import site

            for sp in site.getsitepackages():
                cand = Path(sp) / "nvidia" / "cu13" / "lib" / "libcudart.so.13"
                if cand.is_file():
                    cudart = ctypes.CDLL(str(cand))
                    break
        if cudart is None:
            return 0
        torch.cuda.set_device(idx)
        max_bytes = ctypes.c_int(0)
        rc_attr = cudart.cudaDeviceGetAttribute(ctypes.byref(max_bytes), ctypes.c_int(108), ctypes.c_int(idx))
        if rc_attr != 0 or max_bytes.value <= 0:
            return 0
        if raw in ("", "auto"):
            target_bytes = int(max_bytes.value)
        else:
            req_mib = float(raw)
            if req_mib <= 0.0:
                _PERSISTING_L2_CONFIGURED.add(idx)
                return 0
            target_bytes = min(int(req_mib * 1024.0 * 1024.0), int(max_bytes.value))
        rc_set = cudart.cudaDeviceSetLimit(ctypes.c_int(6), ctypes.c_size_t(target_bytes))
        if rc_set == 0:
            _PERSISTING_L2_CONFIGURED.add(idx)
            print(
                f"[xflare-l2] Reserved Persisting L2 on cuda:{idx}: "
                f"{target_bytes / (1024 * 1024):.1f} MiB (max={max_bytes.value / (1024 * 1024):.1f} MiB)",
                flush=True,
            )
            return target_bytes
    except Exception:
        pass
    return 0


_DEFAULT_EXT_BUILD = Path(os.environ.get("XFLARE_EXT_BUILD_DIR", str(Path(os.environ.get("XFLARE_ENV_ROOT", "/data/fast/nvme1/xflare-env")) / "ext" / "hybrid_moe")))
_CU_SOURCE = Path(__file__).resolve().parent.parent.parent / "csrc" / "hybrid_moe" / "xflare_hybrid_ops.cu"


def load_hybrid_ops() -> Any:
    """Compile (once, cached) and load the `xflare_hybrid_ops` SM120 CUDA extension."""
    global _EXT
    if _EXT is not None:
        return _EXT
    _ensure_sm120_cuda_home()
    _DEFAULT_EXT_BUILD.mkdir(parents=True, exist_ok=True)
    _EXT = load_cpp_ext(
        name="xflare_hybrid_ops",
        sources=[str(_CU_SOURCE)],
        build_directory=str(_DEFAULT_EXT_BUILD),
        extra_include_paths=[str(_CU_SOURCE.parent)],
        extra_cuda_cflags=[
            "-O3",
            "--use_fast_math",
            "-gencode=arch=compute_120a,code=sm_120a",
        ],
        verbose=False,
    )
    ensure_custom_ops_registered()
    if torch.cuda.is_available():
        dev = torch.cuda.current_device()
        get_elastic_stream(dev)
        get_pregate_stream(dev)
        configure_persisting_l2(dev)
    return _EXT


def ensure_custom_ops_registered() -> None:
    """Register `xflare::*` custom ops + FakeTensor meta implementations for `torch.compile`."""
    global _OPS_REGISTERED
    if _OPS_REGISTERED or torch is None:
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
        "xflare::hybrid_moe_batch_prefill_dispatch",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights", "miss_ids", "cpu_out_tmp"),
    )
    def _hybrid_moe_batch_prefill_dispatch(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        miss_ids: torch.Tensor,
        cpu_out_tmp: torch.Tensor,
        layer_id: int,
        hot_slots: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_batch_prefill_dispatch(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            local_ids,
            local_weights,
            miss_ids,
            cpu_out_tmp,
            int(layer_id),
            int(hot_slots),
        )

    @_hybrid_moe_batch_prefill_dispatch.register_fake
    def _hybrid_moe_batch_prefill_dispatch_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        miss_ids: torch.Tensor,
        cpu_out_tmp: torch.Tensor,
        layer_id: int,
        hot_slots: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_batch_prefill_combine",
        mutates_args=("mailbox_u8", "dev_seq_state", "out_bf16"),
    )
    def _hybrid_moe_batch_prefill_combine(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        cpu_out_tmp: torch.Tensor,
        x_keepalive: torch.Tensor,
        miss_ids_keepalive: torch.Tensor,
        weights_keepalive: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_batch_prefill_combine(
            mailbox_u8,
            dev_seq_state,
            out_bf16,
            cpu_out_tmp,
            x_keepalive,
            miss_ids_keepalive,
            weights_keepalive,
            int(timeout_ns),
        )

    @_hybrid_moe_batch_prefill_combine.register_fake
    def _hybrid_moe_batch_prefill_combine_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        cpu_out_tmp: torch.Tensor,
        x_keepalive: torch.Tensor,
        miss_ids_keepalive: torch.Tensor,
        weights_keepalive: torch.Tensor,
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

    @torch.library.custom_op(
        "xflare::hybrid_sparse_add",
        mutates_args=("out_bf16",),
    )
    def _hybrid_sparse_add(
        out_bf16: torch.Tensor,
        src_bf16: torch.Tensor,
        stage_ids: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_sparse_add(out_bf16, src_bf16, stage_ids)

    @_hybrid_sparse_add.register_fake
    def _hybrid_sparse_add_fake(
        out_bf16: torch.Tensor,
        src_bf16: torch.Tensor,
        stage_ids: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_cpushare_start",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_cpushare_start(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        tmp_bf16: torch.Tensor,
        tile0_eids: torch.Tensor,
        tile1_eids: torch.Tensor,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_cpushare_start(
            mailbox_u8, dev_seq_state, x_bf16, route_ids, route_weights, tmp_bf16,
            tile0_eids, tile1_eids, int(layer_id), int(timeout_ns),
        )

    @_hybrid_cpushare_start.register_fake
    def _hybrid_cpushare_start_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        tmp_bf16: torch.Tensor,
        tile0_eids: torch.Tensor,
        tile1_eids: torch.Tensor,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_cpushare_start_mxfp8",
        mutates_args=("mailbox_u8", "dev_seq_state", "tmp_bf16"),
    )
    def _hybrid_cpushare_start_mxfp8(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        a_fp8: torch.Tensor,
        a_sc: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        tmp_bf16: torch.Tensor,
        tile0_eids: torch.Tensor,
        tile1_eids: torch.Tensor,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_cpushare_start_mxfp8(
            mailbox_u8, dev_seq_state, a_fp8, a_sc, route_ids, route_weights, tmp_bf16,
            tile0_eids, tile1_eids, int(layer_id), int(timeout_ns),
        )

    @_hybrid_cpushare_start_mxfp8.register_fake
    def _hybrid_cpushare_start_mxfp8_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        a_fp8: torch.Tensor,
        a_sc: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        tmp_bf16: torch.Tensor,
        tile0_eids: torch.Tensor,
        tile1_eids: torch.Tensor,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_cpushare_collect_batch",
        mutates_args=("mailbox_u8", "dev_seq_state", "out0", "out1", "out2", "out3"),
    )
    def _hybrid_cpushare_collect_batch(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out0: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor,
        out3: torch.Tensor,
        tmp_bf16: torch.Tensor,
        batch_idx: int,
        chunk_tokens: int,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_cpushare_collect_batch(
            mailbox_u8, dev_seq_state, out0, out1, out2, out3, tmp_bf16,
            int(batch_idx), int(chunk_tokens), int(layer_id), int(timeout_ns),
        )

    @_hybrid_cpushare_collect_batch.register_fake
    def _hybrid_cpushare_collect_batch_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out0: torch.Tensor,
        out1: torch.Tensor,
        out2: torch.Tensor,
        out3: torch.Tensor,
        tmp_bf16: torch.Tensor,
        batch_idx: int,
        chunk_tokens: int,
        layer_id: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_ingest_prefill",
        mutates_args=("ring_tokens", "ring_meta", "ht_5gram", "ht_3gram", "slot_tail", "slot_meta"),
    )
    def _hybrid_recall_ingest_prefill(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        token_ids: torch.Tensor,
        live_counts: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_ingest_prefill(
            ring_tokens, ring_meta, ht_5gram, ht_3gram, slot_tail, slot_meta,
            token_ids.to(torch.int64).contiguous(), live_counts.to(torch.int32).contiguous(),
            row_slot_ids.to(torch.int32).contiguous(), row_generations.to(torch.int64).contiguous(),
        )

    @_hybrid_recall_ingest_prefill.register_fake
    def _hybrid_recall_ingest_prefill_fake(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        token_ids: torch.Tensor,
        live_counts: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_ingest_prefill_packed",
        mutates_args=("ring_tokens", "ring_meta", "ht_5gram", "ht_3gram", "slot_tail", "slot_meta"),
    )
    def _hybrid_recall_ingest_prefill_packed(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        token_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        lengths: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_ingest_prefill_packed(
            ring_tokens,
            ring_meta,
            ht_5gram,
            ht_3gram,
            slot_tail,
            slot_meta,
            token_ids.to(torch.int64).contiguous(),
            query_start_loc.to(torch.int32).contiguous(),
            lengths.to(torch.int32).contiguous(),
            row_slot_ids.to(torch.int32).contiguous(),
            row_generations.to(torch.int64).contiguous(),
        )

    @_hybrid_recall_ingest_prefill_packed.register_fake
    def _hybrid_recall_ingest_prefill_packed_fake(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        token_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        lengths: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_propose_override",
        mutates_args=("ring_meta", "candidates", "drafts", "valid", "probabilities", "confidence"),
    )
    def _hybrid_recall_propose_override(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_propose_override(
            ring_tokens, ring_meta, ht_5gram, ht_3gram, slot_tail, slot_meta,
            row_slot_ids.to(torch.int32).contiguous(), row_generations.to(torch.int64).contiguous(),
            submitted.to(torch.bool).contiguous(),
            candidates, drafts, valid, probabilities, confidence,
        )

    @_hybrid_recall_propose_override.register_fake
    def _hybrid_recall_propose_override_fake(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_propose_override_vp",
        mutates_args=(
            "ring_meta",
            "candidates",
            "drafts",
            "valid",
            "probabilities",
            "confidence",
            "tile_masses",
            "norm_stats",
        ),
    )
    def _hybrid_recall_propose_override_vp(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
        vocab_offset: torch.Tensor,
        tile_masses: torch.Tensor,
        norm_stats: torch.Tensor,
        full_vocab_size: int,
        deferred_norm: bool,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_propose_override_vp(
            ring_tokens,
            ring_meta,
            ht_5gram,
            ht_3gram,
            slot_tail,
            slot_meta,
            row_slot_ids.to(torch.int32).contiguous(),
            row_generations.to(torch.int64).contiguous(),
            submitted.to(torch.bool).contiguous(),
            candidates,
            drafts,
            valid,
            probabilities,
            confidence,
            vocab_offset.to(torch.int32).contiguous(),
            tile_masses,
            norm_stats,
            int(full_vocab_size),
            bool(deferred_norm),
        )

    @_hybrid_recall_propose_override_vp.register_fake
    def _hybrid_recall_propose_override_vp_fake(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
        vocab_offset: torch.Tensor,
        tile_masses: torch.Tensor,
        norm_stats: torch.Tensor,
        full_vocab_size: int,
        deferred_norm: bool,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_ingest_decode",
        mutates_args=("ring_tokens", "ring_meta", "ht_5gram", "ht_3gram", "slot_tail", "slot_meta"),
    )
    def _hybrid_recall_ingest_decode(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        candidates: torch.Tensor,
        emitted_ids: torch.Tensor,
        emitted_count: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_ingest_decode(
            ring_tokens, ring_meta, ht_5gram, ht_3gram, slot_tail, slot_meta,
            row_slot_ids.to(torch.int32).contiguous(), row_generations.to(torch.int64).contiguous(),
            candidates.to(torch.int64).contiguous(), emitted_ids.to(torch.int64).contiguous(),
            emitted_count.to(torch.int32).contiguous(),
        )

    @_hybrid_recall_ingest_decode.register_fake
    def _hybrid_recall_ingest_decode_fake(
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        candidates: torch.Tensor,
        emitted_ids: torch.Tensor,
        emitted_count: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_ingest_prefill_sam",
        mutates_args=("mailbox_u8", "ring_tokens", "ring_meta", "ht_5gram", "ht_3gram", "slot_tail", "slot_meta"),
    )
    def _hybrid_recall_ingest_prefill_sam(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        token_ids: torch.Tensor,
        live_counts: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_ingest_prefill_sam(
            mailbox_u8,
            ring_tokens, ring_meta, ht_5gram, ht_3gram, slot_tail, slot_meta,
            token_ids.to(torch.int64).contiguous(), live_counts.to(torch.int32).contiguous(),
            row_slot_ids.to(torch.int32).contiguous(), row_generations.to(torch.int64).contiguous(),
        )

    @_hybrid_recall_ingest_prefill_sam.register_fake
    def _hybrid_recall_ingest_prefill_sam_fake(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        token_ids: torch.Tensor,
        live_counts: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_propose_override_sam",
        mutates_args=(
            "mailbox_u8",
            "ring_meta",
            "candidates",
            "drafts",
            "valid",
            "probabilities",
            "confidence",
            "causal_confidence",
        ),
    )
    def _hybrid_recall_propose_override_sam(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
        causal_confidence: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_propose_override_sam(
            mailbox_u8,
            ring_tokens, ring_meta, ht_5gram, ht_3gram, slot_tail, slot_meta,
            row_slot_ids.to(torch.int32).contiguous(), row_generations.to(torch.int64).contiguous(),
            submitted.to(torch.bool).contiguous(),
            candidates, drafts, valid, probabilities, confidence, causal_confidence,
        )

    @_hybrid_recall_propose_override_sam.register_fake
    def _hybrid_recall_propose_override_sam_fake(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
        causal_confidence: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_propose_override_vp_sam",
        mutates_args=(
            "mailbox_u8",
            "ring_meta",
            "candidates",
            "drafts",
            "valid",
            "probabilities",
            "confidence",
            "causal_confidence",
            "tile_masses",
            "norm_stats",
        ),
    )
    def _hybrid_recall_propose_override_vp_sam(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
        causal_confidence: torch.Tensor,
        vocab_offset: torch.Tensor,
        tile_masses: torch.Tensor,
        norm_stats: torch.Tensor,
        full_vocab_size: int,
        deferred_norm: bool,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_propose_override_vp_sam(
            mailbox_u8,
            ring_tokens,
            ring_meta,
            ht_5gram,
            ht_3gram,
            slot_tail,
            slot_meta,
            row_slot_ids.to(torch.int32).contiguous(),
            row_generations.to(torch.int64).contiguous(),
            submitted.to(torch.bool).contiguous(),
            candidates,
            drafts,
            valid,
            probabilities,
            confidence,
            causal_confidence,
            vocab_offset.to(torch.int32).contiguous(),
            tile_masses,
            norm_stats,
            int(full_vocab_size),
            bool(deferred_norm),
        )

    @_hybrid_recall_propose_override_vp_sam.register_fake
    def _hybrid_recall_propose_override_vp_sam_fake(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        submitted: torch.Tensor,
        candidates: torch.Tensor,
        drafts: torch.Tensor,
        valid: torch.Tensor,
        probabilities: torch.Tensor,
        confidence: torch.Tensor,
        causal_confidence: torch.Tensor,
        vocab_offset: torch.Tensor,
        tile_masses: torch.Tensor,
        norm_stats: torch.Tensor,
        full_vocab_size: int,
        deferred_norm: bool,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_recall_ingest_decode_sam",
        mutates_args=("mailbox_u8", "ring_tokens", "ring_meta", "ht_5gram", "ht_3gram", "slot_tail", "slot_meta"),
    )
    def _hybrid_recall_ingest_decode_sam(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        candidates: torch.Tensor,
        emitted_ids: torch.Tensor,
        emitted_count: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_recall_ingest_decode_sam(
            mailbox_u8,
            ring_tokens, ring_meta, ht_5gram, ht_3gram, slot_tail, slot_meta,
            row_slot_ids.to(torch.int32).contiguous(), row_generations.to(torch.int64).contiguous(),
            candidates.to(torch.int64).contiguous(), emitted_ids.to(torch.int64).contiguous(),
            emitted_count.to(torch.int32).contiguous(),
        )

    @_hybrid_recall_ingest_decode_sam.register_fake
    def _hybrid_recall_ingest_decode_sam_fake(
        mailbox_u8: torch.Tensor,
        ring_tokens: torch.Tensor,
        ring_meta: torch.Tensor,
        ht_5gram: torch.Tensor,
        ht_3gram: torch.Tensor,
        slot_tail: torch.Tensor,
        slot_meta: torch.Tensor,
        row_slot_ids: torch.Tensor,
        row_generations: torch.Tensor,
        candidates: torch.Tensor,
        emitted_ids: torch.Tensor,
        emitted_count: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_causal_draft_truncate",
        mutates_args=("mailbox_u8", "eff_prefix_limits"),
    )
    def _hybrid_causal_draft_truncate(
        mailbox_u8: torch.Tensor,
        causal_confidence: torch.Tensor,
        submitted: torch.Tensor,
        prefix_limits: torch.Tensor,
        eff_prefix_limits: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_causal_draft_truncate(
            mailbox_u8,
            causal_confidence.contiguous(),
            submitted.to(torch.bool).contiguous(),
            prefix_limits.to(torch.int32).contiguous(),
            eff_prefix_limits,
        )

    @_hybrid_causal_draft_truncate.register_fake
    def _hybrid_causal_draft_truncate_fake(
        mailbox_u8: torch.Tensor,
        causal_confidence: torch.Tensor,
        submitted: torch.Tensor,
        prefix_limits: torch.Tensor,
        eff_prefix_limits: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_causal_draft_truncate_and_publish",
        mutates_args=(
            "mailbox_u8",
            "confidence_output",
            "proposal_valid",
            "conf_alloc_out",
            "eff_prefix_limits",
        ),
    )
    def _hybrid_causal_draft_truncate_and_publish(
        mailbox_u8: torch.Tensor,
        causal_confidence: torch.Tensor,
        submitted: torch.Tensor,
        prefix_limits: torch.Tensor,
        frame: torch.Tensor,
        confidence_output: torch.Tensor,
        proposal_valid: torch.Tensor,
        conf_alloc_out: torch.Tensor,
        eff_prefix_limits: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_causal_draft_truncate_and_publish(
            mailbox_u8,
            causal_confidence.contiguous(),
            submitted.to(torch.bool).contiguous(),
            prefix_limits.to(torch.int32).contiguous(),
            frame.contiguous(),
            confidence_output,
            proposal_valid,
            conf_alloc_out,
            eff_prefix_limits,
        )

    @_hybrid_causal_draft_truncate_and_publish.register_fake
    def _hybrid_causal_draft_truncate_and_publish_fake(
        mailbox_u8: torch.Tensor,
        causal_confidence: torch.Tensor,
        submitted: torch.Tensor,
        prefix_limits: torch.Tensor,
        frame: torch.Tensor,
        confidence_output: torch.Tensor,
        proposal_valid: torch.Tensor,
        conf_alloc_out: torch.Tensor,
        eff_prefix_limits: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch_v9",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights"),
    )
    def _hybrid_moe_dispatch_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
        expert_format: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch_v9(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            w1,
            s1,
            g1,
            w2,
            s2,
            g2,
            tile_eids_2d,
            tile_maps_2d,
            local_ids,
            local_weights,
            int(layer_id),
            int(hot_slots),
            int(expert_format),
        )

    @_hybrid_moe_dispatch_v9.register_fake
    def _hybrid_moe_dispatch_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
        expert_format: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_chunked_cpu_v9",
        mutates_args=("mailbox_u8", "dev_seq_state", "out_bf16"),
    )
    def _hybrid_moe_chunked_cpu_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        out_bf16: torch.Tensor,
        layer_id: int,
        hot_slots: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_chunked_cpu_v9(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            out_bf16,
            int(layer_id),
            int(hot_slots),
            int(timeout_ns),
        )

    @_hybrid_moe_chunked_cpu_v9.register_fake
    def _hybrid_moe_chunked_cpu_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        out_bf16: torch.Tensor,
        layer_id: int,
        hot_slots: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_dma_request_v9",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_stage_dma_request_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        next_tile_expert_ids: torch.Tensor,
        s0_w1: torch.Tensor,
        s0_s1: torch.Tensor,
        s0_g1: torch.Tensor,
        s0_w2: torch.Tensor,
        s0_s2: torch.Tensor,
        s0_g2: torch.Tensor,
        s1_w1: torch.Tensor,
        s1_s1: torch.Tensor,
        s1_g1: torch.Tensor,
        s1_w2: torch.Tensor,
        s1_s2: torch.Tensor,
        s1_g2: torch.Tensor,
        expert_format: int,
        has_next: int,
        layer_id: int,
        buf_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_dma_request_v9(
            mailbox_u8,
            dev_seq_state,
            tile_expert_ids.contiguous(),
            next_tile_expert_ids.contiguous(),
            s0_w1,
            s0_s1,
            s0_g1,
            s0_w2,
            s0_s2,
            s0_g2,
            s1_w1,
            s1_s1,
            s1_g1,
            s1_w2,
            s1_s2,
            s1_g2,
            int(expert_format),
            int(has_next),
            int(layer_id),
            int(buf_id),
        )

    @_hybrid_stage_dma_request_v9.register_fake
    def _hybrid_stage_dma_request_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        next_tile_expert_ids: torch.Tensor,
        s0_w1: torch.Tensor,
        s0_s1: torch.Tensor,
        s0_g1: torch.Tensor,
        s0_w2: torch.Tensor,
        s0_s2: torch.Tensor,
        s0_g2: torch.Tensor,
        s1_w1: torch.Tensor,
        s1_s1: torch.Tensor,
        s1_g1: torch.Tensor,
        s1_w2: torch.Tensor,
        s1_s2: torch.Tensor,
        s1_g2: torch.Tensor,
        expert_format: int,
        has_next: int,
        layer_id: int,
        buf_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_fast_copy_requests",
        mutates_args=("mailbox",),
    )
    def _hybrid_fast_copy_requests(
        ids: torch.Tensor,
        live_rows: torch.Tensor,
        mailbox: torch.Tensor,
        n: int,
        has_limit: bool,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_fast_copy_requests(
            ids.contiguous(),
            live_rows,
            mailbox,
            int(n),
            bool(has_limit),
        )

    @_hybrid_fast_copy_requests.register_fake
    def _hybrid_fast_copy_requests_fake(
        ids: torch.Tensor,
        live_rows: torch.Tensor,
        mailbox: torch.Tensor,
        n: int,
        has_limit: bool,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch_v9_elastic",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights"),
    )
    def _hybrid_moe_dispatch_v9_elastic(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        ew1: torch.Tensor,
        es1: torch.Tensor,
        eg1: torch.Tensor,
        ew2: torch.Tensor,
        es2: torch.Tensor,
        eg2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        base_hot_slots: int,
        elastic_slots: int,
        expert_format: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch_v9_elastic(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            w1,
            s1,
            g1,
            w2,
            s2,
            g2,
            ew1,
            es1,
            eg1,
            ew2,
            es2,
            eg2,
            tile_eids_2d,
            tile_maps_2d,
            local_ids,
            local_weights,
            int(layer_id),
            int(base_hot_slots),
            int(elastic_slots),
            int(expert_format),
        )

    @_hybrid_moe_dispatch_v9_elastic.register_fake
    def _hybrid_moe_dispatch_v9_elastic_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        ew1: torch.Tensor,
        es1: torch.Tensor,
        eg1: torch.Tensor,
        ew2: torch.Tensor,
        es2: torch.Tensor,
        eg2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        layer_id: int,
        base_hot_slots: int,
        elastic_slots: int,
        expert_format: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_elastic_invalidate_sync",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_elastic_invalidate_sync(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_elastic_invalidate_sync(mailbox_u8, dev_seq_state, int(timeout_ns))

    @_hybrid_elastic_invalidate_sync.register_fake
    def _hybrid_elastic_invalidate_sync_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_ring_prefetch_v9",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_stage_ring_prefetch_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        buf_stride: int,
        s1_off: int,
        g1_off: int,
        w2_off: int,
        s2_off: int,
        g2_off: int,
        num_bufs: int,
        num_prefetch: int,
        expert_format: int,
        layer_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_ring_prefetch_v9(
            mailbox_u8,
            dev_seq_state,
            tile_eids_2d,
            stage_arena_u8,
            int(buf_stride),
            int(s1_off),
            int(g1_off),
            int(w2_off),
            int(s2_off),
            int(g2_off),
            int(num_bufs),
            int(num_prefetch),
            int(expert_format),
            int(layer_id),
        )

    @_hybrid_stage_ring_prefetch_v9.register_fake
    def _hybrid_stage_ring_prefetch_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        buf_stride: int,
        s1_off: int,
        g1_off: int,
        w2_off: int,
        s2_off: int,
        g2_off: int,
        num_bufs: int,
        num_prefetch: int,
        expert_format: int,
        layer_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_ring_tile_v9",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_stage_ring_tile_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        next_tile_expert_ids: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        buf_stride: int,
        s1_off: int,
        g1_off: int,
        w2_off: int,
        s2_off: int,
        g2_off: int,
        num_bufs: int,
        expert_format: int,
        has_next: int,
        layer_id: int,
        ring_buf_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_ring_tile_v9(
            mailbox_u8,
            dev_seq_state,
            tile_expert_ids.contiguous(),
            next_tile_expert_ids.contiguous(),
            stage_arena_u8,
            int(buf_stride),
            int(s1_off),
            int(g1_off),
            int(w2_off),
            int(s2_off),
            int(g2_off),
            int(num_bufs),
            int(expert_format),
            int(has_next),
            int(layer_id),
            int(ring_buf_id),
        )

    @_hybrid_stage_ring_tile_v9.register_fake
    def _hybrid_stage_ring_tile_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_expert_ids: torch.Tensor,
        next_tile_expert_ids: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        buf_stride: int,
        s1_off: int,
        g1_off: int,
        w2_off: int,
        s2_off: int,
        g2_off: int,
        num_bufs: int,
        expert_format: int,
        has_next: int,
        layer_id: int,
        ring_buf_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_elastic_invalidate_range_sync",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_elastic_invalidate_range_sync(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        used_bytes: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_elastic_invalidate_range_sync(
            mailbox_u8,
            dev_seq_state,
            stage_arena_u8,
            int(used_bytes),
            int(timeout_ns),
        )

    @_hybrid_elastic_invalidate_range_sync.register_fake
    def _hybrid_elastic_invalidate_range_sync_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        used_bytes: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_ring_stream_start_v9",
        mutates_args=("mailbox_u8", "dev_seq_state", "stage_arena_u8"),
    )
    def _hybrid_stage_ring_stream_start_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        buf_stride: int,
        s1_off: int,
        g1_off: int,
        w2_off: int,
        s2_off: int,
        g2_off: int,
        num_bufs: int,
        num_prefetch: int,
        expert_format: int,
        layer_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_ring_stream_start_v9(
            mailbox_u8,
            dev_seq_state,
            tile_eids_2d,
            stage_arena_u8,
            int(buf_stride),
            int(s1_off),
            int(g1_off),
            int(w2_off),
            int(s2_off),
            int(g2_off),
            int(num_bufs),
            int(num_prefetch),
            int(expert_format),
            int(layer_id),
        )

    @_hybrid_stage_ring_stream_start_v9.register_fake
    def _hybrid_stage_ring_stream_start_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        stage_arena_u8: torch.Tensor,
        buf_stride: int,
        s1_off: int,
        g1_off: int,
        w2_off: int,
        s2_off: int,
        g2_off: int,
        num_bufs: int,
        num_prefetch: int,
        expert_format: int,
        layer_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_ring_stream_start_pair_v9",
        mutates_args=("mailbox_u8", "dev_seq_state"),
    )
    def _hybrid_stage_ring_stream_start_pair_v9(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        s0_w1: torch.Tensor,
        s0_s1: torch.Tensor,
        s0_g1: torch.Tensor,
        s0_w2: torch.Tensor,
        s0_s2: torch.Tensor,
        s0_g2: torch.Tensor,
        s1_w1: torch.Tensor,
        s1_s1: torch.Tensor,
        s1_g1: torch.Tensor,
        s1_w2: torch.Tensor,
        s1_s2: torch.Tensor,
        s1_g2: torch.Tensor,
        num_prefetch: int,
        expert_format: int,
        layer_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_ring_stream_start_pair_v9(
            mailbox_u8,
            dev_seq_state,
            tile_eids_2d.contiguous(),
            s0_w1,
            s0_s1,
            s0_g1,
            s0_w2,
            s0_s2,
            s0_g2,
            s1_w1,
            s1_s1,
            s1_g1,
            s1_w2,
            s1_s2,
            s1_g2,
            int(num_prefetch),
            int(expert_format),
            int(layer_id),
        )

    @_hybrid_stage_ring_stream_start_pair_v9.register_fake
    def _hybrid_stage_ring_stream_start_pair_v9_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        s0_w1: torch.Tensor,
        s0_s1: torch.Tensor,
        s0_g1: torch.Tensor,
        s0_w2: torch.Tensor,
        s0_s2: torch.Tensor,
        s0_g2: torch.Tensor,
        s1_w1: torch.Tensor,
        s1_s1: torch.Tensor,
        s1_g1: torch.Tensor,
        s1_w2: torch.Tensor,
        s1_s2: torch.Tensor,
        s1_g2: torch.Tensor,
        num_prefetch: int,
        expert_format: int,
        layer_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_ring_wait_tile_v9",
        mutates_args=("mailbox_u8",),
    )
    def _hybrid_stage_ring_wait_tile_v9(
        mailbox_u8: torch.Tensor,
        target_ready_tiles: int,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_ring_wait_tile_v9(mailbox_u8, int(target_ready_tiles), int(timeout_ns))

    @_hybrid_stage_ring_wait_tile_v9.register_fake
    def _hybrid_stage_ring_wait_tile_v9_fake(
        mailbox_u8: torch.Tensor,
        target_ready_tiles: int,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_stage_ring_mark_consumed_v9",
        mutates_args=("mailbox_u8",),
    )
    def _hybrid_stage_ring_mark_consumed_v9(
        mailbox_u8: torch.Tensor,
        consumed_tiles: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_stage_ring_mark_consumed_v9(mailbox_u8, int(consumed_tiles))

    @_hybrid_stage_ring_mark_consumed_v9.register_fake
    def _hybrid_stage_ring_mark_consumed_v9_fake(
        mailbox_u8: torch.Tensor,
        consumed_tiles: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch_v9_elastic_split",
        mutates_args=("mailbox_u8", "dev_seq_state", "base_ids", "base_weights", "elas_ids", "elas_weights"),
    )
    def _hybrid_moe_dispatch_v9_elastic_split(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        ew1: torch.Tensor,
        es1: torch.Tensor,
        eg1: torch.Tensor,
        ew2: torch.Tensor,
        es2: torch.Tensor,
        eg2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        base_ids: torch.Tensor,
        base_weights: torch.Tensor,
        elas_ids: torch.Tensor,
        elas_weights: torch.Tensor,
        layer_id: int,
        base_hot_slots: int,
        elastic_slots: int,
        expert_format: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch_v9_elastic_split(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            w1, s1, g1, w2, s2, g2,
            ew1, es1, eg1, ew2, es2, eg2,
            tile_eids_2d,
            tile_maps_2d,
            base_ids,
            base_weights,
            elas_ids,
            elas_weights,
            int(layer_id),
            int(base_hot_slots),
            int(elastic_slots),
            int(expert_format),
        )

    @_hybrid_moe_dispatch_v9_elastic_split.register_fake
    def _hybrid_moe_dispatch_v9_elastic_split_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        ew1: torch.Tensor,
        es1: torch.Tensor,
        eg1: torch.Tensor,
        ew2: torch.Tensor,
        es2: torch.Tensor,
        eg2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        base_ids: torch.Tensor,
        base_weights: torch.Tensor,
        elas_ids: torch.Tensor,
        elas_weights: torch.Tensor,
        layer_id: int,
        base_hot_slots: int,
        elastic_slots: int,
        expert_format: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_combine_elastic",
        mutates_args=("mailbox_u8", "out_bf16"),
    )
    def _hybrid_moe_combine_elastic(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        elas_out_bf16: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_combine_elastic(mailbox_u8, dev_seq_state, out_bf16, elas_out_bf16, int(timeout_ns))

    @_hybrid_moe_combine_elastic.register_fake
    def _hybrid_moe_combine_elastic_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        elas_out_bf16: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::start_elastic_moe",
        mutates_args=("output", "scratch", "storage"),
    )
    def _start_elastic_moe(
        source: torch.Tensor,
        elas_weights: torch.Tensor,
        elas_ids: torch.Tensor,
        output: torch.Tensor,
        scratch: torch.Tensor,
        scale_inputs: list[torch.Tensor],
        storage: list[torch.Tensor],
        plan_handle: int,
        a4_prefill: bool,
        prequant_a_values: Optional[torch.Tensor],
        prequant_a_scales: Optional[torch.Tensor],
    ) -> None:
        from b12x.moe.fused_moe import prepared_moe_out, prepared_moe_prequant_out

        main = torch.cuda.current_stream(source.device)
        aux = get_elastic_stream(source.device)
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            if prequant_a_values is not None and prequant_a_scales is not None:
                prepared_moe_prequant_out(
                    source, prequant_a_values, prequant_a_scales, elas_weights, elas_ids, output,
                    scratch, scale_inputs, storage, int(plan_handle), True, None, None, None, None, None,
                    False, bool(a4_prefill),
                )
            else:
                prepared_moe_out(
                    source, elas_weights, elas_ids, output, scratch, scale_inputs, storage,
                    int(plan_handle), True, None, None, None, None, None, False, bool(a4_prefill),
                )

    @_start_elastic_moe.register_fake
    def _start_elastic_moe_fake(
        source: torch.Tensor,
        elas_weights: torch.Tensor,
        elas_ids: torch.Tensor,
        output: torch.Tensor,
        scratch: torch.Tensor,
        scale_inputs: list[torch.Tensor],
        storage: list[torch.Tensor],
        plan_handle: int,
        a4_prefill: bool,
        prequant_a_values: Optional[torch.Tensor],
        prequant_a_scales: Optional[torch.Tensor],
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::join_elastic_moe",
        mutates_args=("output", "scratch", "storage"),
    )
    def _join_elastic_moe(
        source: torch.Tensor,
        elas_weights: torch.Tensor,
        elas_ids: torch.Tensor,
        output: torch.Tensor,
        scratch: torch.Tensor,
        scale_inputs: list[torch.Tensor],
        storage: list[torch.Tensor],
        prequant_a_values: Optional[torch.Tensor],
        prequant_a_scales: Optional[torch.Tensor],
    ) -> None:
        del source, elas_weights, elas_ids, scratch, scale_inputs, storage, prequant_a_values, prequant_a_scales
        main = torch.cuda.current_stream(output.device)
        aux = get_elastic_stream(output.device)
        main.wait_stream(aux)

    @_join_elastic_moe.register_fake
    def _join_elastic_moe_fake(
        source: torch.Tensor,
        elas_weights: torch.Tensor,
        elas_ids: torch.Tensor,
        output: torch.Tensor,
        scratch: torch.Tensor,
        scale_inputs: list[torch.Tensor],
        storage: list[torch.Tensor],
        prequant_a_values: Optional[torch.Tensor],
        prequant_a_scales: Optional[torch.Tensor],
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_dispatch_v9_miss_gpu",
        mutates_args=("mailbox_u8", "dev_seq_state", "local_ids", "local_weights", "miss_ids", "miss_weights"),
    )
    def _hybrid_moe_dispatch_v9_miss_gpu(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        miss_ids: torch.Tensor,
        miss_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
        expert_format: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_dispatch_v9_miss_gpu(
            mailbox_u8,
            dev_seq_state,
            x_bf16.contiguous(),
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map,
            w1,
            s1,
            g1,
            w2,
            s2,
            g2,
            tile_eids_2d,
            tile_maps_2d,
            local_ids,
            local_weights,
            miss_ids,
            miss_weights,
            int(layer_id),
            int(hot_slots),
            int(expert_format),
        )

    @_hybrid_moe_dispatch_v9_miss_gpu.register_fake
    def _hybrid_moe_dispatch_v9_miss_gpu_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        x_bf16: torch.Tensor,
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        w1: torch.Tensor,
        s1: torch.Tensor,
        g1: torch.Tensor,
        w2: torch.Tensor,
        s2: torch.Tensor,
        g2: torch.Tensor,
        tile_eids_2d: torch.Tensor,
        tile_maps_2d: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        miss_ids: torch.Tensor,
        miss_weights: torch.Tensor,
        layer_id: int,
        hot_slots: int,
        expert_format: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_miss_gpu_load_b12x_nvfp4",
        mutates_args=("mailbox_u8", "dst_w1", "dst_s1", "dst_g1", "dst_w2", "dst_s2", "dst_g2"),
    )
    def _hybrid_miss_gpu_load_b12x_nvfp4(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_g1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
        dst_g2: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_miss_gpu_load_b12x_nvfp4(
            mailbox_u8,
            dev_seq_state,
            dst_w1,
            dst_s1,
            dst_g1,
            dst_w2,
            dst_s2,
            dst_g2,
        )

    @_hybrid_miss_gpu_load_b12x_nvfp4.register_fake
    def _hybrid_miss_gpu_load_b12x_nvfp4_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_g1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
        dst_g2: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_miss_gpu_load_b12x_nvfp4_start",
        mutates_args=("mailbox_u8", "dst_w1", "dst_s1", "dst_g1", "dst_w2", "dst_s2", "dst_g2"),
    )
    def _hybrid_miss_gpu_load_b12x_nvfp4_start(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_g1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
        dst_g2: torch.Tensor,
    ) -> None:
        ext = load_hybrid_ops()
        main = torch.cuda.current_stream(dst_w1.device)
        aux = get_elastic_stream(dst_w1.device)
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            ext.hybrid_miss_gpu_load_b12x_nvfp4(
                mailbox_u8,
                dev_seq_state,
                dst_w1,
                dst_s1,
                dst_g1,
                dst_w2,
                dst_s2,
                dst_g2,
            )

    @_hybrid_miss_gpu_load_b12x_nvfp4_start.register_fake
    def _hybrid_miss_gpu_load_b12x_nvfp4_start_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_g1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
        dst_g2: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_miss_gpu_load_b12x_nvfp4_join",
        mutates_args=("dst_w1", "dst_s1", "dst_g1", "dst_w2", "dst_s2", "dst_g2"),
    )
    def _hybrid_miss_gpu_load_b12x_nvfp4_join(
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_g1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
        dst_g2: torch.Tensor,
    ) -> None:
        del dst_s1, dst_g1, dst_w2, dst_s2, dst_g2
        main = torch.cuda.current_stream(dst_w1.device)
        aux = get_elastic_stream(dst_w1.device)
        main.wait_stream(aux)

    @_hybrid_miss_gpu_load_b12x_nvfp4_join.register_fake
    def _hybrid_miss_gpu_load_b12x_nvfp4_join_fake(
        dst_w1: torch.Tensor,
        dst_s1: torch.Tensor,
        dst_g1: torch.Tensor,
        dst_w2: torch.Tensor,
        dst_s2: torch.Tensor,
        dst_g2: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op("xflare::inplace_copy", mutates_args=("dst",))
    def _xflare_inplace_copy(dst: torch.Tensor, src: torch.Tensor) -> None:
        dst.copy_(src)

    @_xflare_inplace_copy.register_fake
    def _xflare_inplace_copy_fake(dst: torch.Tensor, src: torch.Tensor) -> None:
        return None

    @torch.library.custom_op(
        "xflare::op2a_filter_norm_probs",
        mutates_args=("valid_u8", "out_probs_f32"),
    )
    def _op2a_filter_norm_probs(
        scores_f32: torch.Tensor,
        valid_u8: torch.Tensor,
        top_k_i32: torch.Tensor,
        top_p_f32: torch.Tensor,
        params_f32: torch.Tensor,
        slots_i32: Optional[torch.Tensor],
        capacity: int,
        param_stride: int,
        cur_width: int,
        out_probs_f32: torch.Tensor,
    ) -> None:
        load_hybrid_ops().op2a_filter_norm_probs(
            scores_f32, valid_u8, top_k_i32, top_p_f32, params_f32, slots_i32,
            int(capacity), int(param_stride), int(cur_width), out_probs_f32,
        )

    @_op2a_filter_norm_probs.register_fake
    def _op2a_filter_norm_probs_fake(
        scores_f32: torch.Tensor,
        valid_u8: torch.Tensor,
        top_k_i32: torch.Tensor,
        top_p_f32: torch.Tensor,
        params_f32: torch.Tensor,
        slots_i32: Optional[torch.Tensor],
        capacity: int,
        param_stride: int,
        cur_width: int,
        out_probs_f32: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::op2b_stochastic_verify",
        mutates_args=(
            "out_tokens_i64", "out_proposed_i32", "out_accepted_i32",
            "out_offered_i32", "out_valid_u8", "out_rng_inc_i64", "out_survival_f32",
        ),
    )
    def _op2b_stochastic_verify(
        draft_probs_f32: torch.Tensor,
        draft_ids_i64: torch.Tensor,
        draft_valid_u8: torch.Tensor,
        target_probs_f32: torch.Tensor,
        target_valid_u8: torch.Tensor,
        slots_i32: torch.Tensor,
        generations_i64: torch.Tensor,
        live_rows_i32: torch.Tensor,
        state_gen_i64: torch.Tensor,
        state_status_i32: torch.Tensor,
        state_seed_u64: torch.Tensor,
        rng_gen_i64: torch.Tensor,
        rng_offset_i64: torch.Tensor,
        token_limits_i32: Optional[torch.Tensor],
        out_tokens_i64: torch.Tensor,
        out_proposed_i32: torch.Tensor,
        out_accepted_i32: torch.Tensor,
        out_offered_i32: torch.Tensor,
        out_valid_u8: torch.Tensor,
        out_rng_inc_i64: torch.Tensor,
        out_survival_f32: torch.Tensor,
        capacity: int,
        draw_reservation: int,
        draft_k: int,
        survival_cols: int,
    ) -> None:
        load_hybrid_ops().op2b_stochastic_verify(
            draft_probs_f32, draft_ids_i64, draft_valid_u8, target_probs_f32, target_valid_u8,
            slots_i32, generations_i64, live_rows_i32, state_gen_i64, state_status_i32,
            state_seed_u64, rng_gen_i64, rng_offset_i64, token_limits_i32,
            out_tokens_i64, out_proposed_i32, out_accepted_i32, out_offered_i32,
            out_valid_u8, out_rng_inc_i64, out_survival_f32,
            int(capacity), int(draw_reservation), int(draft_k), int(survival_cols),
        )

    @_op2b_stochastic_verify.register_fake
    def _op2b_stochastic_verify_fake(
        draft_probs_f32: torch.Tensor,
        draft_ids_i64: torch.Tensor,
        draft_valid_u8: torch.Tensor,
        target_probs_f32: torch.Tensor,
        target_valid_u8: torch.Tensor,
        slots_i32: torch.Tensor,
        generations_i64: torch.Tensor,
        live_rows_i32: torch.Tensor,
        state_gen_i64: torch.Tensor,
        state_status_i32: torch.Tensor,
        state_seed_u64: torch.Tensor,
        rng_gen_i64: torch.Tensor,
        rng_offset_i64: torch.Tensor,
        token_limits_i32: Optional[torch.Tensor],
        out_tokens_i64: torch.Tensor,
        out_proposed_i32: torch.Tensor,
        out_accepted_i32: torch.Tensor,
        out_offered_i32: torch.Tensor,
        out_valid_u8: torch.Tensor,
        out_rng_inc_i64: torch.Tensor,
        out_survival_f32: torch.Tensor,
        capacity: int,
        draw_reservation: int,
        draft_k: int,
        survival_cols: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::op2c_draft_score_select_sample",
        mutates_args=(
            "local_cands_i64", "block_max_f32", "maximum_f32", "valid_u8",
            "packed_topk_i32", "packed_topp_f32", "sampled_i64",
        ),
    )
    def _op2c_draft_score_select_sample(
        logits: torch.Tensor,
        logit_stride: int,
        bias: Optional[torch.Tensor],
        bias_stride: int,
        histogram_i32: torch.Tensor,
        hist_stride: int,
        prefix_ids_i64: torch.Tensor,
        candidate_stride: int,
        prefix_len: int,
        slots_i32: torch.Tensor,
        generations_i64: torch.Tensor,
        live_rows_i32: torch.Tensor,
        state_gen_i64: torch.Tensor,
        state_status_i32: torch.Tensor,
        state_topk_i32: torch.Tensor,
        params_f32: torch.Tensor,
        grammar_mask_i32: torch.Tensor,
        mask_stride: int,
        grammar_en_i32: torch.Tensor,
        seed_i64: torch.Tensor,
        offset_i64: torch.Tensor,
        local_cands_i64: torch.Tensor,
        block_max_f32: torch.Tensor,
        maximum_f32: torch.Tensor,
        valid_u8: torch.Tensor,
        packed_topk_i32: torch.Tensor,
        packed_topp_f32: torch.Tensor,
        probs_f32: Optional[torch.Tensor],
        sampled_i64: torch.Tensor,
        support_ids_i64: Optional[torch.Tensor],
        support_probs_f32: Optional[torch.Tensor],
        write_dense: bool,
        B: int,
        V: int,
        capacity: int,
    ) -> None:
        load_hybrid_ops().op2c_draft_score_select_sample(
            logits, int(logit_stride), bias, int(bias_stride),
            histogram_i32, int(hist_stride), prefix_ids_i64, int(candidate_stride),
            int(prefix_len), slots_i32, generations_i64, live_rows_i32,
            state_gen_i64, state_status_i32, state_topk_i32, params_f32,
            grammar_mask_i32, int(mask_stride), grammar_en_i32, seed_i64, offset_i64,
            local_cands_i64, block_max_f32, maximum_f32, valid_u8,
            packed_topk_i32, packed_topp_f32, probs_f32, sampled_i64,
            support_ids_i64, support_probs_f32, bool(write_dense),
            int(B), int(V), int(capacity),
        )

    @_op2c_draft_score_select_sample.register_fake
    def _op2c_draft_score_select_sample_fake(
        logits: torch.Tensor,
        logit_stride: int,
        bias: Optional[torch.Tensor],
        bias_stride: int,
        histogram_i32: torch.Tensor,
        hist_stride: int,
        prefix_ids_i64: torch.Tensor,
        candidate_stride: int,
        prefix_len: int,
        slots_i32: torch.Tensor,
        generations_i64: torch.Tensor,
        live_rows_i32: torch.Tensor,
        state_gen_i64: torch.Tensor,
        state_status_i32: torch.Tensor,
        state_topk_i32: torch.Tensor,
        params_f32: torch.Tensor,
        grammar_mask_i32: torch.Tensor,
        mask_stride: int,
        grammar_en_i32: torch.Tensor,
        seed_i64: torch.Tensor,
        offset_i64: torch.Tensor,
        local_cands_i64: torch.Tensor,
        block_max_f32: torch.Tensor,
        maximum_f32: torch.Tensor,
        valid_u8: torch.Tensor,
        packed_topk_i32: torch.Tensor,
        packed_topp_f32: torch.Tensor,
        probs_f32: Optional[torch.Tensor],
        sampled_i64: torch.Tensor,
        support_ids_i64: Optional[torch.Tensor],
        support_probs_f32: Optional[torch.Tensor],
        write_dense: bool,
        B: int,
        V: int,
        capacity: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::recall_v4_ingest_prefill",
        mutates_args=("sam_ws", "mailbox_u8"),
    )
    def recall_v4_ingest_prefill(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        token_ids_i64: torch.Tensor,
        live_counts_i32: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
    ) -> None:
        load_hybrid_ops().recall_v4_ingest_prefill(
            sam_ws, mailbox_u8, token_ids_i64, live_counts_i32, row_slots_i32, row_gens_i64
        )

    @recall_v4_ingest_prefill.register_fake
    def _recall_v4_ingest_prefill_fake(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        token_ids_i64: torch.Tensor,
        live_counts_i32: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::recall_v4_ingest_prefill_packed",
        mutates_args=("sam_ws", "mailbox_u8"),
    )
    def recall_v4_ingest_prefill_packed(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        token_ids_i64: torch.Tensor,
        query_start_loc_i32: torch.Tensor,
        lengths_i32: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
    ) -> None:
        load_hybrid_ops().recall_v4_ingest_prefill_packed(
            sam_ws, mailbox_u8, token_ids_i64, query_start_loc_i32, lengths_i32, row_slots_i32, row_gens_i64
        )

    @recall_v4_ingest_prefill_packed.register_fake
    def _recall_v4_ingest_prefill_packed_fake(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        token_ids_i64: torch.Tensor,
        query_start_loc_i32: torch.Tensor,
        lengths_i32: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::recall_v4_ingest_decode",
        mutates_args=("sam_ws", "mailbox_u8"),
    )
    def recall_v4_ingest_decode(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
        candidates_i64: torch.Tensor,
        emitted_ids_i64: torch.Tensor,
        emitted_count_i32: torch.Tensor,
    ) -> None:
        load_hybrid_ops().recall_v4_ingest_decode(
            sam_ws, mailbox_u8, row_slots_i32, row_gens_i64, candidates_i64, emitted_ids_i64, emitted_count_i32
        )

    @recall_v4_ingest_decode.register_fake
    def _recall_v4_ingest_decode_fake(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
        candidates_i64: torch.Tensor,
        emitted_ids_i64: torch.Tensor,
        emitted_count_i32: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::recall_v4_propose_and_gate",
        mutates_args=(
            "sam_ws",
            "mailbox_u8",
            "candidates_i64",
            "drafts_i64",
            "valid_u8",
            "probabilities_f32",
            "cal_conf_out_f32",
            "selected_m_out_i32",
            "conf_frame_out_f32",
        ),
    )
    def recall_v4_propose_and_gate(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
        submitted_u8: torch.Tensor,
        prefix_limits_i32: torch.Tensor,
        candidates_i64: torch.Tensor,
        drafts_i64: torch.Tensor,
        valid_u8: torch.Tensor,
        probabilities_f32: torch.Tensor,
        raw_conf_f32: torch.Tensor,
        cal_conf_out_f32: torch.Tensor,
        selected_m_out_i32: torch.Tensor,
        frame_idx: torch.Tensor,
        conf_frame_out_f32: torch.Tensor,
    ) -> None:
        load_hybrid_ops().recall_v4_propose_and_gate(
            sam_ws,
            mailbox_u8,
            row_slots_i32,
            row_gens_i64,
            submitted_u8,
            prefix_limits_i32,
            candidates_i64,
            drafts_i64,
            valid_u8,
            probabilities_f32,
            raw_conf_f32,
            cal_conf_out_f32,
            selected_m_out_i32,
            frame_idx,
            conf_frame_out_f32,
        )

    @recall_v4_propose_and_gate.register_fake
    def _recall_v4_propose_and_gate_fake(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        row_slots_i32: torch.Tensor,
        row_gens_i64: torch.Tensor,
        submitted_u8: torch.Tensor,
        prefix_limits_i32: torch.Tensor,
        candidates_i64: torch.Tensor,
        drafts_i64: torch.Tensor,
        valid_u8: torch.Tensor,
        probabilities_f32: torch.Tensor,
        raw_conf_f32: torch.Tensor,
        cal_conf_out_f32: torch.Tensor,
        selected_m_out_i32: torch.Tensor,
        frame_idx: torch.Tensor,
        conf_frame_out_f32: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::recall_v4_apply_ngram_prior_step",
        mutates_args=("draft_logits",),
    )
    def recall_v4_apply_ngram_prior_step(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        pending_tokens_i64: torch.Tensor,
        candidates_i64: torch.Tensor,
        prefix_offset: int,
        slots_i32: torch.Tensor,
        draft_logits: torch.Tensor,
        prior_scale: float,
    ) -> None:
        load_hybrid_ops().recall_v4_apply_ngram_prior_step(
            sam_ws,
            mailbox_u8,
            pending_tokens_i64,
            candidates_i64,
            int(prefix_offset),
            slots_i32,
            draft_logits,
            float(prior_scale),
        )

    @recall_v4_apply_ngram_prior_step.register_fake
    def _recall_v4_apply_ngram_prior_step_fake(
        sam_ws: torch.Tensor,
        mailbox_u8: torch.Tensor,
        pending_tokens_i64: torch.Tensor,
        candidates_i64: torch.Tensor,
        prefix_offset: int,
        slots_i32: torch.Tensor,
        draft_logits: torch.Tensor,
        prior_scale: float,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::op1_pregate_start",
        mutates_args=("mailbox_u8", "scores_f32", "arrive_ctr", "pregate_seq_state"),
    )
    def _op1_pregate_start(
        mailbox_u8: torch.Tensor,
        x_bf16: torch.Tensor,
        w_gate_bf16: torch.Tensor,
        hot_slot_map: torch.Tensor,
        scores_f32: torch.Tensor,
        arrive_ctr: torch.Tensor,
        pregate_seq_state: torch.Tensor,
        layer_id: int,
    ) -> None:
        ext = load_hybrid_ops()
        main = torch.cuda.current_stream(x_bf16.device)
        aux = get_pregate_stream(x_bf16.device)
        aux.wait_stream(main)
        with torch.cuda.stream(aux):
            ext.op1_pregate_start(
                mailbox_u8,
                x_bf16.contiguous(),
                w_gate_bf16.contiguous(),
                hot_slot_map,
                scores_f32,
                arrive_ctr,
                pregate_seq_state,
                int(layer_id),
            )

    @_op1_pregate_start.register_fake
    def _op1_pregate_start_fake(
        mailbox_u8: torch.Tensor,
        x_bf16: torch.Tensor,
        w_gate_bf16: torch.Tensor,
        hot_slot_map: torch.Tensor,
        scores_f32: torch.Tensor,
        arrive_ctr: torch.Tensor,
        pregate_seq_state: torch.Tensor,
        layer_id: int,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::op1_pregate_join",
        mutates_args=("pregate_seq_state",),
    )
    def _op1_pregate_join(
        pregate_seq_state: torch.Tensor,
    ) -> None:
        main = torch.cuda.current_stream(pregate_seq_state.device)
        aux = get_pregate_stream(pregate_seq_state.device)
        main.wait_stream(aux)

    @_op1_pregate_join.register_fake
    def _op1_pregate_join_fake(
        pregate_seq_state: torch.Tensor,
    ) -> None:
        return None

    @torch.library.custom_op(
        "xflare::hybrid_moe_combine_l2_prefetch",
        mutates_args=("mailbox_u8", "dev_seq_state", "out_bf16", "l2_sink_i32"),
    )
    def _hybrid_moe_combine_l2_prefetch(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        extra_out_bf16: Optional[torch.Tensor],
        next_w0: Optional[torch.Tensor],
        next_w1: Optional[torch.Tensor],
        next_w2: Optional[torch.Tensor],
        l2_sink_i32: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_moe_combine_l2_prefetch(
            mailbox_u8,
            dev_seq_state,
            out_bf16,
            extra_out_bf16,
            next_w0,
            next_w1,
            next_w2,
            l2_sink_i32,
            int(timeout_ns),
        )

    @_hybrid_moe_combine_l2_prefetch.register_fake
    def _hybrid_moe_combine_l2_prefetch_fake(
        mailbox_u8: torch.Tensor,
        dev_seq_state: torch.Tensor,
        out_bf16: torch.Tensor,
        extra_out_bf16: Optional[torch.Tensor],
        next_w0: Optional[torch.Tensor],
        next_w1: Optional[torch.Tensor],
        next_w2: Optional[torch.Tensor],
        l2_sink_i32: torch.Tensor,
        timeout_ns: int,
    ) -> None:
        return None


    @torch.library.custom_op(
        "xflare::hybrid_selective_topk_plan",
        mutates_args=("dyn_eids", "dyn_tile_maps", "gpu_mask"),
    )
    def _hybrid_selective_topk_plan(
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        dyn_eids: torch.Tensor,
        dyn_tile_maps: torch.Tensor,
        gpu_mask: torch.Tensor,
        min_me: int,
        n_top: int,
        hot_slots: int,
    ) -> None:
        ext = load_hybrid_ops()
        ext.hybrid_selective_topk_plan(
            route_ids.contiguous(),
            route_weights.contiguous(),
            hot_slot_map.contiguous(),
            dyn_eids,
            dyn_tile_maps,
            gpu_mask,
            int(min_me),
            int(n_top),
            int(hot_slots),
        )

    @_hybrid_selective_topk_plan.register_fake
    def _hybrid_selective_topk_plan_fake(
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        hot_slot_map: torch.Tensor,
        dyn_eids: torch.Tensor,
        dyn_tile_maps: torch.Tensor,
        gpu_mask: torch.Tensor,
        min_me: int,
        n_top: int,
        hot_slots: int,
    ) -> None:
        return None

    _OPS_REGISTERED = True
    try:
        from xflare_recipes.op2_hooks import install_op2_ingraph_hooks
        install_op2_ingraph_hooks(ensure_custom_ops_registered)
    except Exception:
        pass


class _FastCopyRequestsLauncher:
    """Drop-in grid-subscript launcher replacing upstream Triton `_copy_requests` (111.66ms -> 0.247ms!)."""

    def __getitem__(self, _grid: Any):
        def _launch(
            ids: torch.Tensor,
            live_rows: torch.Tensor,
            mailbox: torch.Tensor,
            n: int,
            _block: int,
            has_limit: bool,
        ) -> None:
            torch.ops.xflare.hybrid_fast_copy_requests(
                ids,
                live_rows,
                mailbox,
                int(n),
                bool(has_limit),
            )

        return _launch


_NGRAM_COPY_HOOK_INSTALLED = False


def install_fast_ngram_copy_hook() -> None:
    """Monkey-patch `ignition.components.ngram_delivery._copy_requests` without touching upstream files.

    Accelerates all 4 opaque custom ops (`publish_requests`, `publish_advisory_requests`,
    `_requests`, `_advisory_requests`) by 452x (0.11 GB/s -> 50.85 GB/s on PCIe 5.0 SM120)
    using a standard CUDA kernel (`node_kind == 0`) that exports cleanly via heliopause/helios.
    """
    global _NGRAM_COPY_HOOK_INSTALLED
    if _NGRAM_COPY_HOOK_INSTALLED:
        return
    ensure_custom_ops_registered()
    import ignition.components.ngram_delivery as nd

    nd._copy_requests = _FastCopyRequestsLauncher()
    _NGRAM_COPY_HOOK_INSTALLED = True


def _xflare_side_stream_require_open(self: Any) -> None:
    """Guard `side_streams.Task._require_open` against unbacked SymInt `self.handle` in Ignition AOT workers.

    Matches upstream `hyperflare-recipes` #568 (`Task._require_open`): always enforce `_closed`,
    and skip the `_TASKS` membership and `self.run is None` checks while compiling or when
    `self.handle` is a `torch.SymInt`, preserving full eager/runtime validation.
    """
    from hyperflare_recipes.components import side_streams as _ss

    if getattr(self, "_closed", False):
        raise RuntimeError(f"side-stream task {self.handle} ({self.purpose}) is closed")
    if not torch.compiler.is_compiling() and not isinstance(self.handle, torch.SymInt):
        if self.handle not in _ss._TASKS or self.run is None:
            raise RuntimeError(f"side-stream task {self.handle} ({self.purpose}) is closed")


def _upstream_require_open_has_symint_guard(fn: Any) -> bool:
    """Return True if upstream `Task._require_open` natively guards `torch.SymInt` + `is_compiling` (#568)."""
    if fn is None or fn is _xflare_side_stream_require_open:
        return False
    try:
        import inspect
        src = inspect.getsource(fn)
    except Exception:
        return False
    return "SymInt" in src and "is_compiling" in src


def _install_side_stream_compile_guard() -> None:
    """Idempotently guard `side_streams.Task._require_open` inside both rank and spawned AOT compile workers.

    When upstream `hyperflare-recipes` already ships the native #568 `SymInt` + `is_compiling`
    guard, leave upstream's implementation intact instead of overwriting it.
    """
    try:
        from hyperflare_recipes.components import side_streams as _ss

        task_cls = getattr(_ss, "Task", None)
        if task_cls is None:
            return
        orig = getattr(task_cls, "_require_open", None)
        if orig is _xflare_side_stream_require_open or _upstream_require_open_has_symint_guard(orig):
            return
        task_cls._require_open = _xflare_side_stream_require_open
    except Exception:
        pass


def _install_b12x_sm110_split_lagged_fix() -> None:
    """Zero-intrusion runtime shim for upstream b12x `readonly_fn_{m8,wide}_grid_ctas` on 96..127-SM GPUs
    (e.g. 110-SM RTX PRO 5000) where `budget = ((sm_count - 8) // 8) * 8 = 96` exceeded
    `split_lagged_partials_shape` (`folded = 80`)."""
    try:
        import b12x.norm.mhc._split_lagged as _sl
    except Exception:
        return

    if getattr(_sl, "_xflare_sm110_patched", False):
        return
    orig_m8 = _sl.readonly_fn_m8_grid_ctas
    orig_wide = _sl.readonly_fn_wide_grid_ctas

    def _patched_m8(hidden: int, sm_count: int, *, k_steps: int | None = None) -> int:
        res = int(orig_m8(hidden, sm_count, k_steps=k_steps))
        if k_steps is None:
            folded = (int(hidden) // 32) // int(_sl.mhc_ro_m8_k_steps(hidden, k_steps=None))
            return min(res, folded)
        return res

    def _patched_wide(hidden: int, sm_count: int, *, k_steps: int | None = None) -> int:
        res = int(orig_wide(hidden, sm_count, k_steps=k_steps))
        if k_steps is None:
            folded = (int(hidden) // 32) // int(_sl.mhc_ro_k_steps(hidden, k_steps=None))
            return min(res, folded)
        return res

    _sl.readonly_fn_m8_grid_ctas = _patched_m8
    _sl.readonly_fn_wide_grid_ctas = _patched_wide
    _sl._xflare_sm110_patched = True


# Install both compile-worker-safe guards idempotently on `xflare_recipes.ops` import so every
# spawned Ignition AOT `compile_worker` unpickling any XFlare or Recall graph gets them automatically!
_install_b12x_sm110_split_lagged_fix()
_install_side_stream_compile_guard()
try:
    from xflare_recipes.op2_hooks import install_op2_ingraph_hooks as _install_op2_hooks
    _install_op2_hooks(ensure_custom_ops_registered)
except Exception:
    pass
