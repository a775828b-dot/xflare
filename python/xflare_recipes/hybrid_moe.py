# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic Hybrid CPU/GPU MoE attachment for Ignition SM120 static CUDA Graph export.

Design:
- Keeps only `hot_slots` native `b12x` MXFP4 experts per layer resident in VRAM (0 staging memcpy
  on hot hits) and maps global expert IDs [0..E-1] through a persistent GPU `hot_slot_map[E]`.
- Allocates a Node-0 Mapped-Host mailbox (`xflare_mailbox`) via `core_storage.host_allocate(...)`
  so Helios maps the mailbox at the recorded CPU=GPU UVA on startup and binds `xflare-cpu`.
- Hooks `PreparedRoutedExperts.__new__` cleanly (without modifying upstream `hyperflare_recipes`)
  to dispatch `HybridLayerExperts` into `PreparedHybridRoutedExperts`.
- Supports `host_mode="stub"` (T0.6a / T0.7 SM120 TP1 export + VRAM accounting) and
  `host_mode="mailbox"` (Phase 1+ full GPU-hot + CPU-miss concurrent execution).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any, ClassVar

import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .common import (
    EXPERT_FMT_B12X_MXFP4,
    EXPERT_FMT_B12X_NVFP4,
    EXPERT_FMT_ROW_MXFP8,
    EXPERT_FMT_ROW_NVFP4,
)
from .ops import (
    _install_b12x_sm110_split_lagged_fix,
    _install_side_stream_compile_guard,
    _xflare_side_stream_require_open,
    ensure_custom_ops_registered,
)

# Register `torch.ops.xflare.*` schemas + FakeTensor metas at import time so
# Ignition's `compile_workers` subprocesses always see the custom ops cleanly
# (without loading the CUDA `.so` prematurely before `with ModuleImages():`).
ensure_custom_ops_registered()


# Default Node-0 Mapped-Host mailbox size: 8 MiB (4 THP pages on Node 0; ABI v3 supports up to
# 256 tokens x 5120 BF16 input/output + 1536 CpuRoutes -> 4x fewer cold prefill reads!).
DEFAULT_MAILBOX_BYTES = 8 * 1024 * 1024
MAX_SINGLE_SHOT_TOKENS = 256
MAX_BATCH_PREFILL_TOKENS = 4096
STAGE_TILE_EXPERTS = 32
STAGE_PREFILL_MIN_TOKENS = 2048
DECODE_TIMEOUT_NS = 500_000_000     # 500 ms hardware %globaltimer guard (absorbs rare NVMe/OS stalls)
PREFILL_TIMEOUT_NS = 4_000_000_000  # 4 s per prefill chunk/tile guard


_ADAPTIVE_TOPK_REF_EXPERT_BYTES = 18_804_736  # Exact b12x W4A8 MXFP4 single-expert stride at (H=5120, I=2304)


def compute_adaptive_topk_plan(
    *,
    tokens: int,
    layer: int,
    num_layers: int,
    stage_min_tokens: int,
    hidden_size: int,
    intermediate_size: int,
    expert_format: int,
    batch_prefill_dma: bool = True,
    profile: str | None = None,
    tail_min_me_override: int = 0,
    tp_world_size: int = 1,
) -> tuple[str, int, int] | None:
    """Model-agnostic TP1+TP2 Selective Top-K Stage-Ring || BatchPrefillDma planner (T2-3).

    Returns:
      - `None` for `T <= 128` (uses pure expert-grouped `BatchPrefillDma` on prefill graphs)
        or when `profile` is disabled (`off`/`0`/`none`).
      - `("split_256", want_exp, min_me)` for `256 <= T < stage_min_tokens` (256..4096 when
        `stage_min_tokens=8192`) balancing GPU PCIe 5.0 Stage-Ring against CPU AVX-512
        `BatchPrefillDma` on both MXFP4 (`DS4.1`) and NVFP4 (`GLM-5.4`), with automatic
        half-width 2x PCIe scaling for `tp_world_size >= 2`.
      - `("stage_prune", 0, 1)` for `stage_min_tokens <= T <= 8192` to mask zero-hit cold experts
        in-place at Stage-DMA entry.
    """
    prof = (
        os.environ.get("XFLARE_STAGE_SPLIT_PROFILE", "adaptive_topk")
        if profile is None
        else profile
    ).strip().lower()
    if prof in ("", "off", "0", "false", "none"):
        return None
    if prof != "adaptive_topk":
        return None
    if num_layers <= 0 or not (0 <= layer < num_layers):
        return None
    if tokens <= 128:
        return None

    mid_layer = num_layers // 2
    if expert_format == EXPERT_FMT_B12X_MXFP4:
        single_exp_bytes = HybridMoeRuntime.b12x_experts_plane_layout(1, hidden_size, intermediate_size)[3]
    elif expert_format in (EXPERT_FMT_ROW_NVFP4, EXPERT_FMT_B12X_NVFP4):
        single_exp_bytes = HybridMoeRuntime.mini_experts_plane_layout(1, hidden_size, intermediate_size, True)[5]
    else:
        single_exp_bytes = HybridMoeRuntime.mini_experts_plane_layout(1, hidden_size, intermediate_size, False)[5]
    scale = max(0.25, float(single_exp_bytes) / float(_ADAPTIVE_TOPK_REF_EXPERT_BYTES))

    def _scale_tp(want_exp: int, min_me: int) -> tuple[str, int, int]:
        if int(tp_world_size) >= 2:
            want_exp = min(256, ((int(round(want_exp * 1.5)) + 1) // 2) * 2)
            min_me = max(2, int(round(min_me * 0.75)))
        return ("split_256", int(want_exp), int(min_me))

    if (
        expert_format == EXPERT_FMT_B12X_MXFP4
        and batch_prefill_dma
        and MAX_SINGLE_SHOT_TOKENS <= tokens < stage_min_tokens
    ):
        # T3-3 SM120 20L real-weight sweep on DS4.1-1214 (MXFP4, 0% NVMe cold-tail, 100% 8-NUMA DDR5):
        # - For T <= 2048, pure 112-thread BatchPrefillDma beats Stage-Ring split by 1.10x..1.61x
        #   because concurrent repack steals 3/8 cores/node + DDR5 read/write bandwidth.
        # - At T = 4096 (2048 < T < stage_min_tokens=8192), k_gpu=2 (64 heavy experts, min_me>=28)
        #   fits 100% in the 2-buf ping-pong ring and hits the global optimum: 1,674ms (2.18x vs v0100
        #   3,649ms full Stage-DMA, and 1.10x faster than pure BatchPrefillDma 1,843ms!).
        if tokens <= 2048:
            return None
        if tokens <= 4096:
            base_min_me = (
                tail_min_me_override
                if (tail_min_me_override > 0 and layer >= mid_layer)
                else 28
            )
            return _scale_tp(64, max(1, int(round(base_min_me * scale))))

    if (
        expert_format == EXPERT_FMT_B12X_NVFP4
        and batch_prefill_dma
        and MAX_SINGLE_SHOT_TOKENS <= tokens < stage_min_tokens
    ):
        if tokens <= 256:
            return _scale_tp(16, 8)
        if tokens <= 512:
            return _scale_tp(48, 10)
        if tokens <= 1024:
            return _scale_tp(80, 10)
        if tokens <= 2048:
            return _scale_tp(112, 12)
        if tokens <= 4096:
            return _scale_tp(160, 12)

    if stage_min_tokens <= tokens <= 8192:
        return ("stage_prune", 0, 1)

    return None


def compute_stage_slab_bytes(hidden_size: int, intermediate_size: int, tile_experts: int = STAGE_TILE_EXPERTS) -> int:
    """Exact byte size of one `b12x` W4A8 staging slab matching `crates/xflare-cpu/src/stage.rs`."""
    b_w1 = tile_experts * (2 * intermediate_size) * (hidden_size // 2)
    b_s1 = tile_experts * (2 * intermediate_size) * (hidden_size // 32)
    b_w2 = tile_experts * hidden_size * (intermediate_size // 2)
    b_s2 = tile_experts * hidden_size * (intermediate_size // 32)
    off = (b_w1 + 63) & ~63
    off = (off + b_s1 + 63) & ~63
    off = (off + b_w2 + 63) & ~63
    return (off + b_s2 + 4095) & ~4095


def _out_chunks_flat_contiguous(
    out_chunks: list[torch.Tensor],
    moe_chunk_tokens: int,
    *,
    out_chunks_contiguous: bool | None = None,
) -> bool:
    """Return whether `out_chunks` form one contiguous flat buffer without crashing TorchDynamo.

    PyTorch 2.14.1+ TorchDynamo cannot trace `int(tensor.data_ptr())` (or raw storage
    pointer checks) inside `aot_compile(..., fullgraph=True)`. Callers that know chunk
    layout statically should pass `out_chunks_contiguous`; during compilation without an
    explicit hint we fail closed to `False` so `2 <= moe_split <= 4` stays usable while
    `5..16` requires explicit opt-in.
    """
    if out_chunks_contiguous is not None:
        return bool(out_chunks_contiguous)
    if hasattr(torch, "compiler") and torch.compiler.is_compiling():
        return False
    return all(
        int(out_chunks[p].data_ptr())
        == int(out_chunks[0].data_ptr())
        + p * moe_chunk_tokens * int(out_chunks[0].shape[1]) * out_chunks[0].element_size()
        for p in range(1, len(out_chunks))
    )


def _commit_out_chunks(
    res: torch.Tensor,
    out_chunks: list[torch.Tensor] | None,
    moe_chunk_tokens: int,
    accumulate_into_chunks: bool,
) -> torch.Tensor:
    """Write or accumulate `res` into `out_chunks` (Guardrail 2: prevents uninitialized VRAM on LayerMajor T=4096)."""
    if out_chunks is None:
        return res
    if len(out_chunks) == 1:
        if accumulate_into_chunks:
            out_chunks[0].add_(res)
        else:
            out_chunks[0].copy_(res)
        return res
    offset = 0
    for ch in out_chunks:
        c_tok = int(ch.shape[0]) if int(ch.shape[0]) > 0 else int(moe_chunk_tokens)
        sl = res[offset : offset + c_tok]
        if accumulate_into_chunks:
            ch.add_(sl)
        else:
            ch.copy_(sl)
        offset += c_tok
    return res


@dataclass(frozen=True)
class HybridMoeConfig:
    num_layers: int
    num_experts: int
    hidden_size: int
    intermediate_size: int
    top_k: int
    hot_slots: int
    host_mode: str = "stub"  # "stub" (T0.6a/T0.7) | "mailbox" (Phase 1+)
    mailbox_bytes: int = DEFAULT_MAILBOX_BYTES
    stage_prefill: bool = False  # Phase 3 double-buffered GPU PCIe 5.0 H2D cold-expert streaming
    stage_dma: bool = True  # Phase 3.6 ABI v6/v9 direct Hardware Copy Engine DMA (Socket-0 MPOL_INTERLEAVE)
    stage_tile_experts: int = STAGE_TILE_EXPERTS
    stage_min_tokens: int = STAGE_PREFILL_MIN_TOKENS
    stage_layer_end: int | None = 20  # Layer upper bound for Stage-DMA prefill (`None` = all `num_layers`; `20` = DS4.1 encoder)
    max_moe_chunk_tokens: int = 16384  # Max tokens per sub-call inside Stage-DMA prefill (`16384` b12x / compacted SiTU)
    layer_formats: tuple[int, ...] = ()  # Per-layer format code (`0`=b12x_mxfp4, `1`=row_nvfp4, `2`=row_mxfp8)
    dynamic_hot_swap: bool = False  # Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swap
    cpushare_prefill: bool = False  # v2.3 zero-VRAM cooperative Prefill CPU-Share (offload last 2 cold tiles)
    elastic_hot_slots: int = 0  # Read-only DDR5-backed elastic GPU hot slots sharing the prefill/stage arena
    tp_world_size: int = 1  # Tensor-parallel world size (1=TP1, 2=TP2, 4=TP4)
    stage_ring_bufs: int = 2  # Number of GPU staging ring buffers for b12x prefill (2=legacy double-buf, 4=inter-layer ring prefetch)
    stage_double_bank: bool = False  # 2x(K/2) ping-pong GPU stage banks (e.g. 2x4 on TP4) overlapping L+1 DMA across norm_b
    stage_next_layer_map: tuple[tuple[int, int], ...] = ()  # Optional explicit (layer -> next_layer) Stage-DMA lookahead overrides (e.g. GlmLoop cycle-0 L53 -> L26)

    def resolved_stage_layer_end(self) -> int:
        return self.num_layers if self.stage_layer_end is None else int(self.stage_layer_end)

    def format_for_layer(self, layer: int) -> int:
        if 0 <= layer < len(self.layer_formats):
            return int(self.layer_formats[layer])
        return EXPERT_FMT_B12X_MXFP4


def _extract_b12x_nvfp4_6planes(weights: Any):
    """Return canonical 6-plane `(w1, s1, g1, w2, s2, g2)` for `b12x_nvfp4` (including `W4A16_NATIVE`)."""
    rep = getattr(weights, "representation", None)
    rv = getattr(rep, "value", None) if rep is not None else None
    if (
        rv is not None
        and hasattr(rv, "w13")
        and hasattr(rv, "w13_scale")
        and hasattr(rv, "w13_global_scale")
        and hasattr(rv, "w2")
        and hasattr(rv, "w2_scale")
        and hasattr(rv, "w2_global_scale")
    ):
        return (
            rv.w13,
            rv.w13_scale,
            rv.w13_global_scale,
            rv.w2,
            rv.w2_scale,
            rv.w2_global_scale,
        )
    if (
        hasattr(weights, "w1_alphas")
        and weights.w1_alphas is not None
        and hasattr(weights, "w2_alphas")
        and weights.w2_alphas is not None
    ):
        return (
            weights.w1_fp4,
            weights.w1_blockscale,
            weights.w1_alphas,
            weights.w2_fp4,
            weights.w2_blockscale,
            weights.w2_alphas,
        )
    return None


class HybridMoeRuntime:
    """Owns the Node-0 Mapped-Host mailbox, optional Phase 3 staging slab, and per-layer lookup tables."""

    def __init__(self, config: HybridMoeConfig, *, device: torch.device, core_storage: Any) -> None:
        self.config = config
        self.device = device
        self.mailbox = core_storage.host_allocate("xflare_mailbox", (config.mailbox_bytes,), torch.uint8)
        try:
            self.mailbox.name = "xflare_mailbox"
        except AttributeError:
            pass
        # Persistent GPU-side monotonic sequence state (16 x i64):
        # [0]=monotonic seq, [1]=active seq (0=skip), [2]=gpu_l2_done_seq,
        # [3]=ok, [4]=mask_valid, [5..8]=active_tok_mask[0..3]
        seq_init = torch.zeros((16,), dtype=torch.int64, device=device)
        self.dev_seq_state = persistent_copy(seq_init)
        record_numeric_tensor(self.dev_seq_state)
        # [P2-1]/[P2-2] Persistent <2.1 KiB Pre-Gate + Persisting L2 Prefetch state (zeroed in reset_for_export)
        pregate_cap = max(int(config.num_experts), 512)
        self.pregate_scores_f32 = persistent_copy(
            torch.zeros((pregate_cap,), dtype=torch.float32, device=device)
        )
        record_numeric_tensor(self.pregate_scores_f32)
        self.pregate_arrive_ctr = persistent_copy(
            torch.zeros((1,), dtype=torch.int32, device=device)
        )
        record_numeric_tensor(self.pregate_arrive_ctr)
        self.pregate_seq_state = persistent_copy(
            torch.zeros((1,), dtype=torch.int32, device=device)
        )
        record_numeric_tensor(self.pregate_seq_state)
        self.l2_prefetch_sink = persistent_copy(
            torch.zeros((1,), dtype=torch.int32, device=device)
        )
        record_numeric_tensor(self.l2_prefetch_sink)
        self.layer_router_weights: dict[int, torch.Tensor] = {}
        self.layer_attn_l2_self: dict[
            int, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
        ] = {}
        self.layer_next_attn_l2: dict[
            int, tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]
        ] = {}
        self.layer_maps: dict[int, torch.Tensor] = {}
        self.layer_hot_tensors: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.layer_hot_tensors_v9: dict[
            int,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.layer_tile_eids: dict[int, list[torch.Tensor]] = {}
        self.layer_tile_maps: dict[int, list[torch.Tensor]] = {}
        self.layer_tile_2d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stage_slab: Any = None
        self.stage_experts: Any = None
        self.stage_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stage_experts_pair: tuple[Any, Any] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.stage_tensors_pair_v9: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.stage_experts_by_fmt: dict[int, tuple[Any, Any]] = {}
        self.stage_tensors_v9_by_fmt: dict[
            int,
            tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
        ] = {}
        self.stage_ring_experts_by_fmt: dict[int, tuple[Any, ...]] = {}
        self.stage_ring_layout_by_fmt: dict[int, tuple[torch.Tensor, int, int, int, int, int, int, int]] = {}
        self.layer_elastic_weights: dict[int, Any] = {}
        self.layer_elastic_tensors_v9: dict[
            int,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] = {}
        self.elastic_layer_end_bytes: dict[int, int] = {}
        self.shared_arena_u8: torch.Tensor | None = None
        self.stage_arena_u8: torch.Tensor | None = None
        self.stage_arena_b_u8: torch.Tensor | None = None
        self.stage_ring_bank_arenas: tuple[torch.Tensor, torch.Tensor] | None = None
        self.lm_arena_u8: torch.Tensor | None = None
        self.lm_workspace_u8: torch.Tensor | None = None
        self.stage_ring_bytes: int = 0
        self.suppress_stage: bool = False
        self.skip_prepare: bool = False
        self._sentinel_u8: torch.Tensor | None = None
        self._sentinel_f32: torch.Tensor | None = None
        self._sentinel_i32_1d: torch.Tensor | None = None
        self._dyn_split_eids: torch.Tensor | None = None
        # Shared preparation-only example buffers keyed by shape to avoid 40x VRAM duplication!
        self._example_routes: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._example_mxfp8: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        # Share stateless `stage_moe_pair` (m0, m1) across ALL encoder layers & ALL capacities sharing
        # the same `moe_chunk_tokens` (`stage_experts_pair[0/1]` are identical GPU weight tensors across layers!)
        # -> cuts 360 duplicate PreparedRoutedExperts down to ~8, saving >1 GiB VRAM & 2x compile time!
        self._shared_stage_moe_pairs: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self._shared_stage_ring_moes: dict[tuple[Any, ...], tuple[Any, ...]] = {}
        self._shared_situ_stage_pairs: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self._shared_miss_gpu_moe: dict[tuple[Any, ...], Any] = {}
        # ABI v6 Hardware-Copy-Engine DMA uses Socket-0 MPOL_INTERLEAVE(Node 0..3) pinned RAM in Rust,
        # eliminating the 573.75 MiB Node-0 Mapped-Host slab and SM copy kernel completely!
        if config.stage_prefill and config.host_mode == "mailbox" and not getattr(config, "stage_dma", True):
            slab_bytes = compute_stage_slab_bytes(
                config.hidden_size, config.intermediate_size, config.stage_tile_experts
            )
            self.stage_slab = core_storage.host_allocate("xflare_stage_slab", (2 * slab_bytes,), torch.uint8)
        if config.host_mode == "mailbox":
            # Load SM120 CUDA custom ops INSIDE `with ModuleImages():` so CUPTI records their cubins!
            from xflare_recipes.ops import load_hybrid_ops

            load_hybrid_ops()
            # Eagerly allocate persistent 1-element ABI v9 sentinels BEFORE TorchDynamo tracing;
            # lazy allocation inside traced forwards turns them into mutated attributes pointing
            # into Inductor's transient memory-planning pool (pinning the entire pool on exit!).
            self.get_v9_sentinels()
            if config.stage_prefill:
                self.get_dyn_split_eids_buf(config.stage_tile_experts)

    def get_example_routes(self, tokens: int, top_k: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tokens, top_k)
        pair = self._example_routes.get(key)
        if pair is None:
            ids = torch.zeros((tokens, top_k), dtype=torch.int32, device=self.device)
            w = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device=self.device)
            pair = (ids, w)
            self._example_routes[key] = pair
        return pair

    def get_example_mxfp8(self, tokens: int, hidden: int) -> tuple[torch.Tensor, torch.Tensor]:
        key = (tokens, hidden)
        pair = self._example_mxfp8.get(key)
        if pair is None:
            a_fp8 = torch.zeros((tokens, hidden), dtype=torch.float8_e4m3fn, device=self.device)
            a_sc = torch.full((tokens, hidden // 32), 127, dtype=torch.uint8, device=self.device)
            pair = (a_fp8, a_sc)
            self._example_mxfp8[key] = pair
        return pair

    def release_examples(self) -> None:
        self._example_routes.clear()
        self._shared_situ_stage_pairs.clear()
        for a_fp8, a_sc in self._example_mxfp8.values():
            if a_fp8.is_cuda and a_fp8.untyped_storage().nbytes() > 0:
                a_fp8.untyped_storage().resize_(0)
            if a_sc.is_cuda and a_sc.untyped_storage().nbytes() > 0:
                a_sc.untyped_storage().resize_(0)
        self._example_mxfp8.clear()

    def register_stage_experts(self, stage_experts: Any, stage_experts_1: Any = None) -> None:
        """Bind shared `S_stage=16` GPU `b12x` staging weight container(s) (double-buffered for ABI v6 DMA)."""
        self.stage_experts = stage_experts
        t0 = (
            stage_experts.w1_fp4,
            stage_experts.w1_blockscale,
            stage_experts.w2_fp4,
            stage_experts.w2_blockscale,
        )
        self.stage_tensors = t0
        if stage_experts_1 is not None:
            t1 = (
                stage_experts_1.w1_fp4,
                stage_experts_1.w1_blockscale,
                stage_experts_1.w2_fp4,
                stage_experts_1.w2_blockscale,
            )
            self.stage_experts_pair = (stage_experts, stage_experts_1)
            self.stage_tensors_pair = (t0, t1)
            p0_v9 = _extract_b12x_nvfp4_6planes(stage_experts)
            p1_v9 = _extract_b12x_nvfp4_6planes(stage_experts_1)
            if p0_v9 is not None and p1_v9 is not None and p0_v9[2].ndim in (1, 2):
                self.stage_tensors_pair_v9 = (p0_v9, p1_v9)
            else:
                _, sf32, _ = self.get_v9_sentinels()
                self.stage_tensors_pair_v9 = (
                    (
                        stage_experts.w1_fp4,
                        stage_experts.w1_blockscale,
                        sf32,
                        stage_experts.w2_fp4,
                        stage_experts.w2_blockscale,
                        sf32,
                    ),
                    (
                        stage_experts_1.w1_fp4,
                        stage_experts_1.w1_blockscale,
                        sf32,
                        stage_experts_1.w2_fp4,
                        stage_experts_1.w2_blockscale,
                        sf32,
                    ),
                )

    def get_dyn_split_eids_buf(self, tile_sz: int) -> torch.Tensor:
        """Lazily allocate persistent `(8, tile_sz)` int32 buffer for CUDA-Graph-safe dynamic Top-K tiles."""
        if self._dyn_split_eids is None:
            self._dyn_split_eids = persistent_copy(
                torch.full((8, tile_sz), -1, dtype=torch.int32, device=self.device)
            )
            record_numeric_tensor(self._dyn_split_eids)
        return self._dyn_split_eids

    def get_v9_sentinels(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lazily allocate non-empty recorded persistent 1-element sentinels for ABI v9 optional planes."""
        if self._sentinel_u8 is None:
            self._sentinel_u8 = persistent_copy(torch.zeros((1,), dtype=torch.uint8, device=self.device))
            record_numeric_tensor(self._sentinel_u8)
        if self._sentinel_f32 is None:
            self._sentinel_f32 = persistent_copy(torch.zeros((1,), dtype=torch.float32, device=self.device))
            record_numeric_tensor(self._sentinel_f32)
        if self._sentinel_i32_1d is None:
            self._sentinel_i32_1d = persistent_copy(torch.zeros((1,), dtype=torch.int32, device=self.device))
            record_numeric_tensor(self._sentinel_i32_1d)
        return self._sentinel_u8, self._sentinel_f32, self._sentinel_i32_1d

    def register_stage_experts_for_format(
        self,
        expert_format: int,
        stage_experts_0: Any,
        stage_experts_1: Any,
    ) -> None:
        """Bind double-buffered 6-plane staging weight containers (`MiniExperts` NVFP4 or MXFP8) for ABI v9 DMA."""
        _, sf32, _ = self.get_v9_sentinels()
        has_gain = int(expert_format) == EXPERT_FMT_ROW_NVFP4
        t0 = (
            stage_experts_0.w13,
            stage_experts_0.s13,
            stage_experts_0.g13 if has_gain else sf32,
            stage_experts_0.w2,
            stage_experts_0.s2,
            stage_experts_0.g2 if has_gain else sf32,
        )
        t1 = (
            stage_experts_1.w13,
            stage_experts_1.s13,
            stage_experts_1.g13 if has_gain else sf32,
            stage_experts_1.w2,
            stage_experts_1.s2,
            stage_experts_1.g2 if has_gain else sf32,
        )
        self.stage_experts_by_fmt[int(expert_format)] = (stage_experts_0, stage_experts_1)
        self.stage_tensors_v9_by_fmt[int(expert_format)] = (t0, t1)

    def register_layer_weights(self, layer: int, hot_weights: Any) -> None:
        """Retain canonical GPU tensor views for Phase 3.5 dynamic hot-slot DMA swapping (v8 4-plane or v9 6-plane)."""
        if hot_weights is None:
            return
        if self.config.dynamic_hot_swap and self.config.host_mode == "mailbox":
            if hasattr(hot_weights, "w1_fp4"):
                fmt = self.config.format_for_layer(layer)
                self.layer_hot_tensors[layer] = (
                    hot_weights.w1_fp4,
                    hot_weights.w1_blockscale,
                    hot_weights.w2_fp4,
                    hot_weights.w2_blockscale,
                )
                _, sf32, _ = self.get_v9_sentinels()
                p_v9 = _extract_b12x_nvfp4_6planes(hot_weights) if fmt == EXPERT_FMT_B12X_NVFP4 else None
                if p_v9 is not None:
                    self.layer_hot_tensors_v9[layer] = p_v9
                else:
                    self.layer_hot_tensors_v9[layer] = (
                        hot_weights.w1_fp4,
                        hot_weights.w1_blockscale,
                        sf32,
                        hot_weights.w2_fp4,
                        hot_weights.w2_blockscale,
                        sf32,
                    )
            elif hasattr(hot_weights, "w13"):
                _, sf32, _ = self.get_v9_sentinels()
                fmt = self.config.format_for_layer(layer)
                has_gain = fmt == EXPERT_FMT_ROW_NVFP4
                self.layer_hot_tensors_v9[layer] = (
                    hot_weights.w13,
                    hot_weights.s13,
                    hot_weights.g13 if has_gain else sf32,
                    hot_weights.w2,
                    hot_weights.s2,
                    hot_weights.g2 if has_gain else sf32,
                )

    def register_layer_map(
        self,
        layer: int,
        hot_expert_ids: list[int],
        *,
        cold_rank_order: list[int] | None = None,
    ) -> torch.Tensor:
        slot_map = torch.full((self.config.num_experts,), -1, dtype=torch.int32, device=self.device)
        hot_set: set[int] = set()
        for slot, eid in enumerate(hot_expert_ids):
            if 0 <= eid < self.config.num_experts:
                slot_map[eid] = slot
                hot_set.add(eid)
        persisted = persistent_copy(slot_map)
        record_numeric_tensor(persisted)
        self.layer_maps[layer] = persisted

        if self.config.stage_prefill and self.config.host_mode == "mailbox":
            if cold_rank_order is not None:
                seen: set[int] = set(hot_set)
                cold_ids: list[int] = []
                for e in cold_rank_order:
                    if 0 <= e < self.config.num_experts and e not in seen:
                        cold_ids.append(e)
                        seen.add(e)
                for e in range(self.config.num_experts):
                    if e not in seen:
                        cold_ids.append(e)
            else:
                cold_ids = [e for e in range(self.config.num_experts) if e not in hot_set]
            tile_sz = self.config.stage_tile_experts
            # Ensure at least 1 spare `-1` slot exists in the last tile when `dynamic_hot_swap=True`
            # so lock-free 3-stage swapping maintains a strict 384-expert bijection at every nanosecond!
            need_spare = 1 if self.config.dynamic_hot_swap else 0
            num_tiles = (len(cold_ids) + need_spare + tile_sz - 1) // tile_sz
            eids_2d_cpu = torch.full((num_tiles, tile_sz), -1, dtype=torch.int32)
            maps_2d_cpu = torch.full((num_tiles, self.config.num_experts), -1, dtype=torch.int32)
            # Round 4 Snake-Balanced GPU Tiles + Zipf Cold-Tail:
            # Round 3 CUPTI proved monotonic Zipf-descending tiles cause +290 ms Jensen's-inequality
            # compute/DMA imbalance (`sum(max(c_t, D))`). Instead:
            # - Keep the coldest tail experts in the final tile(s) (last 2 tiles = 34..36 coldest experts
            #   for Compact Zipf CPU-Share when `cpushare_prefill=True`, or final remainder tile otherwise).
            # - Snake-distribute (`0..G-1, G-1..0`) all GPU-streamed experts across GPU tiles `0..G-1`
            #   so every GPU tile has identical expected compute load -> minimal `hybrid_stage_wait`!
            gpu_tiles = (num_tiles - 2) if (self.config.cpushare_prefill and num_tiles >= 4) else (len(cold_ids) // tile_sz)
            gpu_count = min(len(cold_ids), gpu_tiles * tile_sz)
            gpu_cold = cold_ids[:gpu_count]
            tail_cold = cold_ids[gpu_count:]
            if gpu_tiles > 0:
                tile_pos = [0] * gpu_tiles
                for idx, ce in enumerate(gpu_cold):
                    row = idx // gpu_tiles
                    col = idx % gpu_tiles
                    t = col if (row % 2 == 0) else (gpu_tiles - 1 - col)
                    pos = tile_pos[t]
                    tile_pos[t] = pos + 1
                    eids_2d_cpu[t, pos] = ce
                    maps_2d_cpu[t, ce] = pos
            for idx, ce in enumerate(tail_cold):
                t = gpu_tiles + (idx // tile_sz)
                pos = idx % tile_sz
                eids_2d_cpu[t, pos] = ce
                maps_2d_cpu[t, ce] = pos
            eids_2d_p = persistent_copy(eids_2d_cpu.to(self.device))
            record_numeric_tensor(eids_2d_p)
            maps_2d_p = persistent_copy(maps_2d_cpu.to(self.device))
            record_numeric_tensor(maps_2d_p)
            self.layer_tile_2d[layer] = (eids_2d_p, maps_2d_p)
            self.layer_tile_eids[layer] = [eids_2d_p[t] for t in range(num_tiles)]
            self.layer_tile_maps[layer] = [maps_2d_p[t] for t in range(num_tiles)]
        return persisted

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        buffers["xflare_mailbox"] = self.mailbox.device_view
        if self.stage_slab is not None:
            buffers["xflare_stage_slab"] = self.stage_slab.device_view
        if self.shared_arena_u8 is not None:
            buffers["xflare_shared_arena"] = self.shared_arena_u8
        if self.stage_arena_u8 is not None:
            buffers["xflare_stage_arena"] = self.stage_arena_u8
        if self.stage_arena_b_u8 is not None:
            buffers["xflare_stage_arena_b"] = self.stage_arena_b_u8
        if self.lm_arena_u8 is not None:
            buffers["xflare_lm_arena"] = self.lm_arena_u8

    @staticmethod
    def b12x_experts_plane_layout(
        num_slots: int,
        hidden: int,
        inter: int,
        align: int = 256,
    ) -> tuple[int, int, int, int]:
        """Exact byte offsets `(s1_off, w2_off, s2_off, stride)` for `num_slots` b12x W4A8 MXFP4 experts."""
        w1_b = num_slots * (2 * inter) * (hidden // 2)
        s1_b = num_slots * (2 * inter) * (hidden // 32)
        w2_b = num_slots * hidden * (inter // 2)
        s2_b = num_slots * hidden * (inter // 32)
        s1_off = (w1_b + align - 1) & ~(align - 1)
        w2_off = (s1_off + s1_b + align - 1) & ~(align - 1)
        s2_off = (w2_off + w2_b + align - 1) & ~(align - 1)
        stride = (s2_off + s2_b + 4095) & ~4095
        return s1_off, w2_off, s2_off, stride

    @classmethod
    def view_b12x_experts_from_u8(
        cls,
        arena_u8: torch.Tensor,
        base_off: int,
        num_slots: int,
        hidden: int,
        inter: int,
        *,
        swiglu_limit: float | None = 7.0,
    ) -> Any:
        """Construct zero-copy `b12x` W4A8 `PreparedExperts` directly inside `arena_u8[base_off : base_off + stride]`."""
        from b12x.moe import fused_moe as moe
        from ignition.preparation.persistent import persistent_empty

        s1_off, w2_off, s2_off, _ = cls.b12x_experts_plane_layout(num_slots, hidden, inter)
        w1_b = num_slots * (2 * inter) * (hidden // 2)
        s1_b = num_slots * (2 * inter) * (hidden // 32)
        w2_b = num_slots * hidden * (inter // 2)
        s2_b = num_slots * hidden * (inter // 32)
        w13 = arena_u8[base_off : base_off + w1_b].view(num_slots, 2 * inter, hidden // 2)
        s13 = arena_u8[base_off + s1_off : base_off + s1_off + s1_b].view(num_slots, 2 * inter, hidden // 32)
        w2 = arena_u8[base_off + w2_off : base_off + w2_off + w2_b].view(num_slots, hidden, inter // 2)
        s2 = arena_u8[base_off + s2_off : base_off + s2_off + s2_b].view(num_slots, hidden, inter // 32)
        ones_1 = persistent_copy(torch.ones((num_slots,), dtype=torch.float32, device=arena_u8.device))
        ones_2 = persistent_copy(torch.ones((num_slots,), dtype=torch.float32, device=arena_u8.device))
        plan = moe.plan_weights(
            source=moe.PackedSource(format="fp4_e8m0_k32", w13_layout="w13"),
            geometry=moe.MoEGeometry(num_experts=num_slots, hidden_size=hidden, intermediate_size=inter),
            activation=moe.ActivationSpec(
                mode="a8",
                nonlinearity="silu",
                swiglu_limit=swiglu_limit,
                io_dtype=torch.bfloat16,
            ),
        )
        packed = moe.PackedWeights(
            w13=w13,
            w2=w2,
            w13_block_scales=s13,
            w2_block_scales=s2,
            w13_global_scales=ones_1,
            w2_global_scales=ones_2,
        )
        import inspect as _inspect
        prep_kw: dict[str, Any] = {"plan": plan, "weights": packed, "allocate": persistent_empty}
        try:
            from b12x.moe.fused_moe import planning as _fused_planning
            if "w4a8_weight_pack" in _inspect.signature(_fused_planning.prepare_weights).parameters:
                prep_kw["w4a8_weight_pack"] = "standard"
        except Exception:
            pass
        prep = moe.prepare_weights(**prep_kw)
        if (
            prep.w1_fp4.data_ptr() != w13.data_ptr()
            or prep.w1_blockscale.data_ptr() != s13.data_ptr()
            or prep.w2_fp4.data_ptr() != w2.data_ptr()
            or prep.w2_blockscale.data_ptr() != s2.data_ptr()
        ):
            raise RuntimeError("b12x W4A8 preparation did not stay zero-copy inside shared_arena_u8")
        return prep

    def allocate_and_bind_b12x_shared_arena(
        self,
        *,
        lm_workspace_bytes: int = 0,
        swiglu_limit: float | None = 7.0,
        lm_pool: Any = None,
    ) -> int:
        """Allocate runtime GPU byte arena(s) for `b12x` W4A8 hybrid MoE shared across disjoint modes:
        - Region 0 (`stage_arena_u8`, kept mapped during `session.tune()`): double-buffered `b12x`
          Stage-DMA buffers (`2 x S_tile`) + elastic hot layers `0..n_in_stage-1` (always includes Layer 0).
        - Region 1 (`lm_arena_u8`, allocated inside `lm_pool` when provided so its `~4.5 GiB` physical
          backing can be released during `session.tune()` and rematerialized before graph capture!):
          Layer-Major 64K workspace + elastic hot layers `n_in_stage..L-1`.
        Falls back to one unified `shared_arena_u8` when `lm_pool is None`.
        """
        cfg = self.config
        if cfg.host_mode != "mailbox":
            return 0
        h, inter, tile_n = cfg.hidden_size, cfg.intermediate_size, cfg.stage_tile_experts
        stage_ring_bytes = 0
        stage_stride = 0
        s1_off = w2_off = s2_off = 0
        n_stage_bufs = max(2, min(8, int(cfg.stage_ring_bufs)))
        if cfg.stage_prefill and cfg.stage_dma:
            s1_off, w2_off, s2_off, stage_stride = self.b12x_experts_plane_layout(tile_n, h, inter)
            stage_ring_bytes = (n_stage_bufs * stage_stride + 4095) & ~4095

        lm_ws_aligned = (int(lm_workspace_bytes) + 4095) & ~4095
        elas_slots = int(cfg.elastic_hot_slots) if (cfg.hot_slots > 0 and cfg.dynamic_hot_swap) else 0
        if 0 < elas_slots < cfg.top_k:
            raise ValueError(
                f"b12x elastic_hot_slots ({elas_slots}) must be 0 or >= top_k ({cfg.top_k})"
            )

        if lm_pool is not None and stage_ring_bytes > 0:
            e_stride = 0
            n_in_stage = 0
            if elas_slots > 0:
                _, _, _, e_stride = self.b12x_experts_plane_layout(elas_slots, h, inter)
                n_in_stage = min(cfg.num_layers, max(1, stage_ring_bytes // e_stride))
            stage_bytes = max(stage_ring_bytes, n_in_stage * e_stride)
            rem_layers = max(0, cfg.num_layers - n_in_stage) if elas_slots > 0 else 0
            lm_bytes = max(lm_ws_aligned, rem_layers * e_stride)

            stage_arena = torch.zeros((stage_bytes,), dtype=torch.uint8, device=self.device)
            self.stage_arena_u8 = stage_arena
            self.shared_arena_u8 = None
            self.stage_ring_bytes = stage_ring_bytes
            ring_exps = tuple(
                self.view_b12x_experts_from_u8(stage_arena, b * stage_stride, tile_n, h, inter, swiglu_limit=swiglu_limit)
                for b in range(n_stage_bufs)
            )
            self.register_stage_experts(ring_exps[0], ring_exps[1])
            if n_stage_bufs >= 2:
                self.stage_ring_experts_by_fmt[EXPERT_FMT_B12X_MXFP4] = ring_exps
                self.stage_ring_layout_by_fmt[EXPERT_FMT_B12X_MXFP4] = (
                    stage_arena, stage_stride, s1_off, 0, w2_off, s2_off, 0, n_stage_bufs
                )

            lm_arena = None
            if lm_bytes > 0:
                with lm_pool:
                    lm_arena = torch.zeros((lm_bytes,), dtype=torch.uint8, device=self.device)
                self.lm_arena_u8 = lm_arena
                if lm_workspace_bytes > 0:
                    self.lm_workspace_u8 = lm_arena

            if elas_slots > 0:
                _, sf32, _ = self.get_v9_sentinels()
                # Pin representative boundary layers (L0 + decoder_start L20 + L1/L2/L15/L21) in the
                # always-mapped `stage_arena` so every coalesced `b12x` tuning group benchmarks mapped VRAM
                # while `lm_arena` (32 layers = 4.48 GiB) unmaps cleanly during `session.tune()`!
                pin_candidates = (0, cfg.num_layers // 2, 1, 2, 15, cfg.num_layers // 2 + 1)
                stage_layer_list: list[int] = []
                for cand in pin_candidates:
                    if 0 <= cand < cfg.num_layers and cand not in stage_layer_list and len(stage_layer_list) < n_in_stage:
                        stage_layer_list.append(cand)
                for l in range(cfg.num_layers):
                    if len(stage_layer_list) >= n_in_stage:
                        break
                    if l not in stage_layer_list:
                        stage_layer_list.append(l)
                stage_slot_of = {l: idx for idx, l in enumerate(stage_layer_list)}
                lm_idx = 0
                for l in range(cfg.num_layers):
                    if l in stage_slot_of:
                        idx = stage_slot_of[l]
                        ew = self.view_b12x_experts_from_u8(
                            stage_arena, idx * e_stride, elas_slots, h, inter, swiglu_limit=swiglu_limit
                        )
                        self.elastic_layer_end_bytes[l] = (idx + 1) * e_stride
                    else:
                        assert lm_arena is not None
                        off = lm_idx * e_stride
                        lm_idx += 1
                        ew = self.view_b12x_experts_from_u8(
                            lm_arena, off, elas_slots, h, inter, swiglu_limit=swiglu_limit
                        )
                        self.elastic_layer_end_bytes[l] = stage_bytes + off + e_stride
                    self.layer_elastic_weights[l] = ew
                    self.layer_elastic_tensors_v9[l] = (
                        ew.w1_fp4,
                        ew.w1_blockscale,
                        sf32,
                        ew.w2_fp4,
                        ew.w2_blockscale,
                        sf32,
                    )
            return stage_bytes + lm_bytes

        prefill_total = stage_ring_bytes + lm_ws_aligned
        total_elastic_bytes = 0
        layer_elas_offs: list[tuple[int, int, int]] = []
        if elas_slots > 0:
            _, _, _, e_stride = self.b12x_experts_plane_layout(elas_slots, h, inter)
            for l in range(cfg.num_layers):
                layer_elas_offs.append((l, total_elastic_bytes, elas_slots))
                total_elastic_bytes += e_stride
                self.elastic_layer_end_bytes[l] = total_elastic_bytes

        if (
            cfg.stage_double_bank
            and stage_ring_bytes > 0
            and n_stage_bufs >= 4
            and (n_stage_bufs % 2 == 0)
            and elas_slots == 0
            and lm_workspace_bytes == 0
        ):
            bank_bufs = n_stage_bufs // 2
            bank_bytes = (bank_bufs * stage_stride + 4095) & ~4095
            arena0 = torch.zeros((bank_bytes,), dtype=torch.uint8, device=self.device)
            arena1 = torch.zeros((bank_bytes,), dtype=torch.uint8, device=self.device)
            self.shared_arena_u8 = arena0
            self.stage_arena_b_u8 = arena1
            self.stage_ring_bank_arenas = (arena0, arena1)
            self.stage_ring_bytes = 2 * bank_bytes
            ring_exps = tuple(
                self.view_b12x_experts_from_u8(arena0, b * stage_stride, tile_n, h, inter, swiglu_limit=swiglu_limit)
                for b in range(bank_bufs)
            ) + tuple(
                self.view_b12x_experts_from_u8(arena1, b * stage_stride, tile_n, h, inter, swiglu_limit=swiglu_limit)
                for b in range(bank_bufs)
            )
            self.register_stage_experts(ring_exps[0], ring_exps[1])
            self.stage_ring_experts_by_fmt[EXPERT_FMT_B12X_MXFP4] = ring_exps
            self.stage_ring_layout_by_fmt[EXPERT_FMT_B12X_MXFP4] = (
                arena0, stage_stride, s1_off, 0, w2_off, s2_off, 0, n_stage_bufs
            )
            return 2 * bank_bytes

        arena_bytes = max(prefill_total, total_elastic_bytes)
        if arena_bytes <= 0:
            return 0

        arena = torch.zeros((arena_bytes,), dtype=torch.uint8, device=self.device)
        self.shared_arena_u8 = arena
        self.stage_ring_bytes = stage_ring_bytes
        if stage_ring_bytes > 0:
            ring_exps = tuple(
                self.view_b12x_experts_from_u8(arena, b * stage_stride, tile_n, h, inter, swiglu_limit=swiglu_limit)
                for b in range(n_stage_bufs)
            )
            self.register_stage_experts(ring_exps[0], ring_exps[1])
            if n_stage_bufs >= 2:
                self.stage_ring_experts_by_fmt[EXPERT_FMT_B12X_MXFP4] = ring_exps
                self.stage_ring_layout_by_fmt[EXPERT_FMT_B12X_MXFP4] = (
                    arena, stage_stride, s1_off, 0, w2_off, s2_off, 0, n_stage_bufs
                )
        if lm_workspace_bytes > 0 and arena_bytes > stage_ring_bytes:
            self.lm_workspace_u8 = arena[stage_ring_bytes:]
        if elas_slots > 0 and layer_elas_offs:
            _, sf32, _ = self.get_v9_sentinels()
            for l, base_off, l_slots in layer_elas_offs:
                ew = self.view_b12x_experts_from_u8(arena, base_off, l_slots, h, inter, swiglu_limit=swiglu_limit)
                self.layer_elastic_weights[l] = ew
                self.layer_elastic_tensors_v9[l] = (
                    ew.w1_fp4,
                    ew.w1_blockscale,
                    sf32,
                    ew.w2_fp4,
                    ew.w2_blockscale,
                    sf32,
                )
        return arena_bytes

    @staticmethod
    def mini_experts_plane_layout(
        num_slots: int,
        hidden: int,
        inter: int,
        is_nvfp4: bool,
        align: int = 256,
    ) -> tuple[int, int, int, int, int, int]:
        pack, blk = (2, 16) if is_nvfp4 else (1, 32)
        w1_b = num_slots * (2 * inter) * (hidden // pack)
        s1_b = num_slots * (2 * inter) * (hidden // blk)
        g_el = (2 * num_slots) if is_nvfp4 else num_slots
        g1_b = g_el * 4
        w2_b = num_slots * hidden * (inter // pack)
        s2_b = num_slots * hidden * (inter // blk)
        g2_b = g_el * 4
        s1_off = (w1_b + align - 1) & ~(align - 1)
        g1_off = (s1_off + s1_b + align - 1) & ~(align - 1)
        w2_off = (g1_off + g1_b + align - 1) & ~(align - 1)
        s2_off = (w2_off + w2_b + align - 1) & ~(align - 1)
        g2_off = (s2_off + s2_b + align - 1) & ~(align - 1)
        stride = (g2_off + g2_b + 4095) & ~4095
        return s1_off, g1_off, w2_off, s2_off, g2_off, stride

    @classmethod
    def view_mini_experts_from_u8(
        cls,
        arena_u8: torch.Tensor,
        base_off: int,
        num_slots: int,
        hidden: int,
        inter: int,
        is_nvfp4: bool,
        mini_cls: Any,
    ) -> Any:
        pack, blk = (2, 16) if is_nvfp4 else (1, 32)
        w_dt = torch.uint8 if is_nvfp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if is_nvfp4 else torch.uint8
        s1_off, g1_off, w2_off, s2_off, g2_off, _ = cls.mini_experts_plane_layout(
            num_slots, hidden, inter, is_nvfp4
        )
        w1_b = num_slots * (2 * inter) * (hidden // pack)
        s1_b = num_slots * (2 * inter) * (hidden // blk)
        g_el = (2 * num_slots) if is_nvfp4 else num_slots
        g_b = g_el * 4
        w2_b = num_slots * hidden * (inter // pack)
        s2_b = num_slots * hidden * (inter // blk)

        w13 = arena_u8[base_off : base_off + w1_b].view(w_dt).view(num_slots, 2 * inter, hidden // pack)
        s13 = arena_u8[base_off + s1_off : base_off + s1_off + s1_b].view(s_dt).view(num_slots, 2 * inter, hidden // blk)
        g_shape = (2, num_slots) if is_nvfp4 else (num_slots,)
        g13 = arena_u8[base_off + g1_off : base_off + g1_off + g_b].view(torch.float32).view(g_shape)
        w2 = arena_u8[base_off + w2_off : base_off + w2_off + w2_b].view(w_dt).view(num_slots, hidden, inter // pack)
        s2 = arena_u8[base_off + s2_off : base_off + s2_off + s2_b].view(s_dt).view(num_slots, hidden, inter // blk)
        g2 = arena_u8[base_off + g2_off : base_off + g2_off + g_b].view(torch.float32).view(g_shape)
        return mini_cls(w13, s13, g13, w2, s2, g2, nvfp4=is_nvfp4)

    def allocate_and_bind_shared_arena(
        self,
        *,
        mini_cls: Any,
        lm_workspace_bytes: int = 0,
    ) -> torch.Tensor | None:
        """Allocate one unified runtime GPU byte arena shared safely across disjoint execution modes:
        - Prefill Region A `[0 .. stage_ring_bytes)`: `5`-way NVFP4 / `3`-way MXFP8 Stage-DMA ring
        - Prefill Region B `[stage_ring_bytes .. stage_ring_bytes + lm_workspace_bytes)`: Layer-Major 67K workspace
        - Decode Region `[0 .. total_elastic_bytes)`: `+S_elas` read-only DDR5-backed elastic GPU hot experts/layer
        """
        cfg = self.config
        if cfg.host_mode != "mailbox":
            return None
        h, inter, tile_n = cfg.hidden_size, cfg.intermediate_size, cfg.stage_tile_experts
        fmts_present = set(cfg.layer_formats)
        stage_ring_bytes = 0
        ring_specs: dict[int, tuple[int, tuple[int, int, int, int, int, int]]] = {}
        if cfg.stage_prefill and cfg.stage_dma:
            for fmt_code, is_nv, n_bufs in (
                (EXPERT_FMT_ROW_NVFP4, True, 5),
                (EXPERT_FMT_ROW_MXFP8, False, 3),
            ):
                if fmt_code in fmts_present:
                    lay = self.mini_experts_plane_layout(tile_n, h, inter, is_nv)
                    stride = lay[5]
                    stage_ring_bytes = max(stage_ring_bytes, n_bufs * stride)
                    ring_specs[fmt_code] = (n_bufs, lay)
        stage_ring_bytes = (stage_ring_bytes + 4095) & ~4095

        prefill_total = stage_ring_bytes + ((int(lm_workspace_bytes) + 4095) & ~4095)
        elas_slots = int(cfg.elastic_hot_slots) if (cfg.hot_slots > 0 and cfg.dynamic_hot_swap) else 0
        total_elastic_bytes = 0
        layer_elas_offs: list[tuple[int, int, bool, int]] = []
        if elas_slots > 0:
            nv_layers = sum(1 for l in range(cfg.num_layers) if cfg.format_for_layer(l) == EXPERT_FMT_ROW_NVFP4)
            mx_layers = sum(1 for l in range(cfg.num_layers) if cfg.format_for_layer(l) == EXPERT_FMT_ROW_MXFP8)
            nv_slots = elas_slots
            mx_slots = elas_slots
            if nv_layers > 0 and mx_layers > 0 and prefill_total > 0:
                # Asymmetric format-weighted elastic pool (0 extra VRAM beyond `prefill_total`!):
                # MXFP8 experts carry ~1.89x more DDR5 bytes than NVFP4, so boosting MXFP8 elastic slots
                # cuts tail p95/p99 CPU layer latency while fitting strictly inside `prefill_total`.
                _, _, _, _, _, nv_one = self.mini_experts_plane_layout(1, h, inter, True)
                _, _, _, _, _, mx_one = self.mini_experts_plane_layout(1, h, inter, False)
                cand_mx = min(max(elas_slots, int(round(elas_slots * 1.77))), 32)
                mx_bytes = mx_layers * self.mini_experts_plane_layout(cand_mx, h, inter, False)[5]
                if mx_bytes + nv_layers * nv_one <= prefill_total:
                    rem = prefill_total - mx_bytes
                    cand_nv = max(1, int(rem // max(1, nv_layers * nv_one)))
                    while (
                        cand_nv > 1
                        and mx_bytes + nv_layers * self.mini_experts_plane_layout(cand_nv, h, inter, True)[5]
                        > prefill_total
                    ):
                        cand_nv -= 1
                    # Also pack any leftover bytes into extra MXFP8 slots if room remains
                    nv_bytes = nv_layers * self.mini_experts_plane_layout(cand_nv, h, inter, True)[5]
                    while (
                        cand_mx < 32
                        and nv_bytes + mx_layers * self.mini_experts_plane_layout(cand_mx + 1, h, inter, False)[5]
                        <= prefill_total
                    ):
                        cand_mx += 1
                    nv_slots, mx_slots = cand_nv, cand_mx
            for l in range(cfg.num_layers):
                f_code = cfg.format_for_layer(l)
                if f_code not in (EXPERT_FMT_ROW_NVFP4, EXPERT_FMT_ROW_MXFP8):
                    continue
                is_nv = f_code == EXPERT_FMT_ROW_NVFP4
                l_slots = nv_slots if is_nv else mx_slots
                _, _, _, _, _, e_stride = self.mini_experts_plane_layout(l_slots, h, inter, is_nv)
                layer_elas_offs.append((l, total_elastic_bytes, is_nv, l_slots))
                total_elastic_bytes += e_stride

        arena_bytes = max(prefill_total, total_elastic_bytes)
        if arena_bytes <= 0:
            return None

        arena = torch.zeros((arena_bytes,), dtype=torch.uint8, device=self.device)
        self.shared_arena_u8 = arena
        self.stage_ring_bytes = stage_ring_bytes
        if stage_ring_bytes > 0:
            stage_slice = arena[:stage_ring_bytes]
            for fmt_code, (n_bufs, lay) in ring_specs.items():
                is_nv = fmt_code == EXPERT_FMT_ROW_NVFP4
                s1_off, g1_off, w2_off, s2_off, g2_off, stride = lay
                exps = tuple(
                    self.view_mini_experts_from_u8(stage_slice, b * stride, tile_n, h, inter, is_nv, mini_cls)
                    for b in range(n_bufs)
                )
                self.stage_ring_experts_by_fmt[fmt_code] = exps
                self.stage_ring_layout_by_fmt[fmt_code] = (
                    stage_slice,
                    stride,
                    s1_off,
                    g1_off,
                    w2_off,
                    s2_off,
                    g2_off,
                    n_bufs,
                )
        if lm_workspace_bytes > 0 and arena_bytes > stage_ring_bytes:
            self.lm_workspace_u8 = arena[stage_ring_bytes:]
        if elas_slots > 0 and layer_elas_offs:
            _, sf32, _ = self.get_v9_sentinels()
            for l, base_off, is_nv, l_slots in layer_elas_offs:
                ew = self.view_mini_experts_from_u8(arena, base_off, l_slots, h, inter, is_nv, mini_cls)
                self.layer_elastic_weights[l] = ew
                self.layer_elastic_tensors_v9[l] = (
                    ew.w13,
                    ew.s13,
                    ew.g13 if is_nv else sf32,
                    ew.w2,
                    ew.s2,
                    ew.g2 if is_nv else sf32,
                )
        return arena

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        from ignition.preparation.disposable import storage_ranges

        out: list[tuple[int, int]] = []
        for t in (self.shared_arena_u8, self.stage_arena_u8, self.lm_arena_u8):
            if t is not None:
                out.extend(storage_ranges(t))
        return tuple(out)

    def register_layer_router(self, layer: int, w_gate: Any) -> None:
        """Register contiguous 2D BF16 router weight `[E, H]` for `[P2-1]` side-stream Pre-Gate."""
        if (
            isinstance(w_gate, torch.Tensor)
            and w_gate.is_cuda
            and w_gate.ndim == 2
            and w_gate.dtype == torch.bfloat16
            and w_gate.is_contiguous()
            and int(w_gate.shape[1]) % 8 == 0
        ):
            self.layer_router_weights[int(layer)] = w_gate

    @staticmethod
    def extract_contiguous_u8_view(obj: Any, max_bytes: int | None = None) -> torch.Tensor | None:
        """Extract a zero-copy 1D contiguous `uint8` CUDA view of a weight tensor/container for L2 prefetch."""
        cur = obj
        for _ in range(4):
            if cur is None or isinstance(cur, torch.Tensor):
                break
            if hasattr(cur, "wo_a"):
                cur = cur.wo_a
            elif hasattr(cur, "weight") and not isinstance(cur.weight, torch.Tensor):
                cur = cur.weight
            elif hasattr(cur, "values") and isinstance(cur.values, torch.Tensor):
                cur = cur.values
            elif hasattr(cur, "weight") and isinstance(cur.weight, torch.Tensor):
                cur = cur.weight
            elif hasattr(cur, "parts") and len(cur.parts) > 0:
                cur = cur.parts[0]
            else:
                return None
        if not isinstance(cur, torch.Tensor) or not cur.is_cuda or not cur.is_contiguous():
            return None
        if cur.nbytes < 32:
            return None
        u8 = cur.reshape(-1).view(torch.uint8)
        if max_bytes is not None:
            if max_bytes < 32:
                return None
            cap = int(max_bytes) & ~31
            if u8.numel() > cap:
                u8 = u8[:cap]
        return u8

    def resolve_l2_prefetch_budget_bytes(self, default_bytes: int = 60 * 1024 * 1024) -> int:
        """Determine per-layer L2 prefetch clamp matching hardware Persisting L2 limit (60 MiB on PRO 5000)."""
        raw = os.environ.get("XFLARE_PERSISTING_L2_MIB", "auto").strip().lower()
        if raw in ("0", "off", "false", "none"):
            return 0
        max_hw = default_bytes
        try:
            import ctypes

            cudart = None
            for libname in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
                try:
                    cudart = ctypes.CDLL(libname)
                    break
                except OSError:
                    continue
            if cudart is not None:
                val = ctypes.c_int(0)
                idx = int(self.device.index if self.device.index is not None else 0)
                if cudart.cudaDeviceGetAttribute(ctypes.byref(val), ctypes.c_int(108), ctypes.c_int(idx)) == 0 and val.value > 0:
                    max_hw = int(val.value)
        except Exception:
            pass
        if raw not in ("", "auto"):
            try:
                req = int(float(raw) * 1024.0 * 1024.0)
                return max(0, min(req, max_hw))
            except ValueError:
                pass
        return max_hw

    def register_layer_attn_l2_weights(
        self,
        layer: int,
        objs: tuple[Any, ...] | list[Any],
        *,
        budget_bytes: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Extract up to 3 contiguous `uint8` CUDA views for layer `layer` clamped to Persisting L2 budget."""
        rem = self.resolve_l2_prefetch_budget_bytes() if budget_bytes is None else int(budget_bytes)
        views: list[torch.Tensor | None] = []
        for obj in objs:
            if len(views) >= 3:
                break
            if rem < 32:
                views.append(None)
                continue
            v = self.extract_contiguous_u8_view(obj, max_bytes=rem)
            if v is not None:
                rem = max(0, rem - int(v.numel()))
            views.append(v)
        while len(views) < 3:
            views.append(None)
        tup = (views[0], views[1], views[2])
        self.layer_attn_l2_self[int(layer)] = tup
        return tup

    def bind_next_layer_attn_l2(self, next_layer_map: dict[int, int]) -> None:
        """Populate `layer_next_attn_l2[l]` from `layer_attn_l2_self[next_layer_map[l]]`."""
        for layer, nxt in next_layer_map.items():
            views = self.layer_attn_l2_self.get(int(nxt))
            if views is not None:
                self.layer_next_attn_l2[int(layer)] = views

    def reset_for_export(self) -> None:
        for t in (
            self.shared_arena_u8,
            self.stage_arena_u8,
            self.lm_arena_u8,
            self.dev_seq_state,
            self.pregate_scores_f32,
            self.pregate_arrive_ctr,
            self.pregate_seq_state,
            self.l2_prefetch_sink,
        ):
            if t is not None:
                t.zero_()

    def close(self) -> None:
        pass


@weight_container(("hot_weights", "hot_slot_map", "stage_weights", "stage_weights_1"))
@dataclass(frozen=True)
class HybridLayerExperts:
    """Drop-in replacement for full `PackedExperts` carrying only `S` GPU-hot slots per layer."""

    layer: int
    hot_weights: Any
    hot_slot_map: torch.Tensor
    num_total_experts: int
    hot_slots: int
    runtime: HybridMoeRuntime
    stage_weights: Any = None
    stage_weights_1: Any = None

    _is_xflare_hybrid_experts: ClassVar[bool] = True

    @property
    def plan(self):
        return getattr(self.hot_weights, "plan", None)

    @property
    def num_experts(self) -> int:
        return self.num_total_experts

    @property
    def hidden_size(self) -> int:
        return int(getattr(self.hot_weights, "hidden_size", self.runtime.config.hidden_size))

    @property
    def intermediate_size(self) -> int:
        return int(getattr(self.hot_weights, "intermediate_size", self.runtime.config.intermediate_size))

    @property
    def has_csf_blocks(self) -> bool:
        return False


class PreparedHybridRoutedExperts:
    """Prepared hybrid CPU/GPU routed experts executing GPU-hot slots in-place via b12x."""

    _is_tiered_routed_experts: ClassVar[bool] = True

    @classmethod
    def from_hybrid_layer(
        cls,
        source: torch.Tensor,
        experts: HybridLayerExperts,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        a4_prefill_terms: int | None = None,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
        prequant_mxfp8: bool = False,
        **_extra_kwargs: Any,
    ) -> PreparedHybridRoutedExperts:
        return cls(
            source,
            experts,
            ids,
            weights,
            output,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=None,  # ids/weights are remapped to hot slots before b12x executes
            a4_prefill=a4_prefill,
            a4_prefill_terms=a4_prefill_terms,
            routing=routing,
            router=router,
            route_output=route_output,
            activation_mode=activation_mode,
            a_scales=a_scales,
            reserve_sms=reserve_sms,
            prequant_mxfp8=prequant_mxfp8,
        )

    def __init__(
        self,
        source: torch.Tensor,
        layer_experts: HybridLayerExperts,
        ids: torch.Tensor,
        weights: torch.Tensor,
        output: torch.Tensor,
        *,
        session: PreparationSession,
        name: str,
        workspace: Any = None,
        router_plan: Any = None,
        a4_prefill: bool = False,
        a4_prefill_terms: int | None = None,
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
        prequant_mxfp8: bool = False,
        **_extra_kwargs: Any,
    ) -> None:
        self.layer = layer_experts.layer
        self.is_prefill_graph: bool = str(name).startswith(
            ("prefill", "terminal_prefill", "scored_prefill", "packed-terminal-prefill", "lm.", "glm54_lm")
        )
        self.is_decode_or_spec_graph: bool = str(name).startswith(
            ("decode", "resume", "speculative", "packed-speculative")
        )
        self.hot_slot_map = layer_experts.hot_slot_map
        self.hot_slots = layer_experts.hot_slots
        self.num_total_experts = layer_experts.num_total_experts
        self.runtime = layer_experts.runtime
        self.mailbox_view = layer_experts.runtime.mailbox.device_view
        self.dev_seq_state = layer_experts.runtime.dev_seq_state
        self.host_mode = layer_experts.runtime.config.host_mode
        self.expert_format = layer_experts.runtime.config.format_for_layer(self.layer)
        self.hot_tensors = layer_experts.runtime.layer_hot_tensors.get(self.layer)
        self.hot_tensors_v9 = layer_experts.runtime.layer_hot_tensors_v9.get(self.layer)
        self.elastic_weights = layer_experts.runtime.layer_elastic_weights.get(self.layer)
        self.elastic_tensors_v9 = layer_experts.runtime.layer_elastic_tensors_v9.get(self.layer)
        self.elastic_slots = (
            int(self.elastic_weights.w1_fp4.shape[0])
            if (self.elastic_weights is not None and hasattr(self.elastic_weights, "w1_fp4"))
            else 0
        )
        self.tile_2d = layer_experts.runtime.layer_tile_2d.get(self.layer)
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        self.reduces_into_shared = False
        self.scale_plan = None
        self._is_noop = False
        self._xflare_functionalized = False
        self._pregate_in_flight = False
        self.pregate_w_gate: torch.Tensor | None = self.runtime.layer_router_weights.get(self.layer)
        self.pregate_eligible: bool = bool(
            self.host_mode == "mailbox"
            and 0 < self.tokens <= 32
            and self.pregate_w_gate is not None
            and os.environ.get("XFLARE_PREGATE", "1") != "0"
        )
        self.next_attn_tensors: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] = (
            self.runtime.layer_next_attn_l2.get(self.layer, (None, None, None))
            if (self.host_mode == "mailbox" and 0 < self.tokens <= 32)
            else (None, None, None)
        )
        if getattr(layer_experts.runtime, "skip_prepare", False):
            self._is_noop = True
            self.pregate_eligible = False
            self.next_attn_tensors = (None, None, None)
            self.hot = None
            self.elastic_hot = None
            self.miss_gpu_moe = None
            self.stage_moe = None
            self.stage_moe_pair = None
            self.plan = None
            return

        max_chunk = int(self.runtime.config.max_moe_chunk_tokens)
        stage_end = self.runtime.config.resolved_stage_layer_end()
        if (
            self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and not self.runtime.suppress_stage
            and self.tokens > max_chunk
        ):
            # Keep every b12x MoE workspace <= 0.72 GiB (<= max_moe_chunk_tokens/sub-call) while still
            # streaming each PCIe DMA tile ONLY ONCE across all T tokens!
            split = 1
            for cand in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32):
                if self.tokens % cand == 0 and (self.tokens // cand) <= max_chunk:
                    split = cand
                    break
            self.moe_split = split
        else:
            self.moe_split = 1
        self.moe_chunk_tokens = self.tokens // self.moe_split
        ex_src = source[: self.moe_chunk_tokens]
        ex_out = output[: self.moe_chunk_tokens]
        ex_ids, ex_weights = self.runtime.get_example_routes(self.moe_chunk_tokens, self.top_k)

        # P6.3 Single-Pass Pre-Quantized MXFP8 (`22x -> 1x`): for Stage-DMA prefill (`T >= stage_min_tokens`),
        # prepare `hot` and `stage_moe_pair` with `input_format="mxfp8"` so BF16 activations are quantized
        # ONCE per layer (0.75 ms overlapped behind Tile 0 DMA) instead of 22x across hot + 21 cold tiles!
        self.use_prequant_stage = (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.expert_format == EXPERT_FMT_B12X_MXFP4
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts_pair is not None
            and self.runtime.stage_tensors_pair is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
            and a_scales is None
            and source.dtype == torch.bfloat16
            and int(source.shape[1]) % 32 == 0
        )
        if self.use_prequant_stage:
            ex_moe_src, ex_moe_scales = self.runtime.get_example_mxfp8(
                self.moe_chunk_tokens, int(source.shape[1])
            )
        else:
            ex_moe_src, ex_moe_scales = ex_src, a_scales

        import inspect as _inspect
        _pre_sig_params = _inspect.signature(PreparedRoutedExperts.__init__).parameters
        _supports_prequant_kw = "prequant_mxfp8" in _pre_sig_params
        hot_prequant = bool(prequant_mxfp8 and ex_moe_scales is None)
        hot_prequant_kw: dict[str, Any] = {"prequant_mxfp8": hot_prequant} if _supports_prequant_kw else {}
        raw_prequant = bool(prequant_mxfp8 and a_scales is None)
        raw_prequant_kw: dict[str, Any] = {"prequant_mxfp8": raw_prequant} if _supports_prequant_kw else {}
        if a4_prefill_terms is not None and "a4_prefill_terms" in _pre_sig_params:
            hot_prequant_kw["a4_prefill_terms"] = a4_prefill_terms
            raw_prequant_kw["a4_prefill_terms"] = a4_prefill_terms

        # Scope `B12X_DYNAMIC_DETERMINISTIC_OUTPUT=1` (W4A16TopKSum) to small/medium M <= 2048
        # (all decode, speculative, DSpark, and split_256/medium prefill). On large Stage-DMA /
        # Layer-Major prefill chunks (moe_chunk_tokens > 2048, e.g. 16384), deterministic_output=True
        # inflates b12x workspace_nbytes by +960 MiB (16384 * 6 * 5120 * 2 B routed-pair scratch),
        # causing Warm serving graphs OOM on 72 GiB GPUs.
        _det_env = os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", "")
        _det_env_on = _det_env not in ("", "0", "false", "False")
        _max_det_m = int(os.environ.get("XFLARE_DET_OUTPUT_MAX_M", "2048"))
        _disable_large_det = bool(_det_env_on and int(self.moe_chunk_tokens) > _max_det_m)
        _saved_b12x_det = None
        if _disable_large_det:
            from b12x.moe import fused_moe as _b12x_fused_moe
            _no_det_routing = _b12x_fused_moe.RoutingSpec(deterministic_output=False)
            hot_prequant_kw = {**hot_prequant_kw, "routing": _no_det_routing}
            raw_prequant_kw = {**raw_prequant_kw, "routing": _no_det_routing}
            _saved_b12x_det = os.environ.get("B12X_DYNAMIC_DETERMINISTIC_OUTPUT")
            os.environ["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] = "0"
            if self.layer == 0:
                print(
                    f"[xflare-det-scope] Large prefill chunk M={self.moe_chunk_tokens} > {_max_det_m}: "
                    f"scoped deterministic_output=False (avoids +960 MiB prefill scratch bloat)",
                    flush=True,
                )
        try:
            self._init_prepared_routed_experts(
                source=source,
                layer_experts=layer_experts,
                ex_src=ex_src,
                ex_moe_src=ex_moe_src,
                ex_ids=ex_ids,
                ex_weights=ex_weights,
                ex_out=ex_out,
                output=output,
                session=session,
                name=name,
                workspace=workspace,
                a4_prefill=a4_prefill,
                activation_mode=activation_mode,
                a_scales=a_scales,
                ex_moe_scales=ex_moe_scales,
                reserve_sms=reserve_sms,
                hot_prequant=hot_prequant,
                hot_prequant_kw=hot_prequant_kw,
                raw_prequant=raw_prequant,
                raw_prequant_kw=raw_prequant_kw,
                stage_end=stage_end,
            )
        finally:
            if _disable_large_det:
                if _saved_b12x_det is not None:
                    os.environ["B12X_DYNAMIC_DETERMINISTIC_OUTPUT"] = _saved_b12x_det
                else:
                    os.environ.pop("B12X_DYNAMIC_DETERMINISTIC_OUTPUT", None)

    @staticmethod
    def _filter_expert_call(
        experts: Any, a4_prefill: bool, kw: dict[str, Any]
    ) -> tuple[bool, dict[str, Any]]:
        act = getattr(getattr(experts, "plan", None), "activation", None)
        # W4A16_NATIVE (`a16_max_tokens > 0`) auto-selects `activation_mode="a16"` inside
        # `PreparedRoutedExperts.__init__`, which b12x rejects if combined with `a4_prefill=True`
        # or `a4_prefill_terms`.
        if int(getattr(act, "a16_max_tokens", 0) or 0) > 0:
            if "a4_prefill_terms" in kw:
                kw = {k: v for k, v in kw.items() if k != "a4_prefill_terms"}
            return False, kw
        if getattr(act, "outer_scale", None) == "token" and "a4_prefill_terms" in kw:
            return a4_prefill, {k: v for k, v in kw.items() if k != "a4_prefill_terms"}
        return a4_prefill, kw

    @staticmethod
    def _filter_expert_kwargs(experts: Any, kw: dict[str, Any]) -> dict[str, Any]:
        return PreparedHybridRoutedExperts._filter_expert_call(experts, False, kw)[1]

    def _init_prepared_routed_experts(
        self,
        *,
        source: torch.Tensor,
        layer_experts: HybridLayerExperts,
        ex_src: torch.Tensor,
        ex_moe_src: torch.Tensor,
        ex_ids: torch.Tensor,
        ex_weights: torch.Tensor,
        ex_out: torch.Tensor,
        output: torch.Tensor,
        session: Any,
        name: str,
        workspace: Any,
        a4_prefill: bool,
        activation_mode: Any,
        a_scales: torch.Tensor | None,
        ex_moe_scales: torch.Tensor | None,
        reserve_sms: int,
        hot_prequant: bool,
        hot_prequant_kw: dict[str, Any],
        raw_prequant: bool,
        raw_prequant_kw: dict[str, Any],
        stage_end: int,
    ) -> None:
        # Wrap ONE unmodified b12x PreparedRoutedExperts bound directly to this layer's S hot slots!
        _hot_a4, _hot_kw = self._filter_expert_call(layer_experts.hot_weights, a4_prefill, hot_prequant_kw)
        self.hot = PreparedRoutedExperts(
            ex_moe_src,
            layer_experts.hot_weights,
            ex_ids,
            ex_weights,
            ex_out,
            session=session,
            name=name,
            workspace=workspace,
            router_plan=None,
            a4_prefill=_hot_a4,
            activation_mode=activation_mode,
            a_scales=ex_moe_scales,
            reserve_sms=reserve_sms,
            **_hot_kw,
        )
        self.plan = self.hot.plan
        self.elastic_hot: PreparedRoutedExperts | None = None
        if (
            self.host_mode == "mailbox"
            and self.tokens <= MAX_SINGLE_SHOT_TOKENS
            and self.elastic_weights is not None
            and self.elastic_slots > 0
        ):
            _el_a4, _el_kw = self._filter_expert_call(self.elastic_weights, a4_prefill, hot_prequant_kw)
            self.elastic_hot = PreparedRoutedExperts(
                ex_moe_src,
                self.elastic_weights,
                ex_ids,
                ex_weights,
                torch.empty_like(ex_out),
                session=session,
                name=f"{name}.elastic",
                workspace=workspace,
                router_plan=None,
                a4_prefill=_el_a4,
                activation_mode=activation_mode,
                a_scales=ex_moe_scales,
                reserve_sms=reserve_sms,
                **_el_kw,
            )

        # Phase 3 / 3.6: For large prefill (T >= stage_min_tokens), bind shared S_stage=16 b12x runner(s)!
        self.stage_moe: PreparedRoutedExperts | None = None
        self.stage_moe_pair: tuple[PreparedRoutedExperts, PreparedRoutedExperts] | None = None
        self.stage_slab_view: torch.Tensor | None = None
        self.stage_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.stage_tensors_pair_v9: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.miss_gpu_moe: PreparedRoutedExperts | None = None
        if (
            self.host_mode == "mailbox"
            and self.expert_format == EXPERT_FMT_B12X_NVFP4
            and 3 <= self.tokens <= 16
            and self.elastic_hot is None
            and self.runtime.stage_experts_pair is not None
            and self.runtime.stage_tensors_pair_v9 is not None
            and os.environ.get("XFLARE_EXPORT_DECODE_MISS_GPU", "0") != "0"
        ):
            mkey = (id(session), self.tokens, bool(a4_prefill), activation_mode, int(reserve_sms), raw_prequant)
            cached_mg = self.runtime._shared_miss_gpu_moe.get(mkey)
            if cached_mg is None:
                mg_uid = len(self.runtime._shared_miss_gpu_moe)
                mg_sfx = "" if mg_uid == 0 else f".u{mg_uid}"
                ex_m_ids, ex_m_w = self.runtime.get_example_routes(self.tokens, 2)
                _mg_a4, _mg_kw = self._filter_expert_call(self.runtime.stage_experts_pair[0], a4_prefill, raw_prequant_kw)
                cached_mg = PreparedRoutedExperts(
                    source,
                    self.runtime.stage_experts_pair[0],
                    ex_m_ids,
                    ex_m_w,
                    output,
                    session=session,
                    name=f"xflare.miss_gpu.t{self.tokens}{mg_sfx}",
                    workspace=workspace,
                    router_plan=None,
                    a4_prefill=_mg_a4,
                    activation_mode=activation_mode,
                    a_scales=a_scales,
                    reserve_sms=reserve_sms,
                    **_mg_kw,
                )
                self.runtime._shared_miss_gpu_moe[mkey] = cached_mg
                print(
                    f"[xflare-miss-gpu-export] Wired zero-VRAM multi-stream Decode Miss-GPU (T={self.tokens}, stage0 slots=0..2)",
                    flush=True,
                )
            self.miss_gpu_moe = cached_mg
            self.stage_tensors_pair_v9 = self.runtime.stage_tensors_pair_v9
        self.tile_eids: list[torch.Tensor] = []
        self.tile_maps: list[torch.Tensor] = []
        self.next_layer_tile0: torch.Tensor | None = None
        self.next_layer_flag: int = 0
        self.stage_ring_moes: tuple[PreparedRoutedExperts, ...] | None = None
        self.stage_ring_layout: tuple[torch.Tensor, int, int, int, int, int, int, int] | None = None
        self.stage_ring_bank_arenas: tuple[torch.Tensor, torch.Tensor] | None = None
        self.is_first_stage_layer: bool = False
        self.next_layer_tile_2d: tuple[torch.Tensor, torch.Tensor] | None = None
        self.is_pipelined_ffn: bool = False
        self._ring_call_phase: int = 0
        try:
            import sys as _sys
            _f = _sys._getframe(1)
            for _ in range(6):
                if _f is None:
                    break
                _cself = _f.f_locals.get("self")
                if _cself is not None and hasattr(_cself, "pipelined_ffn"):
                    self.is_pipelined_ffn = bool(_cself.pipelined_ffn)
                    break
                _f = _f.f_back
        except Exception:
            self.is_pipelined_ffn = False
        if (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts_pair is not None
            and self.runtime.stage_tensors_pair is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
        ):
            stage_key = (
                id(session),
                self.moe_chunk_tokens,
                self.top_k,
                self.use_prequant_stage,
                bool(a4_prefill),
                activation_mode,
                int(reserve_sms),
                hot_prequant,
            )
            cached_pair = self.runtime._shared_stage_moe_pairs.get(stage_key)
            if cached_pair is None:
                st_uid = len(self.runtime._shared_stage_moe_pairs)
                st_sfx = "" if st_uid == 0 else f".u{st_uid}"
                st0_a4, st0_kw = self._filter_expert_call(self.runtime.stage_experts_pair[0], a4_prefill, hot_prequant_kw)
                st1_a4, st1_kw = self._filter_expert_call(self.runtime.stage_experts_pair[1], a4_prefill, hot_prequant_kw)
                m0 = PreparedRoutedExperts(
                    ex_moe_src, self.runtime.stage_experts_pair[0], ex_ids, ex_weights, ex_out,
                    session=session, name=f"xflare.stage0.t{self.moe_chunk_tokens}{st_sfx}", workspace=workspace, router_plan=None,
                    a4_prefill=st0_a4, activation_mode=activation_mode, a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                    **st0_kw,
                )
                m1 = PreparedRoutedExperts(
                    ex_moe_src, self.runtime.stage_experts_pair[1], ex_ids, ex_weights, ex_out,
                    session=session, name=f"xflare.stage1.t{self.moe_chunk_tokens}{st_sfx}", workspace=workspace, router_plan=None,
                    a4_prefill=st1_a4, activation_mode=activation_mode, a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                    **st1_kw,
                )
                cached_pair = (m0, m1)
                self.runtime._shared_stage_moe_pairs[stage_key] = cached_pair
            self.stage_moe_pair = cached_pair
            self.stage_tensors_pair = self.runtime.stage_tensors_pair
            self.stage_tensors_pair_v9 = self.runtime.stage_tensors_pair_v9
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
            # Cross-layer L+1 Tile 0 (and final stage layer -> first routed layer wrap-around) lookahead -> 99.9%+ hit rate!
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            # Split DS4.1 encoder (0..19) and decoder (20..39) into independent quiescent ring chains
            # so encoder-only prefill graphs terminate at Layer 19 with ZERO dangling DMA!
            dec_boundary = 20 if self.runtime.config.num_layers == 40 else stage_end
            self.is_first_stage_layer = (self.layer == first_routed or self.layer == dec_boundary)
            explicit_next_map = dict(self.runtime.config.stage_next_layer_map)
            if self.layer in explicit_next_map:
                nxt_l = int(explicit_next_map[self.layer])
                nxt_tiles = self.runtime.layer_tile_eids.get(nxt_l)
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 100 + nxt_l
            elif (self.layer + 1) < stage_end and (self.layer + 1) in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[self.layer + 1]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 2
                if (self.layer + 1) != dec_boundary:
                    self.next_layer_tile_2d = self.runtime.layer_tile_2d.get(self.layer + 1)
            elif (self.layer + 1) == stage_end and first_routed in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[first_routed]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 3
            # Optional K-buffer Autonomous Inter-Layer Ring Prefetch (`stage_ring_bufs >= 3`, e.g. 4 on DS4.1 TP4)
            ring_exps_b12x = self.runtime.stage_ring_experts_by_fmt.get(self.expert_format)
            ring_lay_b12x = self.runtime.stage_ring_layout_by_fmt.get(self.expert_format)
            if (
                self.expert_format == EXPERT_FMT_B12X_MXFP4
                and ring_exps_b12x is not None
                and ring_lay_b12x is not None
                and len(ring_exps_b12x) >= 3
                and self.tile_2d is not None
            ):
                cached_ring = self.runtime._shared_stage_ring_moes.get(stage_key)
                if cached_ring is None:
                    r_uid = len(self.runtime._shared_stage_ring_moes)
                    ring_list = [cached_pair[0], cached_pair[1]]
                    for rb in range(2, len(ring_exps_b12x)):
                        _rb_a4, _rb_kw = self._filter_expert_call(ring_exps_b12x[rb], a4_prefill, hot_prequant_kw)
                        ring_list.append(
                            PreparedRoutedExperts(
                                ex_moe_src, ring_exps_b12x[rb], ex_ids, ex_weights, ex_out,
                                session=session, name=f"xflare.stage{rb}.t{self.moe_chunk_tokens}.u{r_uid}",
                                workspace=workspace, router_plan=None,
                                a4_prefill=_rb_a4, activation_mode=activation_mode,
                                a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                                **_rb_kw,
                            )
                        )
                    cached_ring = tuple(ring_list)
                    self.runtime._shared_stage_ring_moes[stage_key] = cached_ring
                self.stage_ring_moes = cached_ring
                self.stage_ring_layout = ring_lay_b12x
                self.stage_ring_bank_arenas = self.runtime.stage_ring_bank_arenas
                if self.layer == 0 and self.tokens >= 4096:
                    print(
                        f"[xflare-ring4-init] L={self.layer} T={self.tokens} pipelined={self.is_pipelined_ffn} "
                        f"nbufs={len(cached_ring)} double_bank={self.stage_ring_bank_arenas is not None} "
                        f"first={self.is_first_stage_layer} next={self.next_layer_tile_2d is not None}",
                        flush=True,
                    )
        elif (
            not self.runtime.suppress_stage
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts is not None
            and self.runtime.stage_slab is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
        ):
            # Reuse `output` and shared `(ex_ids, ex_weights)` — `functional()` only reads layout metadata!
            _s1_a4, _s1_kw = self._filter_expert_call(self.runtime.stage_experts, a4_prefill, raw_prequant_kw)
            self.stage_moe = PreparedRoutedExperts(
                source,
                self.runtime.stage_experts,
                ex_ids,
                ex_weights,
                output,
                session=session,
                name=f"{name}.stage",
                workspace=workspace,
                router_plan=None,
                a4_prefill=_s1_a4,
                activation_mode=activation_mode,
                a_scales=a_scales,
                reserve_sms=reserve_sms,
                **_s1_kw,
            )
            self.stage_slab_view = self.runtime.stage_slab.device_view
            self.stage_tensors = self.runtime.stage_tensors
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]

        # Phase 2 (P3): Model-agnostic `XFLARE_STAGE_SPLIT_PROFILE=adaptive_topk`:
        # - `T == 256` (`1M + 256` incremental prefill): PCIe top-K cold tile || ABI v10.4 BatchPrefillDma
        # - `stage_min_tokens <= T <= 8192`: in-place zero-hit cold-tile pruning in Stage-DMA
        # - `512 <= T < stage_min_tokens`: strictly untouched when `XFLARE_BATCH_PREFILL_DMA=1`!
        self.hybrid_split_gpu_tiles: int = 0
        self.hybrid_split_gpu_experts: int = 0
        self.hybrid_split_min_me: int = 1
        self.hybrid_split_ring_moes: tuple[PreparedRoutedExperts, ...] | None = None
        self.dyn_split_eids_buf: torch.Tensor | None = None
        self._adaptive_stage_prune: bool = False
        _bp_dma_on = os.environ.get("XFLARE_BATCH_PREFILL_DMA", "1") != "0"
        self._use_batch_prefill_dma: bool = bool(
            self.host_mode == "mailbox"
            and _bp_dma_on
            and not self.is_decode_or_spec_graph
            and (
                (self.is_prefill_graph and 64 <= self.tokens <= MAX_BATCH_PREFILL_TOKENS)
                or (MAX_SINGLE_SHOT_TOKENS < self.tokens <= MAX_BATCH_PREFILL_TOKENS)
            )
        )
        _tail_ov = int(os.environ.get("XFLARE_ADAPTIVE_TOPK_TAIL_MIN_ME", "0") or "0")
        _plan = compute_adaptive_topk_plan(
            tokens=self.tokens,
            layer=self.layer,
            num_layers=int(self.runtime.config.num_layers),
            stage_min_tokens=int(self.runtime.config.stage_min_tokens),
            hidden_size=int(self.runtime.config.hidden_size),
            intermediate_size=int(self.runtime.config.intermediate_size),
            expert_format=int(self.expert_format),
            batch_prefill_dma=_bp_dma_on,
            tail_min_me_override=_tail_ov,
            tp_world_size=int(getattr(self.runtime.config, "tp_world_size", 1)),
        )
        if (
            _plan is not None
            and _plan[0] == "split_256"
            and not self.is_decode_or_spec_graph
            and self.layer < stage_end
            and self.stage_moe_pair is None
            and not self.runtime.suppress_stage
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.config.stage_dma
            and self.tile_2d is not None
        ):
            ring_exps_b12x = self.runtime.stage_ring_experts_by_fmt.get(self.expert_format)
            ring_lay_b12x = self.runtime.stage_ring_layout_by_fmt.get(self.expert_format)
            pair_exps = self.runtime.stage_experts_pair
            pair_v9 = self.runtime.stage_tensors_pair_v9
            pair_v8 = self.runtime.stage_tensors_pair
            use_ring_src = (
                ring_exps_b12x is not None and ring_lay_b12x is not None and len(ring_exps_b12x) >= 2
            )
            use_pair_src = (
                not use_ring_src
                and pair_exps is not None
                and (pair_v9 is not None or pair_v8 is not None)
            )
            if use_ring_src or use_pair_src:
                _, want_exp, min_me_gpu = _plan
                tile_sz_cfg = int(self.runtime.config.stage_tile_experts)
                want_tiles = (want_exp + tile_sz_cfg - 1) // tile_sz_cfg
                src_exps = ring_exps_b12x if use_ring_src else pair_exps
                max_tiles = 8 if (use_ring_src or pair_v9 is not None) else 1
                k_gpu = min(want_tiles, max_tiles, int(self.tile_2d[0].shape[0]))
                n_gpu_exp = min(want_exp, k_gpu * tile_sz_cfg)
                n_ring_moes = min(len(src_exps), k_gpu)
                if k_gpu > 0:
                    split_key = (
                        "adaptive_topk_split",
                        id(session),
                        self.tokens,
                        self.top_k,
                        bool(a4_prefill),
                        activation_mode,
                        int(reserve_sms),
                        raw_prequant,
                        n_ring_moes,
                        bool(use_ring_src),
                    )
                    cached_split = self.runtime._shared_stage_ring_moes.get(split_key)
                    if cached_split is None:
                        s_uid = len(self.runtime._shared_stage_ring_moes)
                        _split_list = []
                        for rb in range(n_ring_moes):
                            _sp_a4, _sp_kw = self._filter_expert_call(src_exps[rb], a4_prefill, raw_prequant_kw)
                            _split_list.append(
                                PreparedRoutedExperts(
                                    ex_src,
                                    src_exps[rb],
                                    ex_ids,
                                    ex_weights,
                                    ex_out,
                                    session=session,
                                    name=f"xflare.split{rb}.t{self.tokens}.u{s_uid}",
                                    workspace=workspace,
                                    router_plan=None,
                                    a4_prefill=_sp_a4,
                                    activation_mode=activation_mode,
                                    a_scales=a_scales,
                                    reserve_sms=reserve_sms,
                                    **_sp_kw,
                                )
                            )
                        cached_split = tuple(_split_list)
                        self.runtime._shared_stage_ring_moes[split_key] = cached_split
                    self.hybrid_split_gpu_tiles = k_gpu
                    self.hybrid_split_gpu_experts = n_gpu_exp
                    self.hybrid_split_min_me = int(min_me_gpu)
                    self.hybrid_split_ring_moes = cached_split
                    self.dyn_split_eids_buf = self.runtime.get_dyn_split_eids_buf(tile_sz_cfg)
                    if use_ring_src:
                        self.stage_ring_layout = ring_lay_b12x
                    else:
                        self.stage_tensors_pair = pair_v8
                        self.stage_tensors_pair_v9 = pair_v9
                    self.tile_eids = self.runtime.layer_tile_eids[self.layer]
                    self.tile_maps = self.runtime.layer_tile_maps[self.layer]
                    if self.layer in (0, 3, int(self.runtime.config.num_layers) // 2):
                        print(
                            f"[xflare-adaptive-topk] L={self.layer} T={self.tokens} k_gpu={k_gpu} "
                            f"n_exp={n_gpu_exp} min_me={min_me_gpu} nbufs={n_ring_moes} ring={use_ring_src}",
                            flush=True,
                        )
        elif (
            _plan is not None
            and _plan[0] == "stage_prune"
            and self.stage_moe_pair is not None
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.config.stage_dma
        ):
            self._adaptive_stage_prune = True

    @property
    def binding(self):
        return None if self.hot is None else getattr(self.hot, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        if self.hot is None:
            return False
        ok = bool(getattr(self.hot, "accepts_prequant_mxfp8", False))
        if self.stage_moe_pair is not None:
            ok = ok and bool(getattr(self.stage_moe_pair[0], "accepts_prequant_mxfp8", False))
            ok = ok and bool(getattr(self.stage_moe_pair[1], "accepts_prequant_mxfp8", False))
        if self.stage_ring_moes is not None:
            for rm in self.stage_ring_moes:
                ok = ok and bool(getattr(rm, "accepts_prequant_mxfp8", False))
        if self.stage_moe is not None:
            ok = ok and bool(getattr(self.stage_moe, "accepts_prequant_mxfp8", False))
        return ok

    def functional(self, *, session: PreparationSession):
        if self._is_noop or getattr(self, "_xflare_functionalized", False):
            return self
        self._xflare_functionalized = True
        self.hot.functional(session=session)
        if self.elastic_hot is not None:
            self.elastic_hot.functional(session=session)
        if self.miss_gpu_moe is not None:
            if not getattr(self.miss_gpu_moe, "_xflare_functionalized", False):
                self.miss_gpu_moe.functional(session=session)
                self.miss_gpu_moe._xflare_functionalized = True
        if self.stage_moe_pair is not None:
            m0, m1 = self.stage_moe_pair
            if not getattr(m0, "_xflare_functionalized", False):
                m0.functional(session=session)
                m0._xflare_functionalized = True
            if not getattr(m1, "_xflare_functionalized", False):
                m1.functional(session=session)
                m1._xflare_functionalized = True
        if self.stage_ring_moes is not None:
            for rm in self.stage_ring_moes:
                if not getattr(rm, "_xflare_functionalized", False):
                    rm.functional(session=session)
                    rm._xflare_functionalized = True
        if self.hybrid_split_ring_moes is not None:
            for sm in self.hybrid_split_ring_moes:
                if not getattr(sm, "_xflare_functionalized", False):
                    sm.functional(session=session)
                    sm._xflare_functionalized = True
        if self.stage_moe is not None:
            self.stage_moe.functional(session=session)
        self.runtime.release_examples()
        return self

    supports_shared_overlap: ClassVar[bool] = True

    def maybe_start_pregate(
        self,
        x_norm: torch.Tensor,
        *,
        qkv_encoded_bases: tuple[torch.Tensor, ...] | None = None,
    ) -> None:
        """[P2-1] Launch side-stream Pre-Gate and pin it before Attention via zero-copy `order_barrier`."""
        if (
            not self.pregate_eligible
            or self.pregate_w_gate is None
            or x_norm.ndim != 2
            or x_norm.dtype != torch.bfloat16
            or not x_norm.is_contiguous()
        ):
            return
        assert not self._pregate_in_flight, f"layer {self.layer}: duplicate pregate_start without join"
        from hyperflare_recipes.components.collectives import order_barrier

        torch.ops.xflare.op1_pregate_start(
            self.mailbox_view,
            x_norm,
            self.pregate_w_gate,
            self.hot_slot_map,
            self.runtime.pregate_scores_f32,
            self.runtime.pregate_arrive_ctr,
            self.runtime.pregate_seq_state,
            self.layer,
        )
        # anchor(1st arg=writes)=Attention input, dependencies(2nd arg=reads)=[pregate_seq_state]: 0 clone / 0 snapshot!
        order_barrier(x_norm, [self.runtime.pregate_seq_state])
        if (
            qkv_encoded_bases is not None
            and len(qkv_encoded_bases) > 0
            and isinstance(qkv_encoded_bases[0], torch.Tensor)
        ):
            order_barrier(qkv_encoded_bases[0], [self.runtime.pregate_seq_state])
        self._pregate_in_flight = True

    def maybe_join_pregate(self, anchor: torch.Tensor | None = None) -> None:
        """[P2-1] Close the in-flight side-stream Pre-Gate 1:1 before MoE dispatch (zero dangling forks)."""
        if self._pregate_in_flight:
            self._pregate_in_flight = False
            if anchor is not None:
                from hyperflare_recipes.components.collectives import order_barrier

                order_barrier(self.runtime.pregate_seq_state, [anchor])
            torch.ops.xflare.op1_pregate_join(self.runtime.pregate_seq_state)
            if anchor is not None:
                from hyperflare_recipes.components.collectives import order_barrier

                order_barrier(anchor, [self.runtime.pregate_seq_state])

    def _invoke_combine(
        self,
        out: torch.Tensor,
        extra_out: torch.Tensor | None,
        timeout_ns: int,
    ) -> None:
        """[P2-2] Unified combine across all 3 decode exits with 32B Persisting L2 prefetch (env-rollbackable)."""
        if os.environ.get("XFLARE_COMBINE_L2_PREFETCH", "1") != "0" and self.tokens <= 32:
            w0, w1, w2 = self.next_attn_tensors
            torch.ops.xflare.hybrid_moe_combine_l2_prefetch(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                extra_out,
                w0,
                w1,
                w2,
                self.runtime.l2_prefetch_sink,
                timeout_ns,
            )
        elif extra_out is not None:
            torch.ops.xflare.hybrid_moe_combine_elastic(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                extra_out,
                timeout_ns,
            )
        else:
            torch.ops.xflare.hybrid_moe_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                timeout_ns,
            )

    def start_stage_ring_prefetch(self, *, has_cpushare_chunks: bool = True) -> bool:
        """Pre-launch Layer 0's autonomous K-tile Stage-DMA ring before Step B Attention."""
        if (
            self.stage_ring_moes is None
            or self.stage_ring_layout is None
            or self.tile_2d is None
            or not self.is_first_stage_layer
            or self.is_pipelined_ffn
            or not self.tile_eids
        ):
            return False
        full_num_tiles = len(self.tile_eids)
        use_cpushare = (
            has_cpushare_chunks
            and bool(getattr(self.runtime.config, "cpushare_prefill", False))
            and 2 <= self.moe_split <= 16
            and full_num_tiles >= 4
            and self.tokens == self.moe_split * self.moe_chunk_tokens
            and self.tokens <= 65536
        )
        num_gpu_tiles = (full_num_tiles - 2) if use_cpushare else full_num_tiles
        if num_gpu_tiles <= 0:
            return False
        r_arena, r_stride, r_s1, r_g1, r_w2, r_s2, r_g2, r_nbufs = self.stage_ring_layout
        use_double_bank = (
            self.stage_ring_bank_arenas is not None
            and r_nbufs >= 4
            and (r_nbufs % 2 == 0)
            and (2 * num_gpu_tiles <= r_nbufs)
        )
        if use_double_bank:
            eff_ring_nbufs = r_nbufs // 2
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            cur_bank = (self.layer - first_routed) & 1
            cur_ring_arena = self.stage_ring_bank_arenas[cur_bank]
        else:
            eff_ring_nbufs = r_nbufs
            cur_ring_arena = r_arena
        np_base = min(eff_ring_nbufs, num_gpu_tiles)
        np_arg = (np_base | (num_gpu_tiles << 8)) if num_gpu_tiles < full_num_tiles else np_base
        torch.ops.xflare.hybrid_stage_ring_stream_start_v9(
            self.mailbox_view,
            self.dev_seq_state,
            self.tile_2d[0],
            cur_ring_arena,
            r_stride,
            r_s1,
            r_g1,
            r_w2,
            r_s2,
            r_g2,
            eff_ring_nbufs,
            np_arg,
            self.expert_format,
            self.layer,
        )
        if bool(getattr(self.runtime.config, "cpushare_prefill", False)):
            # Latch `mb->door` (~1.5 us async queue ack on `xflare-stage-ring-r0`) so subsequent
            # `hybrid_cpushare_start*` doorbells can never overwrite `STAGE_PREFETCH_RING`!
            torch.ops.xflare.hybrid_stage_wait(
                self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
            )
        return True

    @property
    def uses_stage_dma_chunks(self) -> bool:
        """True when ``__call__`` executes the Stage-DMA path that honors ``shared_into_chunks_fn``."""
        if self._is_noop or self.stage_moe_pair is None or self.stage_tensors_pair is None:
            return False
        return not (self.host_mode == "mailbox" and self.tokens <= MAX_SINGLE_SHOT_TOKENS)

    def __call__(
        self,
        source: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        router_logits: torch.Tensor | None = None,
        selected_logits: torch.Tensor | None = None,
        image_mask: torch.Tensor | None = None,
        num_valid_tokens: torch.Tensor | None = None,
        prequant_a_values: torch.Tensor | None = None,
        prequant_a_scales: torch.Tensor | None = None,
        a_scales: torch.Tensor | None = None,
        out_buf: torch.Tensor | None = None,
        out_chunks: list[torch.Tensor] | None = None,
        out_chunks_contiguous: bool | None = None,
        accumulate_into_chunks: bool = False,
        shared_scratch_buf: torch.Tensor | None = None,
        stage_tmp_buf: torch.Tensor | None = None,
        shared_fn: Any = None,
        shared_into_chunks_fn: Any = None,
        elastic_invalidated: bool = False,
        ring_prestarted: bool = False,
    ) -> torch.Tensor:
        del router_logits, selected_logits, image_mask, num_valid_tokens
        self.maybe_join_pregate(source)
        if shared_fn is not None and out_chunks is not None and len(out_chunks) == self.moe_split:
            # Chunked accumulation has no shared-expert fusion point; the shared
            # output would be dropped silently, so refuse the combination.
            raise ValueError("shared experts cannot be fused with chunked outputs yet")
        stage_end = self.runtime.config.resolved_stage_layer_end()
        use_adaptive_split_256 = (
            self.host_mode == "mailbox"
            and not self.is_decode_or_spec_graph
            and self.layer < stage_end
            and self.hybrid_split_gpu_tiles > 0
            and self.hybrid_split_ring_moes is not None
            and (self.stage_ring_layout is not None or self.stage_tensors_pair_v9 is not None or self.stage_tensors_pair is not None)
            and self.dyn_split_eids_buf is not None
            and self.tile_2d is not None
            and source.dtype == torch.bfloat16
            and os.environ.get("XFLARE_BATCH_PREFILL_DMA", "1") != "0"
        )
        if (
            self.host_mode == "mailbox"
            and self.tokens <= MAX_SINGLE_SHOT_TOKENS
            and not use_adaptive_split_256
            and not (self._use_batch_prefill_dma and source.dtype == torch.bfloat16)
        ):
            if shared_into_chunks_fn is not None:
                raise ValueError("shared_into_chunks_fn is only supported on the Stage-DMA prefill path")
            # Concurrent GPU-hot (+ optional read-only Elastic hot) + CPU-miss execution (T <= 256):
            # 1. Dispatch partitions hot vs miss, sends misses + BF16 activations to Node-0 mailbox, rings doorbell.
            local_ids = torch.empty_like(ids, dtype=torch.int32)
            local_weights = torch.empty_like(weights, dtype=torch.float32)
            if (
                self.elastic_hot is not None
                and self.elastic_tensors_v9 is not None
                and self.hot_tensors_v9 is not None
            ):
                hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
                ew1, es1, eg1, ew2, es2, eg2 = self.elastic_tensors_v9
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                else:
                    _, _, si32 = self.runtime.get_v9_sentinels()
                    te2d = tm2d = si32
                base_ids = local_ids
                base_w = local_weights
                elas_ids = torch.empty_like(ids, dtype=torch.int32)
                elas_w = torch.empty_like(weights, dtype=torch.float32)
                torch.ops.xflare.hybrid_moe_dispatch_v9_elastic_split(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    ew1,
                    es1,
                    eg1,
                    ew2,
                    es2,
                    eg2,
                    te2d,
                    tm2d,
                    base_ids,
                    base_w,
                    elas_ids,
                    elas_w,
                    self.layer,
                    self.hot_slots,
                    self.elastic_slots,
                    self.expert_format,
                )
                # 2. Execute base GPU-hot (main stream) + elastic GPU-hot (concurrent aux stream)
                #    + 8-NUMA CPU misses IN PARALLEL (zero PyTorch mask/where/add overhead)!
                concurrent_elas = (
                    os.environ.get("XFLARE_CONCURRENT_ELASTIC", "1") != "0"
                    and getattr(self.elastic_hot, "output", None) is None
                    and not getattr(self.elastic_hot, "prequantized_input", False)
                    and not getattr(self.elastic_hot, "integrated_routing", False)
                    and a_scales is None
                )
                if concurrent_elas:
                    e_shape, e_stride, e_dtype = self.elastic_hot.output_layout
                    out_e = torch.empty_strided(e_shape, e_stride, dtype=e_dtype, device=source.device)
                    scratch_e = torch.empty(self.elastic_hot.workspace_nbytes, dtype=torch.uint8, device=source.device)
                    storage_e = [
                        torch.empty_strided(s_sh, s_st, dtype=s_dt, device=source.device)
                        for s_sh, s_st, s_dt in self.elastic_hot.scale_layouts
                    ]
                    scale_in_e = list(self.elastic_hot.scale_inputs)
                    a4_flag = bool(self.elastic_hot.precision.get("a4_prefill", False))
                    torch.ops.xflare.start_elastic_moe(
                        source,
                        elas_w,
                        elas_ids,
                        out_e,
                        scratch_e,
                        scale_in_e,
                        storage_e,
                        int(self.elastic_hot.plan.handle),
                        a4_flag,
                        prequant_a_values,
                        prequant_a_scales,
                    )
                    out = self.hot(
                        source,
                        base_ids,
                        base_w,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                    torch.ops.xflare.join_elastic_moe(
                        source,
                        elas_w,
                        elas_ids,
                        out_e,
                        scratch_e,
                        scale_in_e,
                        storage_e,
                        prequant_a_values,
                        prequant_a_scales,
                    )
                else:
                    out = self.hot(
                        source,
                        base_ids,
                        base_w,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                    out_e = self.elastic_hot(
                        source,
                        elas_ids,
                        elas_w,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                shared_out = shared_fn() if shared_fn is not None else None
                # 3. Wait for CPU completion + fuse `out += out_e + cpu_out` (+ L2 prefetch next MLA)!
                timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 32 else PREFILL_TIMEOUT_NS
                self._invoke_combine(out, out_e, timeout_ns)
                return out + shared_out if shared_out is not None else out
            if (
                self.miss_gpu_moe is not None
                and self.hot_tensors_v9 is not None
                and self.stage_tensors_pair_v9 is not None
            ):
                hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
                v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2 = self.stage_tensors_pair_v9[0]
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                else:
                    _, _, si32 = self.runtime.get_v9_sentinels()
                    te2d = tm2d = si32
                miss_ids = torch.empty((self.tokens, 2), dtype=torch.int32, device=source.device)
                miss_weights = torch.empty((self.tokens, 2), dtype=torch.float32, device=source.device)
                torch.ops.xflare.hybrid_moe_dispatch_v9_miss_gpu(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    miss_ids,
                    miss_weights,
                    self.layer,
                    self.hot_slots,
                    self.expert_format,
                )
                torch.ops.xflare.hybrid_miss_gpu_load_b12x_nvfp4_start(
                    self.mailbox_view,
                    self.dev_seq_state,
                    v0_w1,
                    v0_s1,
                    v0_g1,
                    v0_w2,
                    v0_s2,
                    v0_g2,
                )
                out = self.hot(
                    source,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                shared_out = shared_fn() if shared_fn is not None else None
                torch.ops.xflare.hybrid_miss_gpu_load_b12x_nvfp4_join(
                    v0_w1,
                    v0_s1,
                    v0_g1,
                    v0_w2,
                    v0_s2,
                    v0_g2,
                )
                out_m = self.miss_gpu_moe(
                    source,
                    miss_ids,
                    miss_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 32 else PREFILL_TIMEOUT_NS
                self._invoke_combine(out, out_m, timeout_ns)
                return out + shared_out if shared_out is not None else out
            route_count = self.tokens * self.top_k
            if route_count > 1536 or self.hot_slots > 128 or getattr(self.runtime.config, "tp_world_size", 1) > 1 or (self.hot_tensors_v9 is not None and self.expert_format == EXPERT_FMT_B12X_NVFP4):
                if self.hot_tensors_v9 is not None:
                    hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
                else:
                    su8, sf32, _ = self.runtime.get_v9_sentinels()
                    hw1 = hs1 = hw2 = hs2 = su8
                    hg1 = hg2 = sf32
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                else:
                    _, _, si32 = self.runtime.get_v9_sentinels()
                    te2d = tm2d = si32
                torch.ops.xflare.hybrid_moe_dispatch_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    self.layer,
                    self.hot_slots,
                    self.expert_format,
                )
            elif self.hot_tensors is not None:
                hw1, hs1, hw2, hs2 = self.hot_tensors
                if self.tile_2d is not None:
                    te2d, tm2d = self.tile_2d
                    torch.ops.xflare.hybrid_moe_dispatch_v5(
                        self.mailbox_view,
                        self.dev_seq_state,
                        source,
                        ids.to(torch.int32),
                        weights.to(torch.float32),
                        self.hot_slot_map,
                        hw1,
                        hs1,
                        hw2,
                        hs2,
                        te2d,
                        tm2d,
                        local_ids,
                        local_weights,
                        self.layer,
                        self.hot_slots,
                    )
                else:
                    torch.ops.xflare.hybrid_moe_dispatch_v4(
                        self.mailbox_view,
                        self.dev_seq_state,
                        source,
                        ids.to(torch.int32),
                        weights.to(torch.float32),
                        self.hot_slot_map,
                        hw1,
                        hs1,
                        hw2,
                        hs2,
                        local_ids,
                        local_weights,
                        self.layer,
                        self.hot_slots,
                    )
            else:
                torch.ops.xflare.hybrid_moe_dispatch(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    local_ids,
                    local_weights,
                    self.layer,
                )
            # 2. Execute GPU-hot experts in-place via b12x WHILE 8-NUMA CPU computes misses in parallel!
            out = self.hot(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
                a_scales=a_scales,
            )
            shared_out = shared_fn() if shared_fn is not None else None
            # 3. Wait for CPU completion (with hardware %globaltimer timeout guard) & fuse out += cpu_out (+ L2 prefetch)!
            timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 32 else PREFILL_TIMEOUT_NS
            self._invoke_combine(out, None, timeout_ns)
            return out + shared_out if shared_out is not None else out

        # Phase 3.6 ABI v6 + v2.3 ABI v7: Direct Hardware Copy Engine double-buffered DMA overlapped
        # 100% with b12x stage_moe + bit-exact `hybrid_sparse_add` + optional Cooperative Prefill CPU-Share!
        if self.stage_moe_pair is not None and self.stage_tensors_pair is not None:
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            if (
                self.layer == first_routed
                and not elastic_invalidated
                and self.elastic_slots > 0
                and self.host_mode == "mailbox"
            ):
                torch.ops.xflare.hybrid_elastic_invalidate_sync(
                    self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                )
            s0_w1, s0_s1, s0_w2, s0_s2 = self.stage_tensors_pair[0]
            s1_w1, s1_s1, s1_w2, s1_s2 = self.stage_tensors_pair[1]
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            num_tiles = len(self.tile_eids)
            direct_ok = (
                getattr(self.hot, "output", True) is None
                and not getattr(self.hot, "integrated_routing", False)
                and not getattr(self.hot, "grouped_output", False)
                and a_scales is None
                and getattr(self.stage_moe_pair[0], "output", True) is None
                and getattr(self.stage_moe_pair[1], "output", True) is None
            )
            out_dtype = (
                out_chunks[0].dtype
                if (out_chunks is not None and len(out_chunks) > 0)
                else (out_buf.dtype if out_buf is not None else torch.bfloat16)
            )
            max_ws = (
                max(
                    self.hot.workspace_nbytes,
                    self.stage_moe_pair[0].workspace_nbytes,
                    self.stage_moe_pair[1].workspace_nbytes,
                )
                if direct_ok
                else 0
            )
            owned_scratch = False
            if direct_ok:
                if shared_scratch_buf is not None and shared_scratch_buf.nbytes >= max_ws:
                    shared_scratch = shared_scratch_buf
                else:
                    shared_scratch = torch.empty(max_ws, dtype=torch.uint8, device=source.device)
                    owned_scratch = True
            else:
                shared_scratch = None
            owned_tmp = False
            if direct_ok and shared_scratch is not None:
                if stage_tmp_buf is not None and stage_tmp_buf.shape == (self.moe_chunk_tokens, source.shape[1]):
                    stage_out_tmp = stage_tmp_buf
                else:
                    stage_out_tmp = torch.empty(
                        (self.moe_chunk_tokens, source.shape[1]), dtype=out_dtype, device=source.device
                    )
                    owned_tmp = True
            else:
                stage_out_tmp = None

            use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split
            cpushare_enabled = bool(getattr(self.runtime.config, "cpushare_prefill", False))
            is_flat_contiguous = (
                cpushare_enabled
                and use_chunks
                and _out_chunks_flat_contiguous(
                    out_chunks,
                    self.moe_chunk_tokens,
                    out_chunks_contiguous=out_chunks_contiguous,
                )
            )
            cpushare_split_ok = cpushare_enabled and (
                (2 <= self.moe_split <= 4) or (2 <= self.moe_split <= 16 and is_flat_contiguous)
            )
            use_cpushare_mxfp8 = (
                cpushare_enabled
                and cpushare_split_ok
                and use_chunks
                and stage_out_tmp is not None
                and num_tiles >= 4
                and self.tokens == self.moe_split * self.moe_chunk_tokens
                and self.tokens <= 65536
                and prequant_a_values is not None
                and prequant_a_scales is not None
            )
            use_cpushare_bf16 = (
                not use_cpushare_mxfp8
                and cpushare_enabled
                and cpushare_split_ok
                and use_chunks
                and stage_out_tmp is not None
                and num_tiles >= 4
                and self.tokens == self.moe_split * self.moe_chunk_tokens
                and self.tokens <= 65536
                and source.dtype == torch.bfloat16
            )
            use_cpushare = use_cpushare_mxfp8 or use_cpushare_bf16
            num_gpu_tiles = (num_tiles - 2) if use_cpushare else num_tiles

            if use_cpushare_mxfp8:
                # Round 4 Zero-VRAM Compact Zipf MXFP8 CPU-Share:
                # Packs ONLY touched rows (~0.49% = ~1,850 rows -> ~9.8 MB = 0.17 ms D2H!) into `stage_out_tmp`,
                # drains tiny D2H before GPU Hot MoE touches `stage_out_tmp`, and computes all ~1,935 routes on
                # 64 EPYC cores inside the 28 ms zero-DMA Hot-MoE window (0 PCIe H2D interference, -990 ms on 256K!).
                torch.ops.xflare.hybrid_cpushare_start_mxfp8(
                    self.mailbox_view,
                    self.dev_seq_state,
                    prequant_a_values.contiguous(),
                    prequant_a_scales.contiguous(),
                    ids_i32.contiguous(),
                    w_f32.contiguous(),
                    stage_out_tmp,
                    self.tile_eids[num_gpu_tiles],
                    self.tile_eids[num_gpu_tiles + 1],
                    self.layer,
                    PREFILL_TIMEOUT_NS,
                )
            elif use_cpushare_bf16:
                torch.ops.xflare.hybrid_cpushare_start(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source.contiguous(),
                    ids_i32.contiguous(),
                    w_f32.contiguous(),
                    stage_out_tmp,
                    self.tile_eids[num_gpu_tiles],
                    self.tile_eids[num_gpu_tiles + 1],
                    self.layer,
                    PREFILL_TIMEOUT_NS,
                )

            use_b12x_ring = (
                self.stage_ring_moes is not None
                and self.stage_ring_layout is not None
                and self.tile_2d is not None
                and num_gpu_tiles > 0
                and (not self.is_pipelined_ffn or num_gpu_tiles <= len(self.stage_ring_moes))
            )
            use_stage_v9 = (
                self.expert_format == EXPERT_FMT_B12X_NVFP4
                and self.stage_tensors_pair_v9 is not None
            )
            ring_reuse_vram = False
            ring_launch_next = False
            use_double_bank = False
            bank_moe_off = 0
            eff_ring_nbufs = 0
            cur_ring_arena = None
            nxt_ring_arena = None
            if use_b12x_ring:
                r_arena, r_stride, r_s1, r_g1, r_w2, r_s2, r_g2, r_nbufs = self.stage_ring_layout
                use_double_bank = (
                    self.stage_ring_bank_arenas is not None
                    and r_nbufs >= 4
                    and (r_nbufs % 2 == 0)
                    and (2 * num_gpu_tiles <= r_nbufs)
                )
                if use_double_bank:
                    eff_ring_nbufs = r_nbufs // 2
                    cur_bank = (self.layer - first_routed) & 1
                    nxt_bank = 1 - cur_bank
                    cur_ring_arena = self.stage_ring_bank_arenas[cur_bank]
                    nxt_ring_arena = self.stage_ring_bank_arenas[nxt_bank]
                    bank_moe_off = cur_bank * eff_ring_nbufs
                    if self.is_pipelined_ffn:
                        # Double-bank ping-pong (`2x4` on TP4):
                        # Call 0 (`norm_a`): consumes `bank(L)`, finishes `hybrid_stage_wait()`, and
                        # IMMEDIATELY launches `L+1` DMA into `bank(L+1)` BEFORE `norm_b` runs!
                        # Call 1 (`norm_b`): zero-DMA read from `bank(L)` while PCIe overlaps `L+1` into `bank(L+1)`!
                        phase = self._ring_call_phase
                        self._ring_call_phase = 1 - phase
                        ring_reuse_vram = (phase == 1)
                        ring_launch_next = (phase == 0)
                    else:
                        ring_reuse_vram = False
                        ring_launch_next = True
                else:
                    eff_ring_nbufs = r_nbufs
                    cur_ring_arena = r_arena
                    nxt_ring_arena = r_arena
                    bank_moe_off = 0
                    # Single-bank (`ring4` on TP4 / `ring8` on TP2):
                    # Call 0 (`norm_a`) loads/waits `ring[0..K-1]` and keeps them resident;
                    # Call 1 (`norm_b`) reuses `ring[0..K-1]` with 0-DMA and then launches Layer L+1.
                    if self.is_pipelined_ffn and num_gpu_tiles <= r_nbufs:
                        phase = self._ring_call_phase
                        self._ring_call_phase = 1 - phase
                        ring_reuse_vram = (phase == 1)
                        ring_launch_next = (phase == 1)
                    else:
                        ring_reuse_vram = False
                        ring_launch_next = True
                if not ring_reuse_vram and self.is_first_stage_layer and not ring_prestarted:
                    full_cur_tiles = int(self.tile_2d[0].shape[0])
                    cur_np_base = min(eff_ring_nbufs, num_gpu_tiles)
                    cur_np_arg = (
                        (cur_np_base | (num_gpu_tiles << 8))
                        if num_gpu_tiles < full_cur_tiles
                        else cur_np_base
                    )
                    torch.ops.xflare.hybrid_stage_ring_stream_start_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        self.tile_2d[0],
                        cur_ring_arena,
                        r_stride,
                        r_s1,
                        r_g1,
                        r_w2,
                        r_s2,
                        r_g2,
                        eff_ring_nbufs,
                        cur_np_arg,
                        self.expert_format,
                        self.layer,
                    )
                    if bool(getattr(self.runtime.config, "cpushare_prefill", False)):
                        torch.ops.xflare.hybrid_stage_wait(
                            self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                        )
            eff_tile_eids = self.tile_eids
            if (
                not use_b12x_ring
                and not use_cpushare
                and self._adaptive_stage_prune
                and num_gpu_tiles > 0
            ):
                # In-place zero-hit cold-tile pruning (100% bit-exact, preserves slot indices so
                # StageSlabIndex::find_superset hits cached slabs with 0 repack and skips empty tail/tiles).
                flat_ids_p = ids_i32.reshape(-1)
                valid_m_p = (flat_ids_p >= 0).to(torch.int32)
                safe_ids_p = flat_ids_p.clamp(0, self.num_total_experts - 1).to(torch.int64)
                counts_p = torch.zeros((self.num_total_experts,), dtype=torch.int32, device=source.device)
                counts_p.scatter_add_(0, safe_ids_p, valid_m_p)
                pruned_list: list[torch.Tensor] = []
                for _ti in range(num_gpu_tiles):
                    _te = self.tile_eids[_ti]
                    _vte = _te >= 0
                    _ste = _te.clamp(0, self.num_total_experts - 1).to(torch.int64)
                    _act = _vte & (counts_p.index_select(0, _ste) > 0)
                    pruned_list.append(torch.where(_act, _te, -1))
                eff_tile_eids = pruned_list
            if not use_b12x_ring and num_gpu_tiles > 0:
                if num_gpu_tiles > 1:
                    nxt0, hn0 = eff_tile_eids[1], 1
                elif self.next_layer_tile0 is not None:
                    nxt0, hn0 = self.next_layer_tile0, self.next_layer_flag
                else:
                    nxt0, hn0 = eff_tile_eids[0], 0
                if use_stage_v9:
                    v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2 = self.stage_tensors_pair_v9[0]
                    v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2 = self.stage_tensors_pair_v9[1]
                    torch.ops.xflare.hybrid_stage_dma_request_v9(
                        self.mailbox_view, self.dev_seq_state,
                        eff_tile_eids[0], nxt0,
                        v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2,
                        v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2,
                        self.expert_format, hn0, self.layer, 0,
                    )
                else:
                    torch.ops.xflare.hybrid_stage_dma_request(
                        self.mailbox_view, self.dev_seq_state,
                        eff_tile_eids[0], nxt0,
                        s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                        hn0, self.layer, 0,
                    )
            if shared_into_chunks_fn is not None and out_chunks is not None and len(out_chunks) == self.moe_split:
                # Overlap shared_experts behind Tile 0 PCIe DMA while writing directly into out_chunks
                # (zero 384 MiB temp tensor, zero final scratch.down + shared HBM add!).
                shared_into_chunks_fn()
                accumulate_into_chunks = True
            use_mxfp8 = (
                bool(getattr(self.hot, "prequantized_input", False))
                and bool(getattr(self.stage_moe_pair[0], "prequantized_input", False))
                and bool(getattr(self.stage_moe_pair[1], "prequantized_input", False))
            )
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
            external_mxfp8 = (
                use_mxfp8 and prequant_a_values is not None and prequant_a_scales is not None
            )
            if use_mxfp8:
                if external_mxfp8:
                    a_fp8, a_sc = prequant_a_values, prequant_a_scales
                else:
                    need_fp8 = int(source.shape[0]) * int(source.shape[1])
                    need_sc = int(source.shape[0]) * (int(source.shape[1]) // 32)
                    ws_off = (max_ws + 255) & ~255
                    sc_off = (ws_off + need_fp8 + 255) & ~255
                    if shared_scratch is not None and shared_scratch.nbytes >= sc_off + need_sc:
                        # Zero-extra-VRAM aliasing in idle tail of `moe_shared_scratch` (saves 645 MiB at 128K!)
                        a_fp8 = shared_scratch[ws_off : ws_off + need_fp8].view(torch.float8_e4m3fn).view(source.shape)
                        a_sc = shared_scratch[sc_off : sc_off + need_sc].view((source.shape[0], source.shape[1] // 32))
                    else:
                        a_fp8 = torch.empty(source.shape, dtype=torch.float8_e4m3fn, device=source.device)
                        a_sc = torch.empty(
                            (source.shape[0], source.shape[1] // 32), dtype=torch.uint8, device=source.device
                        )
                    torch.ops.xflare.hybrid_quantize_bf16_to_mxfp8(source, a_fp8, a_sc)
            else:
                a_fp8 = a_sc = None

            if self.moe_split == 1:
                target_out = out_chunks[0] if (out_chunks is not None and len(out_chunks) == 1) else out_buf
                if direct_ok and shared_scratch is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    out = target_out if target_out is not None else torch.empty(source.shape, dtype=out_dtype, device=source.device)
                    hot_dst = stage_out_tmp if (accumulate_into_chunks and target_out is not None and stage_out_tmp is not None) else out
                    hot_storage = [
                        torch.empty_strided(s, st, dtype=dt, device=source.device)
                        for s, st, dt in self.hot.scale_layouts
                    ]
                    if use_mxfp8:
                        prepared_moe_mxfp8_out(
                            a_fp8, a_sc, local_weights, local_ids, hot_dst,
                            shared_scratch[: self.hot.workspace_nbytes],
                            self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                            True, None, None, None, None, None, False, self.hot.precision.get("a4_prefill"),
                        )
                    else:
                        prepared_moe_out(
                            source, local_weights, local_ids, hot_dst,
                            shared_scratch[: self.hot.workspace_nbytes],
                            self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                            True, None, None, None, None, None, False, self.hot.precision.get("a4_prefill"),
                        )
                    if hot_dst is not out:
                        torch.ops.xflare.hybrid_sparse_add(out, hot_dst, local_ids)
                    del hot_storage
                else:
                    out = self.hot(
                        a_fp8 if use_mxfp8 else source, local_ids, local_weights,
                        prequant_a_values=None if use_mxfp8 else prequant_a_values,
                        prequant_a_scales=None if use_mxfp8 else prequant_a_scales,
                        a_scales=a_sc if use_mxfp8 else a_scales,
                    )
                    if target_out is not None:
                        if accumulate_into_chunks:
                            target_out.add_(out)
                        else:
                            target_out.copy_(out)
                        out = target_out
            else:
                H = self.moe_chunk_tokens
                use_chunks = out_chunks is not None and len(out_chunks) == self.moe_split
                out = None if use_chunks else (out_buf if out_buf is not None else torch.empty(source.shape, dtype=out_dtype, device=source.device))
                if direct_ok and shared_scratch is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    hot_storage = [
                        torch.empty_strided(s, st, dtype=dt, device=source.device)
                        for s, st, dt in self.hot.scale_layouts
                    ]
                    hot_a4 = self.hot.precision.get("a4_prefill")
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        dst_p = out_chunks[p] if use_chunks else out[p0:p1]
                        hot_dst_p = stage_out_tmp if (accumulate_into_chunks and stage_out_tmp is not None) else dst_p
                        if use_mxfp8:
                            prepared_moe_mxfp8_out(
                                a_fp8[p0:p1], a_sc[p0:p1], local_weights[p0:p1], local_ids[p0:p1], hot_dst_p,
                                shared_scratch[: self.hot.workspace_nbytes],
                                self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                                True, None, None, None, None, None, False, hot_a4,
                            )
                        else:
                            prepared_moe_out(
                                source[p0:p1], local_weights[p0:p1], local_ids[p0:p1], hot_dst_p,
                                shared_scratch[: self.hot.workspace_nbytes],
                                self.hot.scale_inputs, hot_storage, self.hot.plan.handle,
                                True, None, None, None, None, None, False, hot_a4,
                            )
                        if hot_dst_p is not dst_p:
                            torch.ops.xflare.hybrid_sparse_add(dst_p, hot_dst_p, local_ids[p0:p1])
                    del hot_storage
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        ho = self.hot(
                            a_fp8[p0:p1] if use_mxfp8 else source[p0:p1],
                            local_ids[p0:p1],
                            local_weights[p0:p1],
                            a_scales=a_sc[p0:p1] if use_mxfp8 else None,
                        )
                        dst_p = out_chunks[p] if use_chunks else out[p0:p1]
                        if accumulate_into_chunks:
                            dst_p.add_(ho)
                        else:
                            dst_p.copy_(ho)
                        del ho
            del local_ids, local_weights
            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_gpu_tiles):
                if use_b12x_ring:
                    buf_id = bank_moe_off + (t % eff_ring_nbufs)
                    if not ring_reuse_vram:
                        torch.ops.xflare.hybrid_stage_ring_wait_tile_v9(
                            self.mailbox_view, t + 1, PREFILL_TIMEOUT_NS
                        )
                else:
                    buf_id = t & 1
                    torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                    if t + 1 < num_gpu_tiles:
                        if t + 2 < num_gpu_tiles:
                            nxt, hn = eff_tile_eids[t + 2], 1
                        elif self.next_layer_tile0 is not None:
                            nxt, hn = self.next_layer_tile0, self.next_layer_flag
                        else:
                            nxt, hn = eff_tile_eids[t + 1], 0
                        if use_stage_v9:
                            v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2 = self.stage_tensors_pair_v9[0]
                            v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2 = self.stage_tensors_pair_v9[1]
                            torch.ops.xflare.hybrid_stage_dma_request_v9(
                                self.mailbox_view, self.dev_seq_state,
                                eff_tile_eids[t + 1], nxt,
                                v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2,
                                v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2,
                                self.expert_format, hn, self.layer, (t + 1) & 1,
                            )
                        else:
                            torch.ops.xflare.hybrid_stage_dma_request(
                                self.mailbox_view, self.dev_seq_state,
                                eff_tile_eids[t + 1], nxt,
                                s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                                hn, self.layer, (t + 1) & 1,
                            )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                if direct_ok and shared_scratch is not None and stage_out_tmp is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    H = self.moe_chunk_tokens
                    sm = self.stage_ring_moes[buf_id] if use_b12x_ring else self.stage_moe_pair[buf_id]
                    st_storage = [
                        torch.empty_strided(s, st, dtype=dt, device=source.device)
                        for s, st, dt in sm.scale_layouts
                    ]
                    sm_a4 = sm.precision.get("a4_prefill")
                    sm_ws = shared_scratch[: sm.workspace_nbytes]
                    if self.moe_split == 1:
                        if use_mxfp8:
                            prepared_moe_mxfp8_out(
                                a_fp8, a_sc, stage_weights, stage_ids, stage_out_tmp,
                                sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                True, None, None, None, None, None, False, sm_a4,
                            )
                        else:
                            prepared_moe_out(
                                source, stage_weights, stage_ids, stage_out_tmp,
                                sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                True, None, None, None, None, None, False, sm_a4,
                            )
                        torch.ops.xflare.hybrid_sparse_add(out, stage_out_tmp, stage_ids)
                    else:
                        for p in range(self.moe_split):
                            p0, p1 = p * H, (p + 1) * H
                            if use_mxfp8:
                                prepared_moe_mxfp8_out(
                                    a_fp8[p0:p1], a_sc[p0:p1], stage_weights[p0:p1], stage_ids[p0:p1], stage_out_tmp,
                                    sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                    True, None, None, None, None, None, False, sm_a4,
                                )
                            else:
                                prepared_moe_out(
                                    source[p0:p1], stage_weights[p0:p1], stage_ids[p0:p1], stage_out_tmp,
                                    sm_ws, sm.scale_inputs, st_storage, sm.plan.handle,
                                    True, None, None, None, None, None, False, sm_a4,
                                )
                            if use_chunks:
                                torch.ops.xflare.hybrid_sparse_add(out_chunks[p], stage_out_tmp, stage_ids[p0:p1])
                            else:
                                torch.ops.xflare.hybrid_sparse_add(out[p0:p1], stage_out_tmp, stage_ids[p0:p1])
                    del st_storage
                elif self.moe_split == 1:
                    sm_fb = self.stage_ring_moes[buf_id] if use_b12x_ring else self.stage_moe_pair[buf_id]
                    stage_out = sm_fb(
                        a_fp8 if use_mxfp8 else source, stage_ids, stage_weights,
                        prequant_a_values=prequant_a_values, prequant_a_scales=prequant_a_scales,
                        a_scales=a_sc if use_mxfp8 else a_scales,
                    )
                    torch.ops.xflare.hybrid_sparse_add(out, stage_out, stage_ids)
                    del stage_out
                else:
                    H = self.moe_chunk_tokens
                    sm_fb = self.stage_ring_moes[buf_id] if use_b12x_ring else self.stage_moe_pair[buf_id]
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        so = sm_fb(
                            a_fp8[p0:p1] if use_mxfp8 else source[p0:p1],
                            stage_ids[p0:p1],
                            stage_weights[p0:p1],
                            a_scales=a_sc[p0:p1] if use_mxfp8 else None,
                        )
                        if use_chunks:
                            torch.ops.xflare.hybrid_sparse_add(out_chunks[p], so, stage_ids[p0:p1])
                        else:
                            torch.ops.xflare.hybrid_sparse_add(out[p0:p1], so, stage_ids[p0:p1])
                        del so
                if use_b12x_ring and not ring_reuse_vram:
                    torch.ops.xflare.hybrid_stage_ring_mark_consumed_v9(self.mailbox_view, t + 1)
            if use_b12x_ring:
                if not ring_reuse_vram:
                    torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if ring_launch_next and self.next_layer_tile_2d is not None:
                    nxt_eids_2d, _ = self.next_layer_tile_2d
                    nxt_full_tiles = int(nxt_eids_2d.shape[0])
                    nxt_gpu_tiles = (
                        (nxt_full_tiles - 2)
                        if (use_cpushare and nxt_full_tiles >= 4)
                        else nxt_full_tiles
                    )
                    nxt_np_base = min(eff_ring_nbufs, nxt_gpu_tiles)
                    nxt_np_arg = (
                        (nxt_np_base | (nxt_gpu_tiles << 8))
                        if nxt_gpu_tiles < nxt_full_tiles
                        else nxt_np_base
                    )
                    torch.ops.xflare.hybrid_stage_ring_stream_start_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        nxt_eids_2d,
                        nxt_ring_arena,
                        r_stride,
                        r_s1,
                        r_g1,
                        r_w2,
                        r_s2,
                        r_g2,
                        eff_ring_nbufs,
                        nxt_np_arg,
                        self.expert_format,
                        self.layer + 1,
                    )
                    if bool(getattr(self.runtime.config, "cpushare_prefill", False)):
                        # Critical when `use_cpushare=True`: prevent the immediately following
                        # `hybrid_cpushare_collect_batch` kernel (`0.5 us` later) from overwriting
                        # `mb->door` before the CPU mailbox thread latches `STAGE_PREFETCH_RING`!
                        torch.ops.xflare.hybrid_stage_wait(
                            self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                        )
            if use_cpushare:
                pair_k = 1 if self.moe_split <= 4 else ((self.moe_split + 3) // 4)
                o0 = out_chunks[0]
                o1 = out_chunks[pair_k] if len(out_chunks) > pair_k else o0
                o2 = out_chunks[2 * pair_k] if len(out_chunks) > 2 * pair_k else o0
                o3 = out_chunks[3 * pair_k] if len(out_chunks) > 3 * pair_k else o0
                collect_chunk_tokens = pair_k * self.moe_chunk_tokens
                for bi in range(self.moe_split):
                    torch.ops.xflare.hybrid_cpushare_collect_batch(
                        self.mailbox_view,
                        self.dev_seq_state,
                        o0,
                        o1,
                        o2,
                        o3,
                        stage_out_tmp,
                        bi,
                        collect_chunk_tokens,
                        self.layer,
                        PREFILL_TIMEOUT_NS,
                    )
            if use_mxfp8 and not external_mxfp8:
                del a_fp8, a_sc
            if owned_scratch:
                del shared_scratch
            if owned_tmp:
                del stage_out_tmp
            if not use_chunks and shared_fn is not None:
                out = out + shared_fn()
            return out_chunks[0] if use_chunks else out

        # Phase 3 legacy fallback: SM copy kernel from Mapped-Host staging slab
        if self.stage_moe is not None and self.stage_tensors is not None and self.stage_slab_view is not None:
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            num_tiles = len(self.tile_eids)
            if num_tiles > 0:
                # Start CPU repacking tile 0 into slab 0 WHILE GPU computes the S hot experts!
                torch.ops.xflare.hybrid_stage_request(
                    self.mailbox_view,
                    self.dev_seq_state,
                    self.tile_eids[0],
                    self.layer,
                    0,
                )
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
            out = self.hot(
                source,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
                a_scales=a_scales,
            )
            sw1, ss1, sw2, ss2 = self.stage_tensors
            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                slab_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_tiles:
                    # Double-buffer overlap: CPU packs tile (t+1) into the OTHER slab while GPU copies & computes tile t!
                    torch.ops.xflare.hybrid_stage_request(
                        self.mailbox_view,
                        self.dev_seq_state,
                        self.tile_eids[t + 1],
                        self.layer,
                        (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_copy_to_gpu(self.stage_slab_view, slab_id, sw1, ss1, sw2, ss2)
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                stage_out = self.stage_moe(
                    source,
                    stage_ids,
                    stage_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                out.add_(stage_out)
            if shared_fn is not None:
                out = out + shared_fn()
            return out

        # Remap global expert IDs [0..E-1] (or -1 for padded rows) to GPU-hot slot [0..S-1].
        # Misses map to slot -1 with weight 0.0 so b12x skips them cleanly.
        first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
        if (
            self.layer == first_routed
            and not elastic_invalidated
            and self.elastic_slots > 0
            and self.host_mode == "mailbox"
        ):
            torch.ops.xflare.hybrid_elastic_invalidate_sync(
                self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
            )
        if use_adaptive_split_256:
            # Phase 2 (P3): `T == 256` (`1M + 256` incremental prefill) 3-way parallel overlap:
            # Top `n_gpu_exp` cold experts (`count >= min_me`) -> PCIe 5.0 trimmed tile on GPU
            # Remaining cold experts -> ABI v10.4 BatchPrefillDma (CMD=10) on 112-thread CPU
            # GPU-hot + shared_experts -> GPU compute overlapped with both!
            src_c = source.contiguous()
            ids_i32 = ids.to(torch.int32).contiguous()
            w_f32 = weights.to(torch.float32).contiguous()
            k_gpu = self.hybrid_split_gpu_tiles
            tile_sz = int(self.runtime.config.stage_tile_experts)
            n_gpu_exp = self.hybrid_split_gpu_experts if self.hybrid_split_gpu_experts > 0 else (k_gpu * tile_sz)
            n_top = max(1, min(n_gpu_exp, k_gpu * tile_sz, self.num_total_experts))
            dyn_eids = self.dyn_split_eids_buf[:k_gpu]
            dyn_tile_maps = torch.empty(
                (k_gpu, self.num_total_experts), dtype=torch.int32, device=src_c.device
            )
            gpu_mask = torch.empty(
                (self.num_total_experts,), dtype=torch.int32, device=src_c.device
            )
            torch.ops.xflare.hybrid_selective_topk_plan(
                ids_i32,
                w_f32,
                self.hot_slot_map,
                dyn_eids,
                dyn_tile_maps,
                gpu_mask,
                int(self.hybrid_split_min_me),
                int(n_top),
                int(self.hot_slots),
            )
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
            bp_dummy_ids = torch.empty_like(ids_i32)
            bp_dummy_w = torch.empty_like(w_f32)
            miss_ids = torch.empty_like(ids_i32)
            cpu_out_tmp = torch.empty_like(src_c)

            if self.stage_ring_layout is not None or self.stage_tensors_pair_v9 is not None:
                if self.stage_ring_layout is not None:
                    r_arena, r_stride, r_s1, r_g1, r_w2, r_s2, r_g2, r_nbufs = self.stage_ring_layout
                    np_arg = min(k_gpu, int(r_nbufs)) | (k_gpu << 8)
                    torch.ops.xflare.hybrid_stage_ring_stream_start_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        dyn_eids,
                        r_arena,
                        r_stride,
                        r_s1,
                        r_g1,
                        r_w2,
                        r_s2,
                        r_g2,
                        r_nbufs,
                        np_arg,
                        self.expert_format,
                        self.layer,
                    )
                else:
                    v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2 = self.stage_tensors_pair_v9[0]
                    v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2 = self.stage_tensors_pair_v9[1]
                    np_arg = min(k_gpu, 2) | (k_gpu << 8)
                    torch.ops.xflare.hybrid_stage_ring_stream_start_pair_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        dyn_eids,
                        v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2,
                        v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2,
                        np_arg,
                        self.expert_format,
                        self.layer,
                    )
                torch.ops.xflare.hybrid_stage_wait(
                    self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                )
                torch.ops.xflare.hybrid_moe_batch_prefill_dispatch(
                    self.mailbox_view,
                    self.dev_seq_state,
                    src_c,
                    ids_i32,
                    w_f32,
                    gpu_mask,
                    bp_dummy_ids,
                    bp_dummy_w,
                    miss_ids,
                    cpu_out_tmp,
                    self.layer,
                    max(self.hot_slots, 1),
                )
                del bp_dummy_ids, bp_dummy_w
                out = self.hot(
                    src_c,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                shared_out = shared_fn() if shared_fn is not None else None
                stage_ids = torch.empty_like(ids_i32)
                stage_weights = torch.empty_like(w_f32)
                n_rm = len(self.hybrid_split_ring_moes)
                for _t in range(k_gpu):
                    torch.ops.xflare.hybrid_stage_ring_wait_tile_v9(
                        self.mailbox_view, _t + 1, PREFILL_TIMEOUT_NS
                    )
                    torch.ops.xflare.hybrid_stage_remap(
                        ids_i32, w_f32, dyn_tile_maps[_t], stage_ids, stage_weights
                    )
                    sm = self.hybrid_split_ring_moes[_t % n_rm]
                    so = sm(
                        src_c,
                        stage_ids,
                        stage_weights,
                        prequant_a_values=prequant_a_values,
                        prequant_a_scales=prequant_a_scales,
                        a_scales=a_scales,
                    )
                    torch.ops.xflare.hybrid_sparse_add(out, so, stage_ids)
                    del so
                    torch.ops.xflare.hybrid_stage_ring_mark_consumed_v9(self.mailbox_view, _t + 1)
                del stage_ids, stage_weights
            else:
                t0_eids = dyn_eids[0]
                if self.stage_tensors_pair_v9 is not None:
                    v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2 = self.stage_tensors_pair_v9[0]
                    v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2 = self.stage_tensors_pair_v9[1]
                    torch.ops.xflare.hybrid_stage_dma_request_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        t0_eids,
                        t0_eids,
                        v0_w1, v0_s1, v0_g1, v0_w2, v0_s2, v0_g2,
                        v1_w1, v1_s1, v1_g1, v1_w2, v1_s2, v1_g2,
                        self.expert_format,
                        0,
                        self.layer,
                        0,
                    )
                else:
                    s0_w1, s0_s1, s0_w2, s0_s2 = self.stage_tensors_pair[0]
                    s1_w1, s1_s1, s1_w2, s1_s2 = self.stage_tensors_pair[1]
                    torch.ops.xflare.hybrid_stage_dma_request(
                        self.mailbox_view,
                        self.dev_seq_state,
                        t0_eids,
                        t0_eids,
                        s0_w1, s0_s1, s0_w2, s0_s2,
                        s1_w1, s1_s1, s1_w2, s1_s2,
                        0,
                        self.layer,
                        0,
                    )
                out = self.hot(
                    src_c,
                    local_ids,
                    local_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                shared_out = shared_fn() if shared_fn is not None else None
                torch.ops.xflare.hybrid_stage_wait(
                    self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                )
                torch.ops.xflare.hybrid_moe_batch_prefill_dispatch(
                    self.mailbox_view,
                    self.dev_seq_state,
                    src_c,
                    ids_i32,
                    w_f32,
                    gpu_mask,
                    bp_dummy_ids,
                    bp_dummy_w,
                    miss_ids,
                    cpu_out_tmp,
                    self.layer,
                    max(self.hot_slots, 1),
                )
                del bp_dummy_ids, bp_dummy_w
                stage_ids = torch.empty_like(ids_i32)
                stage_weights = torch.empty_like(w_f32)
                torch.ops.xflare.hybrid_stage_remap(
                    ids_i32, w_f32, dyn_tile_maps[0], stage_ids, stage_weights
                )
                so = self.hybrid_split_ring_moes[0](
                    src_c,
                    stage_ids,
                    stage_weights,
                    prequant_a_values=prequant_a_values,
                    prequant_a_scales=prequant_a_scales,
                    a_scales=a_scales,
                )
                torch.ops.xflare.hybrid_sparse_add(out, so, stage_ids)
                del so, stage_ids, stage_weights

            torch.ops.xflare.hybrid_moe_batch_prefill_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                cpu_out_tmp,
                src_c,
                miss_ids,
                w_f32,
                PREFILL_TIMEOUT_NS,
            )
            if shared_into_chunks_fn is not None and out_chunks is not None:
                shared_into_chunks_fn()
                accumulate_into_chunks = True
            res_sp = out + shared_out if shared_out is not None else out
            return _commit_out_chunks(res_sp, out_chunks, self.moe_chunk_tokens, accumulate_into_chunks)

        use_batch_prefill_dma = (
            self._use_batch_prefill_dma
            and source.dtype == torch.bfloat16
        )
        if use_batch_prefill_dma:
            # ABI v10.4 Single-Shot Batched Medium Prefill (`256 < T < stage_min_tokens`):
            # 1. Split hot vs cold on GPU (L2-coherent `__ldcg`) & ring CPU DMA doorbell BEFORE `self.hot`!
            # 2. Execute GPU `self.hot` + `shared_fn()` IN PARALLEL with CPU D2H + 1.00x DDR5 expert waves + H2D!
            # 3. Wait with hardware `%globaltimer` guard & fuse `out += __ldcg(cpu_out_tmp)` across 256 CTAs.
            src_c = source.contiguous()
            ids_i32 = ids.to(torch.int32).contiguous()
            w_f32 = weights.to(torch.float32).contiguous()
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            miss_ids = torch.empty_like(ids_i32)
            cpu_out_tmp = torch.empty_like(src_c)
            torch.ops.xflare.hybrid_moe_batch_prefill_dispatch(
                self.mailbox_view,
                self.dev_seq_state,
                src_c,
                ids_i32,
                w_f32,
                self.hot_slot_map,
                local_ids,
                local_weights,
                miss_ids,
                cpu_out_tmp,
                self.layer,
                self.hot_slots,
            )
            out = self.hot(
                src_c,
                local_ids,
                local_weights,
                prequant_a_values=prequant_a_values,
                prequant_a_scales=prequant_a_scales,
                a_scales=a_scales,
            )
            shared_out = shared_fn() if shared_fn is not None else None
            torch.ops.xflare.hybrid_moe_batch_prefill_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                cpu_out_tmp,
                src_c,
                miss_ids,
                w_f32,
                PREFILL_TIMEOUT_NS,
            )
            if shared_into_chunks_fn is not None and out_chunks is not None:
                shared_into_chunks_fn()
                accumulate_into_chunks = True
            res_bp = out + shared_out if shared_out is not None else out
            return _commit_out_chunks(res_bp, out_chunks, self.moe_chunk_tokens, accumulate_into_chunks)

        if self.host_mode == "mailbox" and (self.hot_tensors is not None or self.hot_tensors_v9 is not None):
            # L2-coherent `__ldcg` remap so dynamic hot-slot swaps stay 100% consistent during chunked prefill too
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
        else:
            valid = ids >= 0
            safe_ids = torch.where(valid, ids, 0).to(torch.int64)
            slot = self.hot_slot_map.index_select(0, safe_ids.reshape(-1)).view_as(ids)
            hit = valid & (slot >= 0)
            local_ids = torch.where(hit, slot, -1).to(torch.int32)
            local_weights = torch.where(hit, weights, 0.0)

        out = self.hot(
            source,
            local_ids,
            local_weights,
            prequant_a_values=prequant_a_values,
            prequant_a_scales=prequant_a_scales,
            a_scales=a_scales,
        )
        if self.host_mode == "mailbox":
            # Large prefill (256 < T < stage_min_tokens): use ABI v9 `routes_ext` (4096 routes/chunk)
            # whenever `256 * top_k > 1536` (e.g. GLM-5.3 K=8 -> 2048 routes/chunk!), avoiding silent drops!
            if MAX_SINGLE_SHOT_TOKENS * self.top_k > 1536 or self.expert_format == EXPERT_FMT_B12X_NVFP4:
                torch.ops.xflare.hybrid_moe_chunked_cpu_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    out,
                    self.layer,
                    self.hot_slots,
                    PREFILL_TIMEOUT_NS,
                )
            else:
                torch.ops.xflare.hybrid_moe_chunked_cpu(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids.to(torch.int32),
                    weights.to(torch.float32),
                    self.hot_slot_map,
                    out,
                    self.layer,
                    PREFILL_TIMEOUT_NS,
                )
        if shared_into_chunks_fn is not None and out_chunks is not None:
            shared_into_chunks_fn()
            accumulate_into_chunks = True
        if shared_fn is not None:
            out = out + shared_fn()
        return _commit_out_chunks(out, out_chunks, self.moe_chunk_tokens, accumulate_into_chunks)


_HOOK_INSTALLED = False
_SITU_HOOK_INSTALLED = False

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as _tl_libdevice
from hyperflare_recipes.components.four_six_quantization import _quantize_block as _4o6_quantize_block
from hyperflare_recipes.components.situ_experts import _expand


@triton.jit
def _compact_clear_kernel(Counts, HitCount, E: tl.constexpr, BE: tl.constexpr):
    e = tl.arange(0, BE)
    tl.store(Counts + e, 0, e < E)
    tl.store(HitCount, 0)


@triton.jit
def _compact_count_kernel(Ids, Counts, R: tl.constexpr, E: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = offs < R
    eid = tl.load(Ids + offs, m, -1)
    hit = m & (eid >= 0) & (eid < E)
    tl.atomic_add(Counts + tl.where(hit, eid, 0), tl.where(hit, 1, 0))


@triton.jit
def _compact_prefix_tasks_kernel(
    Counts,
    Offsets,
    WriteCur,
    TaskExpert,
    TaskBegin,
    Meta,
    E: tl.constexpr,
    BM: tl.constexpr,
    BE: tl.constexpr,
    MaxCap: tl.constexpr,
    MaxTasks: tl.constexpr,
):
    e_idx = tl.arange(0, BE)
    c = tl.load(Counts + e_idx, e_idx < E, 0)
    excl = tl.cumsum(c, 0) - c
    c_safe = tl.maximum(tl.minimum(c, MaxCap - excl), 0)
    tl.store(Counts + e_idx, c_safe, e_idx < E)
    tl.store(Offsets + e_idx, excl, e_idx < E)
    tl.store(WriteCur + e_idx, 0, e_idx < E)
    tl.store(Meta + 0, tl.sum(c_safe, 0))

    t_cnt = (c_safe + BM - 1) // BM
    t_excl = tl.cumsum(t_cnt, 0) - t_cnt
    tl.store(Meta + 1, tl.sum(t_cnt, 0))

    for e in range(E):
        cnt_e = tl.load(Counts + e)
        nt_e = (cnt_e + BM - 1) // BM
        tb_base = tl.sum(tl.where(e_idx == e, t_excl, 0), 0)
        for blk in range(0, nt_e, BE):
            ti = blk + e_idx
            tm = (ti < nt_e) & ((tb_base + ti) < MaxTasks)
            tl.store(TaskExpert + tb_base + ti, e, tm)
            tl.store(TaskBegin + tb_base + ti, ti * BM, tm)


@triton.jit
def _compact_scatter_routes_kernel(
    Ids,
    Counts,
    Offsets,
    WriteCur,
    SortedRoutes,
    DenseSlot,
    R: tl.constexpr,
    E: tl.constexpr,
    B: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * B + tl.arange(0, B)
    m = offs < R
    eid = tl.load(Ids + offs, m, -1)
    hit = m & (eid >= 0) & (eid < E)
    pos = tl.atomic_add(WriteCur + tl.where(hit, eid, 0), tl.where(hit, 1, 0))
    cnt = tl.load(Counts + tl.where(hit, eid, 0), hit, 0)
    ok = hit & (pos < cnt)
    base = tl.load(Offsets + tl.where(ok, eid, 0), ok, 0)
    drow = base + pos
    tl.store(SortedRoutes + drow, offs, ok)
    tl.store(DenseSlot + offs, tl.where(ok, drow, -1), m)


@triton.jit
def _compact_hit_tokens_kernel(
    DenseSlot,
    HitToks,
    HitCount,
    T: tl.constexpr,
    TopK: tl.constexpr,
    B_TOK: tl.constexpr,
):
    pid = tl.program_id(0)
    toks = pid * B_TOK + tl.arange(0, B_TOK)
    m = toks < T
    any_hit = tl.zeros((B_TOK,), dtype=tl.int32)
    for k in tl.static_range(0, TopK):
        d = tl.load(DenseSlot + toks * TopK + k, m, -1)
        any_hit = any_hit | tl.where(d >= 0, 1, 0)
    hit = m & (any_hit != 0)
    n_local = tl.sum(tl.where(hit, 1, 0), 0)
    if n_local > 0:
        one = tl.where(hit, 1, 0)
        excl = tl.cumsum(one, 0) - one
        base = tl.atomic_add(HitCount, n_local)
        tl.store(HitToks + base + excl, toks, hit)


@triton.jit
def _gather_q1_compact(
    SortedRoutes,
    Meta,
    Q1,
    S1,
    O1,
    Q1_perm,
    S1_perm,
    O1_perm,
    TopK: tl.constexpr,
    FP4: tl.constexpr,
    K_q: tl.constexpr,
    K_s: tl.constexpr,
    B_q: tl.constexpr,
    B_s: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    n_hit = tl.load(Meta + 0)
    row = tl.program_id(0).to(tl.int64)
    cq = tl.arange(0, B_q)
    cs = tl.arange(0, B_s)
    mq = cq < K_q
    ms = cs < K_s
    while row < n_hit:
        tok = (tl.load(SortedRoutes + row) // TopK).to(tl.int64)
        if FP4:
            tl.store(Q1_perm + row * K_q + cq, tl.load(Q1 + tok * K_q + cq, mq, 0), mq)
            tl.store(S1_perm + row * K_s + cs, tl.load(S1 + tok * K_s + cs, ms, 0.0), ms)
        else:
            tl.store(Q1_perm + row * K_q + cq, tl.load(Q1 + tok * K_q + cq, mq, 0.0), mq)
            tl.store(S1_perm + row * K_s + cs, tl.load(S1 + tok * K_s + cs, ms, 0), ms)
        tl.store(O1_perm + row, tl.load(O1 + tok))
        row += NUM_PROGS


@triton.jit
def _gemm_contig_1d_persistent(
    A_perm,
    AS_perm,
    AO_perm,
    W,
    WS,
    WG,
    Counts,
    Offsets,
    TaskExpert,
    TaskBegin,
    Meta,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    FP4: tl.constexpr,
    E: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
):
    total_tasks = tl.load(Meta + 1)
    n_tiles = tl.cdiv(N, BN)
    total_tiles = total_tasks * n_tiles
    tile_id = tl.program_id(0)
    while tile_id < total_tiles:
        grp_sz = GROUP_M * n_tiles
        grp_id = tile_id // grp_sz
        first_m = grp_id * GROUP_M
        gm = tl.minimum(total_tasks - first_m, GROUP_M)
        in_grp = tile_id % (gm * n_tiles)
        task = first_m + (in_grp % gm)
        n_pid = in_grp // gm

        expert = tl.load(TaskExpert + task).to(tl.int64)
        r = tl.load(TaskBegin + task) + tl.arange(0, BM)
        cnt = tl.load(Counts + expert)
        live = r < cnt
        ar = (tl.load(Offsets + expert) + r).to(tl.int64)
        n = n_pid * BN + tl.arange(0, BN)
        n_mask = n < N
        acc = tl.zeros((BM, BN), tl.float32)
        if FP4:
            for base in range(tl.cdiv(K, BK)):
                k = base * (BK // 2) + tl.arange(0, BK // 2)
                g = base * (BK // 16) + tl.arange(0, BK // 16)
                a = tl.load(A_perm + ar[:, None] * (K // 2) + k[None, :], live[:, None] & (k[None, :] < K // 2), 0)
                sa = tl.load(AS_perm + ar[:, None] * (K // 16) + g[None, :], live[:, None] & (g[None, :] < K // 16), 0.0)
                w = tl.load(W + (expert * N + n[None, :]) * (K // 2) + k[:, None], n_mask[None, :] & (k[:, None] < K // 2), 0)
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 16) + g[None, :], n_mask[:, None] & (g[None, :] < K // 16), 0.0)
                acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
            gain = (tl.load(AO_perm + ar, live, 0) * tl.load(WG + expert)) * _tl_libdevice.rcp_rn(
                1536.0 * tl.load(WG + E + expert)
            )
            acc *= gain[:, None]
        else:
            for base in range(tl.cdiv(K, BK)):
                k = base * BK + tl.arange(0, BK)
                g = base * (BK // 32) + tl.arange(0, BK // 32)
                a = tl.load(A_perm + ar[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.0)
                sa = tl.load(AS_perm + ar[:, None] * (K // 32) + g[None, :], live[:, None] & (g[None, :] < K // 32), 0)
                w_nk = tl.load(W + (expert * N + n[:, None]) * K + k[None, :], n_mask[:, None] & (k[None, :] < K), 0.0)
                sw = tl.load(WS + (expert * N + n[:, None]) * (K // 32) + g[None, :], n_mask[:, None] & (g[None, :] < K // 32), 0)
                acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(w_nk), sw, "e4m3", acc)
        tl.store(Y + ar[:, None] * N + n[None, :], acc, live[:, None] & n_mask[None, :])
        tile_id += NUM_SMS


@triton.jit
def _act_quant_fast_tiled(
    Pair,
    Weights,
    SortedRoutes,
    Meta,
    Q,
    S,
    Outer,
    I: tl.constexpr,
    FP4: tl.constexpr,
    B_BLK: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    n_hit = tl.load(Meta + 0)
    row = tl.program_id(0).to(tl.int64)
    cols0 = tl.arange(0, B_BLK)
    half_ar = tl.arange(0, B_BLK // 2)
    s16_ar = tl.arange(0, B_BLK // 16)
    s32_ar = tl.arange(0, B_BLK // 32)
    while row < n_hit:
        route = tl.load(SortedRoutes + row).to(tl.int64)
        w_r = tl.load(Weights + route)
        if FP4:
            amax = tl.full((), 0.0, tl.float32)
            for c0 in tl.static_range(0, I, B_BLK):
                c = c0 + cols0
                cm = c < I
                gate = tl.load(Pair + row * (2 * I) + 2 * c, cm, 0.0).to(tl.float32)
                up = tl.load(Pair + row * (2 * I) + 2 * c + 1, cm, 0.0).to(tl.float32)
                sig = tl.inline_asm_elementwise(
                    "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
                    "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
                    "=f,f",
                    [gate],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                gate = 4.0 * tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(gate, 4.0)], dtype=tl.float32, is_pure=True, pack=1
                )
                up = 25.0 * tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(up, 25.0)], dtype=tl.float32, is_pure=True, pack=1
                )
                v_bf = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                amax = tl.maximum(amax, tl.max(tl.abs(v_bf), 0))
            encode = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
            inv_enc = tl.div_rn(1.0, encode)
            outer = amax * (1.0 / 1536.0)
            tl.store(Outer + row, amax)
            for c0 in tl.static_range(0, I, B_BLK):
                c = c0 + cols0
                cm = c < I
                gate = tl.load(Pair + row * (2 * I) + 2 * c, cm, 0.0).to(tl.float32)
                up = tl.load(Pair + row * (2 * I) + 2 * c + 1, cm, 0.0).to(tl.float32)
                sig = tl.inline_asm_elementwise(
                    "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
                    "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
                    "=f,f",
                    [gate],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                gate = 4.0 * tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(gate, 4.0)], dtype=tl.float32, is_pure=True, pack=1
                )
                up = 25.0 * tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(up, 25.0)], dtype=tl.float32, is_pure=True, pack=1
                )
                x = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                q, s = _4o6_quantize_block(x, encode, inv_enc, outer, B_BLK)
                tl.store(Q + row * (I // 2) + (c0 // 2) + half_ar, q, (c0 // 2) + half_ar < I // 2)
                tl.store(S + row * (I // 16) + (c0 // 16) + s16_ar, s, (c0 // 16) + s16_ar < I // 16)
        else:
            tl.store(Outer + row, 1.0)
            for c0 in tl.static_range(0, I, B_BLK):
                c = c0 + cols0
                cm = c < I
                gate = tl.load(Pair + row * (2 * I) + 2 * c, cm, 0.0).to(tl.float32)
                up = tl.load(Pair + row * (2 * I) + 2 * c + 1, cm, 0.0).to(tl.float32)
                sig = tl.inline_asm_elementwise(
                    "{ .reg .f32 t; mul.rn.f32 t, $1, 0fBFB8AA3B; ex2.approx.ftz.f32 t, t; "
                    "add.rn.f32 t, t, 0f3F800000; rcp.approx.ftz.f32 $0, t; }",
                    "=f,f",
                    [gate],
                    dtype=tl.float32,
                    is_pure=True,
                    pack=1,
                )
                gate = 4.0 * tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(gate, 4.0)], dtype=tl.float32, is_pure=True, pack=1
                )
                up = 25.0 * tl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;", "=f,f", [tl.div_rn(up, 25.0)], dtype=tl.float32, is_pure=True, pack=1
                )
                x = tl.where(cm, ((gate * sig) * up * w_r).to(tl.bfloat16).to(tl.float32), 0.0)
                xr = tl.reshape(x, (B_BLK // 32, 32))
                raw = tl.max(tl.abs(xr), 1) * (1.0 / 448.0)
                minimum = tl.full((), 2.0**-127, tl.float32)
                exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
                exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
                scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
                inverse = tl.where(exponent == 0, 2.0**127, _tl_libdevice.rcp_rn(scale))
                q = tl.minimum(tl.maximum(xr * inverse[:, None], -448.0), 448.0).to(tl.float8e4nv)
                tl.store(Q + row * I + c, tl.reshape(q, (B_BLK,)), cm)
                tl.store(S + row * (I // 32) + (c0 // 32) + s32_ar, exponent, (c0 // 32) + s32_ar < I // 32)
        row += NUM_PROGS


@triton.jit
def _reduce_hit_tokens_persistent(
    Out_bf16,
    DenseSlot,
    HitToks,
    HitCount,
    Acc_f32,
    TopK: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
    NUM_PROGS: tl.constexpr,
):
    n_tok = tl.load(HitCount)
    col_blk = tl.program_id(1)
    cols = col_blk * BH + tl.arange(0, BH)
    mask_c = cols < H
    idx = tl.program_id(0)
    while idx < n_tok:
        tok = tl.load(HitToks + idx).to(tl.int64)
        base_r = tok * TopK
        acc = tl.zeros((BH,), dtype=tl.float32)
        for k in tl.static_range(0, TopK):
            drow = tl.load(DenseSlot + base_r + k)
            if drow >= 0:
                acc += tl.load(Out_bf16 + drow.to(tl.int64) * H + cols, mask_c, 0.0).to(tl.float32)
        prev = tl.load(Acc_f32 + tok * H + cols, mask_c, 0.0)
        tl.store(Acc_f32 + tok * H + cols, prev + acc, mask_c)
        idx += NUM_PROGS


@triton.jit
def _gemm_dual_pool(
    A,
    AS,
    AO,
    W0,
    WS0,
    WG0,
    W1,
    WS1,
    WG1,
    Rows,
    Counts,
    TaskExpert,
    TaskBegin,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    TopK: tl.constexpr,
    Capacity: tl.constexpr,
    FIRST: tl.constexpr,
    FP4: tl.constexpr,
    E0: tl.constexpr,
    E1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    task = tl.program_id(0)
    expert = tl.load(TaskExpert + task).to(tl.int64)
    if expert >= 0:
        r = tl.load(TaskBegin + task) + tl.arange(0, BM)
        live = r < tl.load(Counts + expert)
        route = tl.load(Rows + expert * Capacity + r, live, 0).to(tl.int64)
        ar = route // TopK if FIRST else route
        n = tl.program_id(1) * BN + tl.arange(0, BN)
        acc = tl.zeros((BM, BN), tl.float32)
        is_elas = expert >= E0
        eloc = tl.where(is_elas, expert - E0, expert)
        W = tl.where(is_elas, W1, W0)
        WS = tl.where(is_elas, WS1, WS0)
        WG = tl.where(is_elas, WG1, WG0)
        E_g = tl.where(is_elas, E1, E0)
        if FP4:
            for base in range(tl.cdiv(K, BK)):
                k = base * (BK // 2) + tl.arange(0, BK // 2)
                g = base * (BK // 16) + tl.arange(0, BK // 16)
                a = tl.load(A + ar[:, None] * (K // 2) + k[None, :], live[:, None] & (k[None, :] < K // 2), 0)
                sa = tl.load(AS + ar[:, None] * (K // 16) + g[None, :], live[:, None] & (g[None, :] < K // 16), 0.0)
                w = tl.load(W + (eloc * N + n[None, :]) * (K // 2) + k[:, None], (n[None, :] < N) & (k[:, None] < K // 2), 0)
                sw = tl.load(WS + (eloc * N + n[:, None]) * (K // 16) + g[None, :], (n[:, None] < N) & (g[None, :] < K // 16), 0.0)
                acc = tl.dot_scaled(a, sa, "e2m1", w, sw, "e2m1", acc)
            gain = (tl.load(AO + ar, live, 0) * tl.load(WG + eloc)) * _tl_libdevice.rcp_rn(
                1536.0 * tl.load(WG + E_g + eloc)
            )
            acc *= gain[:, None]
        else:
            for base in range(tl.cdiv(K, BK)):
                k = base * BK + tl.arange(0, BK)
                g = base * (BK // 32) + tl.arange(0, BK // 32)
                a = tl.load(A + ar[:, None] * K + k[None, :], live[:, None] & (k[None, :] < K), 0.0)
                sa = tl.load(AS + ar[:, None] * (K // 32) + g[None, :], live[:, None] & (g[None, :] < K // 32), 0)
                w = tl.load(W + (eloc * N + n[:, None]) * K + k[None, :], (n[:, None] < N) & (k[None, :] < K), 0.0)
                sw = tl.load(WS + (eloc * N + n[:, None]) * (K // 32) + g[None, :], (n[:, None] < N) & (g[None, :] < K // 32), 0)
                a_bf = (a.to(tl.float32) * _expand(sa)).to(tl.bfloat16)
                w_bf = (w.to(tl.float32) * _expand(sw)).to(tl.bfloat16)
                acc = tl.dot(a_bf, tl.trans(w_bf), acc)
        tl.store(Y + route[:, None] * N + n[None, :], acc, live[:, None] & (n[None, :] < N))


class PreparedElasticSiTUExperts:
    """Bit-exact dual-pool (`base_weights` + `elastic_weights`) SiTU runner for `T <= 2048` Decode & Medium Prefill."""

    def __init__(self, base_weights: Any, elastic_weights: Any, *, tokens: int, top_k: int) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        from triton.runtime.jit import MockTensor
        from hyperflare_recipes.components.situ_experts import (
            _activate,
            _clear,
            _gemm_tile,
            _pack,
            _quantize,
            _tasks,
        )
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.base_weights = base_weights
        self.elastic_weights = elastic_weights
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self.hidden = int(base_weights.w2.shape[1])
        self.intermediate = int(base_weights.w13.shape[1] // 2)
        self.e0 = int(base_weights.w2.shape[0])
        self.e1 = int(elastic_weights.w2.shape[0])
        self.experts = self.e0 + self.e1
        self.rows = self.tokens * self.top_k
        self.bm, self.bn, self.bk, self.num_warps = _gemm_tile(self.tokens, base_weights.nvfp4)
        self.tasks = triton.cdiv(self.rows, self.bm) + self.experts
        self._clear = _clear
        self._pack = _pack
        self._tasks = _tasks
        self._quantize = _quantize
        self._activate = _activate
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dtype: MockTensor(dtype, (1,))
        self._execute(mock(torch.bfloat16), mock(torch.int32), mock(torch.float32), mock=mock)

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def _execute(self, source: Any, ids: Any, weights: Any, mock: Any = None) -> torch.Tensor | None:
        w0, w1 = self.base_weights, self.elastic_weights
        h, i, r, E = self.hidden, self.intermediate, self.rows, self.experts
        fp4 = bool(w0.nvfp4)

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> Any:
            return mock(dtype) if mock is not None else torch.empty(shape, dtype=dtype, device=source.device)

        counts = empty((E,), torch.int32)
        rows = empty((E, r), torch.int32)
        valid = empty((r,), torch.uint8)
        te = empty((self.tasks,), torch.int32)
        tb = empty((self.tasks,), torch.int32)
        self._call("clear", self._clear, (counts, te), (triton.cdiv(max(E, self.tasks), 256),), E=E, Tasks=self.tasks, B=256)
        self._call("pack", self._pack, (ids, counts, rows, valid, r), (triton.cdiv(r, 256),), E=E, Capacity=r, B=256)
        self._call(
            "tasks",
            self._tasks,
            (counts, te, tb),
            (E,),
            E=E,
            BM=self.bm,
            BE=triton.next_power_of_2(E),
            BT=triton.next_power_of_2(triton.cdiv(r, self.bm)),
        )
        value = source
        output = None
        for label, first, m, k, n, m0, s0, g0, m1, s1, g1 in (
            ("first", True, self.tokens, h, 2 * i, w0.w13, w0.s13, w0.g13, w1.w13, w1.s13, w1.g13),
            ("second", False, r, i, h, w0.w2, w0.s2, w0.g2, w1.w2, w1.s2, w1.g2),
        ):
            q = empty((m, k // 2 if fp4 else k), torch.uint8 if fp4 else torch.float8_e4m3fn)
            s = empty((m, k // (16 if fp4 else 32)), torch.float8_e4m3fn if fp4 else torch.uint8)
            outer = empty((m,), torch.float32)
            self._call(
                label + "_quant",
                self._quantize,
                (value, q, s, outer),
                (m,),
                K=k,
                FP4=fp4,
                B=triton.next_power_of_2(k),
                enable_fp_fusion=False,
            )
            output = empty((r, n), torch.bfloat16)
            self._call(
                label + "_gemm",
                _gemm_dual_pool,
                (q, s, outer, m0, s0, g0, m1, s1, g1, rows, counts, te, tb, output),
                (self.tasks, triton.cdiv(n, self.bn)),
                K=k,
                N=n,
                TopK=self.top_k,
                Capacity=r,
                FIRST=first,
                FP4=fp4,
                E0=self.e0,
                E1=self.e1,
                BM=self.bm,
                BN=self.bn,
                BK=self.bk,
                num_warps=self.num_warps,
                enable_fp_fusion=False,
            )
            if first:
                value = empty((r, i), torch.bfloat16)
                self._call("activate", self._activate, (output, weights, ids, value), (r,), I=i, B=triton.next_power_of_2(i), enable_fp_fusion=False)
        if mock is not None:
            return None
        assert output is not None
        out_f32 = output.view(self.tokens, self.top_k, h).float()
        return torch.where((ids >= 0)[:, :, None], out_f32, 0).sum(1).to(torch.bfloat16)

    def __call__(self, source: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        res = self._execute(source, ids, weights)
        assert res is not None
        return res


class FastFirstQuantSiTU:
    """Quantizes `source` `[T, H]` once per layer across `hot` and all `11` Stage-DMA tiles (saves 11/12 quantizations)."""

    def __init__(self, *, tokens: int, hidden: int, nvfp4: bool) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        import triton
        from triton.runtime.jit import MockTensor
        from hyperflare_recipes.components.situ_experts import _quantize as _situ_quantize
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.tokens = int(tokens)
        self.hidden = int(hidden)
        self.nvfp4 = bool(nvfp4)
        self._triton = triton
        self._quantize = _situ_quantize
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dtype: MockTensor(dtype, (1,))
        self._run(mock(torch.bfloat16), mock=mock)

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def _run(self, source: Any, mock: Any = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        m, k, fp4 = self.tokens, self.hidden, self.nvfp4
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8
        if mock is not None:
            q, s, outer = mock(q_dt), mock(s_dt), mock(torch.float32)
        else:
            dev = source.device
            q = torch.empty((m, k // 2 if fp4 else k), dtype=q_dt, device=dev)
            s = torch.empty((m, k // (16 if fp4 else 32)), dtype=s_dt, device=dev)
            outer = torch.empty((m,), dtype=torch.float32, device=dev)
        self._call(
            "first_quant_full",
            self._quantize,
            (source, q, s, outer),
            (m,),
            K=k,
            FP4=fp4,
            B=self._triton.next_power_of_2(k),
            enable_fp_fusion=False,
        )
        return None if mock is not None else (q, s, outer)

    def __call__(self, source: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        res = self._run(source)
        assert res is not None
        return res


class FastTileSiTUExperts:
    """SM120 Compacted-Persistent Stage-DMA tile runner for `MiniExperts` (`SiTU` NVFP4 & Hardware `dot_scaled` MXFP8):
    - Compacts active routes `[0 .. N_hit)` per tile (`~8.3%` density) and pre-gathers `(q1, s1, outer1)` once per hit,
      eliminating `36x` random uncoalesced GDDR7 activation gathers and `>90%` empty CTA launches.
    - Uses SM120 native hardware `tl.dot_scaled` for BOTH `"e2m1"` (NVFP4, `0` bit diffs) and `"e4m3"` (MXFP8, `3.3x` faster)
      with 1D SM-persistent L2-swizzled (`GROUP_M=8`, `BM=128`) scheduling.
    - Accumulates deterministically into `[T, H]` FP32 over compacted hit-tokens only.
    """

    def __init__(self, weights: Any, *, tokens: int, top_k: int) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        import triton
        from triton.runtime.jit import MockTensor
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.weights = weights
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self.hidden = int(weights.w2.shape[1])
        self.intermediate = int(weights.w13.shape[1] // 2)
        self.experts = int(weights.w2.shape[0])
        self.rows = self.tokens * self.top_k
        fp4 = bool(weights.nvfp4)
        self.bm = 128
        self.bn = 256 if fp4 else 128
        self.bk = 256 if fp4 else 128
        self.num_stages = 2 if fp4 else 3
        self.num_warps = 8
        self.tasks = triton.cdiv(self.rows, self.bm) + self.experts
        self.num_sms = int(torch.cuda.get_device_properties(weights.w13.device).multi_processor_count)
        self._triton = triton
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dtype: MockTensor(dtype, (1,))
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8
        self._execute(
            mock(q_dt),
            mock(s_dt),
            mock(torch.float32),
            mock(torch.int32),
            mock(torch.float32),
            mock(torch.float32),
            mock=mock,
        )

    def _call(self, name: str, kernel: Any, args: tuple[Any, ...], grid: tuple[int, ...], **options: Any) -> None:
        grid3 = (*grid, *((1,) * (3 - len(grid))))
        if torch.compiler.is_compiling() or self._get_proxy_mode() is not None:
            self._launch_triton(kernel, None, args, grid3, **options)
        elif name not in self.programs:
            self.programs[name] = self._prepare_triton(kernel, args, grid3, **options).compiled
        else:
            self._launch_triton(kernel, self.programs[name], args, grid3, **options)

    def _execute(
        self,
        q1: Any,
        s1: Any,
        outer1: Any,
        ids: Any,
        weights: Any,
        acc_f32: Any,
        mock: Any = None,
    ) -> None:
        triton = self._triton
        w, h, i, r, E = self.weights, self.hidden, self.intermediate, self.rows, self.experts
        fp4 = bool(w.nvfp4)
        pack, blk = (2, 16) if fp4 else (1, 32)
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> Any:
            return mock(dtype) if mock is not None else torch.empty(shape, dtype=dtype, device=q1.device)

        be = max(16, triton.next_power_of_2(E))
        counts = empty((E,), torch.int32)
        offsets = empty((E,), torch.int32)
        wcur = empty((E,), torch.int32)
        te = empty((self.tasks,), torch.int32)
        tb = empty((self.tasks,), torch.int32)
        meta = empty((2,), torch.int32)
        hit_count = empty((1,), torch.int32)
        sroutes = empty((r,), torch.int32)
        dslot = empty((r,), torch.int32)
        hit_toks = empty((self.tokens,), torch.int32)

        self._call("clear", _compact_clear_kernel, (counts, hit_count), (1,), E=E, BE=be)
        self._call("count", _compact_count_kernel, (ids, counts), (triton.cdiv(r, 256),), R=r, E=E, B=256)
        self._call(
            "prefix_tasks",
            _compact_prefix_tasks_kernel,
            (counts, offsets, wcur, te, tb, meta),
            (1,),
            E=E,
            BM=self.bm,
            BE=be,
            MaxCap=r,
            MaxTasks=self.tasks,
        )
        self._call(
            "scatter",
            _compact_scatter_routes_kernel,
            (ids, counts, offsets, wcur, sroutes, dslot),
            (triton.cdiv(r, 256),),
            R=r,
            E=E,
            B=256,
        )
        self._call(
            "hit_toks",
            _compact_hit_tokens_kernel,
            (dslot, hit_toks, hit_count),
            (triton.cdiv(self.tokens, 128),),
            T=self.tokens,
            TopK=self.top_k,
            B_TOK=128,
        )

        k_q, k_s = h // pack, h // blk
        b_q, b_s = triton.next_power_of_2(k_q), triton.next_power_of_2(k_s)
        n_gather = min(8 * self.num_sms, max(1, r))
        q1_p = empty((r, k_q), q_dt)
        s1_p = empty((r, k_s), s_dt)
        o1_p = empty((r,), torch.float32)
        self._call(
            "gather_q1",
            _gather_q1_compact,
            (sroutes, meta, q1, s1, outer1, q1_p, s1_p, o1_p),
            (n_gather,),
            TopK=self.top_k,
            FP4=fp4,
            K_q=k_q,
            K_s=k_s,
            B_q=b_q,
            B_s=b_s,
            NUM_PROGS=n_gather,
        )

        pair_out = empty((r, 2 * i), torch.bfloat16)
        self._call(
            "first_gemm",
            _gemm_contig_1d_persistent,
            (q1_p, s1_p, o1_p, w.w13, w.s13, w.g13, counts, offsets, te, tb, meta, pair_out),
            (self.num_sms,),
            K=h,
            N=2 * i,
            FP4=fp4,
            E=E,
            BM=self.bm,
            BN=self.bn,
            BK=self.bk,
            GROUP_M=8,
            NUM_SMS=self.num_sms,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            enable_fp_fusion=False,
        )
        del q1_p, s1_p, o1_p

        q2 = empty((r, i // pack), q_dt)
        s2 = empty((r, i // blk), s_dt)
        outer2 = empty((r,), torch.float32)
        self._call(
            "act_quant_tiled",
            _act_quant_fast_tiled,
            (pair_out, weights, sroutes, meta, q2, s2, outer2),
            (n_gather,),
            I=i,
            FP4=fp4,
            B_BLK=256,
            NUM_PROGS=n_gather,
            num_warps=4,
            enable_fp_fusion=False,
        )
        del pair_out, sroutes

        out_bf16 = empty((r, h), torch.bfloat16)
        self._call(
            "second_gemm",
            _gemm_contig_1d_persistent,
            (q2, s2, outer2, w.w2, w.s2, w.g2, counts, offsets, te, tb, meta, out_bf16),
            (self.num_sms,),
            K=i,
            N=h,
            FP4=fp4,
            E=E,
            BM=self.bm,
            BN=self.bn,
            BK=self.bk,
            GROUP_M=8,
            NUM_SMS=self.num_sms,
            num_warps=self.num_warps,
            num_stages=self.num_stages,
            enable_fp_fusion=False,
        )
        del q2, s2, outer2, counts, offsets, wcur, te, tb, meta

        n_red = min(128, max(1, self.tokens))
        self._call(
            "reduce_hit_toks",
            _reduce_hit_tokens_persistent,
            (out_bf16, dslot, hit_toks, hit_count, acc_f32),
            (n_red, triton.cdiv(h, 512)),
            TopK=self.top_k,
            H=h,
            BH=512,
            NUM_PROGS=n_red,
            num_warps=8,
        )
        del out_bf16, dslot, hit_toks, hit_count

    def accumulate(
        self,
        q1: torch.Tensor,
        s1: torch.Tensor,
        outer1: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        acc_f32: torch.Tensor,
    ) -> None:
        self._execute(q1, s1, outer1, ids, weights, acc_f32)


class PreparedHybridSiTUExperts:
    """Prepared hybrid CPU/GPU SiTU routed experts (`MiniExperts` NVFP4 & MXFP8 via ABI v9 / v9.1).

    Supports:
    - `hot_slots == 0`: 100% CPU (+ 4x9100 PRO `io_uring` cold tail) execution for zero-GPU-expert verification.
    - `hot_slots > 0`, `tokens <= 256`: concurrent GPU (`PreparedSiTUExperts` or `PreparedElasticSiTUExperts`)
      + 8-NUMA CPU (`hybrid_moe_dispatch_v9` / `hybrid_moe_dispatch_v9_elastic`) with base + read-only elastic hot slots.
    - `tokens >= stage_min_tokens`: 60+ GB/s Hardware Copy Engine multi-buffer Stage-DMA Ring (or double-buffered v9)
      with Phase-A attention-overlapped batch prefetch + SM120 `FastTileSiTUExperts`.
    """

    def __init__(
        self,
        layer_experts: HybridLayerExperts,
        *,
        tokens: int,
        top_k: int,
        session: Any = None,
        workspace: Any = None,
        name: str | None = None,
    ) -> None:
        from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

        self.layer = layer_experts.layer
        self.hot_slot_map = layer_experts.hot_slot_map
        self.hot_slots = int(layer_experts.hot_slots)
        self.num_total_experts = int(layer_experts.num_total_experts)
        self.runtime = layer_experts.runtime
        self.mailbox_view = self.runtime.mailbox.device_view
        self.dev_seq_state = self.runtime.dev_seq_state
        self.host_mode = self.runtime.config.host_mode
        self.expert_format = self.runtime.config.format_for_layer(self.layer)
        self.hot_tensors_v9 = self.runtime.layer_hot_tensors_v9.get(self.layer)
        self.elastic_weights = self.runtime.layer_elastic_weights.get(self.layer)
        self.elastic_tensors_v9 = self.runtime.layer_elastic_tensors_v9.get(self.layer)
        self.elastic_slots = int(self.elastic_weights.w2.shape[0]) if self.elastic_weights is not None else 0
        self.total_hot_slots = self.hot_slots + self.elastic_slots
        self.tile_2d = self.runtime.layer_tile_2d.get(self.layer)
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self._is_noop = bool(getattr(self.runtime, "skip_prepare", False))
        if self._is_noop:
            self.hot = None
            self.hot_fast = None
            self.first_quant = None
            self.stage_moe_pair = None
            self.stage_tensors_pair = None
            self.stage_ring_runners = ()
            self.stage_ring_layout = None
            return

        max_chunk = int(self.runtime.config.max_moe_chunk_tokens)
        stage_end = self.runtime.config.resolved_stage_layer_end()
        if self.tokens > max_chunk:
            split = 1
            for cand in range(2, 129):
                if self.tokens % cand == 0 and (self.tokens // cand) <= max_chunk:
                    split = cand
                    break
            self.moe_split = split
        else:
            self.moe_split = 1
        self.moe_chunk_tokens = self.tokens // self.moe_split

        has_ring = (
            self.expert_format in self.runtime.stage_ring_experts_by_fmt
            and self.expert_format in self.runtime.stage_ring_layout_by_fmt
        )
        has_pair = (
            self.expert_format in self.runtime.stage_experts_by_fmt
            and self.expert_format in self.runtime.stage_tensors_v9_by_fmt
        )
        use_stage = (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and (has_ring or has_pair)
            and self.tokens >= self.runtime.config.stage_min_tokens
        )

        self.hot: Any = None
        self.hot_fast: FastTileSiTUExperts | None = None
        self.first_quant: FastFirstQuantSiTU | None = None
        if self.hot_slots > 0 and layer_experts.hot_weights is not None:
            if use_stage:
                self.hot_fast = FastTileSiTUExperts(
                    layer_experts.hot_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                )
            elif self.elastic_weights is not None and self.elastic_slots > 0:
                self.hot = PreparedElasticSiTUExperts(
                    layer_experts.hot_weights,
                    self.elastic_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                )
            else:
                self.hot = PreparedSiTUExperts(
                    layer_experts.hot_weights,
                    tokens=self.moe_chunk_tokens,
                    top_k=self.top_k,
                )

        self.stage_moe_pair: tuple[FastTileSiTUExperts, FastTileSiTUExperts] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.stage_ring_runners: tuple[FastTileSiTUExperts, ...] = ()
        self.stage_ring_layout: tuple[torch.Tensor, int, int, int, int, int, int, int] | None = None
        self.tile_eids: list[torch.Tensor] = []
        self.tile_maps: list[torch.Tensor] = []
        self.next_layer_tile0: torch.Tensor | None = None
        self.next_layer_flag: int = 0
        if use_stage:
            sample_w = (
                self.runtime.stage_ring_experts_by_fmt[self.expert_format][0]
                if has_ring
                else self.runtime.stage_experts_by_fmt[self.expert_format][0]
            )
            is_nvfp4 = bool(sample_w.nvfp4)
            fq_key = ("first_quant", self.tokens, self.runtime.config.hidden_size, is_nvfp4)
            fq = self.runtime._shared_situ_stage_pairs.get(fq_key)
            if fq is None:
                fq = FastFirstQuantSiTU(
                    tokens=self.tokens,
                    hidden=self.runtime.config.hidden_size,
                    nvfp4=is_nvfp4,
                )
                self.runtime._shared_situ_stage_pairs[fq_key] = fq  # type: ignore[assignment]
            self.first_quant = fq  # type: ignore[assignment]

            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
            first_routed = min(self.runtime.layer_tile_eids) if self.runtime.layer_tile_eids else 0
            if (self.layer + 1) < stage_end and (self.layer + 1) in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[self.layer + 1]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 2
            elif (self.layer + 1) == stage_end and first_routed in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[first_routed]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 3

            if has_ring:
                ring_weights = self.runtime.stage_ring_experts_by_fmt[self.expert_format]
                ring_key = ("fast_ring", self.expert_format, self.moe_chunk_tokens, self.top_k, len(ring_weights))
                cached_ring = self.runtime._shared_situ_stage_pairs.get(ring_key)
                if cached_ring is None:
                    cached_ring = tuple(
                        FastTileSiTUExperts(rw, tokens=self.moe_chunk_tokens, top_k=self.top_k)
                        for rw in ring_weights
                    )
                    self.runtime._shared_situ_stage_pairs[ring_key] = cached_ring  # type: ignore[assignment]
                self.stage_ring_runners = cached_ring  # type: ignore[assignment]
                self.stage_ring_layout = self.runtime.stage_ring_layout_by_fmt[self.expert_format]
            else:
                stage_pair_weights = self.runtime.stage_experts_by_fmt[self.expert_format]
                stage_key = ("fast_tile", self.expert_format, self.moe_chunk_tokens, self.top_k)
                cached_pair = self.runtime._shared_situ_stage_pairs.get(stage_key)
                if cached_pair is None:
                    m0 = FastTileSiTUExperts(
                        stage_pair_weights[0],
                        tokens=self.moe_chunk_tokens,
                        top_k=self.top_k,
                    )
                    m1 = FastTileSiTUExperts(
                        stage_pair_weights[1],
                        tokens=self.moe_chunk_tokens,
                        top_k=self.top_k,
                    )
                    cached_pair = (m0, m1)
                    self.runtime._shared_situ_stage_pairs[stage_key] = cached_pair
                self.stage_moe_pair = cached_pair
                self.stage_tensors_pair = self.runtime.stage_tensors_v9_by_fmt[self.expert_format]

    def can_prefetch_stage_ring(self) -> bool:
        return (
            len(self.stage_ring_runners) > 0
            and self.stage_ring_layout is not None
            and self.tile_2d is not None
            and len(self.tile_eids) > 0
        )

    def launch_stage_ring_prefetch(self, max_tiles: int | None = None, *, stream_all: bool = True) -> int:
        """Fire async Phase-A multi-tile Stage-DMA prefetch (`Tiles 0..K_pref-1`) + autonomous full-layer streaming!"""
        if not self.can_prefetch_stage_ring():
            return 0
        assert self.stage_ring_layout is not None and self.tile_2d is not None
        arena_u8, stride, s1_off, g1_off, w2_off, s2_off, g2_off, n_bufs = self.stage_ring_layout
        k_ring = len(self.stage_ring_runners)
        num_tiles = len(self.tile_eids)
        lim = k_ring if max_tiles is None else min(int(max_tiles), k_ring)
        n_pref = min(lim, num_tiles)
        if n_pref <= 0:
            return 0
        te2d, _ = self.tile_2d
        start_op = (
            torch.ops.xflare.hybrid_stage_ring_stream_start_v9
            if stream_all
            else torch.ops.xflare.hybrid_stage_ring_prefetch_v9
        )
        start_op(
            self.mailbox_view,
            self.dev_seq_state,
            te2d,
            arena_u8,
            stride,
            s1_off,
            g1_off,
            w2_off,
            s2_off,
            g2_off,
            n_bufs,
            n_pref,
            self.expert_format,
            self.layer,
        )
        return n_pref

    def _run_hot_split(
        self,
        source: torch.Tensor,
        local_ids: torch.Tensor,
        local_weights: torch.Tensor,
        *,
        out_chunks: list[torch.Tensor] | None = None,
        accumulate_into_chunks: bool = False,
    ) -> torch.Tensor:
        use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split
        if self.hot is None:
            if use_chunks:
                if not accumulate_into_chunks:
                    for c in out_chunks:
                        c.zero_()
                return out_chunks[0]
            if out_chunks is not None and len(out_chunks) == 1:
                if not accumulate_into_chunks:
                    out_chunks[0].zero_()
                return out_chunks[0]
            return torch.zeros_like(source)

        if self.moe_split == 1:
            ho = self.hot(source, local_ids, local_weights)
            if out_chunks is not None and len(out_chunks) == 1:
                if accumulate_into_chunks:
                    out_chunks[0].add_(ho)
                else:
                    out_chunks[0].copy_(ho)
                return out_chunks[0]
            return ho

        H = self.moe_chunk_tokens
        out = None if use_chunks else torch.empty_like(source)
        for p in range(self.moe_split):
            p0, p1 = p * H, (p + 1) * H
            ho = self.hot(source[p0:p1], local_ids[p0:p1], local_weights[p0:p1])
            dst_p = out_chunks[p] if use_chunks else out[p0:p1]
            if accumulate_into_chunks:
                dst_p.add_(ho)
            else:
                dst_p.copy_(ho)
            del ho
        return out_chunks[0] if use_chunks else out

    def __call__(
        self,
        source: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        *,
        out_chunks: list[torch.Tensor] | None = None,
        accumulate_into_chunks: bool = False,
        prefetched_tiles: int = 0,
        acc_f32_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        ids_i32 = ids.to(torch.int32)
        w_f32 = weights.to(torch.float32)

        # 1. Decode & Speculative Verification (`T <= 256`): concurrent GPU (base + elastic) hot + 8-NUMA CPU
        if self.host_mode == "mailbox" and self.tokens <= MAX_SINGLE_SHOT_TOKENS:
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            if self.hot_tensors_v9 is not None:
                hw1, hs1, hg1, hw2, hs2, hg2 = self.hot_tensors_v9
            else:
                su8, sf32, _ = self.runtime.get_v9_sentinels()
                hw1 = hs1 = hw2 = hs2 = su8
                hg1 = hg2 = sf32
            if self.tile_2d is not None:
                te2d, tm2d = self.tile_2d
            else:
                _, _, si32 = self.runtime.get_v9_sentinels()
                te2d = tm2d = si32
            if self.elastic_tensors_v9 is not None and self.elastic_slots > 0:
                ew1, es1, eg1, ew2, es2, eg2 = self.elastic_tensors_v9
                torch.ops.xflare.hybrid_moe_dispatch_v9_elastic(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids_i32,
                    w_f32,
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    ew1,
                    es1,
                    eg1,
                    ew2,
                    es2,
                    eg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    self.layer,
                    self.hot_slots,
                    self.elastic_slots,
                    self.expert_format,
                )
            else:
                torch.ops.xflare.hybrid_moe_dispatch_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    source,
                    ids_i32,
                    w_f32,
                    self.hot_slot_map,
                    hw1,
                    hs1,
                    hg1,
                    hw2,
                    hs2,
                    hg2,
                    te2d,
                    tm2d,
                    local_ids,
                    local_weights,
                    self.layer,
                    self.hot_slots,
                    self.expert_format,
                )
            out = (
                self.hot(source, local_ids, local_weights)
                if self.hot is not None
                else torch.zeros_like(source)
            )
            timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 64 else PREFILL_TIMEOUT_NS
            torch.ops.xflare.hybrid_moe_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                timeout_ns,
            )
            return out

        # 2a. Large Prefill (`T >= stage_min_tokens`) via Autonomous Multi-Buffer Streaming Stage-DMA Ring!
        if len(self.stage_ring_runners) > 0 and self.stage_ring_layout is not None and self.first_quant is not None:
            k_ring = len(self.stage_ring_runners)
            num_tiles = len(self.tile_eids)
            if prefetched_tiles <= 0:
                if self.layer == 0 and self.elastic_slots > 0:
                    sh_arena = getattr(self.runtime, "shared_arena_u8", None)
                    ring_b = int(getattr(self.runtime, "stage_ring_bytes", 0))
                    if sh_arena is not None and ring_b > 0:
                        torch.ops.xflare.hybrid_elastic_invalidate_range_sync(
                            self.mailbox_view,
                            self.dev_seq_state,
                            sh_arena,
                            ring_b,
                            PREFILL_TIMEOUT_NS,
                        )
                    else:
                        torch.ops.xflare.hybrid_elastic_invalidate_sync(
                            self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS
                        )
                init_pref = self.launch_stage_ring_prefetch(max_tiles=k_ring, stream_all=True)
            else:
                init_pref = min(int(prefetched_tiles), k_ring, num_tiles)

            q1_all, s1_all, outer1_all = self.first_quant(source)
            if (
                acc_f32_buf is not None
                and acc_f32_buf.shape == source.shape
                and acc_f32_buf.dtype == torch.float32
            ):
                acc_f32 = acc_f32_buf
                acc_f32.zero_()
            else:
                acc_f32 = torch.zeros(source.shape, dtype=torch.float32, device=source.device)
            H = self.moe_chunk_tokens
            use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split

            if self.hot_fast is not None:
                local_ids = torch.empty_like(ids_i32)
                local_weights = torch.empty_like(w_f32)
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
                if self.moe_split == 1:
                    self.hot_fast.accumulate(q1_all, s1_all, outer1_all, local_ids, local_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        self.hot_fast.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            local_ids[p0:p1],
                            local_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
                del local_ids, local_weights

            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                buf_id = t % k_ring
                if init_pref > 0:
                    torch.ops.xflare.hybrid_stage_ring_wait_tile_v9(
                        self.mailbox_view, t + 1, PREFILL_TIMEOUT_NS
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                sm = self.stage_ring_runners[buf_id]
                if self.moe_split == 1:
                    sm.accumulate(q1_all, s1_all, outer1_all, stage_ids, stage_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        sm.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            stage_ids[p0:p1],
                            stage_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
                if init_pref > 0:
                    torch.ops.xflare.hybrid_stage_ring_mark_consumed_v9(self.mailbox_view, t + 1)

            if init_pref > 0:
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
            del q1_all, s1_all, outer1_all, stage_ids, stage_weights

            if use_chunks:
                for p in range(self.moe_split):
                    p0, p1 = p * H, (p + 1) * H
                    if accumulate_into_chunks:
                        out_chunks[p].add_(acc_f32[p0:p1].to(torch.bfloat16))
                    else:
                        out_chunks[p].copy_(acc_f32[p0:p1])
                del acc_f32
                return out_chunks[0]
            if out_chunks is not None and len(out_chunks) == 1:
                if accumulate_into_chunks:
                    out_chunks[0].add_(acc_f32.to(torch.bfloat16))
                else:
                    out_chunks[0].copy_(acc_f32)
                del acc_f32
                return out_chunks[0]
            out_bf16 = acc_f32.to(torch.bfloat16)
            del acc_f32
            return out_bf16

        # 2b. Legacy double-buffered Stage-DMA v9 fallback
        if self.stage_moe_pair is not None and self.stage_tensors_pair is not None and self.first_quant is not None:
            s0_w1, s0_s1, s0_g1, s0_w2, s0_s2, s0_g2 = self.stage_tensors_pair[0]
            s1_w1, s1_s1, s1_g1, s1_w2, s1_s2, s1_g2 = self.stage_tensors_pair[1]
            num_tiles = len(self.tile_eids)
            if num_tiles > 0:
                if num_tiles > 1:
                    nxt0, hn0 = self.tile_eids[1], 1
                elif self.next_layer_tile0 is not None:
                    nxt0, hn0 = self.next_layer_tile0, self.next_layer_flag
                else:
                    nxt0, hn0 = self.tile_eids[0], 0
                torch.ops.xflare.hybrid_stage_dma_request_v9(
                    self.mailbox_view,
                    self.dev_seq_state,
                    self.tile_eids[0],
                    nxt0,
                    s0_w1, s0_s1, s0_g1, s0_w2, s0_s2, s0_g2,
                    s1_w1, s1_s1, s1_g1, s1_w2, s1_s2, s1_g2,
                    self.expert_format,
                    hn0,
                    self.layer,
                    0,
                )

            # Quantize `source` `[T, H]` ONCE for this entire layer (overlapped with Tile 0 PCIe 5.0 H2D DMA!)
            q1_all, s1_all, outer1_all = self.first_quant(source)
            if (
                acc_f32_buf is not None
                and acc_f32_buf.shape == source.shape
                and acc_f32_buf.dtype == torch.float32
            ):
                acc_f32 = acc_f32_buf
                acc_f32.zero_()
            else:
                acc_f32 = torch.zeros(source.shape, dtype=torch.float32, device=source.device)
            H = self.moe_chunk_tokens
            use_chunks = self.moe_split > 1 and out_chunks is not None and len(out_chunks) == self.moe_split

            if self.hot_fast is not None:
                local_ids = torch.empty_like(ids_i32)
                local_weights = torch.empty_like(w_f32)
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
                if self.moe_split == 1:
                    self.hot_fast.accumulate(q1_all, s1_all, outer1_all, local_ids, local_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        self.hot_fast.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            local_ids[p0:p1],
                            local_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
                del local_ids, local_weights

            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                buf_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_tiles:
                    if t + 2 < num_tiles:
                        nxt, hn = self.tile_eids[t + 2], 1
                    elif self.next_layer_tile0 is not None:
                        nxt, hn = self.next_layer_tile0, self.next_layer_flag
                    else:
                        nxt, hn = self.tile_eids[t + 1], 0
                    torch.ops.xflare.hybrid_stage_dma_request_v9(
                        self.mailbox_view,
                        self.dev_seq_state,
                        self.tile_eids[t + 1],
                        nxt,
                        s0_w1, s0_s1, s0_g1, s0_w2, s0_s2, s0_g2,
                        s1_w1, s1_s1, s1_g1, s1_w2, s1_s2, s1_g2,
                        self.expert_format,
                        hn,
                        self.layer,
                        (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                sm = self.stage_moe_pair[buf_id]
                if self.moe_split == 1:
                    sm.accumulate(q1_all, s1_all, outer1_all, stage_ids, stage_weights, acc_f32)
                else:
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        sm.accumulate(
                            q1_all[p0:p1],
                            s1_all[p0:p1],
                            outer1_all[p0:p1],
                            stage_ids[p0:p1],
                            stage_weights[p0:p1],
                            acc_f32[p0:p1],
                        )
            del q1_all, s1_all, outer1_all, stage_ids, stage_weights

            if use_chunks:
                for p in range(self.moe_split):
                    p0, p1 = p * H, (p + 1) * H
                    if accumulate_into_chunks:
                        out_chunks[p].add_(acc_f32[p0:p1].to(torch.bfloat16))
                    else:
                        out_chunks[p].copy_(acc_f32[p0:p1])
                del acc_f32
                return out_chunks[0]
            if out_chunks is not None and len(out_chunks) == 1:
                if accumulate_into_chunks:
                    out_chunks[0].add_(acc_f32.to(torch.bfloat16))
                else:
                    out_chunks[0].copy_(acc_f32)
                del acc_f32
                return out_chunks[0]
            out_bf16 = acc_f32.to(torch.bfloat16)
            del acc_f32
            return out_bf16

        # 3. Medium Prefill (`256 < T < stage_min_tokens`) or `host_mode == "stub"`
        if (
            self.host_mode == "mailbox"
            and MAX_SINGLE_SHOT_TOKENS < self.tokens <= MAX_BATCH_PREFILL_TOKENS
            and source.dtype == torch.bfloat16
            and os.environ.get("XFLARE_BATCH_PREFILL_DMA", "1") != "0"
        ):
            src_c = source.contiguous()
            ids_c = ids_i32.contiguous()
            w_c = w_f32.contiguous()
            local_ids = torch.empty_like(ids_c)
            local_weights = torch.empty_like(w_c)
            miss_ids = torch.empty_like(ids_c)
            cpu_out_tmp = torch.empty_like(src_c)
            torch.ops.xflare.hybrid_moe_batch_prefill_dispatch(
                self.mailbox_view,
                self.dev_seq_state,
                src_c,
                ids_c,
                w_c,
                self.hot_slot_map,
                local_ids,
                local_weights,
                miss_ids,
                cpu_out_tmp,
                self.layer,
                self.total_hot_slots,
            )
            out = self._run_hot_split(src_c, local_ids, local_weights)
            torch.ops.xflare.hybrid_moe_batch_prefill_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                cpu_out_tmp,
                src_c,
                miss_ids,
                w_c,
                PREFILL_TIMEOUT_NS,
            )
            return out
        local_ids = torch.empty_like(ids_i32)
        local_weights = torch.empty_like(w_f32)
        if self.host_mode == "mailbox":
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
        else:
            valid = ids_i32 >= 0
            safe_ids = torch.where(valid, ids_i32, 0).to(torch.int64)
            slot = self.hot_slot_map.index_select(0, safe_ids.reshape(-1)).view_as(ids_i32)
            hit = valid & (slot >= 0)
            local_ids = torch.where(hit, slot, -1).to(torch.int32)
            local_weights = torch.where(hit, w_f32, 0.0)
        out = self._run_hot_split(source, local_ids, local_weights)
        if self.host_mode == "mailbox":
            torch.ops.xflare.hybrid_moe_chunked_cpu_v9(
                self.mailbox_view,
                self.dev_seq_state,
                source,
                ids_i32,
                w_f32,
                self.hot_slot_map,
                out,
                self.layer,
                self.total_hot_slots,
                PREFILL_TIMEOUT_NS,
            )
        return out


def install_prepared_routed_experts_hook() -> None:
    """Idempotently hook `PreparedRoutedExperts.__new__` to support `HybridLayerExperts`."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return
    orig_new = PreparedRoutedExperts.__new__

    def _xflare_new(cls, source=None, experts=None, *args, **kwargs):
        if getattr(experts, "_is_xflare_hybrid_experts", False):
            return PreparedHybridRoutedExperts.from_hybrid_layer(source, experts, *args, **kwargs)
        return orig_new(cls, source, experts, *args, **kwargs)

    PreparedRoutedExperts.__new__ = staticmethod(_xflare_new)  # type: ignore[method-assign]
    _HOOK_INSTALLED = True


def install_prepared_situ_experts_hook() -> None:
    """Idempotently hook `PreparedSiTUExperts.__new__` to support `HybridLayerExperts` (`MiniExperts`)."""
    global _SITU_HOOK_INSTALLED
    if _SITU_HOOK_INSTALLED:
        return
    from hyperflare_recipes.components.situ_experts import PreparedSiTUExperts

    orig_new = PreparedSiTUExperts.__new__

    def _xflare_situ_new(cls, weights=None, *args, **kwargs):
        if getattr(weights, "_is_xflare_hybrid_experts", False):
            return PreparedHybridSiTUExperts(weights, *args, **kwargs)
        return orig_new(cls)

    PreparedSiTUExperts.__new__ = staticmethod(_xflare_situ_new)  # type: ignore[method-assign]
    _SITU_HOOK_INSTALLED = True


_PREGATE_HOOKS_INSTALLED = False


def install_pregate_hooks() -> None:
    """Idempotently install compile-worker-safe `[P2-1]` Pre-Gate hooks on DS4.1 & GLM-5.4 layers.

    Zero-overhead & zero side-effect unless an instance explicitly opts in via
    `_xflare_pregate_experts` (DS4.1) or `_xflare_pregate_owner` (GLM-5.4).
    """
    global _PREGATE_HOOKS_INSTALLED
    if _PREGATE_HOOKS_INSTALLED:
        return
    # 1. DeepSeek-V4.1 (`PreparedLayer` + `PreparedAttention`)
    try:
        from hyperflare_recipes.recipes.deepseek41 import attention as _ds41_attn, decoder as _ds41_dec

        if not getattr(_ds41_dec.PreparedLayer, "_xflare_pregate_hooked", False):
            orig_layer_init = _ds41_dec.PreparedLayer.__init__
            orig_layer_run = _ds41_dec.PreparedLayer._run
            orig_layer_call = _ds41_dec.PreparedLayer.__call__

            def _xflare_ds41_layer_init(self, *args, **kwargs):
                orig_layer_init(self, *args, **kwargs)
                exp = getattr(self, "experts", None)
                attn = getattr(self, "attention", None)
                if isinstance(exp, PreparedHybridRoutedExperts) and attn is not None:
                    attn._xflare_pregate_experts = exp

            def _xflare_ds41_layer_run(self, *args, **kwargs):
                exp = getattr(self, "experts", None)
                attn = getattr(self, "attention", None)
                if isinstance(exp, PreparedHybridRoutedExperts) and attn is not None:
                    attn._xflare_pregate_experts = exp
                try:
                    return orig_layer_run(self, *args, **kwargs)
                finally:
                    if isinstance(exp, PreparedHybridRoutedExperts):
                        exp.maybe_join_pregate()

            def _xflare_ds41_layer_call(self, *args, **kwargs):
                exp = getattr(self, "experts", None)
                attn = getattr(self, "attention", None)
                if isinstance(exp, PreparedHybridRoutedExperts) and attn is not None:
                    attn._xflare_pregate_experts = exp
                try:
                    return orig_layer_call(self, *args, **kwargs)
                finally:
                    if isinstance(exp, PreparedHybridRoutedExperts):
                        exp.maybe_join_pregate()

            _ds41_dec.PreparedLayer.__init__ = _xflare_ds41_layer_init  # type: ignore[method-assign]
            _ds41_dec.PreparedLayer._run = _xflare_ds41_layer_run  # type: ignore[method-assign]
            _ds41_dec.PreparedLayer.__call__ = _xflare_ds41_layer_call  # type: ignore[method-assign]
            _ds41_dec.PreparedLayer._xflare_pregate_hooked = True  # type: ignore[attr-defined]

        if not getattr(_ds41_attn.PreparedAttention, "_xflare_pregate_hooked", False):
            orig_attn_run = _ds41_attn.PreparedAttention._run

            def _xflare_ds41_attn_run(self, source, metadata, selection, *args, **kwargs):
                exp = getattr(self, "_xflare_pregate_experts", None)
                if isinstance(exp, PreparedHybridRoutedExperts) and exp.pregate_eligible and not exp._pregate_in_flight:
                    enc_bases = kwargs.get("prequant_qkv_bases")
                    if enc_bases is None:
                        enc_bases = kwargs.get("qkv_encoded_bases")
                    exp.maybe_start_pregate(source, qkv_encoded_bases=enc_bases)
                return orig_attn_run(self, source, metadata, selection, *args, **kwargs)

            _ds41_attn.PreparedAttention._run = _xflare_ds41_attn_run  # type: ignore[method-assign]
            _ds41_attn.PreparedAttention._xflare_pregate_hooked = True  # type: ignore[attr-defined]
    except Exception:
        pass

    # 2. GLM-5.4 (`PreparedGlm54DecoderLayer` + `PreparedGlm54MLA`)
    try:
        from hyperflare_recipes.recipes.glm54 import decoder as _glm_dec, mla as _glm_mla

        if not getattr(_glm_dec.PreparedGlm54DecoderLayer, "_xflare_pregate_hooked", False):
            orig_glm_func = _glm_dec.PreparedGlm54DecoderLayer.functional
            orig_glm_fwd = _glm_dec.PreparedGlm54DecoderLayer.forward

            def _xflare_glm_layer_functional(self, *args, **kwargs):
                res = orig_glm_func(self, *args, **kwargs)
                if getattr(self, "is_moe", False) and getattr(self, "attention", None) is not None:
                    self.attention._xflare_pregate_owner = self
                return res

            def _xflare_glm_layer_forward(self, *args, **kwargs):
                try:
                    return orig_glm_fwd(self, *args, **kwargs)
                finally:
                    exp = getattr(getattr(self, "mlp", None), "experts", None)
                    if isinstance(exp, PreparedHybridRoutedExperts):
                        exp.maybe_join_pregate()

            _glm_dec.PreparedGlm54DecoderLayer.functional = _xflare_glm_layer_functional  # type: ignore[method-assign]
            _glm_dec.PreparedGlm54DecoderLayer.forward = _xflare_glm_layer_forward  # type: ignore[method-assign]
            _glm_dec.PreparedGlm54DecoderLayer._xflare_pregate_hooked = True  # type: ignore[attr-defined]

        if not getattr(_glm_mla.PreparedGlm54MLA, "_xflare_pregate_hooked", False):
            orig_mla_call = _glm_mla.PreparedGlm54MLA.__call__

            def _xflare_glm_mla_call(self, source, *args, **kwargs):
                owner = getattr(self, "_xflare_pregate_owner", None)
                if owner is not None:
                    exp = getattr(getattr(owner, "mlp", None), "experts", None)
                    if isinstance(exp, PreparedHybridRoutedExperts) and exp.pregate_eligible and not exp._pregate_in_flight:
                        exp.maybe_start_pregate(source)
                return orig_mla_call(self, source, *args, **kwargs)

            _glm_mla.PreparedGlm54MLA.__call__ = _xflare_glm_mla_call  # type: ignore[method-assign]
            _glm_mla.PreparedGlm54MLA._xflare_pregate_hooked = True  # type: ignore[attr-defined]
    except Exception:
        pass

    _PREGATE_HOOKS_INSTALLED = True


_install_b12x_sm110_split_lagged_fix()
_install_side_stream_compile_guard()
install_pregate_hooks()
