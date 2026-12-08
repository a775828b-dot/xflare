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
from typing import Any, ClassVar

import torch
from b12x.preparation import PreparationSession

from hyperflare_recipes.components.moe import PreparedRoutedExperts
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.rebuild_manifest import weight_container
from ignition.preparation.tensor_metadata import record_numeric_tensor

from .common import (
    EXPERT_FMT_B12X_MXFP4,
    EXPERT_FMT_ROW_MXFP8,
    EXPERT_FMT_ROW_NVFP4,
)
from .ops import ensure_custom_ops_registered

# Register `torch.ops.xflare.*` schemas + FakeTensor metas at import time so
# Ignition's `compile_workers` subprocesses always see the custom ops cleanly
# (without loading the CUDA `.so` prematurely before `with ModuleImages():`).
ensure_custom_ops_registered()


# Default Node-0 Mapped-Host mailbox size: 8 MiB (4 THP pages on Node 0; ABI v3 supports up to
# 256 tokens x 5120 BF16 input/output + 1536 CpuRoutes -> 4x fewer cold prefill reads!).
DEFAULT_MAILBOX_BYTES = 8 * 1024 * 1024
MAX_SINGLE_SHOT_TOKENS = 256
STAGE_TILE_EXPERTS = 32
STAGE_PREFILL_MIN_TOKENS = 2048
DECODE_TIMEOUT_NS = 50_000_000      # 50 ms hardware %globaltimer guard
PREFILL_TIMEOUT_NS = 4_000_000_000  # 4 s per prefill chunk/tile guard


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
    max_moe_chunk_tokens: int = 16384  # Max tokens per sub-call inside Stage-DMA prefill (`16384` b12x, `4096` SiTU)
    layer_formats: tuple[int, ...] = ()  # Per-layer format code (`0`=b12x_mxfp4, `1`=row_nvfp4, `2`=row_mxfp8)
    dynamic_hot_swap: bool = False  # Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swap
    cpushare_prefill: bool = False  # v2.3 zero-VRAM cooperative Prefill CPU-Share (offload last 2 cold tiles)

    def resolved_stage_layer_end(self) -> int:
        return self.num_layers if self.stage_layer_end is None else int(self.stage_layer_end)

    def format_for_layer(self, layer: int) -> int:
        if 0 <= layer < len(self.layer_formats):
            return int(self.layer_formats[layer])
        return EXPERT_FMT_B12X_MXFP4


class HybridMoeRuntime:
    """Owns the Node-0 Mapped-Host mailbox, optional Phase 3 staging slab, and per-layer lookup tables."""

    def __init__(self, config: HybridMoeConfig, *, device: torch.device, core_storage: Any) -> None:
        self.config = config
        self.device = device
        self.mailbox = core_storage.host_allocate("xflare_mailbox", (config.mailbox_bytes,), torch.uint8)
        # Persistent GPU-side monotonic sequence state: [0]=monotonic seq, [1]=active seq (0=skip)
        seq_init = torch.zeros((2,), dtype=torch.int64, device=device)
        self.dev_seq_state = persistent_copy(seq_init)
        record_numeric_tensor(self.dev_seq_state)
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
        self.stage_experts_by_fmt: dict[int, tuple[Any, Any]] = {}
        self.stage_tensors_v9_by_fmt: dict[
            int,
            tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]],
        ] = {}
        self.suppress_stage: bool = False
        self.skip_prepare: bool = False
        self._sentinel_u8: torch.Tensor | None = None
        self._sentinel_f32: torch.Tensor | None = None
        self._sentinel_i32_1d: torch.Tensor | None = None
        # Shared preparation-only example buffers keyed by shape to avoid 40x VRAM duplication!
        self._example_routes: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        self._example_mxfp8: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
        # Share stateless `stage_moe_pair` (m0, m1) across ALL encoder layers & ALL capacities sharing
        # the same `moe_chunk_tokens` (`stage_experts_pair[0/1]` are identical GPU weight tensors across layers!)
        # -> cuts 360 duplicate PreparedRoutedExperts down to ~8, saving >1 GiB VRAM & 2x compile time!
        self._shared_stage_moe_pairs: dict[tuple[Any, ...], tuple[Any, Any]] = {}
        self._shared_situ_stage_pairs: dict[tuple[Any, ...], tuple[Any, Any]] = {}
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
                self.layer_hot_tensors[layer] = (
                    hot_weights.w1_fp4,
                    hot_weights.w1_blockscale,
                    hot_weights.w2_fp4,
                    hot_weights.w2_blockscale,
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

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return ()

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
    def has_csf_blocks(self) -> bool:
        return False


class PreparedHybridRoutedExperts:
    """Prepared hybrid CPU/GPU routed experts executing GPU-hot slots in-place via b12x."""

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
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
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
            routing=routing,
            router=router,
            route_output=route_output,
            activation_mode=activation_mode,
            a_scales=a_scales,
            reserve_sms=reserve_sms,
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
        routing: Any = None,
        router: Any = None,
        route_output: Any = None,
        activation_mode: Any = None,
        a_scales: Any = None,
        reserve_sms: int = 0,
    ) -> None:
        self.layer = layer_experts.layer
        self.hot_slot_map = layer_experts.hot_slot_map
        self.hot_slots = layer_experts.hot_slots
        self.num_total_experts = layer_experts.num_total_experts
        self.runtime = layer_experts.runtime
        self.mailbox_view = layer_experts.runtime.mailbox.device_view
        self.dev_seq_state = layer_experts.runtime.dev_seq_state
        self.host_mode = layer_experts.runtime.config.host_mode
        self.hot_tensors = layer_experts.runtime.layer_hot_tensors.get(self.layer)
        self.tile_2d = layer_experts.runtime.layer_tile_2d.get(self.layer)
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        self.reduces_into_shared = False
        self.scale_plan = None
        self._is_noop = False
        if getattr(layer_experts.runtime, "skip_prepare", False):
            self._is_noop = True
            self.hot = None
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

        # Wrap ONE unmodified b12x PreparedRoutedExperts bound directly to this layer's S hot slots!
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
            a4_prefill=a4_prefill,
            activation_mode=activation_mode,
            a_scales=ex_moe_scales,
            reserve_sms=reserve_sms,
        )
        self.plan = self.hot.plan

        # Phase 3 / 3.6: For large prefill (T >= stage_min_tokens), bind shared S_stage=16 b12x runner(s)!
        self.stage_moe: PreparedRoutedExperts | None = None
        self.stage_moe_pair: tuple[PreparedRoutedExperts, PreparedRoutedExperts] | None = None
        self.stage_slab_view: torch.Tensor | None = None
        self.stage_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.tile_eids: list[torch.Tensor] = []
        self.tile_maps: list[torch.Tensor] = []
        self.next_layer_tile0: torch.Tensor | None = None
        self.next_layer_flag: int = 0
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
            )
            cached_pair = self.runtime._shared_stage_moe_pairs.get(stage_key)
            if cached_pair is None:
                m0 = PreparedRoutedExperts(
                    ex_moe_src, self.runtime.stage_experts_pair[0], ex_ids, ex_weights, ex_out,
                    session=session, name=f"xflare.stage0.t{self.moe_chunk_tokens}", workspace=workspace, router_plan=None,
                    a4_prefill=a4_prefill, activation_mode=activation_mode, a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                )
                m1 = PreparedRoutedExperts(
                    ex_moe_src, self.runtime.stage_experts_pair[1], ex_ids, ex_weights, ex_out,
                    session=session, name=f"xflare.stage1.t{self.moe_chunk_tokens}", workspace=workspace, router_plan=None,
                    a4_prefill=a4_prefill, activation_mode=activation_mode, a_scales=ex_moe_scales, reserve_sms=reserve_sms,
                )
                cached_pair = (m0, m1)
                self.runtime._shared_stage_moe_pairs[stage_key] = cached_pair
            self.stage_moe_pair = cached_pair
            self.stage_tensors_pair = self.runtime.stage_tensors_pair
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
            # Cross-layer L+1 Tile 0 (and final stage layer -> L0 chunk wrap-around) lookahead -> 99.9%+ hit rate!
            if (self.layer + 1) < stage_end and (self.layer + 1) in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[self.layer + 1]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 2
            elif (self.layer + 1) == stage_end and 0 in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[0]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 3
        elif (
            not self.runtime.suppress_stage
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts is not None
            and self.runtime.stage_slab is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
        ):
            # Reuse `output` and shared `(ex_ids, ex_weights)` — `functional()` only reads layout metadata!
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
                a4_prefill=a4_prefill,
                activation_mode=activation_mode,
                a_scales=a_scales,
                reserve_sms=reserve_sms,
            )
            self.stage_slab_view = self.runtime.stage_slab.device_view
            self.stage_tensors = self.runtime.stage_tensors
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]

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
        if self.stage_moe is not None:
            ok = ok and bool(getattr(self.stage_moe, "accepts_prequant_mxfp8", False))
        return ok

    def functional(self, *, session: PreparationSession):
        if self._is_noop:
            return self
        self.hot.functional(session=session)
        if self.stage_moe_pair is not None:
            m0, m1 = self.stage_moe_pair
            if not getattr(m0, "_xflare_functionalized", False):
                m0.functional(session=session)
                m0._xflare_functionalized = True
            if not getattr(m1, "_xflare_functionalized", False):
                m1.functional(session=session)
                m1._xflare_functionalized = True
        if self.stage_moe is not None:
            self.stage_moe.functional(session=session)
        self.runtime.release_examples()
        return self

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
        accumulate_into_chunks: bool = False,
        shared_scratch_buf: torch.Tensor | None = None,
        stage_tmp_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del router_logits, selected_logits, image_mask, num_valid_tokens
        if self.host_mode == "mailbox" and self.tokens <= MAX_SINGLE_SHOT_TOKENS:
            # Concurrent GPU-hot + CPU-miss execution (T <= 64: decode & speculative verification):
            # 1. Dispatch partitions hot vs miss, sends misses + BF16 activations to Node-0 mailbox, rings doorbell.
            local_ids = torch.empty_like(ids, dtype=torch.int32)
            local_weights = torch.empty_like(weights, dtype=torch.float32)
            if self.hot_tensors is not None:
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
            # 3. Wait for CPU completion (with hardware %globaltimer timeout guard) & fuse out += cpu_out!
            timeout_ns = DECODE_TIMEOUT_NS if self.tokens <= 32 else PREFILL_TIMEOUT_NS
            torch.ops.xflare.hybrid_moe_combine(
                self.mailbox_view,
                self.dev_seq_state,
                out,
                timeout_ns,
            )
            return out

        # Phase 3.6 ABI v6 + v2.3 ABI v7: Direct Hardware Copy Engine double-buffered DMA overlapped
        # 100% with b12x stage_moe + bit-exact `hybrid_sparse_add` + optional Cooperative Prefill CPU-Share!
        if self.stage_moe_pair is not None and self.stage_tensors_pair is not None:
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
            use_cpushare_mxfp8 = (
                bool(getattr(self.runtime.config, "cpushare_prefill", False))
                and self.moe_split >= 2
                and self.moe_split <= 4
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
                and bool(getattr(self.runtime.config, "cpushare_prefill", False))
                and self.moe_split >= 2
                and self.moe_split <= 4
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

            if num_gpu_tiles > 0:
                if num_gpu_tiles > 1:
                    nxt0, hn0 = self.tile_eids[1], 1
                elif self.next_layer_tile0 is not None:
                    nxt0, hn0 = self.next_layer_tile0, self.next_layer_flag
                else:
                    nxt0, hn0 = self.tile_eids[0], 0
                torch.ops.xflare.hybrid_stage_dma_request(
                    self.mailbox_view, self.dev_seq_state,
                    self.tile_eids[0], nxt0,
                    s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                    hn0, self.layer, 0,
                )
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
                buf_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_gpu_tiles:
                    if t + 2 < num_gpu_tiles:
                        nxt, hn = self.tile_eids[t + 2], 1
                    elif self.next_layer_tile0 is not None:
                        nxt, hn = self.next_layer_tile0, self.next_layer_flag
                    else:
                        nxt, hn = self.tile_eids[t + 1], 0
                    torch.ops.xflare.hybrid_stage_dma_request(
                        self.mailbox_view, self.dev_seq_state,
                        self.tile_eids[t + 1], nxt,
                        s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                        hn, self.layer, (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                if direct_ok and shared_scratch is not None and stage_out_tmp is not None:
                    from b12x.moe.fused_moe import prepared_moe_mxfp8_out, prepared_moe_out

                    H = self.moe_chunk_tokens
                    sm = self.stage_moe_pair[buf_id]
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
                    stage_out = self.stage_moe_pair[buf_id](
                        a_fp8 if use_mxfp8 else source, stage_ids, stage_weights,
                        prequant_a_values=prequant_a_values, prequant_a_scales=prequant_a_scales,
                        a_scales=a_sc if use_mxfp8 else a_scales,
                    )
                    torch.ops.xflare.hybrid_sparse_add(out, stage_out, stage_ids)
                    del stage_out
                else:
                    H = self.moe_chunk_tokens
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        so = self.stage_moe_pair[buf_id](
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
            if use_cpushare:
                o0 = out_chunks[0]
                o1 = out_chunks[1] if len(out_chunks) > 1 else o0
                o2 = out_chunks[2] if len(out_chunks) > 2 else o0
                o3 = out_chunks[3] if len(out_chunks) > 3 else o0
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
                        self.moe_chunk_tokens,
                        self.layer,
                        PREFILL_TIMEOUT_NS,
                    )
            if use_mxfp8 and not external_mxfp8:
                del a_fp8, a_sc
            if owned_scratch:
                del shared_scratch
            if owned_tmp:
                del stage_out_tmp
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
            return out

        # Remap global expert IDs [0..E-1] (or -1 for padded rows) to GPU-hot slot [0..S-1].
        # Misses map to slot -1 with weight 0.0 so b12x skips them cleanly.
        if self.host_mode == "mailbox" and self.hot_tensors is not None:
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
            # Large prefill (T > 64): single static CUDA Graph kernel loops 64-token chunks over CPU misses.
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
        return out


_HOOK_INSTALLED = False
_SITU_HOOK_INSTALLED = False

import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice as _tl_libdevice
from hyperflare_recipes.components.four_six_quantization import _quantize_block as _4o6_quantize_block


@triton.jit
def _activate_and_quantize_sparse(
    Pair,
    Weights,
    Ids,
    Q,
    S,
    Outer,
    I: tl.constexpr,
    E: tl.constexpr,
    FP4: tl.constexpr,
    B: tl.constexpr,
):
    route = tl.program_id(0).to(tl.int64)
    eid = tl.load(Ids + route)
    if (eid >= 0) & (eid < E):
        cols = tl.arange(0, B)
        live = cols < I
        gate = tl.load(Pair + route * (2 * I) + 2 * cols, live, 0).to(tl.float32)
        up = tl.load(Pair + route * (2 * I) + 2 * cols + 1, live, 0).to(tl.float32)
        sigmoid = tl.inline_asm_elementwise(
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
        val_bf16 = ((gate * sigmoid) * up * tl.load(Weights + route)).to(tl.bfloat16)
        x = tl.where(live, val_bf16.to(tl.float32), 0.0)
        if FP4:
            amax = tl.max(tl.abs(x), 0)
            encode = tl.minimum(tl.div_rn(1536.0, amax), 3.4028234663852886e38)
            outer = amax * (1.0 / 1536.0)
            q, s = _4o6_quantize_block(x, encode, tl.div_rn(1.0, encode), outer, B)
            tl.store(Q + route * (I // 2) + tl.arange(0, B // 2), q, tl.arange(0, B // 2) < I // 2)
            tl.store(S + route * (I // 16) + tl.arange(0, B // 16), s, tl.arange(0, B // 16) < I // 16)
        else:
            x = tl.reshape(x, (B // 32, 32))
            raw = tl.max(tl.abs(x), 1) * (1.0 / 448.0)
            minimum = tl.full((), 2.0**-127, tl.float32)
            exponent = ((raw.to(tl.int32, bitcast=True) + 0x007FFFFF) & 0x7F800000) >> 23
            exponent = tl.where(raw <= minimum, 0, tl.minimum(exponent, 254))
            scale = tl.maximum((exponent << 23).to(tl.float32, bitcast=True), minimum)
            inverse = tl.where(exponent == 0, 2.0**127, _tl_libdevice.rcp_rn(scale))
            q = tl.minimum(tl.maximum(x * inverse[:, None], -448.0), 448.0).to(tl.float8e4nv)
            tl.store(Q + route * I + cols, tl.reshape(q, (B,)), live)
            groups = tl.arange(0, B // 32)
            tl.store(S + route * (I // 32) + groups, exponent, groups < I // 32)
            outer = 1.0
        tl.store(Outer + route, amax if FP4 else outer)
    else:
        if route == 0:
            tl.store(Outer, 0.0)


@triton.jit
def _reduce_valid_routes_f32(
    Out_bf16,
    Ids,
    Acc_f32,
    TopK: tl.constexpr,
    E: tl.constexpr,
    H: tl.constexpr,
    BH: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1)
    cols = col_blk * BH + tl.arange(0, BH)
    mask_c = cols < H
    acc = tl.zeros((BH,), dtype=tl.float32)
    any_hit = tl.full((), 0, tl.int32)
    base_r = tok * TopK
    for k in tl.static_range(0, TopK):
        eid = tl.load(Ids + base_r + k)
        hit = (eid >= 0) & (eid < E)
        any_hit = any_hit | tl.where(hit, 1, 0)
        if hit:
            acc += tl.load(Out_bf16 + (base_r + k) * H + cols, mask_c, 0.0).to(tl.float32)
    if any_hit != 0:
        prev = tl.load(Acc_f32 + tok * H + cols, mask_c, 0.0)
        tl.store(Acc_f32 + tok * H + cols, prev + acc, mask_c)


def _get_situ_triton_kernels() -> tuple[Any, ...]:
    return (_activate_and_quantize_sparse, _reduce_valid_routes_f32)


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
    """Sparse Stage-DMA tile runner for `MiniExperts` (`SiTU` NVFP4/MXFP8, 100% bit-exact with `PreparedSiTUExperts`):
    - Reuses pre-quantized `(q1, s1, outer1)` across `hot` and all `11` Stage-DMA tiles.
    - Fuses `_activate` + `second_quant` in registers and skips unmapped (`ids < 0`) routes (`~92%` of blocks!).
    - Accumulates only valid routes directly into a shared `[T, H]` FP32 buffer (`66x` less GDDR7 traffic, `-1.5 GiB` pool VRAM).
    """

    def __init__(self, weights: Any, *, tokens: int, top_k: int) -> None:
        from torch.fx.experimental.proxy_tensor import get_proxy_mode
        import triton
        from triton.runtime.jit import MockTensor
        from hyperflare_recipes.components.situ_experts import (
            _clear as _situ_clear,
            _gemm as _situ_gemm,
            _gemm_tile as _situ_gemm_tile,
            _pack as _situ_pack,
            _tasks as _situ_tasks,
        )
        from ignition.preparation.triton import launch_triton, prepare_triton

        self.weights = weights
        self.tokens = int(tokens)
        self.top_k = int(top_k)
        self.hidden = int(weights.w2.shape[1])
        self.intermediate = int(weights.w13.shape[1] // 2)
        self.experts = int(weights.w2.shape[0])
        self.rows = self.tokens * self.top_k
        self.bm, self.bn, self.bk, self.num_warps = _situ_gemm_tile(self.tokens, weights.nvfp4)
        self.tasks = triton.cdiv(self.rows, self.bm) + self.experts
        self._triton = triton
        self._clear = _situ_clear
        self._pack = _situ_pack
        self._tasks = _situ_tasks
        self._gemm = _situ_gemm
        self._act_quant, self._reduce_f32 = _get_situ_triton_kernels()
        self._get_proxy_mode = get_proxy_mode
        self._prepare_triton = prepare_triton
        self._launch_triton = launch_triton
        self.programs: dict[str, Any] = {}
        mock = lambda dtype: MockTensor(dtype, (1,))
        fp4 = bool(weights.nvfp4)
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
        q_dt = torch.uint8 if fp4 else torch.float8_e4m3fn
        s_dt = torch.float8_e4m3fn if fp4 else torch.uint8

        def empty(shape: tuple[int, ...], dtype: torch.dtype) -> Any:
            return mock(dtype) if mock is not None else torch.empty(shape, dtype=dtype, device=q1.device)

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

        pair_out = empty((r, 2 * i), torch.bfloat16)
        self._call(
            "first_gemm",
            self._gemm,
            (q1, s1, outer1, w.w13, w.s13, w.g13, rows, counts, te, tb, pair_out),
            (self.tasks, triton.cdiv(2 * i, self.bn)),
            K=h,
            N=2 * i,
            TopK=self.top_k,
            Capacity=r,
            FIRST=True,
            FP4=fp4,
            E=E,
            BM=self.bm,
            BN=self.bn,
            BK=self.bk,
            num_warps=self.num_warps,
            enable_fp_fusion=False,
        )

        q2 = empty((r, i // 2 if fp4 else i), q_dt)
        s2 = empty((r, i // (16 if fp4 else 32)), s_dt)
        outer2 = empty((r,), torch.float32)
        self._call(
            "act_quant_sparse",
            self._act_quant,
            (pair_out, weights, ids, q2, s2, outer2),
            (r,),
            I=i,
            E=E,
            FP4=fp4,
            B=triton.next_power_of_2(i),
            num_warps=8,
            enable_fp_fusion=False,
        )
        del pair_out

        out_bf16 = empty((r, h), torch.bfloat16)
        self._call(
            "second_gemm",
            self._gemm,
            (q2, s2, outer2, w.w2, w.s2, w.g2, rows, counts, te, tb, out_bf16),
            (self.tasks, triton.cdiv(h, self.bn)),
            K=i,
            N=h,
            TopK=self.top_k,
            Capacity=r,
            FIRST=False,
            FP4=fp4,
            E=E,
            BM=self.bm,
            BN=self.bn,
            BK=self.bk,
            num_warps=self.num_warps,
            enable_fp_fusion=False,
        )
        del q2, s2, outer2, counts, rows, valid, te, tb

        self._call(
            "reduce_sparse",
            self._reduce_f32,
            (out_bf16, ids, acc_f32),
            (self.tokens, triton.cdiv(h, 256)),
            TopK=self.top_k,
            E=E,
            H=h,
            BH=256,
        )
        del out_bf16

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
    """Prepared hybrid CPU/GPU SiTU routed experts (`MiniExperts` NVFP4 & MXFP8 via ABI v9).

    Supports:
    - `hot_slots == 0`: 100% CPU (+ 4x9100 PRO `io_uring` cold tail) execution for zero-GPU-expert verification.
    - `hot_slots > 0`, `tokens <= 256`: concurrent GPU `PreparedSiTUExperts` + 8-NUMA CPU (`hybrid_moe_dispatch_v9`)
      with bidirectional 6-plane dynamic hot-slot swapping.
    - `tokens >= stage_min_tokens`: 60+ GB/s Hardware Copy Engine double-buffered 6-plane Stage-DMA v9
      (`hybrid_stage_dma_request_v9`) with single-pass `FastFirstQuantSiTU` + `FastTileSiTUExperts` sparse FP32 accumulation.
    """

    def __init__(self, layer_experts: HybridLayerExperts, *, tokens: int, top_k: int) -> None:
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

        use_stage = (
            not self.runtime.suppress_stage
            and self.layer < stage_end
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.expert_format in self.runtime.stage_experts_by_fmt
            and self.expert_format in self.runtime.stage_tensors_v9_by_fmt
            and self.tokens >= self.runtime.config.stage_min_tokens
        )

        self.hot = None
        self.hot_fast: FastTileSiTUExperts | None = None
        self.first_quant: FastFirstQuantSiTU | None = None
        if self.hot_slots > 0 and layer_experts.hot_weights is not None:
            if use_stage:
                self.hot_fast = FastTileSiTUExperts(
                    layer_experts.hot_weights,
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
        self.tile_eids: list[torch.Tensor] = []
        self.tile_maps: list[torch.Tensor] = []
        self.next_layer_tile0: torch.Tensor | None = None
        self.next_layer_flag: int = 0
        if use_stage:
            stage_pair_weights = self.runtime.stage_experts_by_fmt[self.expert_format]
            is_nvfp4 = bool(stage_pair_weights[0].nvfp4)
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
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
            if (self.layer + 1) < stage_end and (self.layer + 1) in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[self.layer + 1]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 2
            elif (self.layer + 1) == stage_end and 0 in self.runtime.layer_tile_eids:
                nxt_tiles = self.runtime.layer_tile_eids[0]
                if nxt_tiles:
                    self.next_layer_tile0 = nxt_tiles[0]
                    self.next_layer_flag = 3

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
    ) -> torch.Tensor:
        ids_i32 = ids.to(torch.int32)
        w_f32 = weights.to(torch.float32)

        # 1. Decode & Speculative Verification (`T <= 256`): concurrent GPU hot + 8-NUMA CPU (+ NVMe cold tail)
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

        # 2. Large Prefill (`T >= stage_min_tokens`): ABI v9 6-plane Hardware Copy Engine double-buffered Stage-DMA!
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
                self.hot_slots,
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
