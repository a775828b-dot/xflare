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

from .ops import ensure_custom_ops_registered

# Register `torch.ops.xflare.*` schemas + FakeTensor metas at import time so
# Ignition's `compile_workers` subprocesses always see the custom ops cleanly
# (without loading the CUDA `.so` prematurely before `with ModuleImages():`).
ensure_custom_ops_registered()


# Default Node-0 Mapped-Host mailbox size: 8 MiB (4 THP pages on Node 0; ABI v3 supports up to
# 256 tokens x 5120 BF16 input/output + 1536 CpuRoutes -> 4x fewer cold prefill reads!).
DEFAULT_MAILBOX_BYTES = 8 * 1024 * 1024
MAX_SINGLE_SHOT_TOKENS = 256
STAGE_TILE_EXPERTS = 16
STAGE_PREFILL_MIN_TOKENS = 6144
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
    stage_dma: bool = True  # Phase 3.6 ABI v6 direct Hardware Copy Engine DMA (Socket-0 MPOL_INTERLEAVE)
    stage_tile_experts: int = STAGE_TILE_EXPERTS
    stage_min_tokens: int = STAGE_PREFILL_MIN_TOKENS
    dynamic_hot_swap: bool = False  # Phase 3.5 zero-cost inter-step async DMA dynamic GPU hot-slot swap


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
        self.layer_tile_eids: dict[int, list[torch.Tensor]] = {}
        self.layer_tile_maps: dict[int, list[torch.Tensor]] = {}
        self.layer_tile_2d: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.stage_slab: Any = None
        self.stage_experts: Any = None
        self.stage_tensors: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        self.stage_experts_pair: tuple[Any, Any] | None = None
        self.stage_tensors_pair: tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]] | None = None
        self.suppress_stage: bool = False
        # Shared preparation-only example route buffers keyed by (tokens, top_k) to avoid 40x VRAM duplication!
        self._example_routes: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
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

    def release_examples(self) -> None:
        self._example_routes.clear()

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

    def register_layer_weights(self, layer: int, hot_weights: Any) -> None:
        """Retain canonical GPU tensor views for Phase 3.5 dynamic hot-slot DMA swapping."""
        if self.config.dynamic_hot_swap and self.config.host_mode == "mailbox":
            self.layer_hot_tensors[layer] = (
                hot_weights.w1_fp4,
                hot_weights.w1_blockscale,
                hot_weights.w2_fp4,
                hot_weights.w2_blockscale,
            )

    def register_layer_map(self, layer: int, hot_expert_ids: list[int]) -> torch.Tensor:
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
            cold_ids = [e for e in range(self.config.num_experts) if e not in hot_set]
            tile_sz = self.config.stage_tile_experts
            # Ensure at least 1 spare `-1` slot exists in the last tile when `dynamic_hot_swap=True`
            # so lock-free 3-stage swapping maintains a strict 384-expert bijection at every nanosecond!
            need_spare = 1 if self.config.dynamic_hot_swap else 0
            num_tiles = (len(cold_ids) + need_spare + tile_sz - 1) // tile_sz
            eids_2d_cpu = torch.full((num_tiles, tile_sz), -1, dtype=torch.int32)
            maps_2d_cpu = torch.full((num_tiles, self.config.num_experts), -1, dtype=torch.int32)
            for idx, ce in enumerate(cold_ids):
                t = idx // tile_sz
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

        if (
            self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and not self.runtime.suppress_stage
            and self.tokens > 16384
        ):
            # Keep every b12x MoE workspace <= 0.72 GiB (<= 16384 tokens/sub-call) while still
            # streaming each 16-expert PCIe DMA tile ONLY ONCE across all T tokens (24K..64K)!
            split = 1
            for cand in (2, 3, 4, 5, 6, 7, 8):
                if self.tokens % cand == 0 and (self.tokens // cand) <= 16384:
                    split = cand
                    break
            self.moe_split = split
        else:
            self.moe_split = 1
        self.moe_chunk_tokens = self.tokens // self.moe_split
        ex_src = source[: self.moe_chunk_tokens]
        ex_out = output[: self.moe_chunk_tokens]
        ex_ids, ex_weights = self.runtime.get_example_routes(self.moe_chunk_tokens, self.top_k)

        # Wrap ONE unmodified b12x PreparedRoutedExperts bound directly to this layer's S hot slots!
        self.hot = PreparedRoutedExperts(
            ex_src,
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
            a_scales=a_scales,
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
        if (
            not self.runtime.suppress_stage
            and self.host_mode == "mailbox"
            and self.runtime.config.stage_prefill
            and self.runtime.stage_experts_pair is not None
            and self.runtime.stage_tensors_pair is not None
            and self.tokens >= self.runtime.config.stage_min_tokens
        ):
            m0 = PreparedRoutedExperts(
                ex_src, self.runtime.stage_experts_pair[0], ex_ids, ex_weights, ex_out,
                session=session, name=f"{name}.stage0", workspace=workspace, router_plan=None,
                a4_prefill=a4_prefill, activation_mode=activation_mode, a_scales=a_scales, reserve_sms=reserve_sms,
            )
            m1 = PreparedRoutedExperts(
                ex_src, self.runtime.stage_experts_pair[1], ex_ids, ex_weights, ex_out,
                session=session, name=f"{name}.stage1", workspace=workspace, router_plan=None,
                a4_prefill=a4_prefill, activation_mode=activation_mode, a_scales=a_scales, reserve_sms=reserve_sms,
            )
            self.stage_moe_pair = (m0, m1)
            self.stage_tensors_pair = self.runtime.stage_tensors_pair
            self.tile_eids = self.runtime.layer_tile_eids[self.layer]
            self.tile_maps = self.runtime.layer_tile_maps[self.layer]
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
        return getattr(self.hot, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        ok = bool(getattr(self.hot, "accepts_prequant_mxfp8", False))
        if self.stage_moe_pair is not None:
            ok = ok and bool(getattr(self.stage_moe_pair[0], "accepts_prequant_mxfp8", False))
            ok = ok and bool(getattr(self.stage_moe_pair[1], "accepts_prequant_mxfp8", False))
        if self.stage_moe is not None:
            ok = ok and bool(getattr(self.stage_moe, "accepts_prequant_mxfp8", False))
        return ok

    def functional(self, *, session: PreparationSession):
        self.hot.functional(session=session)
        if self.stage_moe_pair is not None:
            self.stage_moe_pair[0].functional(session=session)
            self.stage_moe_pair[1].functional(session=session)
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

        # Phase 3.6 ABI v6: Direct Hardware Copy Engine double-buffered DMA overlapped 100% with b12x stage_moe!
        if self.stage_moe_pair is not None and self.stage_tensors_pair is not None:
            s0_w1, s0_s1, s0_w2, s0_s2 = self.stage_tensors_pair[0]
            s1_w1, s1_s1, s1_w2, s1_s2 = self.stage_tensors_pair[1]
            ids_i32 = ids.to(torch.int32)
            w_f32 = weights.to(torch.float32)
            num_tiles = len(self.tile_eids)
            if num_tiles > 0:
                nxt0 = self.tile_eids[1] if num_tiles > 1 else self.tile_eids[0]
                torch.ops.xflare.hybrid_stage_dma_request(
                    self.mailbox_view, self.dev_seq_state,
                    self.tile_eids[0], nxt0,
                    s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                    1 if num_tiles > 1 else 0, self.layer, 0,
                )
            local_ids = torch.empty_like(ids_i32)
            local_weights = torch.empty_like(w_f32)
            torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.hot_slot_map, local_ids, local_weights)
            if self.moe_split == 1:
                out = self.hot(
                    source, local_ids, local_weights,
                    prequant_a_values=prequant_a_values, prequant_a_scales=prequant_a_scales, a_scales=a_scales,
                )
            else:
                H = self.moe_chunk_tokens
                out = torch.empty_like(source)
                for p in range(self.moe_split):
                    p0, p1 = p * H, (p + 1) * H
                    ho = self.hot(source[p0:p1], local_ids[p0:p1], local_weights[p0:p1])
                    out[p0:p1].copy_(ho)
                    del ho
            stage_ids = torch.empty_like(ids_i32)
            stage_weights = torch.empty_like(w_f32)
            for t in range(num_tiles):
                buf_id = t & 1
                torch.ops.xflare.hybrid_stage_wait(self.mailbox_view, self.dev_seq_state, PREFILL_TIMEOUT_NS)
                if t + 1 < num_tiles:
                    nxt = self.tile_eids[t + 2] if t + 2 < num_tiles else self.tile_eids[t + 1]
                    torch.ops.xflare.hybrid_stage_dma_request(
                        self.mailbox_view, self.dev_seq_state,
                        self.tile_eids[t + 1], nxt,
                        s0_w1, s0_s1, s0_w2, s0_s2, s1_w1, s1_s1, s1_w2, s1_s2,
                        1 if t + 2 < num_tiles else 0, self.layer, (t + 1) & 1,
                    )
                torch.ops.xflare.hybrid_stage_remap(ids_i32, w_f32, self.tile_maps[t], stage_ids, stage_weights)
                if self.moe_split == 1:
                    stage_out = self.stage_moe_pair[buf_id](
                        source, stage_ids, stage_weights,
                        prequant_a_values=prequant_a_values, prequant_a_scales=prequant_a_scales, a_scales=a_scales,
                    )
                    out.add_(stage_out)
                    del stage_out
                else:
                    H = self.moe_chunk_tokens
                    for p in range(self.moe_split):
                        p0, p1 = p * H, (p + 1) * H
                        so = self.stage_moe_pair[buf_id](source[p0:p1], stage_ids[p0:p1], stage_weights[p0:p1])
                        out[p0:p1].add_(so)
                        del so
            return out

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
