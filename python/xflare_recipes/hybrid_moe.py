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
DECODE_TIMEOUT_NS = 50_000_000      # 50 ms hardware %globaltimer guard
PREFILL_TIMEOUT_NS = 4_000_000_000  # 4 s per 256-tok prefill chunk guard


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


class HybridMoeRuntime:
    """Owns the Node-0 Mapped-Host mailbox and per-layer GPU hot-slot lookup tables."""

    def __init__(self, config: HybridMoeConfig, *, device: torch.device, core_storage: Any) -> None:
        self.config = config
        self.device = device
        self.mailbox = core_storage.host_allocate("xflare_mailbox", (config.mailbox_bytes,), torch.uint8)
        # Persistent GPU-side monotonic sequence state: [0]=monotonic seq, [1]=active seq (0=skip)
        seq_init = torch.zeros((2,), dtype=torch.int64, device=device)
        self.dev_seq_state = persistent_copy(seq_init)
        record_numeric_tensor(self.dev_seq_state)
        self.layer_maps: dict[int, torch.Tensor] = {}
        if config.host_mode == "mailbox":
            # Load SM120 CUDA custom ops INSIDE `with ModuleImages():` so CUPTI records their cubins!
            from xflare_recipes.ops import load_hybrid_ops

            load_hybrid_ops()

    def register_layer_map(self, layer: int, hot_expert_ids: list[int]) -> torch.Tensor:
        slot_map = torch.full((self.config.num_experts,), -1, dtype=torch.int32, device=self.device)
        for slot, eid in enumerate(hot_expert_ids):
            if 0 <= eid < self.config.num_experts:
                slot_map[eid] = slot
        persisted = persistent_copy(slot_map)
        record_numeric_tensor(persisted)
        self.layer_maps[layer] = persisted
        return persisted

    def register_buffers(self, buffers: dict[str, torch.Tensor]) -> None:
        buffers["xflare_mailbox"] = self.mailbox.device_view

    def zero_ranges(self) -> tuple[tuple[int, int], ...]:
        return ()

    def close(self) -> None:
        pass


@weight_container(("hot_weights", "hot_slot_map"))
@dataclass(frozen=True)
class HybridLayerExperts:
    """Drop-in replacement for full `PackedExperts` carrying only `S` GPU-hot slots per layer."""

    layer: int
    hot_weights: Any
    hot_slot_map: torch.Tensor
    num_total_experts: int
    hot_slots: int
    runtime: HybridMoeRuntime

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
        self.tokens = int(source.shape[0])
        self.top_k = int(ids.shape[1])
        self.reduces_into_shared = False
        self.scale_plan = None

        self._example_local_ids = torch.zeros((self.tokens, self.top_k), dtype=torch.int32, device=source.device)
        self._example_local_weights = torch.full(
            (self.tokens, self.top_k), 1.0 / self.top_k, dtype=torch.float32, device=source.device
        )

        # Wrap ONE unmodified b12x PreparedRoutedExperts bound directly to this layer's S hot slots!
        self.hot = PreparedRoutedExperts(
            source,
            layer_experts.hot_weights,
            self._example_local_ids,
            self._example_local_weights,
            output,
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

    @property
    def binding(self):
        return getattr(self.hot, "binding", None)

    @property
    def accepts_prequant_mxfp8(self) -> bool:
        return bool(getattr(self.hot, "accepts_prequant_mxfp8", False))

    def functional(self, *, session: PreparationSession):
        self.hot.functional(session=session)
        self._example_local_ids = None
        self._example_local_weights = None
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

        # Remap global expert IDs [0..E-1] (or -1 for padded rows) to GPU-hot slot [0..S-1].
        # Misses map to slot -1 with weight 0.0 so b12x skips them cleanly.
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
