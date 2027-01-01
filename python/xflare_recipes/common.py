# SPDX-License-Identifier: Apache-2.0
"""Model-agnostic recipe utilities for XFlare Hybrid CPU/GPU MoE export.

Provides:
- Canonical per-layer expert format constants matching `crates/xflare-cpu` & ABI v9 (`0/1/2`).
- `load_hot_expert_profile(...)`: loads `.safetensors` knapsack or `.json` routing frequency profiles.
- `write_hot_init_manifest(...)`: writes `<core_dir>/xflare_hot_init.json` for VRAM-exclusive `xflare-serve`.
- `SelectiveExpertLoaderMixin`: filters checkpoint `_selected_names()` for both per-expert split
  (`layers.<L>.ffn.experts.<E>.*`) and per-layer fused (`...layers.<L>.mlp.experts.*`) MoE checkpoints.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

EXPERT_FMT_B12X_MXFP4 = 0
EXPERT_FMT_ROW_NVFP4 = 1
EXPERT_FMT_ROW_MXFP8 = 2
EXPERT_FMT_B12X_NVFP4 = 3

EXPERT_FMT_CODE_BY_NAME: dict[str, int] = {
    "mxfp4": EXPERT_FMT_B12X_MXFP4,
    "b12x_mxfp4": EXPERT_FMT_B12X_MXFP4,
    "nvfp4": EXPERT_FMT_ROW_NVFP4,
    "mxfp8": EXPERT_FMT_ROW_MXFP8,
    "b12x_nvfp4": EXPERT_FMT_B12X_NVFP4,
}


def load_hot_expert_profile(
    profile_path: Path | str | None,
    *,
    num_layers: int,
    num_experts: int,
    hot_slots: int,
    weighted_knapsack: bool = False,
) -> list[list[int]]:
    """Load per-layer hot expert rankings from `.safetensors` (`knapsack.priority_order` +
    optional `knapsack.layer_weights`) or `.json` (`xtier-seed.json`), or fall back to `[0..S-1]`."""
    clamped_slots = max(0, min(hot_slots, num_experts))
    default_ids = list(range(clamped_slots))
    if clamped_slots == 0:
        return [[] for _ in range(num_layers)]
    if profile_path is None or not Path(profile_path).is_file():
        return [list(default_ids) for _ in range(num_layers)]
    p = Path(profile_path)
    if p.suffix == ".safetensors":
        from safetensors.torch import load_file

        raw = load_file(str(p))
        po = raw["knapsack.priority_order"].to(torch.int64).tolist()
        alloc = [clamped_slots] * num_layers
        if weighted_knapsack and "knapsack.layer_weights" in raw:
            lw = raw["knapsack.layer_weights"].float().tolist()[:num_layers]
            if len(lw) < num_layers:
                lw.extend([1.0] * (num_layers - len(lw)))
            total_w = sum(lw)
            budget = clamped_slots * num_layers
            min_slots = min(8, num_experts)
            # Clamp per layer into [min_slots, num_experts] so b12x route_topk always fits cleanly
            if total_w > 0:
                alloc = [
                    max(min_slots, min(num_experts, int(round(w / total_w * budget))))
                    for w in lw
                ]
            else:
                alloc = [max(min_slots, min(num_experts, clamped_slots))] * num_layers
            diff = budget - sum(alloc)
            order = sorted(range(num_layers), key=lambda i: lw[i], reverse=(diff > 0))
            while diff != 0:
                moved = False
                step = 1 if diff > 0 else -1
                for idx in order:
                    if diff == 0:
                        break
                    nxt = alloc[idx] + step
                    if min_slots <= nxt <= num_experts:
                        alloc[idx] = nxt
                        diff -= step
                        moved = True
                if not moved:
                    break
        return [[int(x) for x in po[l][: alloc[l]]] for l in range(num_layers)]

    raw = json.loads(p.read_text())
    # Native `xtier-seed.json` format: {"layer_ids": [...], "counts": [[384], ...]}
    if isinstance(raw, dict) and "layer_ids" in raw and "counts" in raw:
        lids = raw["layer_ids"]
        cnts = raw["counts"]
        lmap = {int(lid): idx for idx, lid in enumerate(lids)}
        out = []
        for l in range(num_layers):
            if l in lmap:
                row = cnts[lmap[l]]
                # Python's Timsort is stable: sorting ascending range(E) by `row[e]` with `reverse=True`
                # breaks ties deterministically by ascending `e` (`(count, -eid)` descending), matching Rust!
                ranked = sorted(range(len(row)), key=lambda e: row[e], reverse=True)
                out.append(ranked[:clamped_slots])
            else:
                out.append(list(default_ids))
        return out

    out = []
    # Support common seed layouts: {"layers": {"0": [...]}} or {"0": [...]} or list[list[int]]
    layers_obj = raw.get("layers", raw) if isinstance(raw, dict) else raw
    for l in range(num_layers):
        entry = None
        if isinstance(layers_obj, list) and l < len(layers_obj):
            entry = layers_obj[l]
        elif isinstance(layers_obj, dict):
            entry = layers_obj.get(str(l)) or layers_obj.get(l)
        if isinstance(entry, dict):
            entry = entry.get("order") or entry.get("hot") or entry.get("experts")
        if isinstance(entry, list) and len(entry) >= clamped_slots:
            out.append([int(x) for x in entry[:clamped_slots]])
        else:
            out.append(list(default_ids))
    return out


# Keep in sync with crates/xflare-cpu/src/mailbox.rs and
# csrc/hybrid_moe/xflare_hybrid_ops.cu, which assert the same version, struct
# size, and field offsets at compile time.
MAILBOX_ABI_VERSION = 10
MAILBOX_STRUCT_BYTES = 6_824_832


def write_hot_init_manifest(
    export_dir: Path | str,
    hot_ids_per_layer: list[list[int]],
    *,
    model_name: str = "",
    layer_formats: list[str] | None = None,
    elastic_hot_slots: int = 0,
    hot_slots: int | None = None,
    cold_rank_order: list[list[int]] | None = None,
    cpushare_prefill: bool = False,
    stage_tile_experts: int = 32,
    stage_min_tokens: int | None = None,
    recall_tier: str = "v3",
) -> Path:
    """Persist exact initial GPU hot-slot `[layer][slot]` expert IDs (and optional per-layer
    `cold_rank_order`) to `<export_dir>/xflare_hot_init.json` so `xflare-serve --vram-exclusive`
    excludes the exact same experts from Host RAM and seeds Stage-DMA tiles identically."""
    out_dir = Path(export_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "xflare_hot_init.json"
    if hot_slots is not None:
        resolved_hot_slots = max(0, int(hot_slots))
    else:
        non_empty = [len(row) for row in hot_ids_per_layer if len(row) > 0]
        resolved_hot_slots = int(round(sum(non_empty) / len(non_empty))) if non_empty else 0
    payload: dict[str, object] = {
        "num_layers": len(hot_ids_per_layer),
        "hot_slots": resolved_hot_slots,
        "elastic_hot_slots": max(0, int(elastic_hot_slots)),
        "mailbox_abi_version": MAILBOX_ABI_VERSION,
        "mailbox_struct_bytes": MAILBOX_STRUCT_BYTES,
        "cpushare_prefill": bool(cpushare_prefill),
        "stage_tile_experts": int(stage_tile_experts),
        "recall_tier": str(recall_tier).strip().lower() if recall_tier else "v3",
        "hot_eids": [[int(e) for e in row] for row in hot_ids_per_layer],
    }
    if cold_rank_order is not None:
        payload["cold_rank_order"] = [[int(e) for e in row] for row in cold_rank_order]
    if model_name:
        payload["model_name"] = model_name
    if stage_min_tokens is not None and int(stage_min_tokens) > 0:
        payload["stage_min_tokens"] = int(stage_min_tokens)
    if layer_formats is not None:
        payload["layer_formats"] = list(layer_formats)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


class SelectiveExpertLoaderMixin:
    """Mixin for Ignition checkpoint loaders filtering routed-expert and optional Vision tensors.

    Supports two routed-expert checkpoint conventions:
    1. Per-expert split layout (`split_expert_marker=".ffn.experts."`, `split_layer_prefix="layers."`,
       `split_prefix_parts=5`): keeps only `<L>.<E>` prefixes present in `hot_ids_per_layer`.
    2. Per-layer fused layout (`fused_expert_marker=".mlp.experts."`, `fused_layer_prefix="model.llm.layers."`):
       keeps fused tensors only for layers where `len(hot_ids_per_layer[L]) > 0` (so `S=0` skips reading
       the entire 350 GiB routed-expert tensor set during export!).
    """

    include_vision: bool = True
    _hot_prefix_set: set[str]
    _hot_fused_layer_prefixes: set[str]
    _vision_skip_prefixes: tuple[str, ...] = ("vision.", "aligner.", "image_")
    _split_layer_prefix: str = "layers."
    _split_expert_marker: str = ".ffn.experts."
    _split_prefix_parts: int = 5
    _fused_layer_prefix: str = "model.llm.layers."
    _fused_expert_marker: str = ".mlp.experts."

    def init_selective_expert_filter(
        self,
        hot_ids_per_layer: list[list[int]],
        *,
        include_vision: bool = True,
        vision_prefixes: tuple[str, ...] = ("vision.", "aligner.", "image_"),
        split_layer_prefix: str = "layers.",
        split_expert_marker: str = ".ffn.experts.",
        split_prefix_parts: int = 5,
        fused_layer_prefix: str = "model.llm.layers.",
        fused_expert_marker: str = ".mlp.experts.",
    ) -> None:
        self.include_vision = include_vision
        self._vision_skip_prefixes = vision_prefixes
        self._split_layer_prefix = split_layer_prefix
        self._split_expert_marker = split_expert_marker
        self._split_prefix_parts = split_prefix_parts
        self._fused_layer_prefix = fused_layer_prefix
        self._fused_expert_marker = fused_expert_marker
        self._hot_prefix_set = set()
        self._hot_fused_layer_prefixes = set()
        for layer, eids in enumerate(hot_ids_per_layer):
            if len(eids) > 0:
                self._hot_fused_layer_prefixes.add(f"{fused_layer_prefix}{layer}{fused_expert_marker}")
            for eid in eids:
                self._hot_prefix_set.add(f"{split_layer_prefix}{layer}{split_expert_marker}{eid}.")

    def filter_selected_tensor_names(self, base_names: Iterable[str]) -> set[str]:
        selected: set[str] = set()
        for name in base_names:
            if not self.include_vision and self._vision_skip_prefixes and name.startswith(self._vision_skip_prefixes):
                continue
            if self._split_expert_marker and self._split_expert_marker in name and name.startswith(self._split_layer_prefix):
                parts = name.split(".")
                if len(parts) >= self._split_prefix_parts:
                    pref = ".".join(parts[: self._split_prefix_parts]) + "."
                    if pref not in self._hot_prefix_set:
                        continue
            if self._fused_expert_marker and self._fused_expert_marker in name and name.startswith(self._fused_layer_prefix):
                # Keep fused expert tensor only if this layer retains >0 GPU hot slots (or stage buffer on L0/first fmt)
                matched = any(name.startswith(fp) for fp in self._hot_fused_layer_prefixes)
                if not matched:
                    continue
            selected.add(name)
        return selected
