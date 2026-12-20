# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""XFlare's single-GPU SM120 path for GLM-5.3: routed experts on the CPU engine.

``prepare_rank_tp1`` keeps the upstream recipe in charge of the graph catalog and only swaps the
routed experts for ``HybridMoeRuntime``: each layer keeps ``hot_slots`` experts in VRAM and the
remaining ~364 GiB of MXFP4 experts live in the XFW1 pool that ``xflare_pack_glm`` writes and
``xflare-serve`` maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch

from .glm_moe_dsa import bootstrap as glm_bootstrap
from .glm_moe_dsa import weights as glm_weights
from .glm_moe_dsa.config import ModelConfig

from .common import EXPERT_FMT_B12X_MXFP4, EXPERT_FMT_B12X_NVFP4, write_hot_init_manifest
from .hybrid_moe import (
    HybridMoeConfig,
    HybridMoeRuntime,
    install_prepared_routed_experts_hook,
)


@dataclass(frozen=True)
class XFlareGlmTP1Config(glm_bootstrap.PreparationConfig):
    """SM120 TP1 preparation with the routed experts on the CPU engine."""

    #: Fields the shared exporter always passes (xflare's DS4.1 config also declares them).
    minimum_pages: int = 8
    kv_pages: int | None = None
    draft_checkpoint: str | None = None
    speculation_reference_graphs: bool = False
    sm103: object = None
    hot_slots: int = 8
    hot_profile_path: str | None = None
    host_mode: str = "mailbox"
    stage_prefill: bool = False
    stage_dma: bool = True
    dynamic_hot_swap: bool = False
    cpushare_prefill: bool = False
    weighted_knapsack: bool = False
    #: Accepted for the shared exporter's sake; this recipe does not implement these paths.
    layer_major_prefill: bool = False
    context_recall: bool = False
    include_vision: bool = False


def load_glm_hot_expert_profile(profile_path, *, num_layers: int, num_experts: int,
                                hot_slots: int, weighted_knapsack: bool = False,
                                first_routed_layer: int = 3,
                                include_mtp: bool = False,
                                mtp_weight: float = 2.5) -> list[list[int]]:
    """Per-layer hot expert ids from a profile, with optional greedy knapsack allocation.

    When ``include_mtp=True``, Layer 78 (the NextN/MTP routed layer at index
    ``first_routed_layer + num_layers``) is included as row ``num_layers`` in the
    returned list and participates in ``weighted_knapsack`` with call weight
    ``mtp_weight`` (since MTP runs up to 3x per decode step).
    """
    total_layers = num_layers + (1 if include_mtp else 0)
    default = list(range(min(hot_slots, num_experts)))
    if profile_path is None or not Path(profile_path).is_file():
        return [list(default) for _ in range(total_layers)]

    import json

    data = json.loads(Path(profile_path).read_text())
    ranked: list[list[int]] | None = None
    counts: list[list[float]] | None = None

    layers = data.get("layers")
    if isinstance(layers, list) and len(layers) >= first_routed_layer + total_layers:
        ranked = [
            [int(e) for e in row[:hot_slots]]
            for row in layers[first_routed_layer : first_routed_layer + total_layers]
        ]
    elif isinstance(layers, list) and len(layers) >= total_layers:
        ranked = [[int(e) for e in row[:hot_slots]] for row in layers[:total_layers]]

    if ranked is None:
        layer_ids = data.get("layer_ids")
        raw_counts = data.get("counts")
        if isinstance(layer_ids, list) and isinstance(raw_counts, list) and raw_counts:
            if layer_ids and max(int(x) for x in layer_ids) < total_layers:
                by_id = {int(layer_id): row for layer_id, row in zip(layer_ids, raw_counts)}
                rows = [by_id.get(i) for i in range(total_layers)]
            else:
                by_id = {int(layer_id): row for layer_id, row in zip(layer_ids, raw_counts)}
                rows = [by_id.get(first_routed_layer + i) for i in range(total_layers)]
            if rows and all(row is not None for row in rows):
                counts = [[float(v) for v in row[:num_experts]] for row in rows]
        elif isinstance(raw_counts, list) and len(raw_counts) >= first_routed_layer + total_layers:
            rows = raw_counts[first_routed_layer : first_routed_layer + total_layers]
            counts = [[float(v) for v in row[:num_experts]] for row in rows]

    if counts is None:
        miss_counts = data.get("miss_counts")
        if isinstance(miss_counts, list) and len(miss_counts) >= first_routed_layer + total_layers:
            rows = miss_counts[first_routed_layer : first_routed_layer + total_layers]
            counts = [[float(v) for v in row[:num_experts]] for row in rows]

    if counts is not None and weighted_knapsack:
        # b12x moe.decode enforces hot_slots >= top_k (8) on every routed layer.
        # Quantize allocations in steps of 4 so b12x coalesces layers into <= 8 distinct shapes.
        min_per_layer = 8 if hot_slots >= 8 else hot_slots
        max_per_layer = min(64, num_experts)
        step = 4 if (hot_slots - min_per_layer) >= 4 else 1
        alloc = [min_per_layer] * total_layers
        layer_weights = [1.0] * num_layers + ([float(mtp_weight)] if include_mtp else [])
        ranked_counts: list[list[tuple[float, int]]] = []
        probabilities: list[list[float]] = []
        for row in counts:
            total = max(sum(row), 1.0)
            pairs = sorted(((float(count), expert) for expert, count in enumerate(row)),
                           key=lambda item: (-item[0], item[1]))
            ranked_counts.append(pairs)
            probabilities.append([count / total for count, _ in pairs])

        remaining = (hot_slots - min_per_layer) * total_layers
        while remaining >= step:
            best_layer = -1
            best_gain = float("-inf")
            for layer in range(total_layers):
                if alloc[layer] + step > max_per_layer:
                    continue
                gain = layer_weights[layer] * sum(probabilities[layer][alloc[layer] : alloc[layer] + step]) / step
                if gain > best_gain:
                    best_gain = gain
                    best_layer = layer
            if best_layer < 0:
                break
            alloc[best_layer] += step
            remaining -= step

        main_hit = sum(sum(probabilities[l][:alloc[l]]) for l in range(num_layers)) / max(num_layers, 1) * 100.0
        mtp_str = (
            f", L78_MTP slots={alloc[-1]} (hit={sum(probabilities[-1][:alloc[-1]]) * 100.0:.1f}%)"
            if include_mtp
            else ""
        )
        print(f"[xflare-knapsack] layers={total_layers} uniq_shapes={len(set(alloc))} "
              f"slots min/avg/max={min(alloc)}/{sum(alloc) / max(total_layers, 1):.1f}/{max(alloc)}, "
              f"main GPU hit={main_hit:.1f}%{mtp_str}")
        return [[int(expert) for _, expert in ranked_counts[layer][:alloc[layer]]]
                for layer in range(total_layers)]

    if counts is not None:
        return [[int(expert) for _, expert in sorted(
            ((float(count), expert) for expert, count in enumerate(row)),
            key=lambda item: (-item[0], item[1]),
        )[:hot_slots]] for row in counts]

    if ranked is not None:
        return ranked

    return [list(default) for _ in range(total_layers)]


def load_glm_cold_rank_order(profile_path, *, num_layers: int, num_experts: int,
                             first_routed_layer: int = 3,
                             include_mtp: bool = False) -> list[list[int]] | None:
    """Full descending-frequency expert order per routed layer for Snake-Balanced GPU tiles & CPU-Share."""
    total_layers = num_layers + (1 if include_mtp else 0)
    if profile_path is None or not Path(profile_path).is_file():
        return None
    import json

    data = json.loads(Path(profile_path).read_text())
    counts: list[list[float]] | None = None
    layer_ids = data.get("layer_ids")
    raw_counts = data.get("counts")
    if isinstance(layer_ids, list) and isinstance(raw_counts, list) and raw_counts:
        by_id = {int(layer_id): row for layer_id, row in zip(layer_ids, raw_counts)}
        if max(int(x) for x in layer_ids) < total_layers:
            rows = [by_id.get(i) for i in range(total_layers)]
        else:
            rows = [by_id.get(first_routed_layer + i) for i in range(total_layers)]
        if rows and all(row is not None for row in rows):
            counts = [[float(v) for v in row[:num_experts]] for row in rows]
    elif isinstance(raw_counts, list) and len(raw_counts) >= first_routed_layer + total_layers:
        rows = raw_counts[first_routed_layer : first_routed_layer + total_layers]
        counts = [[float(v) for v in row[:num_experts]] for row in rows]
    if counts is None:
        return None
    return [
        [
            int(expert)
            for _, expert in sorted(
                ((float(count), expert) for expert, count in enumerate(row)),
                key=lambda item: (-item[0], item[1]),
            )
        ]
        for row in counts
    ]


def write_glm_hot_init_manifest(
    export_dir: Path | str,
    hot_ids_per_layer: list[list[int]],
    *,
    model_name: str = "",
    layer_formats: list[str] | None = None,
    hot_slots: int | None = None,
    cold_rank_order: list[list[int]] | None = None,
) -> Path:
    """Write `xflare_hot_init.json` for GLM-5.3 with per-layer `hot_eids` and optional `cold_rank_order`."""
    return write_hot_init_manifest(
        export_dir,
        hot_ids_per_layer,
        model_name=model_name,
        layer_formats=layer_formats,
        hot_slots=hot_slots,
        cold_rank_order=cold_rank_order,
    )


def prepare_rank_tp1(snapshot, config, *, progress=None, core_storage=None):
    """Prepare a single-GPU GLM-5.3 Core with the routed experts behind the mailbox."""
    install_prepared_routed_experts_hook()
    if core_storage is None:
        raise ValueError("XFlare TP1 preparation requires core_storage")
    if len(config.devices) != 1:
        raise ValueError(f"XFlare TP1 expects exactly 1 GPU, got {config.devices}")

    snapshot = Path(snapshot).resolve()
    device = torch.device("cuda", config.devices[0])
    torch.cuda.set_device(device)
    capacity = torch.cuda.get_device_capability(device)
    if capacity == (10, 3):
        raise ValueError("XFlare SM120 TP1 path targets SM120/SM121 (b12x), not SM103")

    # One-rank process group: the collectives (vocabulary all-gather et al.) expect one even at TP1.
    import torch.distributed as dist

    started = False
    pg_dir = None
    if not dist.is_initialized():
        import tempfile

        pg_dir = tempfile.mkdtemp(prefix="xflare-pg-glm53-")
        dist.init_process_group("gloo", init_method=f"file://{pg_dir}/store",
                                rank=0, world_size=1)
        started = True

    model = ModelConfig.load(snapshot)
    routed_layers = model.layers - model.dense_layers
    use_mtp = getattr(config, "mtp", False)
    hybrid_num_layers = model.layers + (1 if use_mtp else 0)
    fmt_code = EXPERT_FMT_B12X_NVFP4 if getattr(config, "native_nvfp4", False) else EXPERT_FMT_B12X_MXFP4
    hybrid = HybridMoeConfig(
        num_layers=hybrid_num_layers,
        num_experts=model.experts,
        hidden_size=model.hidden,
        intermediate_size=model.moe_intermediate,
        top_k=model.top_k,
        hot_slots=config.hot_slots,
        host_mode=config.host_mode,
        stage_prefill=config.stage_prefill,
        stage_dma=config.stage_dma,
        stage_layer_end=None,
        max_moe_chunk_tokens=16384,
        layer_formats=(fmt_code,) * hybrid_num_layers,
        dynamic_hot_swap=config.dynamic_hot_swap,
        cpushare_prefill=config.cpushare_prefill,
    )
    runtime = HybridMoeRuntime(hybrid, device=device, core_storage=core_storage)
    hot = load_glm_hot_expert_profile(
        config.hot_profile_path,
        num_layers=routed_layers,
        num_experts=model.experts,
        hot_slots=config.hot_slots,
        weighted_knapsack=config.weighted_knapsack,
        first_routed_layer=model.dense_layers,
        include_mtp=use_mtp,
    )
    cold_rank_order = load_glm_cold_rank_order(
        config.hot_profile_path,
        num_layers=routed_layers,
        num_experts=model.experts,
        first_routed_layer=model.dense_layers,
        include_mtp=use_mtp,
    )
    glm_weights.install_hybrid_experts(runtime, hot_ids=hot, cold_rank_order=cold_rank_order)
    from ignition.preparation.source_identity import current_source_roots, source_roots
    xflare_py_root = Path(__file__).resolve().parent
    xflare_csrc_root = Path(__file__).resolve().parents[2] / "csrc" / "hybrid_moe"
    extra_roots = list(current_source_roots())
    extra_roots.append(("xflare_recipes", xflare_py_root))
    if xflare_csrc_root.is_dir():
        extra_roots.append(("xflare_csrc", xflare_csrc_root))
    try:
        with source_roots(extra_roots):
            prepared = glm_bootstrap.prepare_rank(snapshot, config, rank=0, group=None,
                                                  progress=progress, core_storage=core_storage)
        dense_prefix = [[] for _ in range(model.dense_layers)]
        prepared.xflare_hot_ids = dense_prefix + [list(row) for row in hot]
        prepared.xflare_cold_rank_order = (
            ([[] for _ in range(model.dense_layers)] + [list(row) for row in cold_rank_order])
            if cold_rank_order is not None
            else None
        )
        return prepared
    finally:
        glm_weights.install_hybrid_experts(None, hot_ids=[], cold_rank_order=None)
        if started:
            dist.destroy_process_group()
        if pg_dir is not None:
            import shutil

            shutil.rmtree(pg_dir, ignore_errors=True)
