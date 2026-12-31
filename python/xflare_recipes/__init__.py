# SPDX-License-Identifier: Apache-2.0
"""XFlare model-agnostic Ignition recipe extensions for single-GPU SM120 Hybrid CPU/GPU MoE."""

__version__ = "0.10.0"

from .common import (
    EXPERT_FMT_B12X_MXFP4,
    EXPERT_FMT_CODE_BY_NAME,
    EXPERT_FMT_ROW_MXFP8,
    EXPERT_FMT_ROW_NVFP4,
    SelectiveExpertLoaderMixin,
    load_hot_expert_profile,
    write_hot_init_manifest,
)
try:
    from .hybrid_moe import (
        HybridLayerExperts,
        HybridMoeConfig,
        HybridMoeRuntime,
        PreparedHybridRoutedExperts,
        PreparedHybridSiTUExperts,
        install_prepared_routed_experts_hook,
        install_prepared_situ_experts_hook,
    )
except ImportError:  # pragma: no cover - allows CPU/CI tests without torch/b12x/ignition
    pass

__all__ = [
    "EXPERT_FMT_B12X_MXFP4",
    "EXPERT_FMT_CODE_BY_NAME",
    "EXPERT_FMT_ROW_MXFP8",
    "EXPERT_FMT_ROW_NVFP4",
    "HybridLayerExperts",
    "HybridMoeConfig",
    "HybridMoeRuntime",
    "PreparedHybridRoutedExperts",
    "PreparedHybridSiTUExperts",
    "SelectiveExpertLoaderMixin",
    "install_prepared_routed_experts_hook",
    "install_prepared_situ_experts_hook",
    "load_hot_expert_profile",
    "write_hot_init_manifest",
]
