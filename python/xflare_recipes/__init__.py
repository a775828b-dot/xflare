# SPDX-License-Identifier: Apache-2.0
"""XFlare model-agnostic Ignition recipe extensions for single-GPU SM120 Hybrid CPU/GPU MoE."""

from .hybrid_moe import (
    HybridLayerExperts,
    HybridMoeConfig,
    HybridMoeRuntime,
    PreparedHybridRoutedExperts,
    install_prepared_routed_experts_hook,
)

__all__ = [
    "HybridLayerExperts",
    "HybridMoeConfig",
    "HybridMoeRuntime",
    "PreparedHybridRoutedExperts",
    "install_prepared_routed_experts_hook",
]
