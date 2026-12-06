# SPDX-License-Identifier: Apache-2.0
"""XFlare model-agnostic Ignition recipe extensions for single-GPU SM120 Hybrid CPU/GPU MoE."""

__version__ = "0.1.0"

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
