# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 (``glm_moe_dsa``): MLA + shared DSA indexers, 256 routed experts top-8, FP8/NVFP4.

Dense layers 0-2 are plain MLPs; layers 3-77 route 8 of 256 experts plus one shared expert
(sigmoid gate, ``noaux_tc`` correction bias, ``routed_scaling_factor`` 2.5). Layer 78 is the
single NextN layer. The recipe supports optional MTP speculation through ``RecipeParameters``.
"""

from dataclasses import dataclass

from ignition.declaration import (
    Checkpoint,
    RankCosts,
    RankUsage,
    Recipe,
    SamplingDefaults,
)
from ignition.parameters import PromptLogprobsParameters, RecipeParameters
from ignition.preparation.bootstrap import common_preparation_kwargs

from hyperflare_recipes.parameters import DraftQuantizationParameters, NativeDenseActivationsParameters

from .config import EXPECTED

#: bytes of one routed expert: three projections of [moe_intermediate, hidden] in NVFP4
#: (4 bits per weight) plus one E4M3 scale per 16-element block and a global scale.
_EXPERT_BYTES = 3 * EXPECTED["moe_intermediate_size"] * EXPECTED["hidden_size"] * 9 // 16
_ROUTED_LAYERS = EXPECTED["num_hidden_layers"] - EXPECTED["first_k_dense_replace"]
_EXPERT_POOL_BYTES = _ROUTED_LAYERS * EXPECTED["n_routed_experts"] * _EXPERT_BYTES
#: dense attention + dense MLP + shared expert + embeddings + head, all resident on the device.
_DENSE_DEVICE_BYTES = 24 << 30
_KV_ROW_ELEMENTS = EXPECTED["kv_lora_rank"] + EXPECTED["qk_rope_head_dim"]


@dataclass(frozen=True)
class GlmMoeDsaParameters(RecipeParameters):
    """Preparation parameters for GLM-5.3 checkpoints."""

    native_dense_activations: NativeDenseActivationsParameters = NativeDenseActivationsParameters()
    #: No separate draft model in this recipe; the field keeps the shared exporter's parameter
    #: replacement valid. MTP speculation is carried by ``RecipeParameters.speculation``.
    draft_quantization: DraftQuantizationParameters = DraftQuantizationParameters()


def prepare(snapshot, plan, *, compile_forwards, kernel_cache, progress, retain_graphs=False,
            core_storage=None, ranks=None):
    from ignition.preparation.rank_group import prepare_group

    from .bootstrap import PreparationConfig, prepare_rank

    if ranks is not None:
        raise ValueError("GLM-5.3 preparation requires one GPU on one host")
    config = PreparationConfig(
        **common_preparation_kwargs(plan, compile_forwards=compile_forwards,
                                    kernel_cache=kernel_cache, retain_graphs=retain_graphs),
        devices=tuple(range(plan.world_size)),
    )
    return prepare_group(snapshot, config, prepare_rank, progress=progress,
                         core_storage=core_storage, checkpoint=plan.checkpoint)


def usage(prepared):
    return tuple(RankUsage(rank["pages"], rank["free_device_bytes"])
                 for rank in prepared.memory_report.get("ranks", (prepared.memory_report,)))


RECIPE = Recipe(
    name="glm_moe_dsa",
    served_model_name="GLM-5.3",
    sampling_defaults=SamplingDefaults(temperature=1., top_p=0.95, top_k=-1),
    prepare=prepare,
    usage=usage,
    checkpoints=(
        Checkpoint(
            alias="glm-5.3-nvfp4",
            repository="nv-community/GLM-5.3-NVFP4",
            revision="main",
            architecture="GlmMoeDsaForCausalLM",
            stored_bytes=464_115_789_896,
            device_bytes=_DENSE_DEVICE_BYTES,
            mapped_host_bytes=_EXPERT_POOL_BYTES,
        ),
    ),
    context=524288,
    page_tokens=64,
    verification_rows=4,
    parameters=GlmMoeDsaParameters(
        max_concurrency=2,
        max_concurrency_limit=4,
        prefill_chunk=4096,
        prompt_logprobs=PromptLogprobsParameters(),
    ),
    # One execution row per request, one 64-token KV page per layer in FP8.
    ranks={
        1: RankCosts(48 << 20, 64 * EXPECTED["num_hidden_layers"] * _KV_ROW_ELEMENTS, 8 << 30),
    },
)
