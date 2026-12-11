#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the GLM-5.3 (``glm_moe_dsa``) recipe.

CPU-only assertions (no GPU or checkpoint needed); importing the recipe modules
still requires the export environment (torch / ignition / hyperflare-recipes).
"""

from __future__ import annotations

import inspect

import pytest

from xflare_recipes.fp8_indexer import PreparedFP8Indexer
from xflare_recipes.glm_moe_dsa import bootstrap, config, recipe


def test_glm_moe_dsa_registered():
    assert recipe.RECIPE.name == "glm_moe_dsa"
    assert recipe.RECIPE.checkpoints
    assert recipe.RECIPE.checkpoints[0].alias == "glm-5.3-nvfp4"


def test_glm_moe_dsa_geometry():
    expected = config.EXPECTED
    assert expected["model_type"] == "glm_moe_dsa"
    assert expected["hidden_size"] == 6144
    assert expected["num_hidden_layers"] == 78
    assert expected["first_k_dense_replace"] == 3
    assert expected["num_nextn_predict_layers"] == 1
    assert expected["n_routed_experts"] == 256
    assert expected["num_experts_per_tok"] == 8
    assert expected["kv_lora_rank"] == 512
    assert expected["qk_rope_head_dim"] == 64
    assert expected["index_head_dim"] == 128
    assert expected["index_topk"] == 2048


def test_preparation_config_and_speculative_shapes():
    from ignition.parameters import SpeculationParameters

    no_mtp_cfg = bootstrap.PreparationConfig(
        parameters=recipe.GlmMoeDsaParameters(),
        context=4096,
    )
    assert no_mtp_cfg.context == 4096
    assert no_mtp_cfg.mtp is False

    mtp_cfg = bootstrap.PreparationConfig(
        parameters=recipe.GlmMoeDsaParameters(
            speculation=SpeculationParameters(draft_tokens=3),
        ),
        context=4096,
    )
    assert mtp_cfg.mtp is True
    assert mtp_cfg.speculative_shapes

    with pytest.raises(ValueError, match="one GPU on one host"):
        recipe.prepare(
            None,
            None,
            compile_forwards=False,
            kernel_cache=None,
            progress=None,
            ranks=[0, 1],
        )


def test_fp8_indexer_output_index_space_contract():
    param = inspect.signature(PreparedFP8Indexer.__init__).parameters["output_index_space"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default == "logical"
