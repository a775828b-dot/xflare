# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 (``glm_moe_dsa``) text geometry, expert layout, and shared DSA indexers.

The checkpoint is NVIDIA's ModelOpt mixed-precision release: blockwise FP8 for the dense
projections and NVFP4 for the routed experts, with the single NextN layer left in BF16.
Unlike DeepSeek V4.1 every layer is ``deepseek_sparse_attention``, and the DSA indexer is
*shared*: only the layers listed as ``full`` in ``indexer_types`` carry indexer tensors,
the rest reuse the previous full indexer.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hyperflare_recipes.components.parallel import TensorParallelShard


EXPECTED = {
    "model_type": "glm_moe_dsa",
    "hidden_size": 6144,
    "num_hidden_layers": 78,
    "first_k_dense_replace": 3,
    "num_nextn_predict_layers": 1,
    "intermediate_size": 12288,
    "moe_intermediate_size": 2048,
    "n_routed_experts": 256,
    "n_shared_experts": 1,
    "num_experts_per_tok": 8,
    "n_group": 1,
    "topk_group": 1,
    "scoring_func": "sigmoid",
    "topk_method": "noaux_tc",
    "norm_topk_prob": True,
    "routed_scaling_factor": 2.5,
    "num_attention_heads": 64,
    "q_lora_rank": 2048,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "v_head_dim": 256,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "index_topk": 2048,
    "index_topk_freq": 4,
    "rms_norm_eps": 1e-05,
    "hidden_act": "silu",
    "tie_word_embeddings": False,
    "max_position_embeddings": 1048576,
}


@dataclass(frozen=True)
class AttentionGeometry:
    """MLA shape of one decoder layer plus the rotary dimension it uses."""

    heads: int
    q_lora_rank: int
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    theta: float
    indexer: bool          # this layer carries its own DSA indexer weights

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def local(self, shard: "TensorParallelShard") -> None:
        shard.partition(self.heads)


@dataclass(frozen=True)
class ModelConfig:
    text: dict
    quantization: dict
    indexer_full_layers: tuple[int, ...]

    @classmethod
    def load(cls, snapshot) -> "ModelConfig":
        return cls.from_dict(json.loads((Path(snapshot) / "config.json").read_text()))

    @classmethod
    def from_dict(cls, config) -> "ModelConfig":
        if (config.get("model_type") != EXPECTED["model_type"]
                or config.get("architectures") != ["GlmMoeDsaForCausalLM"]):
            raise ValueError("GLM-5.3 preparation requires GlmMoeDsaForCausalLM")
        for key, expected in EXPECTED.items():
            if config.get(key) != expected:
                raise ValueError(f"GLM-5.3 {key} requires {expected!r}, got {config.get(key)!r}")

        quantization = config.get("quantization_config") or {}
        if quantization.get("quant_method") != "modelopt":
            raise ValueError("GLM-5.3 requires the ModelOpt checkpoint")
        # NextN layer 78 is excluded from quantization (BF16). Uncensored/mixed ModelOpt releases
        # may also keep non-routed projections (dense layers 0-2, self_attn, shared_experts,
        # embed_tokens, lm_head) in BF16, which GlmWeightLoader quantizes to BlockFP8 on load.
        ignored = list(quantization.get("ignore") or [])
        if "model.layers.78*" not in ignored:
            raise ValueError("GLM-5.3 expects the NextN layer (model.layers.78*) excluded from quantization")
        for pat in ignored:
            if pat == "model.layers.78*" or pat in ("lm_head", "model.embed_tokens", "model.embed_tokens*"):
                continue
            if pat.startswith(("model.layers.0", "model.layers.1", "model.layers.2")):
                continue
            if pat.endswith((".self_attn*", ".mlp.shared_experts*")):
                continue
            raise ValueError(f"GLM-5.3 unexpected quantized-ignore pattern excluding routed experts: {pat!r}")

        types = config.get("indexer_types") or []
        if len(types) != config["num_hidden_layers"] or set(types) - {"full", "shared"}:
            raise ValueError("GLM-5.3 indexer_types must describe every layer")
        full = tuple(i for i, kind in enumerate(types) if kind == "full")
        if not full or full[0] != 0:
            raise ValueError("GLM-5.3 indexer sharing must start with a full indexer")

        mlp = config.get("mlp_layer_types") or []
        if len(mlp) != config["num_hidden_layers"]:
            raise ValueError("GLM-5.3 mlp_layer_types must describe every layer")
        dense = config["first_k_dense_replace"]
        if any(kind != "dense" for kind in mlp[:dense]) or any(kind != "sparse" for kind in mlp[dense:]):
            raise ValueError("GLM-5.3 expects dense layers first, routed layers after")

        rope = (config.get("rope_parameters") or {}).get("rope_theta")
        if rope is None:
            raise ValueError("GLM-5.3 requires an explicit rope theta")
        return cls(config, quantization, full)

    # -- geometry ---------------------------------------------------------------
    @property
    def layers(self) -> int:
        return self.text["num_hidden_layers"]

    @property
    def hidden(self) -> int:
        return self.text["hidden_size"]

    @property
    def vocabulary(self) -> int:
        return self.text["vocab_size"]

    @property
    def dense_layers(self) -> int:
        return self.text["first_k_dense_replace"]

    @property
    def experts(self) -> int:
        return self.text["n_routed_experts"]

    @property
    def top_k(self) -> int:
        return self.text["num_experts_per_tok"]

    @property
    def moe_intermediate(self) -> int:
        return self.text["moe_intermediate_size"]

    @property
    def dense_intermediate(self) -> int:
        return self.text["intermediate_size"]

    @property
    def indexer_topk(self) -> int:
        return self.text["index_topk"]

    @property
    def theta(self) -> float:
        return self.text["rope_parameters"]["rope_theta"]

    def attention(self, layer: int) -> AttentionGeometry:
        text = self.text
        return AttentionGeometry(
            heads=text["num_attention_heads"],
            q_lora_rank=text["q_lora_rank"],
            kv_lora_rank=text["kv_lora_rank"],
            qk_nope_head_dim=text["qk_nope_head_dim"],
            qk_rope_head_dim=text["qk_rope_head_dim"],
            v_head_dim=text["v_head_dim"],
            theta=self.theta,
            indexer=layer in self.indexer_full_layers,
        )

    def indexer_layer(self, layer: int) -> int:
        """The layer whose DSA indexer weights ``layer`` reuses."""
        owner = -1
        for full in self.indexer_full_layers:
            if full > layer:
                break
            owner = full
        if owner < 0:
            raise ValueError(f"layer {layer} has no full indexer before it")
        return owner

    # -- per-token cache --------------------------------------------------------
    @property
    def kv_row_elements(self) -> int:
        """Packed MLA row (kv_lora latent + decoupled rope) in elements per token per layer."""
        return self.text["kv_lora_rank"] + self.text["qk_rope_head_dim"]

    def validate_shard(self, shard) -> None:
        for layer in range(self.layers):
            self.attention(layer).local(shard)
        for extent in (self.hidden, self.dense_intermediate, self.moe_intermediate):
            shard.partition(extent, alignment=64)

    def vocabulary_partition(self, shard):
        width = (self.vocabulary + shard.world_size * 64 - 1) // (shard.world_size * 64) * 64
        return shard.rank * width, min((shard.rank + 1) * width, self.vocabulary), width
