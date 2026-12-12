# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""FP8 paged MLA latents and bounded continuation rows for GLM-5.3.

Every GLM-5.3 layer is ``deepseek_sparse_attention``.  The native GLM-NSA cache
record is 656 bytes:

    [0:512]   512 E4M3 latent values
    [512:528] 4 FP32 per-128-element scales
    [528:656] 64 BF16 decoupled RoPE key values

The FP8 indexer keeps a separate 132-byte record per token/layer on the layers
that own an indexer:

    [0:128]   128 E4M3 index-key values
    [128:132] 1 FP32 scale

The NextN/MTP layer adds a Layer 78 draft cache with its own paged latent and
indexer planes.  The draft planes are trailing two-page regions in the
continuation layout, while the backing page specs remain single-page entries.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from hyperflare_recipes.components.paged_state import PagedStateStorage
from ignition.components.state import StateLayout

PAGE_TOKENS = 64
KV_RECORD_BYTES_FP8 = 656
KV_RECORD_BYTES_NVFP4 = 368
KV_RECORD_BYTES = KV_RECORD_BYTES_FP8
INDEX_RECORD_BYTES = 132
KV_DTYPE = torch.uint8


def kv_record_bytes(kv_nvfp4: bool = False) -> int:
    return KV_RECORD_BYTES_NVFP4 if kv_nvfp4 else KV_RECORD_BYTES_FP8


def page_specs(config, shard, *, mtp: bool = False, kv_nvfp4: bool = False):
    """Yield one packed native GLM-NSA latent plane per layer and indexer planes."""
    rec = kv_record_bytes(kv_nvfp4)
    for layer in range(config.layers):
        geometry = config.attention(layer)
        geometry.local(shard)  # validate the shard; latent planes are shard-independent
        yield f"layer{layer}.latent", (PAGE_TOKENS * rec,)

    for layer in config.indexer_full_layers:
        yield f"layer{layer}.index", (PAGE_TOKENS * INDEX_RECORD_BYTES,)

    if mtp:
        yield "draft.latent", (PAGE_TOKENS * rec,)
        yield "draft.index", (PAGE_TOKENS * INDEX_RECORD_BYTES,)


def page_bytes(config, shard, *, mtp: bool = False, kv_nvfp4: bool = False) -> int:
    return sum(shape[0] for _, shape in page_specs(config, shard, mtp=mtp, kv_nvfp4=kv_nvfp4))


def continuation_layout(
    config,
    shard,
    *,
    mtp: bool = False,
    kv_nvfp4: bool = False,
) -> StateLayout:
    """Resident continuation row: paged latents/index keys plus carried hidden state."""
    rec = kv_record_bytes(kv_nvfp4)
    regions = [
        (name, shape, torch.uint8)
        for name, shape in page_specs(config, shard, mtp=False, kv_nvfp4=kv_nvfp4)
    ]
    if mtp:
        regions.extend(
            (
                ("draft.latent", (2, PAGE_TOKENS * rec), torch.uint8),
                ("draft.index", (2, PAGE_TOKENS * INDEX_RECORD_BYTES), torch.uint8),
            )
        )
    regions.extend(
        (
            ("last_hidden", (config.hidden,), torch.bfloat16),
            ("consumed_tokens", (1,), torch.int64),
        )
    )
    return StateLayout.from_specs(regions)


@dataclass(frozen=True)
class ContinuationPool(PagedStateStorage):
    config: object
    shard: object
    kv_record_bytes: int = KV_RECORD_BYTES_FP8

    @classmethod
    def allocate(
        cls,
        config,
        shard,
        slots,
        pages,
        device,
        *,
        storage=None,
        maximum_pages=None,
        maximum_rows=None,
        backed_slots=None,
        mtp=False,
        kv_nvfp4: bool = False,
    ):
        rec = kv_record_bytes(kv_nvfp4)
        layout = continuation_layout(config, shard, mtp=mtp, kv_nvfp4=kv_nvfp4)
        backing = PagedStateStorage.allocate(
            layout,
            page_specs(config, shard, mtp=mtp, kv_nvfp4=kv_nvfp4),
            slots,
            pages,
            device,
            storage=storage,
            maximum_pages=maximum_pages,
            maximum_rows=maximum_rows,
            backed_slots=backed_slots,
        )
        return cls(
            backing.backing,
            backing.layout,
            backing.memory_capacity,
            backing.pages,
            backing.reserved_backing,
            config,
            shard,
            rec,
        )

    def cache(self, layer: int) -> torch.Tensor:
        """``[pages, PAGE_TOKENS, kv_record_bytes]`` uint8 view of one layer's latent cache."""
        return self.pages[f"layer{layer}.latent"].view(-1, PAGE_TOKENS, self.kv_record_bytes)

    def index_cache(self, layer: int) -> torch.Tensor | None:
        """``[pages, PAGE_TOKENS * INDEX_RECORD_BYTES]`` uint8 view, or ``None``."""
        name = f"layer{layer}.index"
        if name not in self.pages:
            return None
        return self.pages[name].view(-1, PAGE_TOKENS * INDEX_RECORD_BYTES)

    def partial_pages(self):
        return tuple(
            (k, v) for k, v in self.pages.items() if not k.startswith("draft.")
        )

    def draft_pages(self):
        return tuple(
            (k, v) for k, v in self.pages.items() if k.startswith("draft.")
        )

    def draft_cache(self) -> torch.Tensor:
        return self.pages["draft.latent"].view(-1, PAGE_TOKENS, self.kv_record_bytes)

    def draft_index_cache(self) -> torch.Tensor:
        return self.pages["draft.index"].view(-1, PAGE_TOKENS * INDEX_RECORD_BYTES)

    @property
    def consumed_tokens(self) -> torch.Tensor:
        return self.region("consumed_tokens")

    def page_count(self) -> int:
        """Number of physical pages the backing store exposes."""
        return int(next(iter(self.pages.values())).shape[0])

    def page_stride_records(self) -> int:
        record = PAGE_TOKENS * self.kv_record_bytes
        if self.layout.row_bytes % record:
            raise ValueError("continuation rows must align to physical GLM-NSA pages")
        return self.layout.row_bytes // record
