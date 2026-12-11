# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""Graph bindings, continuation rows, and paged MLA histories for GLM-5.3."""

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p

from .frontend import FRONTEND
from .pool import PAGE_TOKENS


def checkpoint_encoding(name, dtype, shape):
    """The paged MLA records are opaque FP8 byte planes, so the default codec applies."""
    return c.default_field_encoding(name, dtype, shape)


def prepare(signatures, buffers, pool, *, vocabulary, draft_lag=None):
    inputs = {kind: c.text_inputs(kind) for kind in {s.kind for s in signatures.values()}}
    for kind in ("decode", "speculative"):
        if kind in inputs:
            inputs[kind].pop("token_ids", None)

    continuation = c.state_view("state_pool", pool.layout.row_bytes)
    consumed = pool.layout.region("consumed_tokens")
    cursor = None if draft_lag is None else dict(
        state=c.state_view(
            "state_pool", pool.layout.row_bytes,
            offset=consumed.offset, nbytes=consumed.nbytes,
        ),
        lag_tokens=draft_lag,
    )
    page_tables = [
        dict(buffer="page_tables", page_offset=0),
        *([dict(buffer="draft_page_tables", page_offset=1)]
          if "draft_page_tables" in buffers else []),
    ]
    regions = [c.history_region(buffers, f"cache.{name}", tensor, p.PAGED_KEY_VALUE)
               for name, tensor in pool.pages.items()]
    return c.model_contract(
        vocabulary=vocabulary, page_tokens=PAGE_TOKENS,
        page_tables=page_tables,
        codec_layout=c.codec_layout(pool, regions, buffers, field_encoding=checkpoint_encoding),
        regions=[dict(kind=p.CONTINUATION_STATE, storage=continuation,
                      tokens_per_record=1, window_tokens=0), *regions],
        graphs=c.graph_contracts(signatures, inputs, continuation=continuation,
                                 pending=c.state_view("request_pending_token", 8),
                                 cursor=cursor),
        frontend=FRONTEND)
