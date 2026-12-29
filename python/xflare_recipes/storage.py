# SPDX-License-Identifier: Apache-2.0
"""CoreStorage compatibility subclass for retired-pool recipe fixtures (hyperflare-inference #759).

`hyperflare-inference` PR #759 changed `CoreStorage.transient()` to default `allow_pinned=False`
while retaining `b12x` persistent device-constant routing (`DeviceConstantScope`). Upstream
`hyperflare_recipes` tuning fixtures (`fixtures/projection.py`, `fixtures/varlen_attention.py`)
and recipe preparation scopes intentionally return retired-pool tensors across `storage.transient()`
exits outside `retain_transient_backing()`.

`XFlareCoreStorage` preserves `#759`'s `DeviceConstantScope` and `retain_transient_backing()` leak
checks verbatim while defaulting `allow_pinned=True` outside physical retention scopes (with zero
modifications to upstream `hyperflare-inference` or `hyperflare-recipes`).
"""
from __future__ import annotations

from contextlib import contextmanager

from ignition.preparation.core_storage import CoreStorage


class XFlareCoreStorage(CoreStorage):
    """`CoreStorage` subclass enabling retired-pool transient fixtures outside `retain_transient_backing()`."""

    @contextmanager
    def transient(self, *, allow_pinned: bool | None = None):
        if allow_pinned is None:
            allow_pinned = not bool(getattr(self, "_retention_scope", False))
        with super().transient(allow_pinned=allow_pinned):
            yield
