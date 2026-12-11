# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 chat template assets for the Ignition frontend."""

from __future__ import annotations

import hashlib
from pathlib import Path

from ignition.preparation import contract as c
from ignition.preparation import runtime_core_pb2 as p
from ignition.preparation.frontend import annotated_template_asset, prepare_frontend as _prepare_frontend

#: ChatGLM-style markers: <|system|> <|user|> <|assistant|> <|observation|> with <think> blocks.
FRONTEND = c.frontend(
    tools=p.GLM_ARGUMENT_TAGS,
    assistant_marker="<|assistant|>",
    message_end_markers=["<|user|>", "<|observation|>"],
    prefix_boundary=c.prefix_boundary(["system"]),
)


def prepare_frontend(snapshot, *, eos_token_ids):
    snapshot = Path(snapshot)
    ids = [eos_token_ids] if isinstance(eos_token_ids, int) else list(eos_token_ids or [])
    # PROMPT_JINJA (the default) resolves ``chat_template.jinja`` from the snapshot itself.
    return _prepare_frontend(snapshot, eos_token_ids=ids)


def runtime_assets(snapshot) -> dict:
    """Tokenizer plus the checkpoint chat template (a no-op annotation patch)."""
    snapshot = Path(snapshot)
    tokenizer = snapshot / "tokenizer.json"
    with tokenizer.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"tokenizer": {"path": str(tokenizer), "sha256": digest},
            "chat_template": annotated_template_asset(
                (snapshot / "chat_template.jinja").read_bytes(),
                Path(__file__).with_name("assets") / "chat_template.patch.json")}
