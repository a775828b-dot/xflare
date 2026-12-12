# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 chat template assets for the Ignition frontend."""

from __future__ import annotations

import hashlib
import json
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


def _annotate_glm_chat_template(source: bytes, patch_path: Path) -> dict:
    patch = json.loads(patch_path.read_text())
    if hashlib.sha256(source).hexdigest() == patch["source_sha256"]:
        return annotated_template_asset(source, patch_path)
    # Variant GLM-5.3 checkpoints (e.g. uncensored releases) carry minor preamble edits in
    # chat_template.jinja; insert turn-boundary marks dynamically at the message loop boundaries.
    loop_anchor = b"{%- for m in messages -%}"
    add_gen = b"{%- if add_generation_prompt -%}"
    endfor = b"{%- endfor -%}"
    loop_pos = source.index(loop_anchor)
    add_gen_pos = source.index(add_gen, loop_pos)
    endfor_pos = source.rindex(endfor, loop_pos, add_gen_pos)
    annotated = (
        source[:loop_pos]
        + b"{%- mark -%}"
        + source[loop_pos:endfor_pos]
        + b"{%- mark -%}"
        + source[endfor_pos:]
    )
    return {"text": annotated.decode("utf-8"), "sha256": hashlib.sha256(annotated).hexdigest()}


def runtime_assets(snapshot) -> dict:
    """Tokenizer plus the checkpoint chat template (annotated with Helios turn marks)."""
    snapshot = Path(snapshot)
    tokenizer = snapshot / "tokenizer.json"
    with tokenizer.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    return {"tokenizer": {"path": str(tokenizer), "sha256": digest},
            "chat_template": _annotate_glm_chat_template(
                (snapshot / "chat_template.jinja").read_bytes(),
                Path(__file__).with_name("assets") / "chat_template.patch.json")}
