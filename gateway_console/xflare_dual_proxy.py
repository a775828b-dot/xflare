# SPDX-License-Identifier: Apache-2.0
"""Dual-mode backend probe, prefix-sticky 2xTP4 router, and model aliasing for XFlare `:8000` gateway.

Supports seamless switching between:
  1. `tp8-dp8`: Single-endpoint 8-GPU TP8 backend on `127.0.0.1:30000`
  2. `hyperflare-4x2`: Dual-NUMA XFlare TP4 instances on `127.0.0.1:30001` & `127.0.0.1:30002`
     (prefix-sticky routing across instances, load-skew spill protection, automatic failover if one
     instance is degraded, and transparent model-name aliasing across `DeepSeek-V4.1-Flash-*`).

Can also run standalone on an alternate port for offline mock testing without touching live `:8000`.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import posixpath
import threading
import time
from urllib.parse import quote, unquote, urlsplit

MAX_BODY_BYTES = 64 * 1024 * 1024
MAX_PREFIX_ITEMS = 512
MAX_REWRITER_BUF_BYTES = 64 * 1024

ROUTABLE_PATHS = {
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
}
SYSTEM_ROLES = {"system", "developer"}
VOLATILE_CONTENT_KEYS = frozenset({"cache_control"})
VOLATILE_RESP_ITEM_KEYS = frozenset({"cache_control", "status"})
SESSION_HEADER_NAMES = frozenset({
    "session_id",
    "x-session-id",
    "x-conversation-id",
    "x-thread-id",
})
DEFAULT_ALIASES = ("DeepSeek-V4.1-Flash-1214", "DeepSeek-V4.1-Flash", "DeepSeek-V4.1-Flash-1017")
HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
    "content-length",
}
RESP_SKIP_HEADERS = HOP_HEADERS | {"date", "server"}


def normalize_v1_path(raw_path: str) -> str | None:
    """URL-decode, reject traversal/backslash/control chars, and posixpath-normalize a `/v1/...` path."""
    if not raw_path:
        return None
    cur = raw_path
    for _ in range(3):
        nxt = unquote(cur)
        if nxt == cur:
            break
        cur = nxt
    else:
        if unquote(cur) != cur:
            return None
    if "\\" in cur or any(ord(c) < 0x20 or ord(c) == 0x7F for c in cur):
        return None
    segments = cur.split("/")
    if any(seg in (".", "..") for seg in segments):
        return None
    norm = posixpath.normpath(cur)
    if not norm.startswith("/v1/"):
        return None
    return norm


def parse_content_length_and_te(headers) -> tuple[int | None, bool, bool]:
    """Validate RFC 9112 Content-Length / Transfer-Encoding framing.

    Returns `(content_length, is_chunked, ok)`:
      - Rejects requests carrying BOTH `Content-Length` and `Transfer-Encoding` (`ok=False`).
      - Rejects multiple conflicting or non-digit `Content-Length` values (`ok=False`).
      - Rejects unsupported `Transfer-Encoding` values other than `chunked` (`ok=False`).
    """
    cl_headers = headers.get_all("Content-Length") or []
    te_headers = headers.get_all("Transfer-Encoding") or []
    if cl_headers and te_headers:
        return None, False, False
    if te_headers:
        te_tokens = [t.strip().lower() for h in te_headers for t in h.split(",") if t.strip()]
        if te_tokens != ["chunked"]:
            return None, False, False
        return None, True, True
    if cl_headers:
        cl_tokens = [t.strip() for h in cl_headers for t in h.split(",")]
        if not cl_tokens or any(not t or not t.isascii() or not t.isdigit() for t in cl_tokens):
            return None, False, False
        if len(set(cl_tokens)) > 1:
            return None, False, False
        return int(cl_tokens[0]), False, True
    return 0, False, True


def _canonical_bytes(value) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _step_hash(prev: bytes, payload: bytes) -> bytes:
    h = hashlib.blake2b(digest_size=16)
    h.update(prev)
    h.update(b"\x00")
    h.update(payload)
    return h.digest()


def _strip_volatile(value, drop_keys: frozenset[str] = VOLATILE_CONTENT_KEYS):
    """Recursively remove rolling cache/status annotations that mutate across turns."""
    if isinstance(value, dict):
        return {
            k: _strip_volatile(v, drop_keys)
            for k, v in value.items()
            if k not in drop_keys
        }
    if isinstance(value, list):
        return [_strip_volatile(item, drop_keys) for item in value]
    return value


def _normalize_content(content):
    """Canonicalize message content across OpenAI Chat, Anthropic Messages, and Responses.

    Strips rolling ``cache_control`` breakpoints (which Anthropic / Claude Code clients
    move off prior messages on every turn) and aligns single text-block arrays
    (``[{"type": "text"|"input_text"|"output_text", "text": s}]``) with plain strings ``s``.
    """
    cleaned = _strip_volatile(content, VOLATILE_CONTENT_KEYS)
    if isinstance(cleaned, list):
        norm_blocks = []
        for block in cleaned:
            if (
                isinstance(block, dict)
                and block.get("type") in ("text", "input_text", "output_text")
                and isinstance(block.get("text"), str)
            ):
                b = dict(block)
                b["type"] = "text"
                norm_blocks.append(b)
            else:
                norm_blocks.append(block)
        if (
            len(norm_blocks) == 1
            and isinstance(norm_blocks[0], dict)
            and norm_blocks[0].get("type") == "text"
            and set(norm_blocks[0].keys()) == {"type", "text"}
        ):
            return norm_blocks[0]["text"]
        return norm_blocks
    return cleaned


def _normalize_chat_msg(msg: dict) -> tuple[str, dict]:
    role = str(msg.get("role") or "").lower()
    norm = {"role": role, "content": _normalize_content(msg.get("content"))}
    for opt_key in ("name", "tool_call_id", "tool_calls"):
        if msg.get(opt_key) is not None:
            norm[opt_key] = _strip_volatile(msg.get(opt_key), VOLATILE_CONTENT_KEYS)
    return role, norm


def _normalize_response_item(item) -> tuple[str, dict] | None:
    if isinstance(item, str):
        return "user", {"role": "user", "content": item}
    if not isinstance(item, dict):
        return None
    item_type = item.get("type")
    if item.get("role") is not None and item_type in (None, "message"):
        role = str(item.get("role") or "").lower()
        return role, {"role": role, "content": _normalize_content(item.get("content"))}
    cleaned = _strip_volatile(item, VOLATILE_RESP_ITEM_KEYS)
    role = str(cleaned.get("role") or "").lower()
    return role, cleaned


def _progressive_boundaries(total: int, initial: tuple[int, ...], step: int) -> list[int]:
    bounds = [b for b in initial if b < total]
    last = bounds[-1] if bounds else 0
    if last < step and total > step:
        cur = step
    else:
        cur = last + step
    while cur < total and len(bounds) < MAX_PREFIX_ITEMS - 1:
        bounds.append(cur)
        cur += step
    bounds.append(total)
    return bounds


def _hash_messages(
    messages: list,
    *,
    seed: bytes,
    tools=None,
    include_tools: bool = True,
    system=None,
) -> list[bytes]:
    if include_tools:
        clean_tools = _strip_volatile(tools, VOLATILE_CONTENT_KEYS) if tools is not None else None
        digest = _step_hash(seed, _canonical_bytes(clean_tools) if clean_tools is not None else b"")
    else:
        digest = seed
    if system is not None:
        digest = _step_hash(digest, _canonical_bytes(_normalize_content(system)))
    eligible: list[bytes] = []
    seen_non_system = False
    for msg in messages[:MAX_PREFIX_ITEMS]:
        if not isinstance(msg, dict):
            continue
        role, norm = _normalize_chat_msg(msg)
        digest = _step_hash(digest, _canonical_bytes(norm))
        if role not in SYSTEM_ROLES:
            seen_non_system = True
        if seen_non_system:
            eligible.append(digest)
    return eligible


def _hash_response_items(
    items: list,
    *,
    seed: bytes,
    tools=None,
    include_tools: bool = True,
    instructions=None,
) -> list[bytes]:
    if include_tools:
        clean_tools = _strip_volatile(tools, VOLATILE_CONTENT_KEYS) if tools is not None else None
        digest = _step_hash(seed, _canonical_bytes(clean_tools) if clean_tools is not None else b"")
    else:
        digest = seed
    if instructions is not None:
        digest = _step_hash(digest, _canonical_bytes(_normalize_content(instructions)))
    eligible: list[bytes] = []
    seen_non_system = False
    for raw_item in items[:MAX_PREFIX_ITEMS]:
        parsed = _normalize_response_item(raw_item)
        if parsed is None:
            continue
        role, norm = parsed
        digest = _step_hash(digest, _canonical_bytes(norm))
        if role not in SYSTEM_ROLES:
            seen_non_system = True
        if seen_non_system:
            eligible.append(digest)
    return eligible


def estimate_text_tokens(payload: dict | None, raw_len: int) -> int:
    """Estimate text prompt tokens without letting Base64 image payloads inflate the count.

    Each embedded image block (`image_url`, Anthropic `image`, Responses `input_image`, or
    large `data:image/...` URI) is counted as ~1,024 vision tokens rather than `len(base64) // 4`.
    """
    if not isinstance(payload, dict):
        return max(1, int(raw_len) // 4) if raw_len > 0 else 1

    text_chars = 0
    image_tokens = 0
    stack: list = []
    for key in ("system", "instructions", "tools", "messages", "prompt", "input"):
        val = payload.get(key)
        if val is not None:
            stack.append(val)

    if not stack:
        return max(1, int(raw_len) // 4) if raw_len > 0 else 1

    steps = 0
    while stack and steps < 20000:
        steps += 1
        cur = stack.pop()
        if isinstance(cur, str):
            if len(cur) > 256 and cur.startswith("data:image/"):
                image_tokens += 1024
            else:
                text_chars += len(cur)
        elif isinstance(cur, list):
            if cur and isinstance(cur[0], int):
                image_tokens += len(cur)
            else:
                stack.extend(cur)
        elif isinstance(cur, dict):
            ctype = cur.get("type")
            if ctype in ("image_url", "input_image") or (ctype == "image" and isinstance(cur.get("source"), dict)):
                image_tokens += 1024
                continue
            for k, v in cur.items():
                if k == "image_url":
                    image_tokens += 1024
                elif k == "data" and isinstance(v, str) and len(v) > 512 and cur.get("type") == "base64":
                    image_tokens += 1024
                elif v is not None:
                    stack.append(v)

    est = (text_chars // 4) + image_tokens
    if est <= 0:
        return max(1, int(raw_len) // 4) if raw_len > 0 else 1
    return est


def _hash_messages_nosystem(
    messages: list,
    *,
    seed: bytes = b"chat_nosys:v1",
    min_turn1_bytes: int = 96,
) -> tuple[list[bytes], bool]:
    """Secondary system-agnostic prefix chain over non-system turns only.

    Rescues multi-turn sticky routing when clients mutate timestamps/state in `system` on every
    turn, while guarding against generic Turn-1 collisions:
      - Short Turn-1 messages (`< min_turn1_bytes`) are omitted from position 0 so bare `"hi"`
        never hashes alone; the chain starts at `(user1, assistant1)` instead.
      - Callers only *look up* this chain when `is_multi_turn` is True (`>= 2` non-system turns),
        so parallel brand-new Turn-1 sessions sharing an opening prompt never hotspot one backend.
    """
    non_sys: list[bytes] = []
    for msg in messages[:MAX_PREFIX_ITEMS]:
        if not isinstance(msg, dict):
            continue
        role, norm = _normalize_chat_msg(msg)
        if role in SYSTEM_ROLES:
            continue
        non_sys.append(_canonical_bytes(norm))
    if not non_sys:
        return [], False
    is_multi_turn = len(non_sys) >= 2
    first_substantive = len(non_sys[0]) >= min_turn1_bytes
    if not is_multi_turn and not first_substantive:
        return [], False

    digest = seed
    eligible: list[bytes] = []
    for i, item_bytes in enumerate(non_sys):
        digest = _step_hash(digest, item_bytes)
        if i == 0 and not first_substantive:
            continue
        eligible.append(digest)
    return eligible, is_multi_turn


def _hash_response_items_nosystem(
    items: list,
    *,
    seed: bytes = b"resp_nosys:v1",
    min_turn1_bytes: int = 96,
) -> tuple[list[bytes], bool]:
    non_sys: list[bytes] = []
    for raw_item in items[:MAX_PREFIX_ITEMS]:
        parsed = _normalize_response_item(raw_item)
        if parsed is None:
            continue
        role, norm = parsed
        if role in SYSTEM_ROLES:
            continue
        non_sys.append(_canonical_bytes(norm))
    if not non_sys:
        return [], False
    is_multi_turn = len(non_sys) >= 2
    first_substantive = len(non_sys[0]) >= min_turn1_bytes
    if not is_multi_turn and not first_substantive:
        return [], False

    digest = seed
    eligible: list[bytes] = []
    for i, item_bytes in enumerate(non_sys):
        digest = _step_hash(digest, item_bytes)
        if i == 0 and not first_substantive:
            continue
        eligible.append(digest)
    return eligible, is_multi_turn


def extract_nosys_fallback_hashes(payload: dict | None, path: str) -> tuple[list[bytes], bool]:
    """Return `(nosys_hashes, is_multi_turn)` for rescuing dynamic-system multi-turn sessions."""
    if not isinstance(payload, dict):
        return [], False
    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        return _hash_messages_nosystem(messages)
    norm_path = path.rstrip("/") if isinstance(path, str) else ""
    if norm_path == "/v1/responses":
        inp = payload.get("input")
        if isinstance(inp, str) and inp:
            return _hash_response_items_nosystem([inp])
        if isinstance(inp, list) and inp and any(isinstance(x, (dict, str)) for x in inp[:4]):
            return _hash_response_items_nosystem(inp)
    return [], False


def extract_prefix_hashes(payload: dict | None, path: str) -> list[bytes]:
    """Extract cumulative BLAKE2b prefix hashes across Chat, Anthropic Messages, Responses, and Completions."""
    if not isinstance(payload, dict):
        return []

    norm_path = path.rstrip("/") if isinstance(path, str) else ""

    messages = payload.get("messages")
    if isinstance(messages, list) and messages:
        return _hash_messages(
            messages,
            seed=b"chat:v1",
            tools=payload.get("tools"),
            include_tools=True,
            system=payload.get("system"),
        )

    prompt = payload.get("prompt")
    if prompt is None and norm_path == "/v1/responses":
        prompt = payload.get("input")

    if norm_path == "/v1/responses":
        if isinstance(prompt, str) and prompt:
            return _hash_response_items(
                [prompt],
                seed=b"resp:v1",
                tools=payload.get("tools"),
                include_tools=True,
                instructions=payload.get("instructions"),
            )
        if isinstance(prompt, list) and prompt and any(isinstance(x, (dict, str)) for x in prompt[:4]):
            return _hash_response_items(
                prompt,
                seed=b"resp:v1",
                tools=payload.get("tools"),
                include_tools=True,
                instructions=payload.get("instructions"),
            )

    if isinstance(prompt, list) and prompt and all(isinstance(x, dict) for x in prompt[:4]):
        return _hash_response_items(
            prompt,
            seed=b"resp:v1",
            tools=payload.get("tools"),
            include_tools=True,
            instructions=payload.get("instructions"),
        )

    if isinstance(prompt, str) and len(prompt) >= 64:
        bounds = _progressive_boundaries(len(prompt), (256, 1024, 4096), 4096)
        digest = b"prompt:str:v1"
        eligible: list[bytes] = []
        prev = 0
        for end in bounds:
            digest = _step_hash(digest, prompt[prev:end].encode("utf-8", "replace"))
            eligible.append(digest)
            prev = end
        return eligible

    if isinstance(prompt, list) and prompt and all(isinstance(x, int) for x in prompt[:16]):
        if len(prompt) < 64:
            return []
        bounds = _progressive_boundaries(len(prompt), (64, 256, 1024), 1024)
        digest = b"prompt:ids:v1"
        eligible = []
        prev = 0
        for end in bounds:
            digest = _step_hash(digest, _canonical_bytes(prompt[prev:end]))
            eligible.append(digest)
            prev = end
        return eligible

    return []


def extract_response_id(raw_body: bytes | None) -> str | None:
    """Extract OpenAI `/v1/responses` response ID (`resp_...`) from JSON or SSE payload."""
    if not raw_body:
        return None
    try:
        parsed = json.loads(raw_body)
        if isinstance(parsed, dict):
            rid = parsed.get("id")
            if isinstance(rid, str) and rid:
                return rid
            resp = parsed.get("response")
            if isinstance(resp, dict) and isinstance(resp.get("id"), str) and resp["id"]:
                return resp["id"]
    except ValueError:
        pass
    for line in raw_body.splitlines():
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        chunk = line[5:].lstrip(b" ")
        if not chunk or chunk == b"[DONE]":
            continue
        if b'"response"' not in chunk and b'"resp_' not in chunk and b'"resp-' not in chunk:
            continue
        try:
            evt = json.loads(chunk)
        except ValueError:
            continue
        if isinstance(evt, dict):
            resp = evt.get("response")
            if isinstance(resp, dict) and isinstance(resp.get("id"), str) and resp["id"]:
                return resp["id"]
    return None


def extract_routing_keys(
    payload: dict | None,
    path: str,
    headers=None,
) -> tuple[list[bytes], list[bytes], list[bytes], list[bytes]]:
    """Extract tiered affinity keys: ``(pinned_keys, primary_hashes, session_keys, fallback_hashes)``."""
    pinned_keys: list[bytes] = []
    session_keys: list[bytes] = []
    fallback_hashes: list[bytes] = []
    primary_hashes = extract_prefix_hashes(payload, path)

    if isinstance(payload, dict):
        prev_resp = payload.get("previous_response_id")
        if isinstance(prev_resp, str) and prev_resp.strip():
            pinned_keys.append(_step_hash(b"resp_id:v1", prev_resp.strip().encode("utf-8")))

        pcache_key = payload.get("prompt_cache_key")
        if isinstance(pcache_key, str) and pcache_key.strip():
            session_keys.append(_step_hash(b"pcache_key:v1", pcache_key.strip().encode("utf-8")))

        conv = payload.get("conversation")
        if isinstance(conv, str) and conv.strip():
            session_keys.append(_step_hash(b"conv:v1", conv.strip().encode("utf-8")))
        elif isinstance(conv, dict) and isinstance(conv.get("id"), str) and conv["id"].strip():
            session_keys.append(_step_hash(b"conv:v1", conv["id"].strip().encode("utf-8")))

        meta = payload.get("metadata")
        if isinstance(meta, dict):
            uid = meta.get("user_id")
            if isinstance(uid, str) and "_session_" in uid:
                session_keys.append(_step_hash(b"cc_sess:v1", uid.strip().encode("utf-8")))

        norm_path = path.rstrip("/") if isinstance(path, str) else ""
        messages = payload.get("messages")
        if isinstance(messages, list) and messages:
            fallback_hashes = _hash_messages(
                messages,
                seed=b"chat_notools:v1",
                include_tools=False,
                system=payload.get("system"),
            )
        elif norm_path == "/v1/responses":
            inp = payload.get("input")
            if isinstance(inp, str) and inp:
                fallback_hashes = _hash_response_items(
                    [inp],
                    seed=b"resp_notools:v1",
                    include_tools=False,
                    instructions=payload.get("instructions"),
                )
            elif isinstance(inp, list) and inp and any(isinstance(x, (dict, str)) for x in inp[:4]):
                fallback_hashes = _hash_response_items(
                    inp,
                    seed=b"resp_notools:v1",
                    include_tools=False,
                    instructions=payload.get("instructions"),
                )

    if headers:
        items = headers.items() if hasattr(headers, "items") else ()
        for k, v in items:
            if isinstance(k, str) and k.lower() in SESSION_HEADER_NAMES and isinstance(v, str) and v.strip():
                session_keys.append(_step_hash(b"hdr_sess:v1", f"{k.lower()}:{v.strip()}".encode("utf-8")))

    return pinned_keys, primary_hashes, session_keys, fallback_hashes


@dataclass
class DualLease:
    index: int | None
    port: int | None
    reason: str
    hashes: list[bytes] = field(default_factory=list)
    extra_keys: list[bytes] = field(default_factory=list)
    est_tokens: int = 1
    tracked: bool = False
    released: bool = False
    had_home: bool = False
    n_session_keys: int = 0
    tail_only: bool = False
    nosys_hashes: list[bytes] = field(default_factory=list)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _env_int_signed(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def response_id_from_path(norm_path: str) -> str | None:
    """Return ``<id>`` for ``/v1/responses/<id>[/...]`` (retrieve / cancel / input_items / delete)."""
    prefix = "/v1/responses/"
    if not isinstance(norm_path, str) or not norm_path.startswith(prefix):
        return None
    rid = norm_path[len(prefix):].split("/", 1)[0].strip()
    return rid or None


def _env_miss_policy(name: str, default: str = "least_loaded") -> str:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    return val if val in ("least_loaded", "hash") else default


class HyperFlareDualRouter:
    """Prefix-sticky router for 2xTP4 XFlare backends with overload fallback and failover."""

    def __init__(
        self,
        ports: tuple[int, ...] = (30001, 30002),
        *,
        max_entries: int | None = None,
        ttl_s: float = 7200.0,
        max_inflight: int = 16,
        max_skew: int = 10,
        miss_policy: str | None = None,
        nokey_rank: int | None = None,
        fallback_migrate: bool | None = None,
        skew_exempt_tokens: int | None = None,
        clock=time.monotonic,
    ):
        self.ports = tuple(ports)
        self.dp_size = len(self.ports)
        raw_max_entries = (
            max_entries
            if max_entries is not None
            else _env_int_signed("XFLARE_PROXY_STICKY_MAX_ENTRIES", 250_000)
        )
        self.max_entries = max(1_000, int(raw_max_entries))
        self.ttl_s = ttl_s
        self.max_inflight = max_inflight
        self.max_skew = max_skew
        raw_policy = (
            (miss_policy or "").strip().lower()
            if miss_policy is not None
            else _env_miss_policy("XFLARE_PROXY_STICKY_MISS_POLICY", "least_loaded")
        )
        self.miss_policy = raw_policy if raw_policy in ("least_loaded", "hash") else "least_loaded"
        raw_nokey = (
            nokey_rank
            if nokey_rank is not None
            else _env_int_signed("XFLARE_PROXY_STICKY_NOKEY_RANK", -1)
        )
        self.nokey_rank = raw_nokey if 0 <= raw_nokey < self.dp_size else -1
        self.fallback_migrate = (
            bool(fallback_migrate)
            if fallback_migrate is not None
            else _env_bool("XFLARE_PROXY_STICKY_FALLBACK_MIGRATE", False)
        )
        raw_exempt = (
            skew_exempt_tokens
            if skew_exempt_tokens is not None
            else _env_int_signed("XFLARE_PROXY_STICKY_SKEW_EXEMPT_TOKENS", 32_000)
        )
        self.skew_exempt_tokens = max(0, int(raw_exempt))
        self._clock = clock
        self._lock = threading.Lock()
        self._lru: OrderedDict[bytes, tuple[int, float, bytes | None]] = OrderedDict()
        self._inflight_reqs = [0] * self.dp_size
        self._inflight_tokens = [0] * self.dp_size
        self._rr_cursor = 0
        self._hits = 0
        self._misses = 0
        self._overload_fallbacks = 0
        self._failovers = 0
        self._session_spreads = 0
        self._branch_spreads = 0
        self._resets = 0
        self._nosys_fallback_hits = 0
        self._cost_aware_spills = 0
        self._drain_failovers = 0
        self._miss_reasons: dict[str, int] = {
            "brand_new": 0,
            "multi_turn_miss": 0,
            "branch_spread": 0,
            "session_spread": 0,
            "no_key": 0,
        }
        self._drained_ports: set[int] = set()
        self.metrics_ttl_s: float = 6.0
        self._backend_metrics: list[dict | None] = [None] * self.dp_size

    def reset(self) -> None:
        """Clear stale prefix LRU entries on backend mode switch or restart."""
        with self._lock:
            self._lru.clear()
            self._rr_cursor = 0
            self._resets += 1

    def update_backend_metrics(
        self,
        port: int,
        *,
        active: int,
        pending: int,
        free_kv_tokens: int,
        cached_kv_tokens: int,
        total_kv_tokens: int = 0,
    ) -> None:
        """Feed live backend Prometheus telemetry into load/KV-aware routing decisions."""
        try:
            idx = self.ports.index(int(port))
        except ValueError:
            return
        now = self._clock()
        with self._lock:
            self._backend_metrics[idx] = {
                "active": max(0, int(active)),
                "pending": max(0, int(pending)),
                "free_kv_tokens": max(0, int(free_kv_tokens)),
                "cached_kv_tokens": max(0, int(cached_kv_tokens)),
                "total_kv_tokens": max(0, int(total_kv_tokens)),
                "updated_at": now,
            }

    def drained_ports(self) -> list[int]:
        with self._lock:
            return sorted(self._drained_ports)

    def set_drained(
        self,
        port: int,
        drained: bool,
        *,
        healthy_ports: list[int] | tuple[int, ...] | None = None,
        force: bool = False,
    ) -> tuple[bool, str]:
        p = int(port)
        if p not in self.ports:
            return False, f"unknown backend port: {p}"
        with self._lock:
            if drained:
                if not force:
                    pool = set(healthy_ports) if healthy_ports is not None else set(self.ports)
                    remaining = [x for x in self.ports if x in pool and x != p and x not in self._drained_ports]
                    if not remaining:
                        return False, "cannot drain last healthy backend without force=true"
                self._drained_ports.add(p)
                return True, "drained"
            self._drained_ports.discard(p)
            return True, "undrained"

    def _effective_load_locked(self, idx: int, now: float) -> tuple[int, int, int, int]:
        """Return `(eff_load, backend_pending, reclaimable_kv_tokens, total_kv_tokens)`."""
        m = self._backend_metrics[idx]
        if m is not None and (now - m["updated_at"]) <= self.metrics_ttl_s:
            b_pend = m["pending"]
            b_total = m["active"] + b_pend
            eff = max(self._inflight_reqs[idx], b_total)
            reclaimable = m["free_kv_tokens"] + m["cached_kv_tokens"]
            return eff, b_pend, reclaimable, m["total_kv_tokens"]
        return self._inflight_reqs[idx], 0, -1, 0

    def _pick_least_loaded_locked(self, healthy_indices: list[int], now: float | None = None) -> int:
        n = len(healthy_indices)
        start = self._rr_cursor % n
        cur = self._clock() if now is None else now
        best_idx = healthy_indices[start]

        def _rank_key(idx: int, offset: int) -> tuple[int, int, int, int, int]:
            eff, b_pend, reclaimable, tot_kv = self._effective_load_locked(idx, cur)
            kv_bucket = int((reclaimable / tot_kv) * 20) if (reclaimable >= 0 and tot_kv > 0) else 0
            return (eff, b_pend, -kv_bucket, self._inflight_tokens[idx], offset)

        best_key = _rank_key(best_idx, 0)
        for offset in range(1, n):
            idx = healthy_indices[(start + offset) % n]
            key = _rank_key(idx, offset)
            if key < best_key:
                best_key = key
                best_idx = idx
        self._rr_cursor = (self._rr_cursor + 1) % max(1, n)
        return best_idx

    def _should_spill_locked(
        self,
        idx: int,
        healthy_indices: list[int],
        now: float,
        *,
        est_tokens: int,
        big_warm: bool,
    ) -> tuple[bool, bool]:
        """Return `(should_spill, used_cost_aware)` combining real queue pressure and recompute cost."""
        if len(healthy_indices) <= 1:
            return False, False
        loads = {i: self._effective_load_locked(i, now) for i in healthy_indices}
        load_i, pend_i, _, _ = loads[idx]
        min_load = min(v[0] for v in loads.values())
        delta = load_i - min_load
        if delta <= 0:
            return False, False

        if (load_i >= self.max_inflight or pend_i > 0) and min_load < self.max_inflight:
            if not big_warm:
                return True, False
            q_depth = max(1, pend_i, load_i - self.max_inflight + 1)
            est_wait_s = q_depth * 0.6
            est_recompute_s = est_tokens / 25000.0
            if q_depth >= self.max_skew or est_wait_s > est_recompute_s:
                return True, True
            return False, False

        if load_i >= self.max_inflight and min_load >= self.max_inflight:
            if not big_warm:
                return delta >= self.max_skew, False
            if delta >= self.max_skew and (
                delta >= self.max_skew * 2 or (delta * 0.6) > (est_tokens / 25000.0)
            ):
                return True, True
            return False, False

        if big_warm:
            return False, False
        return delta >= self.max_skew, False

    def _pick_hash_index_locked(self, anchor: bytes, healthy_indices: list[int]) -> int:
        if len(healthy_indices) == self.dp_size:
            return int.from_bytes(anchor[:8], "big") % self.dp_size
        return max(
            healthy_indices,
            key=lambda i: _step_hash(anchor, str(self.ports[i]).encode("ascii")),
        )

    def _lookup_chain_locked(self, hashes: list[bytes], now: float) -> tuple[int | None, int]:
        """Longest recorded prefix of a cumulative hash chain -> ``(backend index, position)``."""
        for pos in range(len(hashes) - 1, -1, -1):
            h = hashes[pos]
            entry = self._lru.get(h)
            if entry is None:
                continue
            idx, ts = entry[0], entry[1]
            if now - ts > self.ttl_s:
                del self._lru[h]
                continue
            if 0 <= idx < self.dp_size:
                self._lru.move_to_end(h)
                return idx, pos
        return None, -1

    def _lookup_longest_locked(self, hashes: list[bytes], now: float) -> int | None:
        return self._lookup_chain_locked(hashes, now)[0]

    def _record_hashes_locked(self, hashes: list[bytes], idx: int, now: float, *, chain: bool = False) -> None:
        if not hashes or not (0 <= idx < self.dp_size):
            return
        last = len(hashes) - 1
        for i, h in enumerate(hashes):
            prev = self._lru.get(h)
            succ = prev[2] if prev is not None else None
            if succ is None and chain and i < last:
                succ = hashes[i + 1]
            self._lru[h] = (idx, now, succ)
            self._lru.move_to_end(h)
        while len(self._lru) > self.max_entries:
            self._lru.popitem(last=False)

    def _record_tail_locked(self, hashes: list[bytes], idx: int, now: float) -> None:
        """Record only the part of a chain that is not known yet, leaving the shared prefix alone."""
        known = -1
        for pos in range(len(hashes) - 1, -1, -1):
            entry = self._lru.get(hashes[pos])
            if entry is not None and (now - entry[1]) <= self.ttl_s:
                known = pos
                break
        self._record_hashes_locked(hashes[known + 1:], idx, now, chain=True)

    def _is_branch_locked(self, hashes: list[bytes], pos: int) -> bool:
        if pos < 0 or pos >= len(hashes) - 1:
            return False
        h, nxt = hashes[pos], hashes[pos + 1]
        idx, ts, succ = self._lru[h]
        if succ is None:
            self._lru[h] = (idx, ts, nxt)
            return False
        return succ != nxt

    def acquire(
        self,
        path: str,
        payload: dict | None,
        *,
        healthy_ports: list[int] | tuple[int, ...] | None = None,
        exclude_ports: set[int] | list[int] | tuple[int, ...] | None = None,
        raw_len: int = 0,
        headers=None,
    ) -> DualLease:
        excluded_set = {int(p) for p in exclude_ports} if exclude_ports else set()
        if healthy_ports is None:
            raw_healthy_indices = [i for i, p in enumerate(self.ports) if p not in excluded_set]
        else:
            healthy_set = {int(p) for p in healthy_ports} - excluded_set
            raw_healthy_indices = [i for i, p in enumerate(self.ports) if p in healthy_set]

        if not raw_healthy_indices:
            return DualLease(index=None, port=None, reason="no_healthy_backend")

        norm_path = path.rstrip("/") if isinstance(path, str) else ""
        if norm_path not in ROUTABLE_PATHS:
            est_tokens = max(1, int(raw_len) // 4) if raw_len > 0 else 1
            now = self._clock()
            with self._lock:
                healthy_indices = [i for i in raw_healthy_indices if self.ports[i] not in self._drained_ports]
                if not healthy_indices:
                    return DualLease(index=None, port=None, reason="no_healthy_backend")
                rid = response_id_from_path(norm_path)
                idx: int | None = None
                reason = "passthrough"
                if rid is not None:
                    resp_key = _step_hash(b"resp_id:v1", rid.encode("utf-8"))
                    owner = self._lookup_longest_locked([resp_key], now)
                    if owner is not None:
                        if owner in healthy_indices:
                            idx = owner
                            reason = "pinned_path"
                        else:
                            idx = self._pick_least_loaded_locked(healthy_indices, now)
                            is_drained = self.ports[owner] in self._drained_ports
                            reason = "drain_failover" if is_drained else "failover"
                            self._failovers += 1
                            if is_drained:
                                self._drain_failovers += 1
                if idx is None:
                    idx = self._pick_least_loaded_locked(healthy_indices, now)
                self._inflight_reqs[idx] += 1
                self._inflight_tokens[idx] += est_tokens
            return DualLease(
                index=idx,
                port=self.ports[idx],
                reason=reason,
                est_tokens=est_tokens,
                tracked=True,
            )

        est_tokens = estimate_text_tokens(payload, raw_len)
        pinned_keys, primary_hashes, session_keys, fallback_hashes = extract_routing_keys(
            payload, norm_path, headers=headers
        )
        nosys_hashes, is_multi_turn = extract_nosys_fallback_hashes(payload, norm_path)
        now = self._clock()
        has_any_key = bool(pinned_keys or primary_hashes or session_keys or fallback_hashes or nosys_hashes)
        has_prefix = bool(primary_hashes or fallback_hashes or nosys_hashes)
        anchor_key = (
            fallback_hashes[0]
            if fallback_hashes
            else (primary_hashes[0] if primary_hashes else (session_keys[0] if session_keys else None))
        )

        with self._lock:
            healthy_indices = [i for i in raw_healthy_indices if self.ports[i] not in self._drained_ports]
            if not healthy_indices:
                return DualLease(index=None, port=None, reason="no_healthy_backend")

            pinned_idx = self._lookup_longest_locked(pinned_keys, now)
            prefix_idx, pos = self._lookup_chain_locked(primary_hashes, now)
            matched_chain = primary_hashes
            via_nosys = False
            if prefix_idx is None:
                prefix_idx, pos = self._lookup_chain_locked(fallback_hashes, now)
                matched_chain = fallback_hashes
            if prefix_idx is None and is_multi_turn and nosys_hashes:
                prefix_idx, pos = self._lookup_chain_locked(nosys_hashes, now)
                if prefix_idx is not None:
                    matched_chain = nosys_hashes
                    via_nosys = True
            session_idx = self._lookup_longest_locked(session_keys, now)
            branch = (
                pinned_idx is None
                and prefix_idx is not None
                and self._is_branch_locked(matched_chain, pos)
            )
            root_branch = branch and pos == 0
            branch_tail = False

            min_load = min(self._effective_load_locked(i, now)[0] for i in healthy_indices)
            idx = None
            reason = ""
            had_home = False
            new_prefix = False

            if pinned_idx is not None:
                had_home = True
                if pinned_idx in healthy_indices:
                    idx, reason = pinned_idx, "sticky_hit"
                    self._hits += 1
                else:
                    idx = self._pick_least_loaded_locked(healthy_indices, now)
                    is_drained = self.ports[pinned_idx] in self._drained_ports
                    reason = "drain_failover" if is_drained else "failover"
                    self._failovers += 1
                    if is_drained:
                        self._drain_failovers += 1
            elif root_branch and not (
                prefix_idx in healthy_indices and self._effective_load_locked(prefix_idx, now)[0] <= min_load
            ):
                branch_tail = True
                idx, reason = self._pick_least_loaded_locked(healthy_indices, now), "branch_spread"
                self._branch_spreads += 1
                self._misses += 1
                self._miss_reasons["branch_spread"] += 1
            elif prefix_idx is not None:
                had_home = True
                branch_tail = branch
                if prefix_idx not in healthy_indices:
                    idx = self._pick_least_loaded_locked(healthy_indices, now)
                    is_drained = self.ports[prefix_idx] in self._drained_ports
                    reason = "drain_failover" if is_drained else "failover"
                    self._failovers += 1
                    if is_drained:
                        self._drain_failovers += 1
                else:
                    big_warm = self.skew_exempt_tokens > 0 and est_tokens >= self.skew_exempt_tokens
                    spill, cost_aware = self._should_spill_locked(
                        prefix_idx, healthy_indices, now, est_tokens=est_tokens, big_warm=big_warm
                    )
                    if spill:
                        idx, reason = self._pick_least_loaded_locked(healthy_indices, now), "overload_fallback"
                        self._overload_fallbacks += 1
                        if cost_aware:
                            self._cost_aware_spills += 1
                    else:
                        idx, reason = prefix_idx, "sticky_hit"
                        self._hits += 1
                        if via_nosys:
                            self._nosys_fallback_hits += 1
            elif session_idx is not None and not has_prefix:
                had_home = True
                if session_idx not in healthy_indices:
                    idx = self._pick_least_loaded_locked(healthy_indices, now)
                    is_drained = self.ports[session_idx] in self._drained_ports
                    reason = "drain_failover" if is_drained else "failover"
                    self._failovers += 1
                    if is_drained:
                        self._drain_failovers += 1
                else:
                    spill, _ = self._should_spill_locked(
                        session_idx, healthy_indices, now, est_tokens=est_tokens, big_warm=False
                    )
                    if spill:
                        idx, reason = self._pick_least_loaded_locked(healthy_indices, now), "overload_fallback"
                        self._overload_fallbacks += 1
                    else:
                        idx, reason = session_idx, "sticky_hit"
                        self._hits += 1
            elif (
                session_idx is not None
                and session_idx in healthy_indices
                and self._effective_load_locked(session_idx, now)[0] <= min_load
            ):
                new_prefix = True
                idx, reason = session_idx, "sticky_hit"
                self._hits += 1
            else:
                new_prefix = True
                if session_idx is not None:
                    self._session_spreads += 1
                if not has_any_key and self.nokey_rank >= 0 and self.nokey_rank in healthy_indices:
                    target, miss_reason = self.nokey_rank, "nokey_pinned"
                elif self.miss_policy == "hash" and anchor_key is not None:
                    target, miss_reason = self._pick_hash_index_locked(anchor_key, healthy_indices), "hash_miss"
                else:
                    target, miss_reason = None, "least_loaded"
                target_spill = False
                if target is not None:
                    target_spill, _ = self._should_spill_locked(
                        target, healthy_indices, now, est_tokens=est_tokens, big_warm=False
                    )
                if target is not None and target_spill:
                    idx, reason = self._pick_least_loaded_locked(healthy_indices, now), "overload_fallback"
                    self._overload_fallbacks += 1
                else:
                    idx = target if target is not None else self._pick_least_loaded_locked(healthy_indices, now)
                    reason = miss_reason
                    self._misses += 1
                    if not has_any_key:
                        self._miss_reasons["no_key"] += 1
                    elif session_idx is not None:
                        self._miss_reasons["session_spread"] += 1
                    elif is_multi_turn:
                        self._miss_reasons["multi_turn_miss"] += 1
                    else:
                        self._miss_reasons["brand_new"] += 1

            if new_prefix:
                self._record_hashes_locked(session_keys, idx, now)
                self._record_hashes_locked(fallback_hashes, idx, now, chain=True)
                self._record_hashes_locked(primary_hashes, idx, now, chain=True)
                self._record_tail_locked(nosys_hashes, idx, now)
            elif branch_tail:
                self._record_tail_locked(fallback_hashes, idx, now)
                self._record_tail_locked(primary_hashes, idx, now)
                self._record_tail_locked(nosys_hashes, idx, now)

            self._inflight_reqs[idx] += 1
            self._inflight_tokens[idx] += est_tokens

        return DualLease(
            index=idx,
            port=self.ports[idx],
            reason=reason,
            hashes=primary_hashes,
            extra_keys=session_keys + fallback_hashes,
            est_tokens=est_tokens,
            tracked=True,
            had_home=had_home,
            n_session_keys=len(session_keys),
            tail_only=branch_tail,
            nosys_hashes=nosys_hashes,
        )

    def release(self, lease: DualLease | None, ok: bool = True, *, response_id: str | None = None) -> None:
        if lease is None or lease.released or not lease.tracked or lease.index is None:
            return
        lease.released = True
        now = self._clock()
        with self._lock:
            idx = lease.index
            if 0 <= idx < self.dp_size:
                self._inflight_reqs[idx] = max(0, self._inflight_reqs[idx] - 1)
                self._inflight_tokens[idx] = max(0, self._inflight_tokens[idx] - lease.est_tokens)
                if ok:
                    migrate = (
                        lease.reason != "overload_fallback"
                        or self.fallback_migrate
                        or not lease.had_home
                    )
                    if lease.tail_only:
                        migrate = False
                    if migrate:
                        n = lease.n_session_keys
                        self._record_hashes_locked(lease.extra_keys[:n], idx, now)
                        self._record_hashes_locked(lease.extra_keys[n:], idx, now, chain=True)
                        self._record_hashes_locked(lease.hashes, idx, now, chain=True)
                        self._record_tail_locked(lease.nosys_hashes, idx, now)
                    if isinstance(response_id, str) and response_id.strip():
                        resp_key = _step_hash(b"resp_id:v1", response_id.strip().encode("utf-8"))
                        self._record_hashes_locked([resp_key], idx, now)

    def stats(self, healthy_ports: list[int] | None = None) -> dict:
        with self._lock:
            routed = self._hits + self._misses + self._overload_fallbacks + self._failovers
            hit_rate = round(100.0 * self._hits / routed, 1) if routed > 0 else 0.0
            return {
                "enabled": True,
                "mode": "hyperflare-4x2",
                "dp_size": self.dp_size,
                "ports": list(self.ports),
                "healthy_ports": list(healthy_ports) if healthy_ports is not None else list(self.ports),
                "miss_policy": self.miss_policy,
                "nokey_rank": self.nokey_rank,
                "fallback_migrate": self.fallback_migrate,
                "skew_exempt_tokens": self.skew_exempt_tokens,
                "session_spreads": self._session_spreads,
                "branch_spreads": self._branch_spreads,
                "lru_size": len(self._lru),
                "inflight_reqs": list(self._inflight_reqs),
                "hits": self._hits,
                "misses": self._misses,
                "overload_fallbacks": self._overload_fallbacks,
                "failovers": self._failovers,
                "resets": self._resets,
                "sticky_hit_rate_pct": hit_rate,
                "drained_ports": sorted(self._drained_ports),
                "nosys_fallback_hits": self._nosys_fallback_hits,
                "cost_aware_spills": self._cost_aware_spills,
                "drain_failovers": self._drain_failovers,
                "miss_reasons": dict(self._miss_reasons),
                "backend_metrics": {
                    str(self.ports[i]): {
                        "active": m["active"],
                        "pending": m["pending"],
                        "reclaimable_kv_m": round((m["free_kv_tokens"] + m["cached_kv_tokens"]) / 1e6, 2),
                        "total_kv_m": round(m["total_kv_tokens"] / 1e6, 2),
                        "age_s": round(max(0.0, self._clock() - m["updated_at"]), 2),
                    }
                    for i, m in enumerate(self._backend_metrics)
                    if m is not None
                },
            }


def _is_safe_model_name(name: str) -> bool:
    return bool(name) and len(name) <= 256 and not any(ord(c) < 0x20 or ord(c) == 0x7F for c in name)


class LineBufferedModelRewriter:
    """Chunk-boundary-safe SSE / line-based response model rewriter with JSON escaping and bounded buffer."""

    def __init__(
        self,
        upstream_model: str,
        client_model: str,
        *,
        max_buf_bytes: int = MAX_REWRITER_BUF_BYTES,
    ):
        self.upstream_model = upstream_model
        self.client_model = client_model
        self.active = bool(
            _is_safe_model_name(upstream_model)
            and _is_safe_model_name(client_model)
            and upstream_model != client_model
        )
        self.max_buf_bytes = max(256, int(max_buf_bytes))
        self._guard_bytes = (
            len(f'"model": {json.dumps(upstream_model, ensure_ascii=False)}'.encode("utf-8")) + 16
            if self.active
            else 64
        )
        self._buf = b""

    def feed(self, chunk: bytes) -> bytes:
        if not self.active or not chunk:
            return chunk
        self._buf += chunk
        out_parts: list[bytes] = []
        if b"\n" in self._buf:
            head, self._buf = self._buf.rsplit(b"\n", 1)
            out_parts.append(rewrite_response_model(head + b"\n", self.upstream_model, self.client_model))
        if len(self._buf) > self.max_buf_bytes:
            tail_start = max(0, len(self._buf) - self._guard_bytes)
            pos = self._buf.rfind(b'"model"', tail_start)
            if pos >= 0:
                cut = pos
            else:
                cut = len(self._buf)
                for plen in range(6, 0, -1):
                    if self._buf.endswith(b'"model"'[:plen]):
                        cut = len(self._buf) - plen
                        break
            if cut > 0:
                head, self._buf = self._buf[:cut], self._buf[cut:]
                out_parts.append(rewrite_response_model(head, self.upstream_model, self.client_model))
        return b"".join(out_parts)

    def flush(self) -> bytes:
        if not self.active or not self._buf:
            return b""
        rem = self._buf
        self._buf = b""
        return rewrite_response_model(rem, self.upstream_model, self.client_model)


def rewrite_model_alias(
    body: bytes | None,
    payload: dict | None,
    upstream_model: str,
    aliases: tuple[str, ...] = DEFAULT_ALIASES,
) -> tuple[bytes | None, str]:
    """Transparently map client model alias to the backend's advertised model name."""
    if not body or not isinstance(payload, dict) or not upstream_model:
        return body, ""
    req_model = str(payload.get("model") or "")
    if req_model and req_model != upstream_model and req_model in aliases and upstream_model in aliases:
        updated = dict(payload)
        updated["model"] = upstream_model
        return json.dumps(updated, ensure_ascii=False).encode("utf-8"), req_model
    return body, ""


def rewrite_response_model(
    raw_body: bytes,
    upstream_model: str,
    client_model: str,
) -> bytes:
    """Restore the client's requested model alias in responses (JSON or SSE) with strict JSON escaping."""
    if (
        not raw_body
        or not _is_safe_model_name(upstream_model)
        or not _is_safe_model_name(client_model)
        or upstream_model == client_model
    ):
        return raw_body
    up_lit = json.dumps(upstream_model, ensure_ascii=False)
    cl_lit = json.dumps(client_model, ensure_ascii=False)
    src = f'"model":{up_lit}'.encode("utf-8")
    src_sp = f'"model": {up_lit}'.encode("utf-8")
    dst = f'"model":{cl_lit}'.encode("utf-8")
    dst_sp = f'"model": {cl_lit}'.encode("utf-8")
    return raw_body.replace(src, dst).replace(src_sp, dst_sp)


def augment_models_payload(raw_body: bytes, aliases: tuple[str, ...] = DEFAULT_ALIASES) -> bytes:
    """Advertise live backend model first (promoting canonical alias only for unversioned names)."""
    try:
        data = json.loads(raw_body)
    except ValueError:
        return raw_body
    if not isinstance(data, dict) or not isinstance(data.get("data"), list) or not data["data"]:
        return raw_body
    existing_ids = {str(item.get("id")) for item in data["data"] if isinstance(item, dict)}
    template = next((item for item in data["data"] if isinstance(item, dict)), None)
    if template is None:
        return raw_body
    live_primary = str(template.get("id") or "")
    changed = False
    for alias in aliases:
        if alias not in existing_ids:
            clone = dict(template)
            clone["id"] = alias
            data["data"].append(clone)
            existing_ids.add(alias)
            changed = True
    primary = live_primary if (live_primary and live_primary != "DeepSeek-V4.1-Flash" and live_primary in aliases) else aliases[0]
    if data["data"] and isinstance(data["data"][0], dict) and data["data"][0].get("id") != primary:
        data["data"].sort(key=lambda item: 0 if isinstance(item, dict) and item.get("id") == primary else 1)
        changed = True
    return json.dumps(data, ensure_ascii=False).encode("utf-8") if changed else raw_body


class BackendModeProbe:
    """Detects whether the host is currently running TP8 (:30000) or XFlare 4+4 (:30001/:30002)."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        tp8_port: int = 30000,
        hf_ports: tuple[int, ...] = (30001, 30002),
        tp8_key_fn=None,
        cache_ttl_s: float = 3.0,
        timeout_s: float = 2.0,
        fail_threshold: int = 2,
        clock=time.monotonic,
    ):
        self.host = host
        self.tp8_port = tp8_port
        self.hf_ports = tuple(hf_ports)
        self._tp8_key_fn = tp8_key_fn
        self.cache_ttl_s = cache_ttl_s
        self.timeout_s = timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._probe_lock = threading.Lock()
        self._refreshing = False
        self._stale = False
        self._cached_at = 0.0
        self._cached: dict | None = None
        self._last_live_key: tuple[str, tuple[int, ...]] | None = None
        self.fail_threshold = max(1, int(fail_threshold))
        self._timeout_fails: dict[int, int] = {}
        self._timed_out_ports: set[int] = set()
        self._last_hf_live: tuple[int, ...] = ()
        self._last_hf_model = ""
        self._on_switch_callbacks: list = []

    def on_backend_switch(self, callback) -> None:
        """Register a zero-arg callback (e.g. router.reset) invoked on mode switch or full outage."""
        with self._lock:
            self._on_switch_callbacks.append(callback)

    def _probe_models(self, port: int, auth_key: str | None = None) -> tuple[bool, str]:
        headers = {"Connection": "close"}
        if auth_key:
            headers["Authorization"] = f"Bearer {auth_key}"
        conn = http.client.HTTPConnection(self.host, port, timeout=self.timeout_s)
        try:
            conn.connect()
        except (OSError, http.client.HTTPException):
            conn.close()
            return False, ""
        try:
            conn.request("GET", "/health", headers=headers)
            health = conn.getresponse()
            health.read()
            if health.status >= 500:
                return False, ""
            conn.close()
            conn.request("GET", "/v1/models", headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return False, ""
            try:
                parsed = json.loads(raw)
                items = parsed.get("data") if isinstance(parsed, dict) else None
                if isinstance(items, list) and items and isinstance(items[0], dict):
                    return True, str(items[0].get("id") or "")
            except ValueError:
                pass
            return True, ""
        except TimeoutError:
            self._timed_out_ports.add(port)
            return False, ""
        except (OSError, http.client.HTTPException):
            return False, ""
        finally:
            conn.close()

    def invalidate(self) -> None:
        """Mark cached probe result stale without wiping `_cached`, preserving stale-while-revalidate."""
        with self._lock:
            self._cached_at = 0.0
            self._stale = True

    def _run_probe(self) -> dict:
        tp8_key = None
        if self._tp8_key_fn is not None:
            try:
                tp8_key = self._tp8_key_fn()
            except OSError:
                tp8_key = None

        tp8_ok, tp8_model = (
            self._probe_models(self.tp8_port, auth_key=tp8_key)
            if self.tp8_port > 0
            else (False, "")
        )
        if tp8_ok:
            self._last_hf_live = ()
            self._timeout_fails.clear()
            self._timed_out_ports.clear()
            result = {
                "mode": "tp8-dp8",
                "host": self.host,
                "port": self.tp8_port,
                "ports": [self.tp8_port],
                "online": True,
                "auth_required": True,
                "upstream_model": tp8_model or "DeepSeek-V4.1-Flash-1017",
                "label": "XFlare · TP8",
            }
        else:
            live_hf: list[int] = []
            hf_model = ""
            for p in self.hf_ports:
                self._timed_out_ports.discard(p)
                ok, model_id = self._probe_models(p, auth_key=None)
                if ok:
                    self._timeout_fails[p] = 0
                    live_hf.append(p)
                    if not hf_model and model_id:
                        hf_model = model_id
                    continue
                fails = self._timeout_fails.get(p, 0) + 1
                self._timeout_fails[p] = fails
                if p in self._timed_out_ports and p in self._last_hf_live and fails < self.fail_threshold:
                    live_hf.append(p)
            if not hf_model and live_hf:
                hf_model = self._last_hf_model
            self._last_hf_live = tuple(live_hf)
            if hf_model:
                self._last_hf_model = hf_model
            if live_hf:
                result = {
                    "mode": "hyperflare-4x2",
                    "host": self.host,
                    "port": live_hf[0],
                    "ports": live_hf,
                    "online": True,
                    "auth_required": False,
                    "upstream_model": hf_model or "DeepSeek-V4.1-Flash",
                    "label": (
                        "XFlare · TP4"
                        if len(self.hf_ports) == 1
                        else f"XFlare 4+4 Cluster ({len(live_hf)}/{len(self.hf_ports)})"
                    ),
                }
            else:
                result = {
                    "mode": "tp8-dp8",
                    "host": self.host,
                    "port": self.tp8_port,
                    "ports": [],
                    "online": False,
                    "auth_required": True,
                    "upstream_model": "",
                    "label": "XFlare · TP8",
                }

        callbacks = []
        with self._lock:
            self._cached = result
            self._cached_at = self._clock()
            self._stale = False
            new_key = (result["mode"], tuple(result["ports"])) if result["online"] else None
            if new_key is not None and self._last_live_key is not None and new_key[0] != self._last_live_key[0]:
                callbacks = list(self._on_switch_callbacks)
            elif new_key is None and self._last_live_key is not None:
                callbacks = list(self._on_switch_callbacks)
            self._last_live_key = new_key
        for cb in callbacks:
            try:
                cb()
            except Exception:
                pass
        return dict(result)

    def detect(self) -> dict:
        now = self._clock()
        with self._lock:
            if self._cached is not None and not self._stale and (now - self._cached_at) < self.cache_ttl_s:
                return dict(self._cached)
            if self._refreshing and self._cached is not None and self._cached.get("online"):
                return dict(self._cached)

        with self._probe_lock:
            now = self._clock()
            with self._lock:
                if self._cached is not None and not self._stale and (now - self._cached_at) < self.cache_ttl_s:
                    return dict(self._cached)
                self._refreshing = True
            try:
                return self._run_probe()
            finally:
                with self._lock:
                    self._refreshing = False


def make_standalone_dual_proxy_handler(
    probe: BackendModeProbe,
    hf_router: HyperFlareDualRouter,
    *,
    api_key: str | None = None,
    tp8_backend_key: str | None = None,
):
    """Standalone HTTP proxy handler used for offline end-to-end mock testing."""

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        timeout = 30.0

        def log_message(self, *_args):
            pass

        def _send_json(self, code: int, obj: dict):
            self.close_connection = True
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            self._dispatch()

        def do_POST(self):
            self._dispatch()

        def _dispatch(self):
            length, is_chunked, framing_ok = parse_content_length_and_te(self.headers)
            if not framing_ok or is_chunked or length is None:
                return self._send_json(400, {"error": "invalid Content-Length or Transfer-Encoding"})

            parsed = urlsplit(self.path)
            raw_decoded = unquote(unquote(parsed.path))
            target = probe.detect()

            if self.command == "GET" and raw_decoded in ("/health", "/healthz"):
                return self._send_json(
                    200,
                    {
                        "proxy": "ok",
                        "backend_online": target["online"],
                        "backend_mode": target["mode"],
                        "backend_port": target["port"],
                        "backend_ports": target["ports"],
                        "backend_label": target["label"],
                        "dp_router": hf_router.stats(target["ports"])
                        if target["mode"] == "hyperflare-4x2"
                        else {"mode": "tp8-dp8", "dp_size": 8},
                    },
                )

            norm_v1_path = normalize_v1_path(parsed.path)
            if norm_v1_path is None:
                return self._send_json(404, {"error": "only /v1/ paths allowed"})

            if api_key is not None:
                auth = self.headers.get("Authorization", "")
                supplied = (
                    auth[7:].strip()
                    if auth.lower().startswith("bearer ")
                    else self.headers.get("x-api-key", "").strip()
                )
                if not supplied or not hmac.compare_digest(supplied, api_key):
                    return self._send_json(401, {"error": "invalid API key"})

            if length < 0 or length > MAX_BODY_BYTES:
                return self._send_json(413, {"error": "request body too large"})
            body = self.rfile.read(length) if length > 0 else None
            if length > 0 and (body is None or len(body) != length):
                return self._send_json(400, {"error": "incomplete request body"})

            payload = None
            if body:
                try:
                    parsed_body = json.loads(body)
                    if isinstance(parsed_body, dict):
                        payload = parsed_body
                except ValueError:
                    pass

            if not target["online"]:
                probe.invalidate()
                target = probe.detect()
            if not target["online"]:
                return self._send_json(502, {"error": "inference backend unavailable"})

            tried_ports: set[int] = set()
            for attempt in range(2):
                lease: DualLease | None = None
                conn: http.client.HTTPConnection | None = None
                status_code = 502
                captured_resp_id: str | None = None
                retry_next_backend = False
                try:
                    dest_port = target["port"]
                    if target["mode"] == "hyperflare-4x2":
                        lease = hf_router.acquire(
                            norm_v1_path,
                            payload,
                            healthy_ports=target["ports"],
                            exclude_ports=tried_ports if tried_ports else None,
                            raw_len=len(body) if body else 0,
                            headers=self.headers,
                        )
                        if lease.port is None:
                            return self._send_json(502, {"error": "no healthy xflare backend"})
                        dest_port = lease.port
                    tried_ports.add(dest_port)
                    out_body, client_model = rewrite_model_alias(body, payload, target["upstream_model"])

                    fwd_headers = {
                        k: v
                        for k, v in self.headers.items()
                        if k.lower() not in (HOP_HEADERS | {"host", "authorization", "x-api-key", "accept-encoding"})
                    }
                    fwd_headers["Host"] = f"{target['host']}:{dest_port}"
                    fwd_headers["Accept-Encoding"] = "identity"
                    if out_body is not None:
                        fwd_headers["Content-Length"] = str(len(out_body))
                    if target["auth_required"] and tp8_backend_key:
                        fwd_headers["Authorization"] = f"Bearer {tp8_backend_key}"

                    fwd_path = quote(norm_v1_path, safe="/:@!$&'()*+,;=-._~")
                    req_path = fwd_path + ("?" + parsed.query if parsed.query else "")

                    conn = http.client.HTTPConnection(target["host"], dest_port, timeout=15)
                    try:
                        conn.connect()
                        conn.request(self.command, req_path, body=out_body, headers=fwd_headers)
                        resp = conn.getresponse()
                    except ValueError:
                        if lease is not None:
                            hf_router.release(lease, ok=False)
                        return self._send_json(400, {"error": "invalid request URL or headers"})
                    except (OSError, http.client.HTTPException):
                        if lease is not None:
                            hf_router.release(lease, ok=False)
                        if attempt == 0:
                            probe.invalidate()
                            target = probe.detect()
                            if target["online"]:
                                retry_next_backend = True
                        if not retry_next_backend:
                            return self._send_json(502, {"error": "upstream connect failed"})

                    if not retry_next_backend:
                        status_code = resp.status
                        raw_resp = resp.read()
                        if norm_v1_path.rstrip("/") == "/v1/responses" and 200 <= status_code < 300:
                            captured_resp_id = extract_response_id(raw_resp)
                        if self.command == "GET" and norm_v1_path == "/v1/models" and status_code == 200:
                            raw_resp = augment_models_payload(raw_resp)
                        elif client_model and status_code == 200:
                            raw_resp = rewrite_response_model(raw_resp, target["upstream_model"], client_model)
                        self.send_response(resp.status, resp.reason)
                        for k, v in resp.getheaders():
                            if k.lower() not in RESP_SKIP_HEADERS:
                                self.send_header(k, v)
                        self.send_header("Content-Length", str(len(raw_resp)))
                        if lease is not None and lease.index is not None:
                            self.send_header("X-XFlare-Backend-Mode", target["mode"])
                            self.send_header("X-XFlare-Backend-Port", str(dest_port))
                            self.send_header("X-XFlare-DP-Rank", str(lease.index))
                            self.send_header("X-XFlare-DP-Route", lease.reason)
                        self.end_headers()
                        self.wfile.write(raw_resp)
                        return
                except (OSError, http.client.HTTPException):
                    self._send_json(502, {"error": "upstream request failed"})
                    return
                finally:
                    if conn is not None:
                        try:
                            conn.close()
                        except OSError:
                            pass
                    if lease is not None:
                        hf_router.release(
                            lease,
                            ok=(200 <= status_code < 300),
                            response_id=captured_resp_id,
                        )
                if retry_next_backend:
                    continue

    return Handler


def start_standalone_dual_proxy(
    probe: BackendModeProbe,
    hf_router: HyperFlareDualRouter,
    *,
    host: str = "127.0.0.1",
    port: int = 0,
    api_key: str | None = None,
    tp8_backend_key: str | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread, int]:
    server = ThreadingHTTPServer(
        (host, port),
        make_standalone_dual_proxy_handler(
            probe, hf_router, api_key=api_key, tp8_backend_key=tp8_backend_key
        ),
    )
    bound_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, bound_port
