# SPDX-License-Identifier: Apache-2.0
"""Phase 4 (P5) live integration tests for the pure-Rust `xflare-gateway` binary.

Verifies:
  1. Cross-protocol PNG re-encode (`lvl=1 -> lvl=9`) `CanonicalImageLru` rewriting across
     `/v1/chat/completions`, Anthropic `/v1/messages`, and OpenAI `/v1/responses` (byte-for-byte
     identical outbound Data-URI -> 100% unpatched `xflare-serve` prefix KV hit; 1px change differs).
  2. TRUE zero-buffer streaming on `/v1/responses` and `/v1/messages` (first delta arrives BEFORE
     upstream sends final chunk; upstream strictly receives `stream: true`).
  3. Double-Parse Guard: backend native structured `delta.tool_calls` pass through untouched.
  4. Security: RFC 9112 `CL.TE` smuggling rejected (400), path traversal rejected (404),
     fail-closed auth (`Bearer` & `x-api-key`), expired key (401), quota-exceeded key (402).
  5. Client disconnect immediately closes upstream TCP connection (`client_cancels >= 1`).
"""

from __future__ import annotations

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENV_TARGET_BIN = Path("/data/fast/nvme1/xflare-env/target/release/xflare-gateway")
LOCAL_TARGET_BIN = REPO_ROOT / "target/release/xflare-gateway"


def _gateway_bin() -> Path:
    if ENV_TARGET_BIN.is_file():
        return ENV_TARGET_BIN
    return LOCAL_TARGET_BIN


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_png_bytes(level: int, tweak_pixel: bool = False) -> bytes:
    w, h = 48, 48
    rows = []
    for y in range(h):
        row = bytearray([0])  # filter type 0
        for x in range(w):
            r = (x * 5) & 0xFF
            g = (y * 5) & 0xFF
            b = ((x + y) * 3) & 0xFF
            if tweak_pixel and x == 10 and y == 10:
                r, g, b = 255, 0, 128
            row.extend((r, g, b))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level))
        + chunk(b"IEND", b"")
    )


def _extract_first_image_url(payload: dict) -> str | None:
    for msg in payload.get("messages", []):
        content = msg.get("content")
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    iu = part.get("image_url")
                    if isinstance(iu, dict):
                        return iu.get("url")
                    if isinstance(iu, str):
                        return iu
    return None


class _MockBackendState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.received_payloads: list[dict] = []
        self.upstream_aborted_event = threading.Event()


def _start_mock_backend(state: _MockBackendState) -> tuple[ThreadingHTTPServer, int]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                body = json.dumps({
                    "object": "list",
                    "data": [{"id": "DeepSeek-V4.1-Flash-1214", "object": "model"}],
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_POST(self) -> None:
            n = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(n) if n > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            with state.lock:
                state.received_payloads.append(payload)

            user_txt = ""
            for m in payload.get("messages", []):
                c = m.get("content")
                if isinstance(c, str):
                    user_txt += " " + c
                elif isinstance(c, list):
                    for p in c:
                        if isinstance(p, dict) and isinstance(p.get("text"), str):
                            user_txt += " " + p["text"]

            if not payload.get("stream", False):
                resp = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": payload.get("model", "DeepSeek-V4.1-Flash-1214"),
                    "choices": [{
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "reasoning_content": "thought",
                            "content": "ok-nonstream",
                        },
                        "finish_reason": "stop",
                    }],
                    "usage": {
                        "prompt_tokens": 120,
                        "completion_tokens": 8,
                        "prompt_cache_hit_tokens": 100,
                    },
                }
                body = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            # Streaming SSE responses
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def send_sse(obj: dict | str) -> None:
                line = f"data: {obj}\n\n" if isinstance(obj, str) else f"data: {json.dumps(obj)}\n\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()

            try:
                if "SLOW_CANCEL_TEST" in user_txt:
                    send_sse({
                        "id": "c-slow",
                        "choices": [{"index": 0, "delta": {"content": "chunk0 "}, "finish_reason": None}],
                    })
                    for i in range(1, 40):
                        time.sleep(0.05)
                        send_sse({
                            "id": "c-slow",
                            "choices": [{"index": 0, "delta": {"content": f"tok{i} "}, "finish_reason": None}],
                        })
                    send_sse("[DONE]")
                    return

                if "NATIVE_TOOL_GUARD" in user_txt:
                    send_sse({
                        "id": "c-nt",
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": 0,
                                    "id": "call_native_99",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup",
                                        "arguments": '{"raw":"<｜DSML｜ calls>"}',
                                    },
                                }]
                            },
                            "finish_reason": None,
                        }],
                    })
                    send_sse({
                        "id": "c-nt",
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10, "prompt_cache_hit_tokens": 40},
                    })
                    send_sse("[DONE]")
                    return

                # True streaming with deliberate 0.35s gap between first and second chunks
                send_sse({
                    "id": "c-stream",
                    "choices": [{"index": 0, "delta": {"reasoning_content": "plan"}, "finish_reason": None}],
                })
                send_sse({
                    "id": "c-stream",
                    "choices": [{"index": 0, "delta": {"content": "ALPHA"}, "finish_reason": None}],
                })
                time.sleep(0.35)
                send_sse({
                    "id": "c-stream",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "tool_calls": [{
                                "index": 0,
                                "id": "call_tool_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
                            }]
                        },
                        "finish_reason": None,
                    }],
                })
                send_sse({
                    "id": "c-stream",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 15, "prompt_cache_hit_tokens": 180},
                })
                send_sse("[DONE]")
            except (BrokenPipeError, ConnectionResetError, OSError):
                state.upstream_aborted_event.set()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, port


@pytest.fixture(scope="module")
def live_gateway():
    gw_bin = _gateway_bin()
    assert gw_bin.is_file(), f"xflare-gateway binary not built at {gw_bin}"

    backend_state = _MockBackendState()
    mock_srv, mock_port = _start_mock_backend(backend_state)
    gw_port = _free_port()

    tmpdir = Path(tempfile.mkdtemp(prefix="xflare_gw_test_"))
    keys_file = tmpdir / "proxy-keys.json"
    keys_file.write_text(
        json.dumps({
            "version": 1,
            "keys": [
                {"id": "k_expired", "key": "xfk_expired_key", "expires_at": 1000, "max_requests": 0},
                {"id": "k_quota", "key": "xfk_quota_1", "expires_at": 0, "max_requests": 1},
            ],
        }),
        encoding="utf-8",
    )

    proc = subprocess.Popen(
        [
            str(gw_bin),
            "--host", "127.0.0.1",
            "--port", str(gw_port),
            "--backends", f"127.0.0.1:{mock_port}",
            "--api-key", "xfk_master_secret",
            "--keys-file", str(keys_file),
            "--aliases", "DeepSeek-V4.1-Flash",
            "--model-profile", "deepseek",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    base_url = f"http://127.0.0.1:{gw_port}"
    deadline = time.monotonic() + 10.0
    ready = False
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=1.0) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.05)
    assert ready, f"xflare-gateway failed to start: {proc.stderr.read() if proc.poll() is not None else ''}"

    try:
        yield base_url, gw_port, backend_state
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
        mock_srv.shutdown()
        mock_srv.server_close()


def _post_json(url: str, body: dict, headers: dict[str, str]) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
    )
    try:
        with urllib.request.urlopen(req, timeout=15.0) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", "replace")
        return e.code, json.loads(raw) if raw.startswith("{") else {"raw": raw}


def test_canonical_image_lru_png_lvl1_to_lvl9_across_all_three_protocols(live_gateway) -> None:
    base_url, _, state = live_gateway
    hdrs = {"Authorization": "Bearer xfk_master_secret"}
    anth_hdrs = {"x-api-key": "xfk_master_secret"}

    png1 = _make_png_bytes(level=1, tweak_pixel=False)
    png9 = _make_png_bytes(level=9, tweak_pixel=False)
    png_diff = _make_png_bytes(level=1, tweak_pixel=True)
    assert png1 != png9

    b64_1 = base64.b64encode(png1).decode("ascii")
    b64_9 = base64.b64encode(png9).decode("ascii")
    b64_diff = base64.b64encode(png_diff).decode("ascii")
    uri_1 = f"data:image/png;base64,{b64_1}"
    uri_9 = f"data:image/png;base64,{b64_9}"
    uri_diff = f"data:image/png;base64,{b64_diff}"

    start_idx = len(state.received_payloads)

    # 1. Chat with PNG lvl=1
    st, _ = _post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri_1}},
                {"type": "text", "text": "describe"},
            ]}],
        },
        hdrs,
    )
    assert st == 200

    # 2. Chat with re-encoded PNG lvl=9
    st, _ = _post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri_9}},
                {"type": "text", "text": "describe again"},
            ]}],
        },
        hdrs,
    )
    assert st == 200

    # 3. Anthropic /v1/messages with PNG lvl=9
    st, anth_resp = _post_json(
        f"{base_url}/v1/messages",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "max_tokens": 64,
            "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64_9}},
                {"type": "text", "text": "describe via anthropic"},
            ]}],
        },
        anth_hdrs,
    )
    assert st == 200
    assert anth_resp["type"] == "message"
    assert anth_resp["usage"]["cache_read_input_tokens"] == 100

    # 4. OpenAI /v1/responses with PNG lvl=9
    st, resp_obj = _post_json(
        f"{base_url}/v1/responses",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": False,
            "input": [{"role": "user", "content": [
                {"type": "input_image", "image_url": uri_9},
                {"type": "input_text", "text": "describe via responses"},
            ]}],
        },
        hdrs,
    )
    assert st == 200
    assert resp_obj["object"] == "response"
    assert resp_obj["usage"]["input_tokens_details"]["cached_tokens"] == 100

    # 5. Chat with 1-pixel modified PNG
    st, _ = _post_json(
        f"{base_url}/v1/chat/completions",
        {
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": False,
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": uri_diff}},
                {"type": "text", "text": "modified pixel"},
            ]}],
        },
        hdrs,
    )
    assert st == 200

    urls = [_extract_first_image_url(p) for p in state.received_payloads[start_idx : start_idx + 5]]
    assert urls[0] == uri_1
    assert urls[1] == uri_1, "Chat PNG lvl=9 MUST be rewritten to byte-identical lvl=1 canonical URI!"
    assert urls[2] == uri_1, "Anthropic PNG lvl=9 MUST be rewritten to byte-identical lvl=1 canonical URI!"
    assert urls[3] == uri_1, "Responses PNG lvl=9 MUST be rewritten to byte-identical lvl=1 canonical URI!"
    assert urls[4] == uri_diff and urls[4] != uri_1, "1-pixel difference MUST NOT collide!"


def test_true_streaming_responses_and_anthropic_messages_zero_buffering(live_gateway) -> None:
    base_url, _, state = live_gateway

    # 1. TRUE streaming /v1/responses
    before = len(state.received_payloads)
    req = urllib.request.Request(
        f"{base_url}/v1/responses",
        data=json.dumps({
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": True,
            "input": "stream weather tool",
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer xfk_master_secret",
        },
    )
    t0 = time.monotonic()
    first_delta_s = None
    seen_events: list[str] = []
    with urllib.request.urlopen(req, timeout=15.0) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if ln.startswith("event:"):
                ev = ln[6:].strip()
                seen_events.append(ev)
                if ev == "response.output_text.delta" and first_delta_s is None:
                    first_delta_s = time.monotonic() - t0
    total_s = time.monotonic() - t0
    assert state.received_payloads[before]["stream"] is True, "/v1/responses MUST stream upstream!"
    assert first_delta_s is not None and first_delta_s < 0.25, (
        f"/v1/responses buffered instead of true streaming! first_delta={first_delta_s:.3f}s total={total_s:.3f}s"
    )
    assert total_s >= 0.30
    assert "response.created" in seen_events
    assert "response.reasoning_summary_text.delta" in seen_events
    assert "response.output_text.delta" in seen_events
    assert "response.function_call_arguments.delta" in seen_events
    assert "response.completed" in seen_events

    # 2. TRUE streaming Anthropic /v1/messages
    req2 = urllib.request.Request(
        f"{base_url}/v1/messages",
        data=json.dumps({
            "model": "DeepSeek-V4.1-Flash-1214",
            "max_tokens": 64,
            "stream": True,
            "messages": [{"role": "user", "content": "stream anthropic tool"}],
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": "xfk_master_secret",
        },
    )
    t0 = time.monotonic()
    first_anth_delta_s = None
    anth_events: list[str] = []
    anth_delta_types: set[str] = set()
    with urllib.request.urlopen(req2, timeout=15.0) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if ln.startswith("event:"):
                anth_events.append(ln[6:].strip())
            elif ln.startswith("data:"):
                d = json.loads(ln[5:].strip())
                if d.get("type") == "content_block_delta":
                    dt = (d.get("delta") or {}).get("type", "")
                    anth_delta_types.add(dt)
                    if dt == "text_delta" and first_anth_delta_s is None:
                        first_anth_delta_s = time.monotonic() - t0
    assert first_anth_delta_s is not None and first_anth_delta_s < 0.25
    assert {"thinking_delta", "text_delta", "input_json_delta"}.issubset(anth_delta_types)
    assert "message_start" in anth_events and "message_stop" in anth_events


def test_double_parse_guard_preserves_native_tool_calls(live_gateway) -> None:
    base_url, _, _ = live_gateway
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": True,
            "messages": [{"role": "user", "content": "NATIVE_TOOL_GUARD"}],
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer xfk_master_secret",
        },
    )
    tool_chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=15.0) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            d = ln[5:].strip()
            if d == "[DONE]":
                break
            obj = json.loads(d)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            tcs = (ch.get("delta") or {}).get("tool_calls")
            if tcs:
                tool_chunks.extend(tcs)
    assert len(tool_chunks) == 1
    assert tool_chunks[0]["id"] == "call_native_99"
    assert tool_chunks[0]["function"]["arguments"] == '{"raw":"<｜DSML｜ calls>"}'
    assert usage["prompt_tokens_details"]["cached_tokens"] == 40


def test_security_cl_te_traversal_auth_and_client_disconnect_cancel(live_gateway) -> None:
    base_url, gw_port, state = live_gateway

    # 1. Raw TCP CL.TE smuggling -> MUST be rejected with 400!
    with socket.create_connection(("127.0.0.1", gw_port), timeout=5.0) as s:
        raw_req = (
            b"POST /v1/chat/completions HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer xfk_master_secret\r\n"
            b"Content-Length: 5\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"\r\n"
            b"0\r\n\r\n"
        )
        s.sendall(raw_req)
        resp_head = s.recv(512).decode("latin-1", "replace")
    assert "400" in resp_head.splitlines()[0], f"CL.TE must return 400, got: {resp_head!r}"

    # 2. Path traversal -> 404
    st, _ = _post_json(
        f"{base_url}/v1/%2e%2e/secret",
        {"hello": "world"},
        {"Authorization": "Bearer xfk_master_secret"},
    )
    assert st == 404

    # 3. Auth checks: missing (401), expired (401), quota=1 (200 then 402)
    st, _ = _post_json(f"{base_url}/v1/chat/completions", {"messages": []}, {})
    assert st == 401
    st, _ = _post_json(
        f"{base_url}/v1/chat/completions",
        {"messages": []},
        {"x-api-key": "xfk_expired_key"},
    )
    assert st == 401
    st1, _ = _post_json(
        f"{base_url}/v1/chat/completions",
        {"model": "DeepSeek-V4.1-Flash-1214", "stream": False, "messages": [{"role": "user", "content": "hi"}]},
        {"x-api-key": "xfk_quota_1"},
    )
    assert st1 == 200
    st2, _ = _post_json(
        f"{base_url}/v1/chat/completions",
        {"model": "DeepSeek-V4.1-Flash-1214", "stream": False, "messages": [{"role": "user", "content": "hi2"}]},
        {"x-api-key": "xfk_quota_1"},
    )
    assert st2 == 402

    # 4. Client disconnect immediately aborts upstream TCP stream
    state.upstream_aborted_event.clear()
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps({
            "model": "DeepSeek-V4.1-Flash-1214",
            "stream": True,
            "messages": [{"role": "user", "content": "SLOW_CANCEL_TEST"}],
        }).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer xfk_master_secret",
        },
    )
    with urllib.request.urlopen(req, timeout=10.0) as r:
        line = r.readline().decode("utf-8", "replace")
        assert "chunk0" in line
    # Close immediately after 1st chunk; upstream must abort quickly!
    assert state.upstream_aborted_event.wait(timeout=1.5), "Upstream was NOT closed on client disconnect!"
    with urllib.request.urlopen(f"{base_url}/metrics?format=json", timeout=5.0) as r:
        metrics = json.loads(r.read().decode("utf-8"))
    assert metrics["client_cancels"] >= 1
    assert metrics["vision_cache"]["rewrites"] >= 3
