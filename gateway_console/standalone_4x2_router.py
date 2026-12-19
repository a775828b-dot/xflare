#!/usr/bin/env python3
"""Standalone production HTTP/1.1 Keep-Alive streaming OpenAI `/v1/*` router for HyperFlare.

Supports both HyperFlare 4+4 (`2xTP4`, e.g. `--ports 30001,30002`) and single-instance TP8
(`--ports 30000`) behind a single unified `:8000/v1` endpoint.

Zero external dependencies (Python 3.10+ stdlib only) and zero dependency on `external_proxy`:
  - Full HTTP/1.1 Keep-Alive + `TCP_NODELAY` (client & upstream) + per-backend upstream
    connection pooling + chunked SSE streaming (`Transfer-Encoding: chunked`), avoiding
    per-request TCP/SSH-tunnel reconnect stalls while remaining backward-compatible with
    HTTP/1.0 and `Connection: close` clients.
  - Multi-turn prefix-sticky routing (BLAKE2b cumulative hash, skipping shared system/developer
    prefixes and salting `tools` so concurrent agents spread evenly while multi-turn sessions
    stay pinned to their warm continuation-state KV instance).
  - Single-flight + stale-while-revalidate backend health probing (eliminates 32-way TTL
    thundering-herd stalls) with automatic failover when one TP4 instance restarts/degrades.
  - True chunk-by-chunk SSE streaming (`read1(65536)` + `flush()`) with chunk-boundary-safe
    `LineBufferedModelRewriter` for transparent model-name aliasing.
  - Optional Bearer / `x-api-key` authentication (`--api-key`, `--api-key-file`, or `ROUTER_API_KEY`).

Examples:
    # 4+4 (2xTP4)
    python3 deploy/standalone_4x2_router.py --host 0.0.0.0 --port 8000 --ports 30001,30002
    # Single-instance TP8
    python3 deploy/standalone_4x2_router.py --host 0.0.0.0 --port 8000 --ports 30000 --max-inflight 32
"""

from __future__ import annotations

import argparse
from collections import deque
import hmac
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import sys
import threading
import time
from urllib.parse import parse_qs, unquote, urlsplit

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import xflare_dual_proxy as dp

MAX_BODY_BYTES = 64 * 1024 * 1024
DEFAULT_KEEPALIVE_TIMEOUT_S = 65.0
DEFAULT_UPSTREAM_POOL_MAX_IDLE = 64
DEFAULT_UPSTREAM_POOL_IDLE_TTL_S = 30.0
DEFAULT_METRICS_POLL_S = 1.5
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})


def _set_tcp_nodelay(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass


class _UpstreamConnPool:
    """Thread-safe per-(host, port) LIFO pool of HTTP/1.1 Keep-Alive connections."""

    def __init__(
        self,
        *,
        max_idle_per_target: int = DEFAULT_UPSTREAM_POOL_MAX_IDLE,
        idle_ttl_s: float = DEFAULT_UPSTREAM_POOL_IDLE_TTL_S,
    ) -> None:
        self._max_idle = max(1, int(max_idle_per_target))
        self._idle_ttl_s = max(1.0, float(idle_ttl_s))
        self._lock = threading.Lock()
        self._pools: dict[tuple[str, int], deque[tuple[http.client.HTTPConnection, float]]] = {}

    def acquire(
        self, host: str, port: int, *, connect_timeout_s: float
    ) -> tuple[http.client.HTTPConnection, bool]:
        key = (host, port)
        now = time.monotonic()
        stale: list[http.client.HTTPConnection] = []
        chosen: http.client.HTTPConnection | None = None
        with self._lock:
            q = self._pools.get(key)
            while q:
                conn, ts = q.pop()  # LIFO: freshest warm socket first
                if conn.sock is not None and (now - ts) < self._idle_ttl_s:
                    chosen = conn
                    break
                stale.append(conn)
        for c in stale:
            try:
                c.close()
            except OSError:
                pass
        if chosen is not None:
            return chosen, True

        conn = http.client.HTTPConnection(host, port, timeout=connect_timeout_s)
        conn.connect()
        _set_tcp_nodelay(conn.sock)
        return conn, False

    def release(
        self, host: str, port: int, conn: http.client.HTTPConnection, *, reusable: bool
    ) -> None:
        if not reusable or conn.sock is None:
            try:
                conn.close()
            except OSError:
                pass
            return
        key = (host, port)
        evicted: http.client.HTTPConnection | None = None
        with self._lock:
            q = self._pools.setdefault(key, deque())
            if len(q) >= self._max_idle:
                evicted, _ = q.popleft()
            q.append((conn, time.monotonic()))
        if evicted is not None:
            try:
                evicted.close()
            except OSError:
                pass

    def close_all(self) -> None:
        conns: list[http.client.HTTPConnection] = []
        with self._lock:
            for q in self._pools.values():
                while q:
                    c, _ = q.popleft()
                    conns.append(c)
            self._pools.clear()
        for c in conns:
            try:
                c.close()
            except OSError:
                pass


class ApiKeyAuthorizer:
    """Thread-safe hot-reloading authorizer for a permanent master key + JSON sub-keys file.

    Sub-keys are stored in the companion JSON format produced by ProxyKeyStore
    (`{"version": 1, "keys": [{"id": ..., "key": ..., "expires_at": 0}, ...]}`).
    Hot-reloads automatically on `(mtime_ns, size)` change with zero router restart.
    """

    def __init__(
        self,
        *,
        master_key: str | None = None,
        keys_file: Path | str | None = None,
    ) -> None:
        self.master_key: str | None = (master_key or "").strip() or None
        self.keys_file: Path | None = Path(keys_file) if keys_file else None
        self._lock = threading.Lock()
        self._cache_sig: tuple[int, int] | None = None
        self._cache_keys: tuple[tuple[str, float], ...] = ()

    @property
    def enabled(self) -> bool:
        return bool(self.master_key) or (self.keys_file is not None and self.keys_file.is_file())

    def _load_extra_keys(self) -> tuple[tuple[str, float], ...]:
        if self.keys_file is None:
            return ()
        try:
            st = self.keys_file.stat()
            sig = (st.st_mtime_ns, st.st_size)
        except OSError:
            with self._lock:
                self._cache_sig = None
                self._cache_keys = ()
            return ()
        with self._lock:
            if self._cache_sig == sig:
                return self._cache_keys
        parsed: list[tuple[str, float]] = []
        try:
            raw = json.loads(self.keys_file.read_text(encoding="utf-8"))
            items = raw.get("keys", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
            for item in items:
                if isinstance(item, dict):
                    k = str(item.get("key") or "").strip()
                    if not k:
                        continue
                    try:
                        exp = float(item.get("expires_at") or 0)
                    except (TypeError, ValueError):
                        exp = 0.0
                    parsed.append((k, exp))
        except (OSError, ValueError):
            parsed = []
        result = tuple(parsed)
        with self._lock:
            self._cache_sig = sig
            self._cache_keys = result
        return result

    def extra_key_count(self) -> int:
        now = time.time()
        return sum(1 for _k, exp in self._load_extra_keys() if not exp or now < exp)

    def verify(self, supplied: str, *, now: float | None = None) -> bool:
        extras = self._load_extra_keys()
        if not self.master_key and not extras:
            return True
        if not supplied:
            return False
        matched = False
        if self.master_key and hmac.compare_digest(supplied, self.master_key):
            matched = True
        cur = time.time() if now is None else now
        for key, exp in extras:
            if hmac.compare_digest(supplied, key):
                if not exp or cur < exp:
                    matched = True
        return matched

    def verify_master(self, supplied: str) -> bool:
        if not self.master_key:
            return not self.enabled
        return bool(supplied) and hmac.compare_digest(supplied, self.master_key)


class _BackendMetricsPoller:
    """Background daemon polling `/metrics` on each backend every ~1.5s for queue & KV-aware routing."""

    _WANTED = frozenset({
        "flare_active_requests",
        "flare_pending_requests",
        "flare_free_kv_tokens",
        "flare_cached_kv_tokens",
        "flare_total_kv_tokens",
    })

    def __init__(
        self,
        *,
        host: str,
        ports: tuple[int, ...],
        router: dp.HyperFlareDualRouter,
        interval_s: float = DEFAULT_METRICS_POLL_S,
        timeout_s: float = 1.0,
    ) -> None:
        self._host = host
        self._ports = tuple(int(p) for p in ports)
        self._router = router
        self._interval_s = max(0.2, float(interval_s))
        self._timeout_s = max(0.2, float(timeout_s))
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None or not self._ports:
            return
        self._thread = threading.Thread(target=self._run, name="router-metrics-poller", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def poll_once(self) -> None:
        for port in self._ports:
            if self._stop.is_set():
                return
            conn = http.client.HTTPConnection(self._host, port, timeout=self._timeout_s)
            try:
                conn.request("GET", "/metrics", headers={"Connection": "close"})
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status != 200 or not raw:
                    continue
                vals: dict[str, int] = {}
                for line in raw.decode("utf-8", errors="ignore").splitlines():
                    if not line or line.startswith("#"):
                        continue
                    k, sep, v = line.rpartition(" ")
                    if sep and k in self._WANTED:
                        try:
                            vals[k] = int(float(v))
                        except ValueError:
                            pass
                if vals:
                    self._router.update_backend_metrics(
                        port,
                        active=vals.get("flare_active_requests", 0),
                        pending=vals.get("flare_pending_requests", 0),
                        free_kv_tokens=vals.get("flare_free_kv_tokens", 0),
                        cached_kv_tokens=vals.get("flare_cached_kv_tokens", 0),
                        total_kv_tokens=vals.get("flare_total_kv_tokens", 0),
                    )
            except (OSError, http.client.HTTPException):
                pass
            finally:
                try:
                    conn.close()
                except OSError:
                    pass

    def _run(self) -> None:
        while not self._stop.is_set():
            self.poll_once()
            self._stop.wait(self._interval_s)


class StreamingRouterHTTPServer(ThreadingHTTPServer):
    request_queue_size = 256
    daemon_threads = True
    allow_reuse_address = True

    def server_close(self) -> None:
        poller = getattr(self, "_metrics_poller", None)
        if poller is not None:
            poller.stop()
        pool = getattr(self.RequestHandlerClass, "_upstream_pool", None)
        if pool is not None:
            pool.close_all()
        super().server_close()


def make_streaming_router_handler(
    probe: dp.BackendModeProbe,
    router: dp.HyperFlareDualRouter,
    *,
    api_key: str | None = None,
    api_keys_file: Path | str | None = None,
    upstream_timeout_s: float = 1800.0,
    connect_timeout_s: float = 15.0,
    keepalive_timeout_s: float = DEFAULT_KEEPALIVE_TIMEOUT_S,
):
    """Build an HTTP/1.1 Keep-Alive handler supporting full SSE streaming + JSON passthrough."""

    upstream_pool = _UpstreamConnPool()
    authorizer = ApiKeyAuthorizer(master_key=api_key, keys_file=api_keys_file)
    conn_stats_lock = threading.Lock()
    conn_stats = {
        "idle_keepalive_resets": 0,
        "active_client_disconnects": 0,
        "upstream_errors": 0,
    }

    def _inc_conn_stat(key: str) -> None:
        with conn_stats_lock:
            conn_stats[key] = conn_stats.get(key, 0) + 1

    def _get_conn_stats() -> dict:
        with conn_stats_lock:
            return dict(conn_stats)

    class Handler(BaseHTTPRequestHandler):
        server_version = "HyperFlareRouter/1.2"
        protocol_version = "HTTP/1.1"
        timeout = keepalive_timeout_s
        _upstream_pool = upstream_pool

        def setup(self) -> None:
            super().setup()
            self._in_active_request = False
            _set_tcp_nodelay(self.connection)

        def handle_one_request(self) -> None:
            """Silently absorb idle Keep-Alive peer resets/timeouts without flooding stderr tracebacks."""
            self._in_active_request = False
            try:
                super().handle_one_request()
            except (ConnectionResetError, BrokenPipeError, TimeoutError, socket.timeout):
                self.close_connection = True
                if self._in_active_request:
                    _inc_conn_stat("active_client_disconnects")
                else:
                    _inc_conn_stat("idle_keepalive_resets")
            except OSError:
                self.close_connection = True
                if self._in_active_request:
                    _inc_conn_stat("active_client_disconnects")
                else:
                    _inc_conn_stat("idle_keepalive_resets")

        def log_message(self, *_args):
            pass

        def _client_wants_keep_alive(self) -> bool:
            conn_hdr = (self.headers.get("Connection") or "").lower()
            tokens = {t.strip() for t in conn_hdr.split(",") if t.strip()}
            if "close" in tokens:
                return False
            if self.request_version >= "HTTP/1.1":
                return True
            return "keep-alive" in tokens

        def _write_connection_headers(self, keep_alive: bool) -> None:
            if keep_alive:
                self.close_connection = False
                self.send_header("Connection", "keep-alive")
                self.send_header("Keep-Alive", f"timeout={int(keepalive_timeout_s)}")
            else:
                self.close_connection = True
                self.send_header("Connection", "close")

        def _send_json(self, code: int, obj: dict, *, keep_alive: bool = False) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self._write_connection_headers(keep_alive)
                self.end_headers()
                self.wfile.write(raw)
                self.wfile.flush()
            except (ConnectionResetError, BrokenPipeError, TimeoutError, OSError):
                self.close_connection = True
                if self._in_active_request:
                    _inc_conn_stat("active_client_disconnects")
                else:
                    _inc_conn_stat("idle_keepalive_resets")

        def _extract_supplied_key(self) -> str:
            auth = self.headers.get("Authorization", "")
            if auth.lower().startswith("bearer "):
                return auth[7:].strip()
            return self.headers.get("x-api-key", "").strip()

        def _check_auth(self) -> bool:
            if not authorizer.enabled:
                return True
            return authorizer.verify(self._extract_supplied_key())

        def _is_loopback_client(self) -> bool:
            host = self.client_address[0] if self.client_address else ""
            return host in LOOPBACK_HOSTS

        def _handle_admin(self, decoded: str, parsed, target: dict, want_keep_alive: bool) -> None:
            if not self._is_loopback_client():
                return self._send_json(403, {"error": "admin endpoints are loopback-only"}, keep_alive=False)
            if authorizer.enabled and not authorizer.verify_master(self._extract_supplied_key()):
                return self._send_json(401, {"error": "master API key required for admin endpoints"}, keep_alive=False)

            if self.command == "GET" and decoded == "/admin/status":
                rstats = router.stats(target["ports"])
                return self._send_json(
                    200,
                    {
                        "ok": True,
                        "backend_ports": target["ports"],
                        "drained_ports": rstats["drained_ports"],
                        "inflight_reqs": dict(zip(rstats["ports"], rstats["inflight_reqs"])),
                        "connection_stats": _get_conn_stats(),
                        "router": rstats,
                    },
                    keep_alive=want_keep_alive,
                )

            if self.command == "POST" and decoded in ("/admin/drain", "/admin/undrain"):
                qs = parse_qs(parsed.query)
                body_obj: dict = {}
                raw_len = self.headers.get("Content-Length")
                try:
                    length = int(raw_len) if raw_len is not None else 0
                except ValueError:
                    return self._send_json(400, {"error": "invalid Content-Length"}, keep_alive=False)
                if 0 < length <= 65536:
                    raw = self.rfile.read(length)
                    try:
                        parsed_obj = json.loads(raw)
                        if isinstance(parsed_obj, dict):
                            body_obj = parsed_obj
                    except ValueError:
                        return self._send_json(400, {"error": "invalid JSON body"}, keep_alive=False)

                raw_port = body_obj.get("port")
                if raw_port is None and "port" in qs and qs["port"]:
                    raw_port = qs["port"][0]
                try:
                    port = int(raw_port)
                except (TypeError, ValueError):
                    return self._send_json(400, {"error": "missing or invalid port"}, keep_alive=want_keep_alive)

                raw_force = body_obj.get("force")
                if raw_force is None and "force" in qs and qs["force"]:
                    raw_force = qs["force"][0].strip().lower() in ("1", "true", "yes")
                force = bool(raw_force)

                want_drain = decoded == "/admin/drain"
                ok, msg = router.set_drained(port, want_drain, healthy_ports=target["ports"], force=force)
                rstats = router.stats(target["ports"])
                code = 200 if ok else (409 if "last healthy" in msg else 400)
                return self._send_json(
                    code,
                    {
                        "ok": ok,
                        "message": msg,
                        "port": port,
                        "drained_ports": rstats["drained_ports"],
                        "inflight_reqs": dict(zip(rstats["ports"], rstats["inflight_reqs"])),
                    },
                    keep_alive=want_keep_alive,
                )

            return self._send_json(404, {"error": "unknown admin endpoint"}, keep_alive=False)

        def _read_chunked_body(self) -> tuple[bytes | None, int]:
            """Decode a `Transfer-Encoding: chunked` request body; returns `(bytes, 200)` or `(None, 400|413)`."""
            parts: list[bytes] = []
            total = 0
            while True:
                size_line = self.rfile.readline(1024)
                if not size_line or not size_line.endswith(b"\n"):
                    return None, 400
                try:
                    size = int(size_line.split(b";", 1)[0].strip() or b"x", 16)
                except ValueError:
                    return None, 400
                if size < 0:
                    return None, 400
                if total + size > MAX_BODY_BYTES:
                    return None, 413
                if size == 0:
                    while True:  # optional trailers up to the blank line
                        trailer = self.rfile.readline(8192)
                        if trailer in (b"\r\n", b"\n", b""):
                            return b"".join(parts), 200
                data = self.rfile.read(size)
                if len(data) != size:
                    return None, 400
                if self.rfile.readline(8) not in (b"\r\n", b"\n"):
                    return None, 400
                parts.append(data)
                total += size

        def do_GET(self):
            self._handle()

        def do_POST(self):
            self._handle()

        def do_DELETE(self):
            self._handle()

        def do_PUT(self):
            self._handle()

        def _handle(self) -> None:
            headers_sent = False
            want_keep_alive = self._client_wants_keep_alive()
            parsed = urlsplit(self.path)
            decoded = unquote(unquote(parsed.path))
            target = probe.detect()

            if self.command == "GET" and decoded == "/health":
                rstats = router.stats(target["ports"])
                drained = rstats.get("drained_ports") or []
                label = target["label"]
                if drained and target["online"]:
                    active_cnt = len([p for p in target["ports"] if p not in drained])
                    label = f"XFlare · 4+4 ({active_cnt}/{len(router.ports)} · {len(drained)} draining)"
                return self._send_json(
                    200,
                    {
                        "proxy": "ok",
                        "backend_online": target["online"],
                        "backend_mode": target["mode"],
                        "backend_port": target["port"],
                        "backend_ports": target["ports"],
                        "backend_label": label,
                        "drained_ports": drained,
                        "auth_extra_keys": authorizer.extra_key_count(),
                        "connection_stats": _get_conn_stats(),
                        "router": rstats,
                    },
                    keep_alive=want_keep_alive,
                )

            if decoded.startswith("/admin/"):
                return self._handle_admin(decoded, parsed, target, want_keep_alive)

            # Errors before draining the request body MUST close the connection so unread bytes
            # cannot corrupt subsequent requests on a persistent socket.
            if not decoded.startswith("/v1/") or any(part in (".", "..") for part in decoded.split("/")) or "\\" in decoded:
                return self._send_json(404, {"error": "only /v1/ paths allowed"}, keep_alive=False)

            self._in_active_request = True

            if not self._check_auth():
                return self._send_json(401, {"error": "invalid or missing API key"}, keep_alive=False)

            raw_length = self.headers.get("Content-Length")
            try:
                length = int(raw_length) if raw_length is not None else 0
            except ValueError:
                return self._send_json(400, {"error": "invalid Content-Length"}, keep_alive=False)
            if length < 0 or length > MAX_BODY_BYTES:
                return self._send_json(413, {"error": "request body too large"}, keep_alive=False)

            if raw_length is None and "chunked" in self.headers.get("Transfer-Encoding", "").lower():
                # Without this a chunked upload was forwarded as an empty body and routed keyless.
                body, chunk_status = self._read_chunked_body()
                if body is None:
                    err_msg = "request body too large" if chunk_status == 413 else "invalid chunked body"
                    return self._send_json(chunk_status, {"error": err_msg}, keep_alive=False)
                body = body or None
            else:
                body = self.rfile.read(length) if length > 0 else None
                if length > 0 and (body is None or len(body) != length):
                    return self._send_json(400, {"error": "incomplete request body"}, keep_alive=False)
            payload = None
            if body:
                try:
                    parsed_body = json.loads(body)
                    if isinstance(parsed_body, dict):
                        payload = parsed_body
                except ValueError:
                    payload = None

            if not target["online"]:
                probe.invalidate()
                target = probe.detect()
            if not target["online"]:
                return self._send_json(502, {"error": "inference backend unavailable"}, keep_alive=want_keep_alive)

            for attempt in range(2):
                lease = router.acquire(
                    decoded,
                    payload,
                    healthy_ports=target["ports"],
                    raw_len=len(body) if body else 0,
                    headers=self.headers,
                )
                if lease.port is None:
                    return self._send_json(502, {"error": "no healthy hyperflare backend"}, keep_alive=want_keep_alive)
                dest_port = lease.port
                out_body, client_model = dp.rewrite_model_alias(
                    body, payload, target.get("upstream_model", "")
                )

                fwd_headers = {
                    k: v
                    for k, v in self.headers.items()
                    if k.lower() not in (dp.HOP_HEADERS | {"host", "authorization", "x-api-key", "accept-encoding"})
                }
                fwd_headers["Host"] = f"{target['host']}:{dest_port}"
                fwd_headers["Accept-Encoding"] = "identity"
                fwd_headers["Connection"] = "keep-alive"
                if out_body is not None:
                    fwd_headers["Content-Length"] = str(len(out_body))

                req_path = parsed.path + ("?" + parsed.query if parsed.query else "")
                status_code = 502
                captured_resp_id: str | None = None
                conn: http.client.HTTPConnection | None = None
                resp: http.client.HTTPResponse | None = None
                upstream_reusable = False

                # Acquire (or transparently refresh a stale pooled socket) and read upstream headers.
                connect_failed = False
                for conn_try in range(2):
                    try:
                        conn, reused = upstream_pool.acquire(
                            target["host"], dest_port, connect_timeout_s=connect_timeout_s
                        )
                    except OSError:
                        connect_failed = True
                        break
                    try:
                        if conn.sock is not None:
                            conn.sock.settimeout(upstream_timeout_s)
                        conn.request(self.command, req_path, body=out_body, headers=fwd_headers)
                        resp = conn.getresponse()
                        break
                    except (OSError, http.client.HTTPException):
                        upstream_pool.release(target["host"], dest_port, conn, reusable=False)
                        conn = None
                        if reused and conn_try == 0:
                            # Idle pooled socket was closed by backend; retry once on a fresh socket.
                            continue
                        connect_failed = True
                        break

                if connect_failed or conn is None or resp is None:
                    router.release(lease, ok=False)
                    if attempt == 0:
                        probe.invalidate()
                        target = probe.detect()
                        if target["online"]:
                            continue
                    return self._send_json(502, {"error": "upstream connect failed"}, keep_alive=want_keep_alive)

                try:
                    status_code = resp.status
                    content_type = resp.getheader("Content-Type") or ""
                    is_sse = "text/event-stream" in content_type.lower()
                    is_responses = decoded.rstrip("/") == "/v1/responses"
                    rewriter = (
                        dp.LineBufferedModelRewriter(target.get("upstream_model", ""), client_model)
                        if (client_model and status_code == 200)
                        else None
                    )
                    buffered_models = self.command == "GET" and decoded == "/v1/models" and status_code == 200
                    buffered_json = bool(rewriter and rewriter.active and not is_sse)
                    no_body_status = status_code in (204, 304)

                    if no_body_status:
                        resp.read()
                        upstream_reusable = not resp.will_close
                        self.send_response(resp.status, resp.reason)
                        for k, v in resp.getheaders():
                            if k.lower() not in dp.HOP_HEADERS:
                                self.send_header(k, v)
                        self.send_header("X-HF-Backend-Port", str(dest_port))
                        self.send_header("X-HF-Route", lease.reason)
                        self._write_connection_headers(want_keep_alive)
                        self.end_headers()
                        headers_sent = True
                        self.wfile.flush()
                    elif buffered_models or buffered_json:
                        raw_resp = resp.read()
                        upstream_reusable = not resp.will_close
                        if is_responses and 200 <= status_code < 300:
                            captured_resp_id = dp.extract_response_id(raw_resp)
                        if buffered_models:
                            raw_resp = dp.augment_models_payload(raw_resp)
                        elif rewriter is not None:
                            raw_resp = dp.rewrite_response_model(
                                raw_resp, target.get("upstream_model", ""), client_model
                            )
                        self.send_response(resp.status, resp.reason)
                        for k, v in resp.getheaders():
                            if k.lower() not in dp.HOP_HEADERS:
                                self.send_header(k, v)
                        self.send_header("Content-Length", str(len(raw_resp)))
                        self.send_header("X-HF-Backend-Port", str(dest_port))
                        self.send_header("X-HF-Route", lease.reason)
                        self._write_connection_headers(want_keep_alive)
                        self.end_headers()
                        headers_sent = True
                        self.wfile.write(raw_resp)
                        self.wfile.flush()
                    else:
                        upstream_cl_raw = resp.getheader("Content-Length")
                        known_cl: int | None = None
                        if (
                            not is_sse
                            and rewriter is None
                            and upstream_cl_raw is not None
                            and upstream_cl_raw.strip().isdigit()
                        ):
                            known_cl = int(upstream_cl_raw.strip())

                        # RFC 9112: HTTP/1.0 clients cannot parse Transfer-Encoding: chunked, so
                        # unknown-length streams on HTTP/1.0 must terminate via Connection: close.
                        resp_keep_alive = want_keep_alive
                        use_chunked = False
                        if known_cl is None:
                            if resp_keep_alive and self.request_version >= "HTTP/1.1":
                                use_chunked = True
                            else:
                                resp_keep_alive = False

                        self.send_response(resp.status, resp.reason)
                        for k, v in resp.getheaders():
                            if k.lower() not in dp.HOP_HEADERS:
                                self.send_header(k, v)
                        if use_chunked:
                            self.send_header("Transfer-Encoding", "chunked")
                        elif known_cl is not None:
                            self.send_header("Content-Length", str(known_cl))
                        self.send_header("X-HF-Backend-Port", str(dest_port))
                        self.send_header("X-HF-Route", lease.reason)
                        self._write_connection_headers(resp_keep_alive)
                        self.end_headers()
                        headers_sent = True

                        def _emit(data: bytes) -> None:
                            if use_chunked:
                                self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
                            else:
                                self.wfile.write(data)
                            if is_sse:
                                self.wfile.flush()

                        resp_id_buf = b""
                        bytes_written = 0
                        while True:
                            chunk = resp.read1(65536)
                            if not chunk:
                                break
                            if is_responses and captured_resp_id is None and 200 <= status_code < 300:
                                if len(resp_id_buf) < 65536:
                                    resp_id_buf += chunk
                                    captured_resp_id = dp.extract_response_id(resp_id_buf)
                            out_chunk = rewriter.feed(chunk) if rewriter is not None else chunk
                            if out_chunk:
                                _emit(out_chunk)
                                bytes_written += len(out_chunk)
                        if rewriter is not None:
                            tail = rewriter.flush()
                            if tail:
                                _emit(tail)
                                bytes_written += len(tail)
                        if use_chunked:
                            self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                        if known_cl is not None and bytes_written != known_cl:
                            self.close_connection = True
                        upstream_reusable = not resp.will_close
                    return
                except (ConnectionResetError, BrokenPipeError):
                    upstream_reusable = False
                    self.close_connection = True
                    _inc_conn_stat("active_client_disconnects")
                    return
                except (OSError, http.client.HTTPException):
                    upstream_reusable = False
                    self.close_connection = True
                    _inc_conn_stat("active_client_disconnects" if headers_sent else "upstream_errors")
                    if not headers_sent:
                        try:
                            self._send_json(502, {"error": "upstream request failed"}, keep_alive=False)
                        except OSError:
                            pass
                    return
                finally:
                    router.release(
                        lease,
                        ok=(200 <= status_code < 300),
                        response_id=captured_resp_id,
                    )
                    upstream_pool.release(target["host"], dest_port, conn, reusable=upstream_reusable)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Standalone HTTP/1.1 Keep-Alive streaming router for HyperFlare (4+4 or single-instance TP8)"
    )
    ap.add_argument("--host", default=os.environ.get("ROUTER_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("ROUTER_PORT", "8000")))
    ap.add_argument("--backend-host", default=os.environ.get("BACKEND_HOST", "127.0.0.1"))
    ap.add_argument("--ports", default=os.environ.get("HF_PORTS", "30001,30002"))
    ap.add_argument("--max-inflight", type=int, default=int(os.environ.get("MAX_INFLIGHT", "24")))
    ap.add_argument("--max-skew", type=int, default=int(os.environ.get("MAX_SKEW", "10")))
    ap.add_argument("--max-entries", type=int, default=None,
                    help="sticky prefix LRU capacity (default: env XFLARE_PROXY_STICKY_MAX_ENTRIES or 250000)")
    ap.add_argument("--api-key", default=os.environ.get("ROUTER_API_KEY", ""))
    ap.add_argument("--api-key-file", default=os.environ.get("ROUTER_API_KEY_FILE", ""))
    ap.add_argument("--api-keys-file", default=os.environ.get("ROUTER_API_KEYS_FILE", ""),
                    help="optional hot-reloaded JSON sub-keys store (default: <api-key-file>.keys.json)")
    ap.add_argument("--probe-ttl-s", type=float, default=5.0)
    ap.add_argument("--probe-fail-threshold", type=int, default=2,
                    help="consecutive /v1/models timeouts before a live backend is dropped")
    ap.add_argument("--miss-policy", choices=("least_loaded", "hash"), default=None,
                    help="placement of new sessions (default: env XFLARE_PROXY_STICKY_MISS_POLICY or least_loaded)")
    ap.add_argument("--keepalive-timeout-s", type=float, default=DEFAULT_KEEPALIVE_TIMEOUT_S,
                    help="client HTTP/1.1 Keep-Alive idle timeout in seconds (default: 65)")
    ap.add_argument("--metrics-poll-s", type=float, default=float(os.environ.get("ROUTER_METRICS_POLL_S", str(DEFAULT_METRICS_POLL_S))),
                    help="background backend /metrics poll interval in seconds (0 disables; default: 1.5)")
    args = ap.parse_args()

    ports = tuple(int(x.strip()) for x in args.ports.split(",") if x.strip())
    if not ports:
        raise SystemExit("ERROR: --ports must specify at least one backend port")

    api_key = args.api_key.strip() or None
    if not api_key and args.api_key_file:
        api_key = Path(args.api_key_file).read_text(encoding="utf-8").strip() or None
    api_keys_file: Path | None = None
    if args.api_keys_file.strip():
        api_keys_file = Path(args.api_keys_file.strip())
    elif args.api_key_file.strip():
        kf = Path(args.api_key_file.strip())
        api_keys_file = kf.with_name(kf.name + ".keys.json")

    probe = dp.BackendModeProbe(
        host=args.backend_host,
        tp8_port=0,  # Disabled in standalone HyperFlare-only mode
        hf_ports=ports,
        cache_ttl_s=args.probe_ttl_s,
        fail_threshold=args.probe_fail_threshold,
    )
    router = dp.HyperFlareDualRouter(
        ports=ports,
        max_entries=args.max_entries,
        max_inflight=args.max_inflight,
        max_skew=args.max_skew,
        miss_policy=args.miss_policy,
    )
    probe.on_backend_switch(router.reset)

    server = StreamingRouterHTTPServer(
        (args.host, args.port),
        make_streaming_router_handler(
            probe,
            router,
            api_key=api_key,
            api_keys_file=api_keys_file,
            keepalive_timeout_s=args.keepalive_timeout_s,
        ),
    )
    if args.metrics_poll_s > 0:
        poller = _BackendMetricsPoller(
            host=args.backend_host,
            ports=ports,
            router=router,
            interval_s=args.metrics_poll_s,
        )
        server._metrics_poller = poller
        poller.start()
    mode_tag = "TP8" if len(ports) == 1 else f"4+4 ({len(ports)}x)"
    print(
        f"HyperFlare {mode_tag} standalone router (HTTP/1.1 Keep-Alive + TCP_NODELAY) listening on "
        f"http://{args.host}:{args.port}/v1 -> backends={list(ports)} "
        f"max_inflight={args.max_inflight} max_skew={args.max_skew} "
        f"auth={'enabled' if api_key else 'disabled'}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
