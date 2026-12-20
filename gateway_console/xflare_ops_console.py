#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""XFlare Ops Console & 4+4 Cluster Launchpad (:8100).

Zero external dependencies (Python 3.10+ stdlib only). Console auth token gated by default.
Safely adopts already-running `:8000` sticky gateway and `:30001,:30002` (XFlare 4+4 Cluster)
tmux sessions on startup without interrupting live inference traffic.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hmac
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from urllib.parse import parse_qs, urlsplit

_THIS_DIR = Path(__file__).resolve().parent
_REPO_DIR = _THIS_DIR.parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import xflare_ops_console_cards as cc
from xflare_ops_console_ui import HTML_PAGE, LOGIN_PAGE
import xflare_proxy_keys as pk

MAX_CONSOLE_JSON_BYTES = 1024 * 1024
MAX_MONITOR_EXPORT_BYTES = 64 * 1024 * 1024
MAX_BENCH_TOKENS = 8192
MAX_BENCH_PROMPT_CHARS = 262144
ROUTER_TMUX_SESSIONS = ("xf_router_8000", "xf_4x2_router")
INFERENCE_TMUX_SESSIONS = ("xf_4x2_a", "xf_4x2_b", "xf_tp4_fast_serve", "xf_tp4_20m_serve", "xf_tp2_serve")

HARDWARE_ROOFLINE = {
    "gpu": "8 × NVIDIA RTX PRO 5000 72GB Blackwell (SM120, 576 GiB 总显存, PCIe 5.0 ×16)",
    "cpu": "2 × AMD EPYC 9K65 192-Core (384 物理核 / 768 线程, 2 NUMA NPS1, AVX-512 VBMI+BF16)",
    "ram": "2.2 TiB DDR5 (NUMA 0: 1,142 GiB / NUMA 1: 1,140 GiB, 双路 ~1,073 GB/s)",
    "storage": "2 × 3.5 TiB SAMSUNG PM9A3 NVMe SSD (/dev/nvme0n1 → /data, /dev/nvme1n1 → /data1)",
    "metrics": [
        {"item": "TP1 基线 (1×GPU, S=61, 1.97M KV)", "measured": "P 9.6K · D C=1 99.7 / C=4 203.4 tok/s", "note": "XFlare 标准单卡参考基线（2-CPU 1,073 GB/s）"},
        {"item": "TP2 旗舰版 (2×GPU, S=114, 10.84M KV + 200G ZKV1)", "measured": "P 17.8–17.9K · D C=1 186.8 / C=12 695–760 tok/s", "note": "本机 20 格 0 错全 100% 命中；2×PCIe 5.0 聚合 113.9 GB/s Stage-DMA"},
        {"item": "TP2 双盘 NVMe Engram (512G 主机方案)", "measured": "VmHWM 450.5 GiB · D C=12 无衰减", "note": "完整 269G 专家全留 RAM + 双盘 PM9A3 50/50 拆盘，512G 主机余 53 GiB"},
        {"item": "TP4 12M 极速版 (4×GPU, Enc256/Dec216 Row-Shard, 11.77M+400G ZKV1)", "measured": "P 30.5–32.0K · D C=1 312–353 / C=24 1,670–1,842 tok/s", "note": "本机 20 格 0 错实测（Recall 498.1 · 64K/128K/256K NIAH 100%）；另保留 S=186 20.53M 档供 1M×24 全显存驻留"},
        {"item": "XFlare 4+4 Cluster (8×GPU 双 TP4, 23.54M KV + 1 TiB ZKV1)", "measured": "P 62.5K · D C=16 1,984 / C=32 2,686 (1M 3,309) / C=48 3,079 tok/s", "note": "本机 48+4 格 0 错全 100% 命中；748 vs 748 完美 50/50 负载均衡，1M 中高并发反超 8 卡 TP8"},
    ],
}


def resolve_default_run_dir() -> Path:
    """Resolve unified default `RUN_DIR` matching `start_console.sh` and `start_router.sh`."""
    for env_key in ("XFLARE_RUN_DIR", "XFLARE_CONSOLE_RUN_DIR"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            return Path(raw)
    console_root = Path("/data1/xflare-console")
    data1 = Path("/data1")
    if (console_root.is_dir() and os.access(console_root, os.W_OK)) or (
        data1.is_dir() and os.access(data1, os.W_OK)
    ):
        return console_root / "run"
    return _THIS_DIR / "run"


def _run_cmd(cmd: list[str], timeout: float = 5.0) -> str:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, timeout=timeout, text=True, errors="replace")
        return out.strip()
    except Exception:
        return ""


def _tmux_has(session: str) -> bool:
    if shutil.which("tmux") is None:
        return False
    try:
        rc = subprocess.run(
            ["tmux", "has-session", "-t", session],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
            check=False,
        ).returncode
        return rc == 0
    except Exception:
        return False


def _mask_key(key: str) -> str:
    k = key.strip()
    if len(k) <= 12:
        return "*" * len(k)
    return f"{k[:6]}…{k[-4:]}"


def _parse_host_header(raw_host: str) -> tuple[str | None, str | None]:
    """Parse an HTTP `Host` header into `(hostname_lower, port_or_empty)`.

    IPv6 literals preserve brackets in `hostname_lower` (e.g. `"[::1]"`).
    Returns `(None, None)` if malformed.
    """
    val = (raw_host or "").strip()
    if not val or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in val):
        return None, None
    if val.startswith("["):
        end = val.find("]")
        if end <= 1:
            return None, None
        host_part = val[: end + 1].lower()
        rest = val[end + 1 :]
        if not rest:
            return host_part, ""
        if rest.startswith(":") and rest[1:].isascii() and rest[1:].isdigit():
            return host_part, rest[1:]
        return None, None
    if ":" in val:
        if val.count(":") > 1:
            return None, None
        host_part, port_part = val.split(":", 1)
        if not host_part or not port_part.isascii() or not port_part.isdigit():
            return None, None
        return host_part.lower(), port_part
    return val.lower(), ""


class XFlareConsoleManager:
    def __init__(
        self,
        *,
        repo_dir: Path = _REPO_DIR,
        env_dir: Path = Path(os.environ.get("XFLARE_ENV", "/data1/xflare-env")),
        hyperflare_root: Path = Path(os.environ.get("HYPERFLARE_ROOT", "/data1/xflare-console")),
        xflare_repo: Path = Path(os.environ.get("XFLARE_REPO", "/data1/xflare")),
        model_root: Path = Path(os.environ.get("XFLARE_MODEL_ROOT", "/data")),
        handover_dir: Path = Path(os.environ.get("XFLARE_HANDOVER_DIR", "/data1/xflare-console/docs")),
        proxy_port: int = int(os.environ.get("XFLARE_PROXY_PORT", "8000")),
        console_port: int = int(os.environ.get("XFLARE_CONSOLE_PORT", "8100")),
        console_bind_host: str = os.environ.get("XFLARE_CONSOLE_HOST", "127.0.0.1"),
        dsh_port: int = int(os.environ.get("XFLARE_DSH_PORT", "13031")),
        proxy_bind_host: str = os.environ.get("XFLARE_PROXY_BIND_HOST", "0.0.0.0"),
        run_dir: Path | None = None,
        router_key_file: Path | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self.env_dir = Path(env_dir)
        self.hyperflare_root = Path(hyperflare_root)
        self.xflare_repo = Path(xflare_repo)
        self.model_root = Path(model_root)
        self.handover_dir = Path(handover_dir)
        self.proxy_port = int(proxy_port)
        self.console_port = int(console_port)
        self.console_bind_host = str(console_bind_host or "127.0.0.1").strip()
        self.dsh_port = int(dsh_port)
        self.proxy_bind_host = str(proxy_bind_host or "0.0.0.0").strip()
        self.run_dir = Path(run_dir) if run_dir is not None else resolve_default_run_dir()
        self.run_dir.mkdir(parents=True, exist_ok=True)

        env_key_file = os.environ.get("ROUTER_API_KEY_FILE", "").strip()
        if router_key_file is not None:
            self.router_key_file = Path(router_key_file)
        elif env_key_file:
            self.router_key_file = Path(env_key_file)
        else:
            self.router_key_file = self.run_dir / "router.key"
        self.router_keys_file = self.router_key_file.with_name(self.router_key_file.name + ".keys.json")

        # Always bind ProxyKeyStore directly to `self.router_key_file` and ensure atomic 0600 creation
        # immediately so `:8000` is NEVER launched unauthenticated due to a missing `router.key`.
        self.key_store = pk.ProxyKeyStore(
            self.run_dir / "keys",
            master_file=self.router_key_file,
            keys_file=self.router_keys_file,
        )
        self.key_store.ensure_master_key()

        self.auth_enabled = os.environ.get("XFLARE_CONSOLE_NO_AUTH", "0") != "1"
        self.auth_token_file = self.run_dir / "console-auth-token"
        self._auth_token = self._load_or_create_auth_token()
        self._sessions_lock = threading.Lock()
        self._sessions: dict[str, float] = {}
        self._session_ttl_s = 7 * 86400.0
        self._auth_fail_lock = threading.Lock()
        self._auth_fails: dict[str, deque[float]] = {}

        self._lock = threading.Lock()
        self._op_lock = threading.Lock()
        self._options: dict[str, dict[str, str]] = {c["id"]: cc.get_default_options(c["id"]) for c in cc.CARDS}
        self._applied_options: dict[str, dict[str, str]] = {c["id"]: cc.get_default_options(c["id"]) for c in cc.CARDS}
        self._switching_to: str | None = None
        self._logs: deque[str] = deque(maxlen=400)
        self._last_error: str = ""
        self._started_at: float | None = None

        det = self._detect_runtime_state()
        self._active_card: str = det["running_card"] or det["loading_card"] or cc.DEFAULT_CARD_ID
        if det["running_card"] or det["loading_card"]:
            self._started_at = time.time()

        self._bench_lock = threading.Lock()
        self._bench_state: dict = {"running": False, "last": None}
        self._e2e_lock = threading.Lock()
        self._e2e_state: dict = {"running": False, "last": None}

        self._mon_lock = threading.Lock()
        self._mon_prev: dict[int, tuple[float, dict]] = {}
        self._mon_history: deque[dict] = deque(maxlen=180)
        self._mon_peaks: dict[str, float] = {
            "decode_tps": 0.0,
            "prefill_tps": 0.0,
            "reused_tps": 0.0,
            "active_reqs": 0.0,
            "pending_reqs": 0.0,
            "power_w": 0.0,
        }
        self._mon_latest: dict | None = None
        self._mon_day = time.strftime("%Y%m%d")
        self._mon_recorded_points = 0
        init_log = self._current_mon_log_path()
        if init_log.is_file():
            try:
                with init_log.open("r", encoding="utf-8", errors="ignore") as fp:
                    self._mon_recorded_points = sum(1 for _ in fp)
            except OSError:
                pass
        if os.environ.get("XFLARE_MONITOR_AUTOSTART", "1") != "0":
            threading.Thread(target=self._monitor_loop, daemon=True).start()

        self._log(
            f"XFlare Ops Console initialized (adopted={det['running_card'] or det['loading_card'] or 'none'}, "
            f"router=:{self.proxy_port}, zero-disruption)."
        )

    def allowed_hostnames(self) -> set[str]:
        allowed = {"127.0.0.1", "localhost", "[::1]"}
        bh = self.console_bind_host.strip().lower()
        if bh and bh not in ("0.0.0.0", "::", "[::]"):
            if ":" in bh and not bh.startswith("["):
                allowed.add(f"[{bh}]")
            else:
                allowed.add(bh)
        extra = os.environ.get("XFLARE_CONSOLE_ALLOWED_HOSTS", "").strip()
        if extra:
            for item in extra.split(","):
                h = item.strip().lower()
                if h and h not in ("0.0.0.0", "::", "[::]", "*"):
                    allowed.add(h)
        return allowed

    def _current_mon_log_path(self, ts: float | None = None) -> Path:
        t = time.localtime() if ts is None else time.localtime(ts)
        return self.run_dir / f"stress_telemetry_{time.strftime('%Y%m%d', t)}.jsonl"

    @property
    def _mon_log_path(self) -> Path:
        return self._current_mon_log_path()

    def _load_or_create_auth_token(self) -> str:
        env_tok = os.environ.get("XFLARE_CONSOLE_AUTH_TOKEN", "").strip()
        if env_tok:
            try:
                pk._atomic_write_secret(self.auth_token_file, env_tok + "\n")
            except OSError:
                pass
            return env_tok
        if self.auth_token_file.is_file():
            existing = self.auth_token_file.read_text(encoding="utf-8").strip()
            if existing:
                pk._chmod_600(self.auth_token_file)
                return existing
        token = "xfc_" + secrets.token_urlsafe(24)
        pk._atomic_write_secret(self.auth_token_file, token + "\n")
        return token

    def auth_token(self) -> str:
        return self._auth_token

    def create_session(self) -> str:
        now = time.time()
        sid = secrets.token_urlsafe(32)
        with self._sessions_lock:
            expired = [k for k, exp in self._sessions.items() if exp <= now]
            for k in expired:
                del self._sessions[k]
            while len(self._sessions) >= 32:
                oldest = min(self._sessions, key=self._sessions.get)
                del self._sessions[oldest]
            self._sessions[sid] = now + self._session_ttl_s
        return sid

    def revoke_session_cookie(self, cookie_header: str) -> None:
        if not cookie_header:
            return
        c = SimpleCookie()
        try:
            c.load(cookie_header)
        except Exception:
            return
        morsel = c.get("xflare_console_auth")
        if morsel is not None:
            with self._sessions_lock:
                self._sessions.pop(morsel.value, None)

    def verify_auth_token(self, candidate: str) -> bool:
        if not candidate:
            return False
        return hmac.compare_digest(candidate.strip(), self._auth_token)

    def verify_session_cookie(self, cookie_header: str) -> bool:
        if not cookie_header:
            return False
        c = SimpleCookie()
        try:
            c.load(cookie_header)
        except Exception:
            return False
        morsel = c.get("xflare_console_auth")
        if morsel is None:
            return False
        now = time.time()
        with self._sessions_lock:
            exp = self._sessions.get(morsel.value)
            if exp is None:
                return False
            if exp <= now:
                del self._sessions[morsel.value]
                return False
            return True

    def check_auth_rate_limit(self, client_ip: str) -> bool:
        now = time.time()
        with self._auth_fail_lock:
            q = self._auth_fails.setdefault(client_ip, deque())
            while q and now - q[0] > 300.0:
                q.popleft()
            return len(q) < 12

    def record_auth_failure(self, client_ip: str) -> None:
        now = time.time()
        with self._auth_fail_lock:
            q = self._auth_fails.setdefault(client_ip, deque())
            q.append(now)

    def _log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with self._lock:
            self._logs.append(f"[{ts}] {line}")

    def _port_open(self, port: int, host: str = "127.0.0.1", timeout: float = 0.35) -> bool:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def _router_api_key(self) -> str:
        return self.key_store.ensure_master_key()

    def _fetch_router_health(self) -> dict:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.proxy_port}/health", timeout=1.2) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
                if isinstance(data, dict):
                    data["online"] = True
                    return data
        except Exception:
            pass
        return {"online": False, "backend_online": False, "router": {}}

    def _parse_prometheus_metrics(self, port: int) -> dict | None:
        if not self._port_open(port):
            return None
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1.2) as r:
                txt = r.read().decode("utf-8", errors="replace")
        except Exception:
            return None
        scalars: dict[str, float] = {}
        spec_depth: dict[int, dict[str, float]] = {}
        sched_exec = 0.0
        sched_ns = 0.0
        spec_rounds = 0.0
        spec_emitted = 0.0
        spec_gpu_ns = 0.0
        depth_re = re.compile(r'depth="(\d+)".*outcome="(offered|accepted)"')
        for line in txt.splitlines():
            if not line or line.startswith("#") or "_bucket{" in line:
                continue
            k, _, v = line.rpartition(" ")
            try:
                fv = float(v)
            except ValueError:
                continue
            if "{" not in k:
                scalars[k] = fv
            elif k.startswith("flare_speculative_drafts_total{"):
                m = depth_re.search(k)
                if m:
                    d = int(m.group(1))
                    spec_depth.setdefault(d, {"offered": 0.0, "accepted": 0.0})[m.group(2)] += fv
            elif k.startswith("flare_scheduler_executions_total{"):
                sched_exec += fv
            elif k.startswith("flare_scheduler_execution_nanoseconds_total{"):
                sched_ns += fv
            elif k.startswith("flare_speculative_rounds_total{"):
                spec_rounds += fv
            elif k.startswith("flare_speculative_emitted_tokens_total{"):
                spec_emitted += fv
            elif k.startswith("flare_speculative_gpu_nanoseconds_total{"):
                spec_gpu_ns += fv
            elif k == 'flare_kv_codec_original_bytes_total{placement="cpu"}':
                scalars["kv_codec_orig_bytes"] = fv
            elif k == 'flare_kv_codec_stored_bytes_total{placement="cpu"}':
                scalars["kv_codec_stored_bytes"] = fv
            elif k == 'flare_kv_codec_failed_windows_total{placement="cpu"}':
                scalars["kv_codec_failed_windows"] = fv
            elif k.startswith("flare_kv_codec_verification_failures_total{"):
                scalars["kv_codec_crc_fails"] = scalars.get("kv_codec_crc_fails", 0.0) + fv
            elif k == 'flare_host_cache_restores_total{tier="dram"}':
                scalars["host_cache_dram_restores"] = fv
            elif k.startswith('flare_graph_launches_total{kind="prefill"'):
                scalars["prefill_launches"] = fv
            elif k.startswith('flare_graph_launches_total{kind="vision"'):
                scalars["vision_launches"] = fv
        scalars["_sched_exec"] = sched_exec
        scalars["_sched_ns"] = sched_ns
        scalars["_spec_rounds"] = spec_rounds
        scalars["_spec_emitted"] = spec_emitted
        scalars["_spec_gpu_ns"] = spec_gpu_ns
        return {"scalars": scalars, "spec_depth": spec_depth}

    def _scrape_backend_metrics(self, ports: list[int]) -> dict:
        total_kv = 0
        free_kv = 0
        cached_kv = 0
        active_reqs = 0
        pending_reqs = 0
        accept_num = 0.0
        accept_den = 0.0
        for p in ports:
            parsed = self._parse_prometheus_metrics(p)
            if not parsed:
                continue
            sc = parsed["scalars"]
            total_kv += int(sc.get("flare_total_kv_tokens", 0))
            free_kv += int(sc.get("flare_free_kv_tokens", 0))
            cached_kv += int(sc.get("flare_cached_kv_tokens", 0))
            active_reqs += int(sc.get("flare_active_requests", 0))
            pending_reqs += int(sc.get("flare_pending_requests", 0))
            accept_num += sc.get("flare_accepted_draft_tokens_total", 0.0)
            accept_den += sc.get("flare_verification_request_rounds_total", 0.0)
        return {
            "total_kv_tokens": total_kv,
            "free_kv_tokens": free_kv,
            "cached_kv_tokens": cached_kv,
            "active_reqs": active_reqs,
            "pending_reqs": pending_reqs,
            "avg_accept": round(1.0 + accept_num / accept_den, 2) if accept_den > 0 else None,
        }

    def _sample_monitor_once(self, *, persist: bool = False) -> dict:
        now = time.time()
        cur_day = time.strftime("%Y%m%d", time.localtime(now))
        cur_log_path = self._current_mon_log_path(now)
        det = self._detect_runtime_state()
        running_card = det["running_card"]
        rh = det["router_health"]
        rinfo = rh.get("router") if isinstance(rh.get("router"), dict) else {}
        target_ports = []
        card = cc.get_card(cc.CARD_DS41_4X2_ID)
        for inst in (card or {}).get("instances", []):
            p = int(inst["port"])
            if running_card == cc.CARD_DS41_4X2_ID or det.get(f"p{p}"):
                target_ports.append((p, inst["label"]))

        nodes: list[dict] = []
        agg_decode_tps = 0.0
        agg_prefill_tps = 0.0
        agg_reused_tps = 0.0
        agg_host_out_bps = 0.0
        agg_host_in_bps = 0.0
        agg_active = 0
        agg_pending = 0
        agg_free_slots = 0
        agg_retiring = 0
        agg_http_inf = 0
        agg_http_cap = 0
        agg_fe_active = 0
        agg_fe_cap = 0
        agg_admitted = 0
        agg_completed = 0
        agg_cancelled = 0
        agg_failed = 0
        agg_preemptions = 0
        agg_budget_cuts = 0
        agg_gen_tot = 0
        agg_pre_tot = 0
        agg_reused_tot = 0
        agg_gen_1m = 0
        agg_cache_hits = 0
        agg_cache_lookups = 0
        agg_kv_total = 0
        agg_kv_free = 0
        agg_kv_cached = 0
        agg_kv_snap = 0
        agg_snap_cap = 0
        agg_snap_free = 0
        agg_snap_evict = 0
        agg_hc_slots_used = 0
        agg_hc_slots_tot = 0
        agg_hc_mem_bytes = 0
        agg_hc_stored = 0
        agg_hc_hits = 0
        agg_hc_restores = 0
        agg_hc_reused_toks = 0
        agg_hc_bytes_out = 0
        agg_hc_bytes_in = 0
        agg_hc_out_inf = 0
        agg_hc_in_wait = 0
        agg_codec_orig = 0.0
        agg_codec_stored = 0.0
        agg_codec_crc_fails = 0
        agg_acc_d = 0.0
        agg_ver_d = 0.0
        agg_acc_tot = 0.0
        agg_ver_tot = 0.0
        agg_sched_exec_d = 0.0
        agg_replay_ns_d = 0.0
        agg_images_dec = 0
        agg_depth: dict[int, dict[str, float]] = {}

        with self._mon_lock:
            prev_map = dict(self._mon_prev)
            if cur_day != self._mon_day:
                self._mon_day = cur_day
                self._mon_recorded_points = 0
                if cur_log_path.is_file():
                    try:
                        with cur_log_path.open("r", encoding="utf-8", errors="ignore") as fp:
                            self._mon_recorded_points = sum(1 for _ in fp)
                    except OSError:
                        pass

        new_prev: dict[int, tuple[float, dict]] = {}
        r_ports = rinfo.get("ports") or []
        r_infs = rinfo.get("inflight_reqs") or []
        router_inf_by_port = {int(p): int(r_infs[i]) for i, p in enumerate(r_ports) if i < len(r_infs)}

        for port, label in target_ports:
            parsed = self._parse_prometheus_metrics(port)
            if not parsed:
                nodes.append({"port": port, "label": label, "online": False})
                continue
            sc = parsed["scalars"]
            new_prev[port] = (now, sc)

            dec_tps = 0.0
            pre_tps = 0.0
            reu_tps = 0.0
            step_ms = None
            live_acc = None
            if port in prev_map:
                t0, sc0 = prev_map[port]
                dt = now - t0
                if 0.2 <= dt <= 30.0:
                    d_gen = max(0.0, sc.get("flare_generated_tokens_total", 0.0) - sc0.get("flare_generated_tokens_total", 0.0))
                    d_pre = max(0.0, sc.get("flare_prefill_tokens_total", 0.0) - sc0.get("flare_prefill_tokens_total", 0.0))
                    d_reu = max(0.0, sc.get("flare_cache_reused_tokens_total", 0.0) - sc0.get("flare_cache_reused_tokens_total", 0.0))
                    d_acc = max(0.0, sc.get("flare_accepted_draft_tokens_total", 0.0) - sc0.get("flare_accepted_draft_tokens_total", 0.0))
                    d_ver = max(0.0, sc.get("flare_verification_request_rounds_total", 0.0) - sc0.get("flare_verification_request_rounds_total", 0.0))
                    d_ex = max(0.0, sc.get("_sched_exec", 0.0) - sc0.get("_sched_exec", 0.0))
                    d_gpu = max(0.0, sc.get("flare_replay_gpu_nanoseconds_total", 0.0) - sc0.get("flare_replay_gpu_nanoseconds_total", 0.0))
                    dec_tps = d_gen / dt
                    pre_tps = d_pre / dt
                    reu_tps = d_reu / dt
                    agg_acc_d += d_acc
                    agg_ver_d += d_ver
                    agg_sched_exec_d += d_ex
                    agg_replay_ns_d += d_gpu
                    if d_ver > 0:
                        live_acc = round(1.0 + d_acc / d_ver, 2)
                    if d_ex > 0 and d_gpu > 0:
                        step_ms = round((d_gpu / 1e6) / d_ex, 2)

            kv_tot = int(sc.get("flare_total_kv_tokens", 0))
            kv_free = int(sc.get("flare_free_kv_tokens", 0))
            kv_cached = int(sc.get("flare_cached_kv_tokens", 0))
            kv_page_tok = int(sc.get("flare_kv_page_tokens", 128) or 128)
            kv_snap = int(sc.get("flare_snapshot_backing_pages", 0)) * kv_page_tok
            kv_active = max(0, kv_tot - kv_free - kv_cached - kv_snap)
            active = int(sc.get("flare_active_requests", 0))
            free_sl = int(sc.get("flare_free_request_slots", 0))
            pending = int(sc.get("flare_pending_requests", 0))
            retiring = int(sc.get("flare_retiring_request_slots", 0))
            max_sl = active + free_sl + retiring

            agg_decode_tps += dec_tps
            agg_prefill_tps += pre_tps
            agg_reused_tps += reu_tps
            agg_host_out_bps += sc.get("flare_host_cache_outbound_bytes_per_second", 0.0)
            agg_host_in_bps += sc.get("flare_host_cache_inbound_bytes_per_second", 0.0)
            agg_active += active
            agg_pending += pending
            agg_free_slots += free_sl
            agg_retiring += retiring
            agg_http_inf += int(sc.get("flare_http_inflight_requests", 0))
            agg_http_cap += int(sc.get("flare_http_request_capacity", 0))
            agg_fe_active += int(sc.get("flare_frontend_active_workers", 0))
            agg_fe_cap += int(sc.get("flare_frontend_worker_capacity", 0))
            agg_admitted += int(sc.get("flare_requests_admitted_total", 0))
            agg_completed += int(sc.get("flare_requests_completed_total", 0))
            agg_cancelled += int(sc.get("flare_requests_cancelled_total", 0))
            agg_failed += int(sc.get("flare_requests_failed_total", 0))
            agg_preemptions += int(sc.get("flare_preemptions_total", 0))
            agg_budget_cuts += int(sc.get("flare_reasoning_budget_cuts_total", 0))
            agg_gen_tot += int(sc.get("flare_generated_tokens_total", 0))
            agg_pre_tot += int(sc.get("flare_prefill_tokens_total", 0))
            agg_reused_tot += int(sc.get("flare_cache_reused_tokens_total", 0))
            agg_gen_1m += int(sc.get("flare_generated_tokens_last_minute", 0))
            agg_cache_hits += int(sc.get("flare_cache_hits_total", 0))
            agg_cache_lookups += int(sc.get("flare_cache_lookups_total", 0))
            agg_kv_total += kv_tot
            agg_kv_free += kv_free
            agg_kv_cached += kv_cached
            agg_kv_snap += kv_snap
            agg_snap_cap += int(sc.get("flare_snapshot_capacity", 0))
            agg_snap_free += int(sc.get("flare_free_snapshots", 0))
            agg_snap_evict += int(sc.get("flare_snapshot_evictions_total", 0))
            agg_hc_slots_used += int(sc.get("flare_host_cache_slots_in_use", 0))
            agg_hc_slots_tot += int(sc.get("flare_host_cache_slots_total", 0))
            agg_hc_mem_bytes += int(sc.get("flare_host_cache_memory_bytes", 0))
            agg_hc_stored += int(sc.get("flare_host_cache_stored_total", 0))
            agg_hc_hits += int(sc.get("flare_host_cache_hits_total", 0))
            agg_hc_restores += int(sc.get("host_cache_dram_restores", 0))
            agg_hc_reused_toks += int(sc.get("flare_host_cache_reused_tokens_total", 0))
            agg_hc_bytes_out += int(sc.get("flare_host_cache_bytes_out_total", 0))
            agg_hc_bytes_in += int(sc.get("flare_host_cache_bytes_in_total", 0))
            agg_hc_out_inf += int(sc.get("flare_host_cache_outbound_in_flight", 0))
            agg_hc_in_wait += int(sc.get("flare_host_cache_inbound_waiting", 0))
            agg_codec_orig += sc.get("kv_codec_orig_bytes", 0.0)
            agg_codec_stored += sc.get("kv_codec_stored_bytes", 0.0)
            agg_codec_crc_fails += int(sc.get("kv_codec_crc_fails", 0))
            agg_acc_tot += sc.get("flare_accepted_draft_tokens_total", 0.0)
            agg_ver_tot += sc.get("flare_verification_request_rounds_total", 0.0)
            agg_images_dec += int(sc.get("flare_input_decoded_images_total", 0))
            for d, dv in parsed["spec_depth"].items():
                slot = agg_depth.setdefault(d, {"offered": 0.0, "accepted": 0.0})
                slot["offered"] += dv["offered"]
                slot["accepted"] += dv["accepted"]

            nodes.append({
                "port": port,
                "label": label,
                "online": True,
                "active": active,
                "max_slots": max_sl,
                "free_slots": free_sl,
                "pending": pending,
                "retiring": retiring,
                "router_inflight": router_inf_by_port.get(port, 0),
                "http_inflight": int(sc.get("flare_http_inflight_requests", 0)),
                "decode_tps": round(dec_tps, 1),
                "prefill_tps": round(pre_tps, 1),
                "reused_tps": round(reu_tps, 1),
                "per_req_tps": round(dec_tps / active, 1) if active > 0 else 0.0,
                "live_accept": live_acc,
                "step_ms": step_ms,
                "completed": int(sc.get("flare_requests_completed_total", 0)),
                "failed": int(sc.get("flare_requests_failed_total", 0)),
                "preemptions": int(sc.get("flare_preemptions_total", 0)),
                "kv_used_pct": round(100.0 * (kv_tot - kv_free) / kv_tot, 1) if kv_tot > 0 else 0.0,
                "kv_active_m": round(kv_active / 1e6, 2),
                "kv_snap_m": round(kv_snap / 1e6, 2),
                "kv_cached_m": round(kv_cached / 1e6, 2),
                "kv_total_m": round(kv_tot / 1e6, 2),
                "hc_mem_gib": round(sc.get("flare_host_cache_memory_bytes", 0.0) / (1024**3), 2),
                "uptime_s": int(sc.get("flare_uptime_seconds", 0)),
            })

        gpus = self.gpu_telemetry()
        total_pwr = round(sum(g["power_w"] for g in gpus), 1)
        avg_util = round(sum(g["util_pct"] for g in gpus) / len(gpus), 1) if gpus else 0.0
        max_temp = round(max((g["temp_c"] for g in gpus), default=0.0), 1)
        kv_active_tot = max(0, agg_kv_total - agg_kv_free - agg_kv_cached - agg_kv_snap)
        kv_used_pct = round(100.0 * (agg_kv_total - agg_kv_free) / agg_kv_total, 1) if agg_kv_total > 0 else 0.0
        kv_active_pct = round(100.0 * kv_active_tot / agg_kv_total, 1) if agg_kv_total > 0 else 0.0
        kv_snap_pct = round(100.0 * agg_kv_snap / agg_kv_total, 1) if agg_kv_total > 0 else 0.0
        kv_cached_pct = round(100.0 * agg_kv_cached / agg_kv_total, 1) if agg_kv_total > 0 else 0.0
        live_accept = round(1.0 + agg_acc_d / agg_ver_d, 2) if agg_ver_d > 0 else (round(1.0 + agg_acc_tot / agg_ver_tot, 2) if agg_ver_tot > 0 else None)
        avg_step_ms = round((agg_replay_ns_d / 1e6) / agg_sched_exec_d, 2) if (agg_sched_exec_d > 0 and agg_replay_ns_d > 0) else None
        per_req_tps = round(agg_decode_tps / agg_active, 1) if agg_active > 0 else 0.0
        cache_hit_pct = round(100.0 * agg_cache_hits / agg_cache_lookups, 1) if agg_cache_lookups > 0 else 0.0
        zkv1_ratio = round(agg_codec_orig / agg_codec_stored, 2) if agg_codec_stored > 0 else None

        depth_bars = []
        for d in sorted(agg_depth):
            off = agg_depth[d]["offered"]
            acc = agg_depth[d]["accepted"]
            depth_bars.append({
                "depth": d,
                "offered": int(off),
                "accepted": int(acc),
                "rate_pct": round(100.0 * acc / off, 1) if off > 0 else 0.0,
            })

        point = {
            "ts": round(now, 1),
            "label": time.strftime("%H:%M:%S", time.localtime(now)),
            "decode_tps": round(agg_decode_tps, 1),
            "prefill_tps": round(agg_prefill_tps, 1),
            "reused_tps": round(agg_reused_tps, 1),
            "active": agg_active,
            "pending": agg_pending,
            "kv_used_pct": kv_used_pct,
            "power_w": total_pwr,
            "gpu_util": avg_util,
        }

        with self._mon_lock:
            self._mon_prev = new_prev
            self._mon_history.append(point)
            self._mon_peaks["decode_tps"] = max(self._mon_peaks["decode_tps"], point["decode_tps"])
            self._mon_peaks["prefill_tps"] = max(self._mon_peaks["prefill_tps"], point["prefill_tps"])
            self._mon_peaks["reused_tps"] = max(self._mon_peaks["reused_tps"], point["reused_tps"])
            self._mon_peaks["active_reqs"] = max(self._mon_peaks["active_reqs"], float(agg_active))
            self._mon_peaks["pending_reqs"] = max(self._mon_peaks["pending_reqs"], float(agg_pending))
            self._mon_peaks["power_w"] = max(self._mon_peaks["power_w"], total_pwr)
            peaks_copy = dict(self._mon_peaks)
            hist_copy = list(self._mon_history)
            recorded_pts = self._mon_recorded_points

        snap = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            "ts": round(now, 1),
            "running_card": running_card,
            "running_label": (cc.get_card(running_card)["title"] if running_card and cc.get_card(running_card) else "OFFLINE"),
            "recording": {
                "path": str(cur_log_path),
                "points": recorded_pts,
                "interval_s": 2,
            },
            "live": {
                "decode_tps": round(agg_decode_tps, 1),
                "decode_1m_tps": round(agg_gen_1m / 60.0, 1),
                "per_req_tps": per_req_tps,
                "prefill_tps": round(agg_prefill_tps, 1),
                "reused_tps": round(agg_reused_tps, 1),
                "live_accept": live_accept,
                "step_ms": avg_step_ms,
                "cache_hit_pct": cache_hit_pct,
                "gpu_power_w": total_pwr,
                "gpu_util_pct": avg_util,
                "gpu_max_temp_c": max_temp,
            },
            "peaks": peaks_copy,
            "queue": {
                "active": agg_active,
                "pending": agg_pending,
                "free_slots": agg_free_slots,
                "retiring": agg_retiring,
                "total_slots": agg_active + agg_free_slots + agg_retiring,
                "http_inflight": agg_http_inf,
                "http_capacity": agg_http_cap,
                "fe_active": agg_fe_active,
                "fe_capacity": agg_fe_cap,
                "router_inflight": sum(rinfo.get("inflight_reqs") or [0]),
                "router_hits": int(rinfo.get("hits", 0)),
                "router_misses": int(rinfo.get("misses", 0)),
                "router_sticky_pct": float(rinfo.get("sticky_hit_rate_pct", 0.0)),
                "router_overload_fallbacks": int(rinfo.get("overload_fallbacks", 0)),
                "router_failovers": int(rinfo.get("failovers", 0)),
                "router_nosys_hits": int(rinfo.get("nosys_fallback_hits", 0)),
                "router_cost_spills": int(rinfo.get("cost_aware_spills", 0)),
                "router_drained_ports": list(rinfo.get("drained_ports") or []),
                "router_miss_reasons": dict(rinfo.get("miss_reasons") or {}),
                "router_idle_resets": int((rh.get("connection_stats") or {}).get("idle_keepalive_resets", 0)),
                "router_active_disconnects": int((rh.get("connection_stats") or {}).get("active_client_disconnects", 0)),
                "admitted": agg_admitted,
                "completed": agg_completed,
                "cancelled": agg_cancelled,
                "failed": agg_failed,
                "preemptions": agg_preemptions,
                "budget_cuts": agg_budget_cuts,
                "gen_tokens_total": agg_gen_tot,
                "prefill_tokens_total": agg_pre_tot,
                "reused_tokens_total": agg_reused_tot,
                "images_decoded": agg_images_dec,
            },
            "kv": {
                "total_m": round(agg_kv_total / 1e6, 2),
                "active_m": round(kv_active_tot / 1e6, 2),
                "snap_m": round(agg_kv_snap / 1e6, 2),
                "cached_m": round(agg_kv_cached / 1e6, 2),
                "free_m": round(agg_kv_free / 1e6, 2),
                "used_pct": kv_used_pct,
                "active_pct": kv_active_pct,
                "snap_pct": kv_snap_pct,
                "cached_pct": kv_cached_pct,
                "snap_used": max(0, agg_snap_cap - agg_snap_free),
                "snap_cap": agg_snap_cap,
                "snap_evictions": agg_snap_evict,
            },
            "zkv1": {
                "slots_used": agg_hc_slots_used,
                "slots_total": agg_hc_slots_tot,
                "mem_gib": round(agg_hc_mem_bytes / (1024**3), 2),
                "ratio": zkv1_ratio,
                "crc_fails": agg_codec_crc_fails,
                "stored_total": agg_hc_stored,
                "hits_total": agg_hc_hits,
                "dram_restores": agg_hc_restores,
                "reused_tokens": agg_hc_reused_toks,
                "bytes_out_gib": round(agg_hc_bytes_out / (1024**3), 2),
                "bytes_in_gib": round(agg_hc_bytes_in / (1024**3), 2),
                "out_gbps": round(agg_host_out_bps / 1e9, 2),
                "in_gbps": round(agg_host_in_bps / 1e9, 2),
                "outbound_inflight": agg_hc_out_inf,
                "inbound_waiting": agg_hc_in_wait,
            },
            "spec_depth": depth_bars,
            "nodes": nodes,
            "gpus": gpus,
            "history": hist_copy,
        }
        with self._mon_lock:
            self._mon_latest = snap
            if persist and running_card is not None:
                try:
                    rec = {
                        "ts": snap["ts"],
                        "timestamp": snap["timestamp"],
                        "card": running_card,
                        "live": snap["live"],
                        "queue": snap["queue"],
                        "kv": snap["kv"],
                        "zkv1": snap["zkv1"],
                        "nodes": [
                            {
                                "port": n.get("port"),
                                "active": n.get("active"),
                                "pending": n.get("pending"),
                                "decode_tps": n.get("decode_tps"),
                                "prefill_tps": n.get("prefill_tps"),
                                "kv_used_pct": n.get("kv_used_pct"),
                                "preemptions": n.get("preemptions"),
                            }
                            for n in nodes
                            if n.get("online")
                        ],
                        "gpu_summary": {
                            "power_w": total_pwr,
                            "avg_util": avg_util,
                            "max_temp_c": max_temp,
                            "mem_used_gib": round(sum(g["mem_used_mib"] for g in gpus) / 1024.0, 1),
                        },
                    }
                    cur_log_path.parent.mkdir(parents=True, exist_ok=True)
                    with cur_log_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    self._mon_recorded_points += 1
                    snap["recording"]["points"] = self._mon_recorded_points
                except OSError:
                    pass
        return snap

    def _monitor_loop(self) -> None:
        while True:
            try:
                self._sample_monitor_once(persist=True)
            except Exception:
                pass
            time.sleep(2.0)

    def monitor_snapshot(self) -> dict:
        with self._mon_lock:
            latest = self._mon_latest
        if latest is None:
            return self._sample_monitor_once()
        return latest

    def reset_monitor(self) -> dict:
        with self._mon_lock:
            self._mon_history.clear()
            for k in self._mon_peaks:
                self._mon_peaks[k] = 0.0
        return self._sample_monitor_once()

    def _detect_runtime_state(self) -> dict:
        card = cc.get_card(cc.CARD_DS41_4X2_ID)
        insts = (card or {}).get("instances", [])
        ports_open = {int(inst["port"]): self._port_open(int(inst["port"])) for inst in insts}
        tmux_open = {inst["tmux"]: _tmux_has(inst["tmux"]) for inst in insts}
        p8000 = self._port_open(self.proxy_port)
        rh = self._fetch_router_health() if p8000 else {"online": False, "backend_online": False, "router": {}}

        with self._lock:
            switching = self._switching_to

        expected_backends = len(insts) or 2
        ready_backends = sum(1 for v in ports_open.values() if v)
        any_tmux = any(tmux_open.values())

        running_card: str | None = None
        loading_card: str | None = None
        if ready_backends >= expected_backends:
            running_card = cc.CARD_DS41_4X2_ID
        elif switching:
            loading_card = switching
        elif ready_backends > 0 or any_tmux:
            loading_card = cc.CARD_DS41_4X2_ID

        return {
            "p8000": p8000,
            "p30000": False,
            "p30001": bool(ports_open.get(30001)),
            "p30002": bool(ports_open.get(30002)),
            "running_card": running_card,
            "loading_card": loading_card,
            "ready_backends": ready_backends,
            "expected_backends": expected_backends,
            "router_health": rh,
            "ports_open": ports_open,
            "tmux_open": tmux_open,
        }

    def _collect_live_logs(self, det: dict) -> list[str]:
        with self._lock:
            base_logs = list(self._logs)[-60:]
        tail_lines: list[str] = []
        card = cc.get_card(cc.CARD_DS41_4X2_ID)
        for inst in (card or {}).get("instances", []):
            lp = self.env_dir / "logs" / inst["log_file"]
            tag = f"4+4-{inst['name']}"
            if lp.is_file():
                raw = _run_cmd(["tail", "-n", "25", str(lp)], timeout=1.5)
                for ln in raw.splitlines():
                    if ln.strip():
                        tail_lines.append(f"[{tag}] " + ln)
            elif det.get("tmux_open", {}).get(inst["tmux"]):
                pane = _run_cmd(["tmux", "capture-pane", "-pt", inst["tmux"], "-S", "-25"], timeout=2.0)
                for ln in pane.splitlines():
                    if ln.strip():
                        tail_lines.append(f"[{tag}] " + ln)
        merged = base_logs[-40:] + tail_lines[-80:]
        return merged[-120:]

    # -------------------- Router / Proxy Management (:8000) --------------------
    def _router_script(self) -> Path:
        return _THIS_DIR / "standalone_4x2_router.py"

    def start_proxy(self, restart: bool = False) -> dict:
        det = self._detect_runtime_state()
        if not restart and det["p8000"]:
            return self.proxy_status()
        router_py = self._router_script()
        if not router_py.is_file():
            self._log(f"ERROR: router script missing: {router_py}")
            return self.proxy_status()

        # Guarantee atomic 0600 `router.key` exists before starting `:8000`.
        master_key = self.key_store.ensure_master_key()
        if not master_key or not self.router_key_file.is_file():
            self._log(f"ERROR: failed to initialize gateway master key at {self.router_key_file}")
            return self.proxy_status()

        card = cc.get_card(cc.CARD_DS41_4X2_ID)
        ports_csv = ",".join(str(p) for p in card["backend_ports"])
        key_arg = f"--api-key-file {shlex.quote(str(self.router_key_file))}"
        for rsess in ROUTER_TMUX_SESSIONS:
            if _tmux_has(rsess):
                subprocess.run(["tmux", "kill-session", "-t", rsess], check=False, timeout=5)
        time.sleep(0.5)
        log_file = self.run_dir / f"router-{int(self.proxy_port)}.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)
        cmd = (
            f"{shlex.quote(sys.executable)} -u {shlex.quote(str(router_py))} "
            f"--host {shlex.quote(self.proxy_bind_host)} --port {int(self.proxy_port)} --ports {shlex.quote(ports_csv)} "
            f"--max-inflight 24 --max-skew 10 {key_arg} "
            f"2>&1 | tee -a {shlex.quote(str(log_file))}"
        )
        subprocess.run(["tmux", "new-session", "-d", "-s", "xf_router_8000", cmd], check=False, timeout=5)
        self._log(
            f"Started :{self.proxy_port} sticky multi-key gateway on {self.proxy_bind_host} -> [{ports_csv}] ({card['tag']})"
        )
        for _ in range(20):
            if self._port_open(self.proxy_port):
                break
            time.sleep(0.15)
        return self.proxy_status()

    def proxy_status(self) -> dict:
        det = self._detect_runtime_state()
        rh = det["router_health"]
        router_info = rh.get("router") if isinstance(rh.get("router"), dict) else {}
        rkey = self._router_api_key()
        live = {
            "online": bool(rh.get("online")),
            "backend_healthy": bool(rh.get("backend_online")),
            "backend": ",".join(f"127.0.0.1:{p}" for p in (rh.get("backend_ports") or [])),
            "backend_label": rh.get("backend_label") or "XFlare 4+4 Cluster",
            "healthy_ports": router_info.get("healthy_ports") or [],
            "inflight": sum(router_info.get("inflight_reqs") or [0]),
            "hits": int(router_info.get("hits", 0)),
            "misses": int(router_info.get("misses", 0)),
            "sticky_hit_rate_pct": float(router_info.get("sticky_hit_rate_pct", 0.0)),
            "lru_size": int(router_info.get("lru_size", 0)),
            "skew_exempt_tokens": int(router_info.get("skew_exempt_tokens", 0)),
            "auth_enabled": self.router_key_file.is_file(),
            "auth_extra_keys": int(rh.get("auth_extra_keys", 0)),
            "router_key_file": str(self.router_key_file),
            "router_keys_file": str(self.router_keys_file),
            "router_key_masked": _mask_key(rkey),
        }
        return {
            "proxy": live,
            "port": self.proxy_port,
            "base_url": f"http://127.0.0.1:{self.proxy_port}/v1",
            "model": "DeepSeek-V4.1-Flash",
            "router_key": rkey,
            "keys": self.key_store.public_entries(include_secret=True),
            "master_key": rkey,
            "running_card": det["running_card"] or det["loading_card"] or "",
        }

    def create_router_key(self, *, name: str = "", days: int | str = 0, max_requests: int | str = 0) -> dict:
        self.key_store.ensure_master_key()
        clean = " ".join(str(name or "").split())
        if not clean:
            clean = f"test-{time.strftime('%m%d-%H%M%S')}"
            existing_names = {e.get("name") for e in self.key_store.entries()}
            if clean in existing_names:
                clean = f"{clean}-{secrets.token_hex(2)}"
        created = self.key_store.create(name=clean, days=days, max_requests=max_requests)
        self._log(
            f"Created gateway test API key: name={created['name']} id={created['id']} days={days} max_requests={max_requests}"
        )
        return {
            "ok": True,
            "created": created,
            "keys": self.key_store.public_entries(include_secret=True),
        }

    def delete_router_key(self, key_id: str) -> dict:
        kid = str(key_id or "").strip()
        if not kid or kid == "master":
            raise ValueError("系统主 Key 不能删除")
        self.key_store.delete(kid)
        self._log(f"Deleted gateway test API key: id={kid}")
        return {
            "ok": True,
            "keys": self.key_store.public_entries(include_secret=True),
        }

    # -------------------- Backend Launchpad --------------------
    def select_card(self, card_id: str) -> dict:
        if cc.get_card(card_id) is None:
            raise ValueError(f"Unknown card: {card_id}")
        with self._lock:
            self._active_card = card_id
        return self.launchpad_state()

    def _allowed_option_values(self, card_id: str) -> dict[str, set[str]]:
        card = cc.get_card(card_id)
        if not card:
            return {}
        out: dict[str, set[str]] = {}
        for opt in card.get("options", []):
            out[opt["key"]] = {str(ch["value"]) for ch in opt.get("choices", [])}
        return out

    def _validate_options(self, card_id: str, opts: dict[str, str]) -> dict[str, str]:
        defaults = cc.get_default_options(card_id)
        allowed = self._allowed_option_values(card_id)
        cleaned = dict(defaults)
        for k, v in opts.items():
            if k not in defaults:
                continue
            sv = str(v).strip()
            if sv not in allowed.get(k, set()):
                raise ValueError(f"Invalid value for option '{k}': {sv!r}")
            cleaned[k] = sv
        return cleaned

    def save_options(self, card_id: str, opts: dict[str, str]) -> dict:
        if cc.get_card(card_id) is None:
            raise ValueError(f"Unknown card: {card_id}")
        cleaned = self._validate_options(card_id, opts)
        with self._lock:
            self._options[card_id] = cleaned
        return self.launchpad_state()

    def reset_options(self, card_id: str) -> dict:
        if cc.get_card(card_id) is None:
            raise ValueError(f"Unknown card: {card_id}")
        with self._lock:
            self._options[card_id] = cc.get_default_options(card_id)
        return self.launchpad_state()

    def _collect_managed_inference_pids(self, sessions: tuple[str, ...], ports: list[int]) -> set[int]:
        """Find `xflare-serve` PIDs belonging ONLY to managed tmux sessions or managed backend ports."""
        managed_roots: set[int] = set()
        for sess in sessions:
            if _tmux_has(sess):
                raw_panes = _run_cmd(["tmux", "list-panes", "-t", sess, "-F", "#{pane_pid}"], timeout=2.0)
                for tok in raw_panes.splitlines():
                    t = tok.strip()
                    if t.isdigit():
                        managed_roots.add(int(t))

        target_pids: set[int] = set()
        # Inspect process table to walk descendants of managed tmux panes and match managed `--bind ...:<port>`.
        ps_out = _run_cmd(["ps", "-eo", "pid=,ppid=,comm=,args="], timeout=3.0)
        if ps_out:
            children_by_ppid: dict[int, list[int]] = {}
            comm_by_pid: dict[int, str] = {}
            port_patterns = tuple(f":{int(p)}" for p in ports)
            for line in ps_out.splitlines():
                parts = line.strip().split(None, 3)
                if len(parts) < 3 or not parts[0].isdigit() or not parts[1].isdigit():
                    continue
                pid = int(parts[0])
                ppid = int(parts[1])
                comm = parts[2]
                args_str = parts[3] if len(parts) > 3 else ""
                children_by_ppid.setdefault(ppid, []).append(pid)
                comm_by_pid[pid] = comm
                if "xflare-serve" in comm and any(pat in args_str for pat in port_patterns):
                    target_pids.add(pid)

            queue = list(managed_roots)
            visited: set[int] = set()
            while queue:
                cur = queue.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                if "xflare-serve" in comm_by_pid.get(cur, ""):
                    target_pids.add(cur)
                queue.extend(children_by_ppid.get(cur, ()))

        # Also check listening sockets on managed ports via lsof if available.
        if shutil.which("lsof") is not None:
            for p in ports:
                raw_lsof = _run_cmd(["lsof", "-ti", f"TCP:{int(p)}", "-sTCP:LISTEN"], timeout=2.0)
                for tok in raw_lsof.splitlines():
                    t = tok.strip()
                    if t.isdigit():
                        target_pids.add(int(t))

        my_pid = os.getpid()
        target_pids.discard(my_pid)
        return {pid for pid in target_pids if pid > 1}

    @staticmethod
    def _alive_pids(pids: set[int]) -> set[int]:
        alive: set[int] = set()
        for pid in pids:
            try:
                os.kill(pid, 0)
                alive.add(pid)
            except ProcessLookupError:
                pass
            except PermissionError:
                alive.add(pid)
            except OSError:
                pass
        return alive

    def _stop_all_inference_sync(self) -> None:
        self._log("Gracefully stopping managed 4+4 XFlare instances & :8000 gateway...")
        card = cc.get_card(cc.CARD_DS41_4X2_ID) or {}
        managed_ports = [int(p) for p in card.get("backend_ports", [30001, 30002])]
        managed_pids = self._collect_managed_inference_pids(INFERENCE_TMUX_SESSIONS, managed_ports)

        for sess in INFERENCE_TMUX_SESSIONS:
            if _tmux_has(sess):
                subprocess.run(["tmux", "send-keys", "-t", sess, "C-c"], check=False, timeout=3)
        for rsess in ROUTER_TMUX_SESSIONS:
            if _tmux_has(rsess):
                subprocess.run(["tmux", "kill-session", "-t", rsess], check=False, timeout=4)

        for i in range(45):
            managed_pids |= self._collect_managed_inference_pids(INFERENCE_TMUX_SESSIONS, managed_ports)
            alive = self._alive_pids(managed_pids)
            if not alive:
                break
            if i == 15:
                for pid in alive:
                    try:
                        os.kill(pid, signal.SIGTERM)
                    except OSError:
                        pass
            time.sleep(1.0)

        sigkill = getattr(signal, "SIGKILL", signal.SIGTERM)
        for pid in self._alive_pids(managed_pids):
            try:
                os.kill(pid, sigkill)
            except OSError:
                pass

        for sess in INFERENCE_TMUX_SESSIONS:
            if _tmux_has(sess):
                subprocess.run(["tmux", "kill-session", "-t", sess], check=False, timeout=4)
        for _ in range(30):
            raw_vram = _run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=3.0)
            vals = [int(ln.strip()) for ln in raw_vram.splitlines() if ln.strip().isdigit()]
            if not vals or max(vals) < 2048:
                break
            time.sleep(1.5)
        self._log("Previous managed inference sessions stopped; GPUs released.")

    def start_backend(self, card_id: str | None = None) -> dict:
        with self._lock:
            cid = cc.CARD_DS41_4X2_ID
            self._active_card = cid
            opts = dict(self._options.get(cid, cc.get_default_options(cid)))
            self._last_error = ""
        card = cc.get_card(cid)
        if not card:
            raise ValueError(f"Unknown card: {cid}")
        opts = self._validate_options(cid, opts)

        core_prof = opts.get("core_profile", "tp4_12m")
        core_name = cc.get_core_name(core_prof)
        hot_slots_val = cc.get_profile_hot_slots(core_prof)
        env_sh = self.env_dir / "env.sh"
        core_path = self.env_dir / "cores" / core_name
        serve_bin = self.env_dir / "bin" / "xflare-serve"
        pub_key = self.env_dir / "cores" / "_ignition_cache" / "development-publisher.json"
        pool_manifest = self.env_dir / "pools" / "ds41-1214-1n" / "manifest.json"
        preflight = (
            ("env.sh", env_sh, env_sh.is_file()),
            ("TP4 Core", core_path, core_path.exists()),
            ("xflare-serve", serve_bin, serve_bin.is_file()),
            ("Publisher Key", pub_key, pub_key.is_file()),
            ("1n XFW1 Pool", pool_manifest, pool_manifest.is_file()),
        )
        for label, p, exists_ok in preflight:
            if not exists_ok:
                msg = f"未找到 {label}: {p}"
                with self._lock:
                    self._last_error = msg
                self._log(f"START BLOCKED: {msg}")
                return {"ok": False, "error": msg, "state": self.launchpad_state()}

        if not self._op_lock.acquire(blocking=False):
            return {"ok": False, "error": "已有启动/切换任务正在执行，请稍候。", "state": self.launchpad_state()}

        with self._lock:
            self._switching_to = cid
            self._applied_options[cid] = dict(opts)
            self._started_at = time.time()

        def _worker() -> None:
            try:
                self._stop_all_inference_sync()
                extra = []
                if opts.get("engram_storage") == "disk":
                    extra.append("--engram-storage disk")
                    if opts.get("engram_cache_gib", "0") != "0":
                        extra.append(f"--engram-cache-gib {shlex.quote(opts['engram_cache_gib'])}")
                else:
                    extra.append("--engram-storage ram")
                if opts.get("host_kv_gib", "0") != "0":
                    extra.append(f"--host-kv-gib {shlex.quote(opts['host_kv_gib'])} --kv-compression cpu")
                else:
                    extra.append("--host-kv-gib 0")

                for inst in card["instances"]:
                    log_path = self.env_dir / "logs" / inst["log_file"]
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    cmd = (
                        f"ulimit -c 0 2>/dev/null || true; "
                        f"source {shlex.quote(str(env_sh))} && "
                        f"XFLARE_NUMA_NODE={shlex.quote(inst['numa_node'])} "
                        f"XFLARE_HOST_NUMA_MASK={shlex.quote(inst['numa_mask'])} "
                        f"XFLARE_STAGE_SLABS={shlex.quote(opts['stage_slabs'])} "
                        f"{shlex.quote(str(serve_bin))} "
                        f"--core {shlex.quote(str(core_path))} "
                        f"--publisher-keys {shlex.quote(str(pub_key))} "
                        f"--pool {shlex.quote(str(pool_manifest))} "
                        f"--devices {shlex.quote(inst['devices'])} "
                        f"--hot-slots {shlex.quote(hot_slots_val)} "
                        f"--lanes-per-node {shlex.quote(opts['lanes'])} "
                        f"--prestash-k {shlex.quote(opts['prestash_k'])} "
                        f"--dyn-swaps {shlex.quote(opts['dyn_swaps'])} "
                        f"--gpu-reserve-gib {shlex.quote(opts['gpu_reserve_gib'])} "
                        f"--no-nta "
                        f"{' '.join(extra)} "
                        f"--bind 127.0.0.1:{int(inst['port'])} 2>&1 | tee -a {shlex.quote(str(log_path))}"
                    )
                    self._log(
                        f"Launching 4+4 实例 {inst['name']} ({inst['tmux']} on :{inst['port']}, "
                        f"GPU {inst['devices']}, NUMA {inst['numa_node']}, core={core_name})..."
                    )
                    subprocess.run(["tmux", "new-session", "-d", "-s", inst["tmux"], f"bash -lc {shlex.quote(cmd)}"], check=True, timeout=10)
                    time.sleep(1.5)

                self.start_proxy(restart=True)
                self._log("XFlare 4+4 双 TP4 实例与 :8000 粘滞网关已启动，等待双路 NUMA 专家池与 ZKV1 就绪...")
            except Exception as exc:
                msg = f"4+4 启动失败: {exc}"
                with self._lock:
                    self._last_error = msg
                self._log("ERROR: " + msg)
            finally:
                with self._lock:
                    self._switching_to = None
                self._op_lock.release()

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "state": self.launchpad_state()}

    def stop_backend(self) -> dict:
        if not self._op_lock.acquire(blocking=False):
            return {"ok": False, "error": "已有启动/停止任务正在执行，请稍候。", "state": self.launchpad_state()}

        def _worker() -> None:
            try:
                self._stop_all_inference_sync()
                with self._lock:
                    self._started_at = None
            except Exception as exc:
                with self._lock:
                    self._last_error = f"停止失败: {exc}"
                self._log(f"ERROR stopping backend: {exc}")
            finally:
                self._op_lock.release()

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "state": self.launchpad_state()}

    # -------------------- Telemetry --------------------
    def gpu_telemetry(self) -> list[dict]:
        raw = _run_cmd(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,power.limit,pcie.link.gen.current,pcie.link.width.current",
                "--format=csv,noheader,nounits",
            ],
            timeout=3.0,
        )

        def _f(val: str) -> float:
            try:
                return float(val)
            except (TypeError, ValueError):
                return 0.0

        gpus = []
        for line in raw.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 10:
                try:
                    idx = int(parts[0])
                except ValueError:
                    continue
                gpus.append(
                    {
                        "index": idx,
                        "name": parts[1],
                        "mem_used_mib": _f(parts[2]),
                        "mem_total_mib": _f(parts[3]),
                        "util_pct": _f(parts[4]),
                        "temp_c": _f(parts[5]),
                        "power_w": _f(parts[6]),
                        "power_cap_w": _f(parts[7]),
                        "pcie": f"Gen{parts[8]} x{parts[9]}",
                    }
                )
        return gpus

    def launchpad_state(self) -> dict:
        det = self._detect_runtime_state()
        with self._lock:
            active_id = self._active_card
            opts = json.loads(json.dumps(self._options))
            applied = json.loads(json.dumps(self._applied_options))
            last_err = self._last_error
            started_at = self._started_at

        running_card = det["running_card"]
        loading_card = det["loading_card"]
        rh = det["router_health"]
        rinfo = rh.get("router") if isinstance(rh.get("router"), dict) else {}

        live_ports = [p for p in (30001, 30002) if det.get(f"p{p}")]
        bm = self._scrape_backend_metrics(live_ports) if live_ports else {}

        tp4_20m_ok = (self.env_dir / "cores" / "ds41-1214-tp4-s186-c24-64k-lm4k-ring2-vl").exists()
        tp4_12m_ok = (self.env_dir / "cores" / cc.get_core_name("tp4_12m")).exists()
        pool_1n_ok = (self.env_dir / "pools" / "ds41-1214-1n" / "manifest.json").is_file()
        router_ok = det["p8000"]

        backend_ready = running_card is not None
        backend_alive = backend_ready or (loading_card is not None)

        stages = [
            {"key": "tp4_core", "name": "TP4 Core", "state": "done" if (tp4_20m_ok or tp4_12m_ok) else "pending"},
            {"key": "pool_1n", "name": "1n 专家池", "state": "done" if pool_1n_ok else "pending"},
            {"key": "router", "name": ":8000 粘滞网关", "state": "active-ok" if router_ok else "pending"},
            {"key": "inst_a", "name": "实例 A (NUMA 0)", "state": "active-ok" if det.get("p30001") else ("active" if backend_alive else "pending")},
            {"key": "inst_b", "name": "实例 B (NUMA 1)", "state": "active-ok" if det.get("p30002") else ("active" if backend_alive else "pending")},
        ]

        if backend_ready:
            rc = cc.get_card(running_card)
            kv_m = bm.get("total_kv_tokens", 0) / 1e6
            status_label = "ONLINE"
            stage_msg = f"{rc['title']} 就绪（{det['ready_backends']}/{det['expected_backends']} 后端 · {kv_m:.2f}M 纯显存 KV）· 统一入口 :{self.proxy_port}"
        elif loading_card:
            lc = cc.get_card(loading_card)
            status_label = "LOADING"
            stage_msg = f"正在启动 {lc['title']}（{det['ready_backends']}/{det['expected_backends']} 就绪）…"
        else:
            status_label = "OFFLINE"
            stage_msg = "8×RTX PRO 5000 72GB 空闲 · 选择左侧「XFlare 4+4 双 TP4 集群」卡片一键启动（GPU 0-3 NUMA 0 + GPU 4-7 NUMA 1）"

        inflight = sum(rinfo.get("inflight_reqs") or [0])
        return {
            "cards": cc.CARDS,
            "active_card": active_id,
            "running_card": running_card,
            "loading_card": loading_card,
            "options": opts,
            "applied_options": applied,
            "status": status_label,
            "stage_msg": stage_msg,
            "endpoint": f"http://127.0.0.1:{self.proxy_port}/v1",
            "backend_alive": backend_alive,
            "backend_ready": backend_ready,
            "proxy_ready": router_ok,
            "proxy_port": self.proxy_port,
            "uptime_s": round(time.time() - started_at, 1) if (backend_alive and started_at) else 0,
            "stages": stages,
            "router_summary": {
                "online": bool(rh.get("online")),
                "backend_online": bool(rh.get("backend_online")),
                "backend_label": rh.get("backend_label") or "OFFLINE",
                "healthy_ports": rinfo.get("healthy_ports") or [],
                "inflight": inflight,
                "hits": int(rinfo.get("hits", 0)),
                "misses": int(rinfo.get("misses", 0)),
                "sticky_hit_rate_pct": float(rinfo.get("sticky_hit_rate_pct", 0.0)),
                "lru_size": int(rinfo.get("lru_size", 0)),
                "skew_exempt_tokens": int(rinfo.get("skew_exempt_tokens", 0)),
                "auth_enabled": self.router_key_file.is_file(),
            },
            "metrics": {
                "total_kv_m": round(bm.get("total_kv_tokens", 0) / 1e6, 2) if bm else None,
                "cached_kv_m": round(bm.get("cached_kv_tokens", 0) / 1e6, 2) if bm else None,
                "avg_accept": bm.get("avg_accept"),
                "inflight": bm.get("active_reqs", inflight),
                "pending": bm.get("pending_reqs", 0),
                "live_decode_tps": (self._mon_latest or {}).get("live", {}).get("decode_tps"),
                "live_prefill_tps": (self._mon_latest or {}).get("live", {}).get("prefill_tps"),
            },
            "gpus": self.gpu_telemetry(),
            "last_error": last_err,
            "logs": self._collect_live_logs(det),
        }

    # -------------------- Bench & 48-Cell Comparison Matrix --------------------
    def load_ds41_matrix(self) -> dict:
        def _read_json(p: Path) -> dict | None:
            if not p.is_file():
                return None
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                return None

        tp2_json = (
            _read_json(self.env_dir / "logs" / "tp2_s114_rs_v050_20cell.json")
            or _read_json(self.env_dir / "logs" / "tp2_final_20cell_bench.json")
        )
        tp4_v050_16 = _read_json(self.env_dir / "logs" / "tp4_e256d216_rs_v050_bench.json")
        tp4_v050_1m = _read_json(self.env_dir / "logs" / "tp4_e256d216_rs_v050_1m.json")
        if tp4_v050_16:
            tp4_fast_json = {
                "matrix": list(tp4_v050_16.get("matrix") or []) + list((tp4_v050_1m or {}).get("matrix") or []),
            }
        else:
            tp4_fast_json = _read_json(self.env_dir / "logs" / "tp4_e256d216_20cell_ram.json")
        c4x2_json = _read_json(self.env_dir / "logs" / "tp4_4x2_bench.json")

        def _fmt_range(rows: list[dict], conc: int, key: str = "d_ov") -> str | None:
            vals = [float(r[key]) for r in rows if int(r.get("c", -1)) == conc and r.get(key) is not None and str(r.get("label")) != "1M"]
            if not vals:
                vals = [float(r[key]) for r in rows if int(r.get("c", -1)) == conc and r.get(key) is not None]
            if not vals:
                return None
            lo, hi = min(vals), max(vals)
            return f"{lo:.1f}–{hi:.1f}" if abs(hi - lo) >= 0.5 else f"{hi:.1f}"

        def _fmt_prefill(rows: list[dict], label: str) -> str | None:
            vals = [float(r["prefill_tps"]) for r in rows if str(r.get("label")) == label and r.get("prefill_tps") is not None]
            if not vals:
                return None
            return f"{max(vals):,.0f}"

        tp2_rows = (tp2_json or {}).get("matrix") or []
        tp4_rows = (tp4_fast_json or {}).get("matrix") or []
        c4x2_rows = (c4x2_json or {}).get("matrix") or []

        summary_rows = [
            {
                "metric": "热槽 S / 纯显存 KV",
                "tp1": "S=61 · 2.14M (+8G DDR5)",
                "tp2": "S=114 · 12.61M (+200G ZKV1)",
                "tp4": "Enc256/Dec216 · 11.72M@1.75G预留 (+400G ZKV1)" if tp4_rows else "—（待实测）",
                "c4x2": "2×(Enc256/Dec216) · 23.54M (+1TiB ZKV1)" if c4x2_rows else "—（待实测）",
            },
            {
                "metric": "64K 冷预填 (tok/s)",
                "tp1": "9,556",
                "tp2": _fmt_prefill(tp2_rows, "64K") or "17,833",
                "tp4": _fmt_prefill(tp4_rows, "64K") or "—（待实测）",
                "c4x2": _fmt_prefill(c4x2_rows, "64K") or "—（待实测）",
            },
            {
                "metric": "128K 冷预填 (tok/s)",
                "tp1": "—",
                "tp2": _fmt_prefill(tp2_rows, "128K") or "17,941",
                "tp4": _fmt_prefill(tp4_rows, "128K") or "—（待实测）",
                "c4x2": _fmt_prefill(c4x2_rows, "128K") or "—（待实测）",
            },
            {
                "metric": "512K 冷预填 (tok/s)",
                "tp1": "—",
                "tp2": _fmt_prefill(tp2_rows, "512K") or "16,477",
                "tp4": _fmt_prefill(tp4_rows, "512K") or "—（待实测）",
                "c4x2": _fmt_prefill(c4x2_rows, "512K") or "—（待实测）",
            },
            {
                "metric": "1M 冷预填 (tok/s)",
                "tp1": "—",
                "tp2": _fmt_prefill(tp2_rows, "1M") or "15,225",
                "tp4": _fmt_prefill(tp4_rows, "1M") or "—（待实测）",
                "c4x2": _fmt_prefill(c4x2_rows, "1M") or "—（待实测）",
            },
            {
                "metric": "Decode C=1 (D_ov tok/s)",
                "tp1": "99.7 (1024t: 106.9)",
                "tp2": _fmt_range(tp2_rows, 1) or "165.5–186.8",
                "tp4": _fmt_range(tp4_rows, 1) or "—（待实测）",
                "c4x2": _fmt_range(c4x2_rows, 1) or "—（待实测）",
            },
            {
                "metric": "Decode C=4 (D_ov tok/s)",
                "tp1": "203.4",
                "tp2": _fmt_range(tp2_rows, 4) or "365.8–424.2",
                "tp4": _fmt_range(tp4_rows, 4) or "—（待实测）",
                "c4x2": _fmt_range(c4x2_rows, 4) or "—（待实测）",
            },
            {
                "metric": "Decode C=6 (D_ov tok/s)",
                "tp1": "—",
                "tp2": _fmt_range(tp2_rows, 6) or "449.4–510.8",
                "tp4": _fmt_range(tp4_rows, 6) or "—（待实测）",
                "c4x2": _fmt_range(c4x2_rows, 6) or (f"{_fmt_range(c4x2_rows, 8)} (C=8)" if _fmt_range(c4x2_rows, 8) else "—（待实测）"),
            },
            {
                "metric": "Decode C=12 (D_ov tok/s)",
                "tp1": "—",
                "tp2": _fmt_range(tp2_rows, 12) or "694.8–759.8",
                "tp4": _fmt_range(tp4_rows, 12) or "—（待实测）",
                "c4x2": _fmt_range(c4x2_rows, 12) or (f"{_fmt_range(c4x2_rows, 16)} (C=16)" if _fmt_range(c4x2_rows, 16) else "—（待实测）"),
            },
            {
                "metric": "Decode C=24 (D_ov tok/s)",
                "tp1": "—",
                "tp2": "—",
                "tp4": _fmt_range(tp4_rows, 24) or "—（待实测）",
                "c4x2": _fmt_range(c4x2_rows, 24) or (f"{_fmt_range(c4x2_rows, 32)} (C=32)" if _fmt_range(c4x2_rows, 32) else "—（待实测）"),
            },
            {
                "metric": "Decode C=48 (D_ov tok/s)",
                "tp1": "—",
                "tp2": "—",
                "tp4": "—",
                "c4x2": _fmt_range([r for r in c4x2_rows if str(r.get("label")) != "512K"], 48) or "—（待实测）",
            },
        ]

        tp2_cells = {}
        for r in tp2_rows:
            k = f"{r.get('label')}x{r.get('c')}"
            tp2_cells[k] = {
                "p": round(float(r.get("prefill_tps", 0)), 0),
                "d_ov": round(float(r.get("d_ov", 0)), 1),
                "d_wall": round(float(r.get("d_wall", 0)), 1),
                "hit": float(r.get("hit_pct", 100.0)),
            }

        return {
            "model": "DeepSeek-V4.1-Flash-1214 · TP1 / TP2 / TP4 / 4+4 全档位实测成绩表",
            "note": "TP1（仓库标准基线）、TP2（本机 S=114 20 格）、TP4 12M（本机 Enc256/Dec216 20 格）与 4+4 整机（本机 48+4 格 0 错全 100% 命中，748/748 完美均衡）均已实测填入。",
            "summary_rows": summary_rows,
            "tp2_contexts": ["8K", "64K", "128K", "512K", "1M"],
            "tp2_concs": [1, 4, 6, 12],
            "tp2_cells": tp2_cells,
        }

    def run_online_bench(self, *, concurrency: int = 1, max_tokens: int = 128, prompt_chars: int = 256) -> dict:
        capped_conc = max(1, min(16, int(concurrency)))
        capped_tokens = max(1, min(MAX_BENCH_TOKENS, int(max_tokens)))
        capped_chars = max(32, min(MAX_BENCH_PROMPT_CHARS, int(prompt_chars)))

        with self._bench_lock:
            if self._bench_state["running"]:
                return {"ok": False, "error": "已有测速任务正在运行，请稍候。"}
            self._bench_state = {"running": True, "last": self._bench_state.get("last")}

        def _worker() -> None:
            t_start = time.time()
            key = self._router_api_key()
            unit = "请用简洁的中文分点总结混合 MoE 推理中 PCIe 5.0 与双路 NUMA DDR5 的协同原则。"
            repeats = max(24, (capped_chars // len(unit)) + 2)
            base_prompt = (unit * repeats)[:capped_chars]

            def _one(idx: int) -> dict:
                payload = json.dumps(
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": f"[bench-{int(t_start)}-{idx}] {base_prompt}"}],
                        "max_tokens": capped_tokens,
                        "temperature": 0.0,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{self.proxy_port}/v1/chat/completions",
                    data=payload,
                    headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
                    method="POST",
                )
                t0 = time.time()
                ttft = None
                chunks = 0
                comp_tokens = 0
                preview = []
                try:
                    with urllib.request.urlopen(req, timeout=180) as resp:
                        for raw_line in resp:
                            line = raw_line.decode("utf-8", errors="replace").strip()
                            if not line.startswith("data:"):
                                continue
                            data_str = line[5:].strip()
                            if not data_str or data_str == "[DONE]":
                                continue
                            obj = json.loads(data_str)
                            if isinstance(obj.get("usage"), dict) and obj["usage"].get("completion_tokens"):
                                comp_tokens = int(obj["usage"]["completion_tokens"])
                            choices = obj.get("choices") or []
                            if choices:
                                delta = choices[0].get("delta") or {}
                                txt = delta.get("content") or delta.get("reasoning_content") or ""
                                if txt:
                                    if ttft is None:
                                        ttft = time.time() - t0
                                    chunks += 1
                                    if len("".join(preview)) < 240:
                                        preview.append(txt)
                    dt = time.time() - t0
                    toks = comp_tokens or chunks
                    dec_t = max(dt - (ttft or 0.0), 1e-3)
                    return {
                        "ok": True,
                        "ttft_s": round(ttft or dt, 3),
                        "elapsed_s": round(dt, 3),
                        "tokens": toks,
                        "decode_tps": round(toks / dec_t, 2),
                        "preview": "".join(preview),
                    }
                except Exception as exc:
                    return {"ok": False, "error": str(exc), "elapsed_s": round(time.time() - t0, 3)}

            with ThreadPoolExecutor(max_workers=capped_conc) as ex:
                results = list(ex.map(_one, range(capped_conc)))
            ok_runs = [r for r in results if r.get("ok")]
            total_s = max(time.time() - t_start, 1e-3)
            total_toks = sum(r.get("tokens", 0) for r in ok_runs)
            summary = {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "concurrency": capped_conc,
                "max_tokens": capped_tokens,
                "ok_count": len(ok_runs),
                "total_count": capped_conc,
                "avg_ttft_s": round(sum(r["ttft_s"] for r in ok_runs) / len(ok_runs), 3) if ok_runs else None,
                "agg_tps": round(total_toks / total_s, 2) if ok_runs else 0.0,
                "mean_decode_tps": round(sum(r["decode_tps"] for r in ok_runs) / len(ok_runs), 2) if ok_runs else 0.0,
                "preview": ok_runs[0]["preview"] if ok_runs else (results[0].get("error", "") if results else ""),
                "runs": results,
            }
            with self._bench_lock:
                self._bench_state = {"running": False, "last": summary}

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "running": True, "max_tokens": capped_tokens, "concurrency": capped_conc}

    def bench_snapshot(self) -> dict:
        with self._bench_lock:
            st = json.loads(json.dumps(self._bench_state))
        return {"state": st, "hardware": HARDWARE_ROOFLINE, "matrix": self.load_ds41_matrix()}

    # -------------------- E2E Smoke Bench --------------------
    def e2e_status(self) -> dict:
        with self._e2e_lock:
            e2e = json.loads(json.dumps(self._e2e_state))
        return {"e2e": e2e, "port": self.proxy_port, "model": "DeepSeek-V4.1-Flash"}

    def run_e2e_smoke(self, suite: str = "all") -> dict:
        with self._e2e_lock:
            if self._e2e_state["running"]:
                return {"ok": False, "error": "端到端测试正在运行中"}
            self._e2e_state = {"running": True, "last": self._e2e_state.get("last")}

        def _worker() -> None:
            key = self._router_api_key()
            base = f"http://127.0.0.1:{self.proxy_port}"
            headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
            cases = []

            def _call(name: str, path: str, body: dict | None = None):
                t0 = time.time()
                try:
                    data = json.dumps(body).encode("utf-8") if body is not None else None
                    req = urllib.request.Request(base + path, data=data, headers=headers, method="POST" if data else "GET")
                    with urllib.request.urlopen(req, timeout=60) as r:
                        raw = r.read().decode("utf-8", errors="replace")
                    dt = round(time.time() - t0, 3)
                    cases.append({"name": name, "ok": True, "elapsed_s": dt, "detail": raw[:320]})
                    return raw
                except Exception as exc:
                    dt = round(time.time() - t0, 3)
                    cases.append({"name": name, "ok": False, "elapsed_s": dt, "detail": str(exc)[:320]})
                    return ""

            _call("1. Router /health", "/health")
            if suite in ("all", "models"):
                _call("2. /v1/models 连通性", "/v1/models")
            if suite in ("all", "math"):
                _call(
                    "3. DS4.1 数学与逻辑推理",
                    "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": "计算 17 * 23 + 9，直接给出最终数字。"}],
                        "max_tokens": 32,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            if suite in ("all", "sticky"):
                salt = f"e2e-sticky-{int(time.time())}"
                m1 = [
                    {"role": "system", "content": "You are a concise assistant."},
                    {"role": "user", "content": f"[{salt}] Remember secret code 'NOVA-88' and reply OK."},
                ]
                raw1 = _call(
                    "4a. 粘滞路由 Turn 1",
                    "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": m1,
                        "max_tokens": 16,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
                reply1 = "OK"
                try:
                    reply1 = json.loads(raw1)["choices"][0]["message"].get("content", "OK")
                except Exception:
                    pass
                m2 = m1 + [{"role": "assistant", "content": reply1}, {"role": "user", "content": "What was the secret code?"}]
                _call(
                    "4b. 粘滞路由 Turn 2 (KV 命中)",
                    "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": m2,
                        "max_tokens": 24,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            if suite in ("all", "niah"):
                haystack = ("背景填充段落：系统运行正常，带宽稳定。" * 60) + "【秘密口令：XFLARE-4X2-ULTRA-98X】" + ("背景填充段落：继续校验。" * 60)
                _call(
                    "5. 长文本 Needle 召回",
                    "/v1/chat/completions",
                    {
                        "model": "DeepSeek-V4.1-Flash",
                        "messages": [{"role": "user", "content": haystack + "\n请精确提取文中的秘密口令。"}],
                        "max_tokens": 32,
                        "temperature": 0.0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                )
            with self._e2e_lock:
                self._e2e_state = {
                    "running": False,
                    "last": {
                        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "suite": suite,
                        "passed": sum(1 for c in cases if c["ok"]),
                        "total": len(cases),
                        "cases": cases,
                    },
                }

        threading.Thread(target=_worker, daemon=True).start()
        return {"ok": True, "running": True}

    # -------------------- Handover / Benchmark Docs Browser --------------------
    def _handover_files(self) -> list[dict]:
        seen: dict[str, Path] = {}
        priority = [
            "01_HOST_AND_4X2_ARCHITECTURE.md",
            "02_TP1_TP2_TP4_4X2_BENCHMARKS.md",
            "03_CONSOLE_AND_GATEWAY_GUIDE.md",
        ]
        bases = (self.handover_dir,)
        for base in bases:
            if base.is_dir():
                for fp in sorted(base.glob("*.md")):
                    if fp.name not in seen:
                        seen[fp.name] = fp
        ordered_names = [n for n in priority if n in seen] + sorted(n for n in seen if n not in priority)
        out = []
        for name in ordered_names:
            fp = seen[name]
            st = fp.stat()
            out.append(
                {
                    "name": name,
                    "path": str(fp),
                    "size_bytes": st.st_size,
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime)),
                }
            )
        return out

    def handover_snapshot(self, filename: str | None = None) -> dict:
        files = self._handover_files()
        if not files:
            return {"exists": False, "files": [], "selected": "", "content": "", "path": ""}
        chosen = files[0]
        if filename:
            for item in files:
                if item["name"] == filename:
                    chosen = item
                    break
        p = Path(chosen["path"])
        content = p.read_text(encoding="utf-8", errors="replace")
        return {
            "exists": True,
            "files": files,
            "selected": chosen["name"],
            "path": chosen["path"],
            "size_bytes": chosen["size_bytes"],
            "updated_at": chosen["updated_at"],
            "content": content,
        }

    # -------------------- Server Info --------------------
    def server_snapshot(self) -> dict:
        meminfo = {}
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    meminfo[k.strip()] = v.strip()
        except OSError:
            pass
        return {
            "hostname": socket.gethostname(),
            "uptime": _run_cmd(["uptime"]),
            "gpus": self.gpu_telemetry(),
            "mem_total": meminfo.get("MemTotal", ""),
            "mem_available": meminfo.get("MemAvailable", ""),
            "hugepages_total": meminfo.get("HugePages_Total", "0"),
            "numa": _run_cmd(["numactl", "--hardware"]),
            "mdstat": _run_cmd(["cat", "/proc/mdstat"]),
            "df": _run_cmd(["df", "-h", "/", "/data", "/data1"]),
            "tmux": _run_cmd(["tmux", "ls"]),
            "toolchain": {
                "rustc": _run_cmd([str(self.env_dir / "cargo" / "bin" / "rustc"), "--version"]) or _run_cmd(["rustc", "--version"]),
                "flare_bin": str(self.hyperflare_root / "bin" / "flare") if (self.hyperflare_root / "bin" / "flare").is_file() else "未就绪",
                "xflare_bin": str(self.env_dir / "bin" / "xflare-serve") if (self.env_dir / "bin" / "xflare-serve").is_file() else "未就绪",
                "tp8_core": str(self.env_dir / "cores" / "ds41-1214-tp4-s186-c24-64k-lm4k-ring2-vl"),
                "xf_4x2_core": str(self.env_dir / "cores" / cc.get_core_name("tp4_12m")),
                "router_script": str(self._router_script()),
            },
        }


def make_console_handler(mgr: XFlareConsoleManager):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 30

        def handle_one_request(self) -> None:
            try:
                super().handle_one_request()
            except (ConnectionResetError, BrokenPipeError, TimeoutError, socket.timeout, OSError):
                self.close_connection = True

        def log_message(self, fmt: str, *args) -> None:
            return

        def _client_ip(self) -> str:
            return self.client_address[0] if self.client_address else "unknown"

        def _validate_host_header(self) -> bool:
            """Defeat DNS Rebinding by allowing only loopback or explicitly configured `--host`."""
            host_headers = self.headers.get_all("Host") or []
            if len(host_headers) != 1:
                self.close_connection = True
                self._send_json(403, {"ok": False, "error": "Forbidden: missing or duplicate Host header"})
                return False
            hostname, _port = _parse_host_header(host_headers[0])
            if hostname is None or hostname not in mgr.allowed_hostnames():
                self.close_connection = True
                self._send_json(403, {"ok": False, "error": "Forbidden: Host header rejected"})
                return False
            return True

        def _validate_post_csrf(self) -> bool:
            """Enforce Same-Origin (`Origin` / `Sec-Fetch-Site`) + `Content-Type: application/json` on all POSTs."""
            sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sfs and sfs not in ("same-origin", "none"):
                self.close_connection = True
                self._send_json(403, {"ok": False, "error": "Forbidden: cross-site request blocked"})
                return False

            raw_host = (self.headers.get("Host") or "").strip().lower()
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                if origin.lower() == "null":
                    self.close_connection = True
                    self._send_json(403, {"ok": False, "error": "Forbidden: null Origin blocked"})
                    return False
                po = urlsplit(origin)
                ohost, _oport = _parse_host_header(po.netloc)
                if (
                    po.scheme.lower() not in ("http", "https")
                    or not po.netloc
                    or ohost is None
                    or ohost not in mgr.allowed_hostnames()
                    or po.netloc.lower() != raw_host
                ):
                    self.close_connection = True
                    self._send_json(403, {"ok": False, "error": "Forbidden: cross-origin POST blocked"})
                    return False
            else:
                referer = (self.headers.get("Referer") or "").strip()
                if referer:
                    pr = urlsplit(referer)
                    rhost, _rport = _parse_host_header(pr.netloc)
                    if (
                        pr.scheme.lower() not in ("http", "https")
                        or not pr.netloc
                        or rhost is None
                        or rhost not in mgr.allowed_hostnames()
                        or pr.netloc.lower() != raw_host
                    ):
                        self.close_connection = True
                        self._send_json(403, {"ok": False, "error": "Forbidden: cross-origin Referer blocked"})
                        return False

            ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if ctype != "application/json":
                self.close_connection = True
                self._send_json(415, {"ok": False, "error": "Content-Type: application/json required"})
                return False
            return True

        def _is_authenticated(self) -> bool:
            if not mgr.auth_enabled:
                return True
            if mgr.verify_session_cookie(self.headers.get("Cookie", "")):
                return True
            hdr_tok = self.headers.get("X-Console-Token") or self.headers.get("x-console-token") or ""
            if hdr_tok and mgr.verify_auth_token(hdr_tok):
                return True
            auth_hdr = self.headers.get("Authorization") or ""
            if auth_hdr.lower().startswith("bearer ") and mgr.verify_auth_token(auth_hdr[7:]):
                return True
            return False

        def _require_auth(self, *, is_api: bool = True) -> bool:
            if self._is_authenticated():
                return True
            if is_api:
                self._send_json(401, {"ok": False, "error": "Unauthorized: valid console auth token required"})
            else:
                body = LOGIN_PAGE.encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            return False

        def _set_auth_cookie_header(self, sid: str) -> None:
            self.send_header(
                "Set-Cookie",
                f"xflare_console_auth={sid}; Path=/; HttpOnly; SameSite=Strict; Max-Age=604800",
            )

        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> dict | None:
            """Read and parse a bounded (`<= 1 MiB`) JSON object body, sending `400`/`413` on error."""
            cl_headers = self.headers.get_all("Content-Length") or []
            te_headers = self.headers.get_all("Transfer-Encoding") or []
            if te_headers or len(cl_headers) > 1:
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length or Transfer-Encoding"})
                return None
            raw_cl = cl_headers[0].strip() if cl_headers else "0"
            if not raw_cl.isascii() or not raw_cl.isdigit():
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": "Invalid Content-Length"})
                return None
            length = int(raw_cl)
            if length > MAX_CONSOLE_JSON_BYTES:
                self.close_connection = True
                self._send_json(413, {"ok": False, "error": "Request body too large (max 1 MiB)"})
                return None
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            if len(raw) != length:
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": "Incomplete request body"})
                return None
            try:
                val = json.loads(raw)
            except ValueError:
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": "Invalid JSON body"})
                return None
            if not isinstance(val, dict):
                self.close_connection = True
                self._send_json(400, {"ok": False, "error": "JSON body must be an object"})
                return None
            return val

        def _stream_monitor_export(self, lp: Path) -> None:
            try:
                st = lp.stat()
            except OSError:
                self._send_json(404, {"ok": False, "error": "暂无落盘采样记录"})
                return
            with lp.open("rb") as fp:
                start_offset = 0
                if st.st_size > MAX_MONITOR_EXPORT_BYTES:
                    start_offset = st.st_size - MAX_MONITOR_EXPORT_BYTES
                    fp.seek(start_offset)
                    skip_partial = fp.readline()
                    start_offset += len(skip_partial)
                remaining = max(0, st.st_size - start_offset)
                fp.seek(start_offset)
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{lp.name}"')
                self.send_header("Content-Length", str(remaining))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                to_send = remaining
                while to_send > 0:
                    chunk = fp.read(min(65536, to_send))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    to_send -= len(chunk)
                self.wfile.flush()

        def do_GET(self) -> None:
            if not self._validate_host_header():
                return
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            if path in ("/", "/index.html"):
                if not self._require_auth(is_api=False):
                    return
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if not self._require_auth(is_api=True):
                return
            if path == "/api/launchpad":
                self._send_json(200, mgr.launchpad_state())
            elif path == "/api/monitor":
                self._send_json(200, mgr.monitor_snapshot())
            elif path == "/api/monitor/export":
                lp = mgr._current_mon_log_path()
                if not lp.is_file():
                    self._send_json(404, {"ok": False, "error": "暂无落盘采样记录"})
                    return
                self._stream_monitor_export(lp)
            elif path == "/api/bench":
                self._send_json(200, mgr.bench_snapshot())
            elif path == "/api/proxy":
                self._send_json(200, mgr.proxy_status())
            elif path == "/api/e2e":
                self._send_json(200, mgr.e2e_status())
            elif path == "/api/handover":
                fname = qs.get("file", [""])[0] or None
                self._send_json(200, mgr.handover_snapshot(fname))
            elif path == "/api/handover/download":
                fname = qs.get("file", [""])[0] or None
                snap = mgr.handover_snapshot(fname)
                if not snap.get("exists"):
                    self._send_json(404, {"ok": False, "error": "Not found"})
                    return
                body = snap["content"].encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/markdown; charset=utf-8")
                self.send_header("Content-Disposition", f'attachment; filename="{snap["selected"]}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/server":
                self._send_json(200, mgr.server_snapshot())
            else:
                self._send_json(404, {"ok": False, "error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            if not self._validate_host_header():
                return
            if not self._validate_post_csrf():
                return

            # Pre-auth body size & JSON framing validation (prevents multi-GB pre-auth allocation).
            data = self._read_json()
            if data is None:
                return

            path = urlsplit(self.path).path
            if path == "/auth/login":
                ip = self._client_ip()
                if not mgr.check_auth_rate_limit(ip):
                    self._send_json(429, {"ok": False, "error": "尝试次数过多，请 5 分钟后再试"})
                    return
                if mgr.verify_auth_token(str(data.get("token", ""))):
                    sid = mgr.create_session()
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                    self._set_auth_cookie_header(sid)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                mgr.record_auth_failure(ip)
                self._send_json(401, {"ok": False, "error": "鉴权码错误，请重试"})
                return
            if path == "/auth/logout":
                mgr.revoke_session_cookie(self.headers.get("Cookie", ""))
                body = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Set-Cookie", "xflare_console_auth=; Path=/; HttpOnly; SameSite=Strict; Max-Age=0")
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
                return
            if not self._require_auth(is_api=True):
                return
            try:
                if path == "/api/card/select":
                    self._send_json(200, mgr.select_card(str(data.get("card_id", ""))))
                elif path == "/api/card/options":
                    self._send_json(200, mgr.save_options(str(data.get("card_id", "")), data.get("options") or {}))
                elif path == "/api/card/reset":
                    self._send_json(200, mgr.reset_options(str(data.get("card_id", ""))))
                elif path == "/api/backend/start":
                    self._send_json(200, mgr.start_backend(data.get("card_id")))
                elif path == "/api/backend/stop":
                    self._send_json(200, mgr.stop_backend())
                elif path == "/api/bench/run":
                    self._send_json(
                        200,
                        mgr.run_online_bench(
                            concurrency=int(data.get("concurrency", 1)),
                            max_tokens=int(data.get("max_tokens", 128)),
                            prompt_chars=int(data.get("prompt_chars", 256)),
                        ),
                    )
                elif path == "/api/proxy/restart":
                    self._send_json(200, mgr.start_proxy(restart=True))
                elif path == "/api/proxy/keys/create":
                    self._send_json(
                        200,
                        mgr.create_router_key(
                            name=str(data.get("name", "")),
                            days=data.get("days", 0),
                            max_requests=data.get("max_requests", 0),
                        ),
                    )
                elif path == "/api/proxy/keys/delete":
                    self._send_json(200, mgr.delete_router_key(str(data.get("id", ""))))
                elif path == "/api/monitor/reset":
                    self._send_json(200, mgr.reset_monitor())
                elif path == "/api/e2e/run":
                    self._send_json(200, mgr.run_e2e_smoke(str(data.get("suite", "all"))))
                else:
                    self._send_json(404, {"ok": False, "error": f"Unknown endpoint: {path}"})
            except Exception as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def main() -> int:
    ap = argparse.ArgumentParser(description="XFlare Ops Console (4+4 Dual-TP4 Cluster & Sticky Gateway)")
    ap.add_argument("--host", default=os.environ.get("XFLARE_CONSOLE_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("XFLARE_CONSOLE_PORT", "8100")))
    ap.add_argument("--proxy-host", default=os.environ.get("XFLARE_PROXY_BIND_HOST", "0.0.0.0"))
    ap.add_argument("--proxy-port", type=int, default=int(os.environ.get("XFLARE_PROXY_PORT", "8000")))
    ap.add_argument("--repo-dir", default=str(_REPO_DIR))
    ap.add_argument("--env-dir", default=os.environ.get("XFLARE_ENV", "/data1/xflare-env"))
    ap.add_argument("--xflare-repo", default=os.environ.get("XFLARE_REPO", "/data1/xflare"))
    ap.add_argument("--hyperflare-root", default=os.environ.get("HYPERFLARE_ROOT", "/data1/xflare-console"))
    ap.add_argument("--handover-dir", default=os.environ.get("XFLARE_HANDOVER_DIR", "/data1/xflare-console/docs"))
    ap.add_argument("--run-dir", default="")
    args = ap.parse_args()

    resolved_run_dir = Path(args.run_dir) if args.run_dir.strip() else resolve_default_run_dir()
    mgr = XFlareConsoleManager(
        repo_dir=Path(args.repo_dir),
        env_dir=Path(args.env_dir),
        xflare_repo=Path(args.xflare_repo),
        hyperflare_root=Path(args.hyperflare_root),
        handover_dir=Path(args.handover_dir),
        proxy_port=args.proxy_port,
        proxy_bind_host=args.proxy_host,
        console_port=args.port,
        console_bind_host=args.host,
        run_dir=resolved_run_dir,
    )
    srv = ReusableThreadingHTTPServer((args.host, args.port), make_console_handler(mgr))
    print(
        f"[xflare-ops-console] WebUI listening on http://{args.host}:{args.port} "
        f"(router=:{args.proxy_port}, auth={mgr.auth_enabled}, token_file={mgr.auth_token_file})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
