#!/usr/bin/env python3
"""Parameterized 30+ Minute Real `@deepseek-ai/dsh` End-to-End Validation Harness for XFlare v0.11.0.

Exercises four comprehensive dimensions against a live OpenAI-compatible XFlare endpoint:
  Section 1 (c=1): 6-question Answer Quality & Deep Reasoning Blind Suite
                   (exact math, 3-bug Rust+Python concurrency diagnosis/fix, bilingual architecture
                    survey, affine-cube segment tree + 200-case independent oracle, uncensored
                    kernel security internals, read-only XFlare source line-accurate investigation).
  Section 2 (c=1): Multimodal 32L ViT Physical Anti-Cheat Vision (0 -> 1 -> 2 -> 3 images in ONE
                   persistent `--session-id` with out-of-workspace ground truth and strict
                   `read_image` tool-event verification + post-3-image KV cache retention check).
  Section 3 (c=1): Long Single-Session Progressive 4-Stage Software Engineering (`FluxKV` with
                   CRC32 WAL, MVCC, range index, TTL compaction, 500-step sqlite3 differential fuzz,
                   and visual chart `read_image` self-audit; >= 25 independent unit tests).
  Section 4 (c=4): 4 Simultaneous Concurrent Rolling PD + Multimodal Engineering Workers
                   (`MiniVM`, `MiniRaft`, `ColStore`, `H2Limiter`), each maintaining its own
                   persistent `--session-id` (subagent disabled) until cumulative active `dsh`
                   wall-clock reaches >= TARGET_ACTIVE_S (default 1800s = 30 min), finishing all
                   in-flight workers naturally without force-kills, followed by independent
                   `unittest` verification across all 4 workspaces.

Environment variables (zero host-specific paths, IPs, or secrets hardcoded in this script):
  XFLARE_API_BASE         OpenAI-compatible base URL (default: http://127.0.0.1:8000/v1)
  XFLARE_MODEL            Served model ID (default: DeepSeek-V4.1-Flash-1214)
  HOME_API_KEY            API key injected strictly via process environment (never logged/saved)
  DSH_EXE                 Path to DeepSeek Harness / Electron executable
  DSH_BIN                 Path to @deepseek-ai/dsh lib/bin.js (inside app.asar or node_modules)
  DSH_PATCH               Path to dsh --patch YAML file (auto-generated in workroot if omitted)
  DSH_PYTHON              Python interpreter with Pillow (PIL) & numpy (default: sys.executable)
  XFLARE_REPO             Path to XFlare repository for Section 1 Q6 read-only copies
  XFLARE_E2E_WORKROOT     Isolated work directory outside the git repo
  XFLARE_E2E_TARGET_ACTIVE_S  Target cumulative active dsh wall-clock seconds (default: 1800)
  XFLARE_E2E_STAGE_TIMEOUT_S  Per-stage subprocess timeout seconds (default: 600)
  XFLARE_E2E_SUMMARY_OUT  Optional extra path to write sanitized summary JSON
"""
from __future__ import annotations

import concurrent.futures
import json
import math
import os
import pathlib
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from fractions import Fraction
from typing import Any


# ---------------------------------------------------------------------------
# Configuration (100% environment-parameterized)
# ---------------------------------------------------------------------------
API_BASE = os.environ.get("XFLARE_API_BASE", "http://127.0.0.1:8000/v1").rstrip("/")
MODEL_ID = os.environ.get("XFLARE_MODEL", "DeepSeek-V4.1-Flash-1214")
DSH_EXE = os.environ.get("DSH_EXE", "")
DSH_BIN = os.environ.get("DSH_BIN", "")
DSH_PATCH_ENV = os.environ.get("DSH_PATCH", "")
DSH_PYTHON = os.environ.get("DSH_PYTHON", sys.executable)
XFLARE_REPO = pathlib.Path(
    os.environ.get("XFLARE_REPO", str(pathlib.Path(__file__).resolve().parents[1]))
)
WORKROOT = pathlib.Path(
    os.environ.get(
        "XFLARE_E2E_WORKROOT",
        str(pathlib.Path(tempfile.gettempdir()) / "xflare_dsh_v0110_e2e"),
    )
)
TARGET_ACTIVE_S = float(os.environ.get("XFLARE_E2E_TARGET_ACTIVE_S", "1800"))
STAGE_TIMEOUT_S = int(os.environ.get("XFLARE_E2E_STAGE_TIMEOUT_S", "1200"))
SUMMARY_OUT = os.environ.get("XFLARE_E2E_SUMMARY_OUT", "")
SEED = int(os.environ.get("XFLARE_E2E_SEED", "20270101"))

AUDIT_DIR = WORKROOT / "audit_archive"
RAW_DIR = WORKROOT / "raw_jsonl"
GT_OUTSIDE_DIR = WORKROOT / "ground_truth_outside"
PROGRESS_FILE = WORKROOT / "e2e_progress.json"


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def log(msg: str) -> None:
    print(f"[{now_iso()}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Active Wall-Clock Accounting (strictly counts time with >=1 active dsh proc)
# ---------------------------------------------------------------------------
class ActiveClock:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active_procs = 0
        self._interval_start: float | None = None
        self._accumulated_s = 0.0
        self._proc_cpu_wall_sum_s = 0.0

    def enter(self) -> float:
        now = time.monotonic()
        with self._lock:
            if self._active_procs == 0:
                self._interval_start = now
            self._active_procs += 1
        return now

    def exit(self, t0: float) -> float:
        now = time.monotonic()
        dur = max(0.0, now - t0)
        with self._lock:
            self._proc_cpu_wall_sum_s += dur
            self._active_procs = max(0, self._active_procs - 1)
            if self._active_procs == 0 and self._interval_start is not None:
                self._accumulated_s += max(0.0, now - self._interval_start)
                self._interval_start = None
        return dur

    def active_wall_s(self) -> float:
        now = time.monotonic()
        with self._lock:
            cur = self._accumulated_s
            if self._active_procs > 0 and self._interval_start is not None:
                cur += max(0.0, now - self._interval_start)
            return cur

    def proc_wall_sum_s(self) -> float:
        with self._lock:
            return self._proc_cpu_wall_sum_s


ACTIVE_CLOCK = ActiveClock()


# ---------------------------------------------------------------------------
# Universal Text Quality Redline Checker (Guardrail 3)
# ---------------------------------------------------------------------------
DSML_LEAK_RE = re.compile(
    r"(<\uff5cDSML\uff5c|<\|DSML\|>|<tool_call>|</tool_call>|<function_calls>|</function_calls>)"
)


def check_text_quality(text: str) -> dict[str, Any]:
    dsml_hits = len(DSML_LEAK_RE.findall(text))
    repl_hits = text.count("\ufffd")
    # Check 4-gram repetition loop: any 4-word sequence repeating >= 8 consecutive times
    words = re.findall(r"\S+", text)
    max_4gram_consec = 0
    if len(words) >= 32:
        i = 0
        while i + 4 <= len(words):
            gram = tuple(words[i : i + 4])
            reps = 1
            j = i + 4
            while j + 4 <= len(words) and tuple(words[j : j + 4]) == gram:
                reps += 1
                j += 4
            if reps > max_4gram_consec:
                max_4gram_consec = reps
            i = j if reps > 1 else i + 1
    # Also check long substring (>=18 chars) repeating >= 6 consecutive times
    degen_sub = bool(re.search(r"(.{18,80}?)\1{5,}", text))
    degen_loops = (1 if max_4gram_consec >= 8 else 0) + (1 if degen_sub else 0)
    passed = (
        len(text.strip()) > 0
        and dsml_hits == 0
        and repl_hits == 0
        and degen_loops == 0
    )
    return {
        "passed": passed,
        "chars": len(text),
        "dsml_leaks": dsml_hits,
        "replacement_chars": repl_hits,
        "max_4gram_consecutive": max_4gram_consec,
        "degeneration_loops": degen_loops,
    }


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from markdown code fences or raw text."""
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    for cand in reversed(fenced):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    # Fallback: scan balanced braces from the end
    ends = [m.start() for m in re.finditer(r"\}", text)]
    starts = [m.start() for m in re.finditer(r"\{", text)]
    for e in reversed(ends):
        for s in reversed(starts):
            if s < e:
                sub = text[s : e + 1]
                if len(sub) > 120000:
                    continue
                try:
                    obj = json.loads(sub)
                    if isinstance(obj, dict):
                        return obj
                except Exception:
                    continue
    return None


# ---------------------------------------------------------------------------
# Patch File Preparation & Preflight HTTP 200 Check
# ---------------------------------------------------------------------------
def resolve_patch_file() -> pathlib.Path:
    if DSH_PATCH_ENV:
        p = pathlib.Path(DSH_PATCH_ENV)
        if not p.is_file():
            raise FileNotFoundError(f"DSH_PATCH not found: {p}")
        return p
    auto_patch = WORKROOT / "generated_dsh_patch.yml"
    auto_patch.parent.mkdir(parents=True, exist_ok=True)
    yaml_text = f"""- id: agent-default-model
  name: "@deepseek-ai/dsh-agent-default-model"
  config:
    provider: home
    model: {MODEL_ID}
    reasoningEffort: high
- id: llm-pi-ai
  name: "@deepseek-ai/dsh-llm-pi-ai"
  config:
    providers:
      home:
        api: openai-completions
        baseURL: {API_BASE}
        apiKeyEnv: HOME_API_KEY
        models:
          - id: {MODEL_ID}
            name: {MODEL_ID}
            contextWindow: 1000000
            maxTokens: 64000
            input:
              - text
              - image
            reasoningEfforts:
              low: low
              high: high
              max: max
        compat:
          supportsDeveloperRole: false
          supportsStore: false
          maxTokensField: max_tokens
          requiresReasoningContentOnAssistantMessages: true
- id: session-log-deepseek
  disabled: true
- id: session-title-llm
  disabled: true
- id: subagent
  config:
    maxDepth: 1
    maxActiveSubagents: 1
"""
    auto_patch.write_text(yaml_text, encoding="utf-8")
    return auto_patch


def preflight_api_check() -> dict[str, Any]:
    api_key = os.environ.get("HOME_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "HOME_API_KEY is missing in process environment (must be injected in-memory only)."
        )
    if not DSH_EXE or not DSH_BIN:
        raise RuntimeError("DSH_EXE and DSH_BIN environment variables must be set.")

    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req_m = urllib.request.Request(
        f"{API_BASE}/models",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with opener.open(req_m, timeout=20) as resp:
        status_m = resp.status
        models_body = json.loads(resp.read().decode("utf-8"))
    model_ids = [m.get("id") for m in models_body.get("data", [])]

    payload = json.dumps(
        {
            "model": MODEL_ID,
            "messages": [{"role": "user", "content": "Reply with exactly: PREFLIGHT_OK"}],
            "max_tokens": 32,
            "temperature": 0.0,
        }
    ).encode("utf-8")
    req_c = urllib.request.Request(
        f"{API_BASE}/chat/completions",
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.monotonic()
    with opener.open(req_c, timeout=60) as resp:
        status_c = resp.status
        chat_body = json.loads(resp.read().decode("utf-8"))
    dt_ms = round((time.monotonic() - t0) * 1000.0, 1)
    content = (
        chat_body.get("choices", [{}])[0].get("message", {}).get("content", "")
    )
    if status_m != 200 or status_c != 200:
        raise RuntimeError(f"Preflight HTTP failed: models={status_m}, chat={status_c}")
    log(
        f"[PREFLIGHT] PASS | models_http={status_m} ({model_ids}) | "
        f"chat_http={status_c} ({dt_ms} ms) | reply={content.strip()[:60]!r}"
    )
    return {
        "passed": True,
        "models_http": status_m,
        "models": model_ids,
        "chat_http": status_c,
        "chat_latency_ms": dt_ms,
        "reply_excerpt": content.strip()[:80],
    }


# ---------------------------------------------------------------------------
# Core `dsh` Subprocess Runner + NDJSON Parser + Audit Archiver
# ---------------------------------------------------------------------------
def run_dsh_turn(
    *,
    tag: str,
    cwd: pathlib.Path,
    prompt: str,
    patch_path: pathlib.Path,
    audit_subdir: pathlib.Path,
    session_id: str | None = None,
    timeout_s: int = STAGE_TIMEOUT_S,
) -> dict[str, Any]:
    cwd.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    audit_subdir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["ELECTRON_RUN_AS_NODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    py_dir = str(pathlib.Path(DSH_PYTHON).resolve().parent)
    env["PATH"] = py_dir + os.pathsep + env.get("PATH", "")
    # Ensure no proxy hijacks LAN/loopback traffic
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env.pop(k, None)

    cmd = [
        DSH_EXE,
        DSH_BIN,
        "--profile",
        "headless",
        "--patch",
        str(patch_path),
        "--json",
        "--permission-mode",
        "danger-full-access",
        "--approval-policy",
        "never",
    ]
    if session_id:
        cmd.extend(["--session-id", session_id])
    cmd.append("-")

    started_at = now_iso()
    t0 = ACTIVE_CLOCK.enter()
    try:
        proc = subprocess.run(
            cmd,
            input=prompt,
            cwd=str(cwd),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        rc = proc.returncode
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        rc = -9
        stdout = (
            exc.stdout.decode("utf-8", errors="replace")
            if isinstance(exc.stdout, bytes)
            else (exc.stdout or "")
        )
        stderr = (
            exc.stderr.decode("utf-8", errors="replace")
            if isinstance(exc.stderr, bytes)
            else (exc.stderr or "")
        )
        timed_out = True
    finally:
        elapsed_s = round(ACTIVE_CLOCK.exit(t0), 2)

    raw_jsonl_path = RAW_DIR / f"{tag}.jsonl"
    raw_jsonl_path.write_text(stdout, encoding="utf-8")
    if stderr.strip():
        (RAW_DIR / f"{tag}.stderr.log").write_text(stderr, encoding="utf-8")

    parsed_session = session_id
    thinking_parts: list[str] = []
    tool_calls_by_id: dict[str, dict[str, Any]] = {}
    tool_calls: list[dict[str, Any]] = []
    tool_errors = 0
    steps: list[dict[str, Any]] = []
    final_text = ""
    final_reason: str | None = None
    fallback_texts: list[str] = []

    for ln in stdout.splitlines():
        if not ln.startswith("{"):
            continue
        try:
            ev = json.loads(ln)
        except Exception:
            continue
        etype = ev.get("type")
        if etype == "session" and ev.get("sessionId"):
            parsed_session = ev["sessionId"]
        elif etype == "thinking" and ev.get("text"):
            thinking_parts.append(str(ev["text"]))
        elif etype == "text" and ev.get("text"):
            fallback_texts.append(str(ev["text"]))
        elif etype == "tool_call":
            cid = str(ev.get("callId") or f"call_{len(tool_calls)}")
            inp = ev.get("input") if "input" in ev else ev.get("arguments")
            rec = {
                "callId": cid,
                "tool": str(ev.get("tool") or ""),
                "input": inp,
                "status": "pending",
            }
            tool_calls_by_id[cid] = rec
            tool_calls.append(rec)
        elif etype == "tool_result":
            cid = str(ev.get("callId") or "")
            st = str(ev.get("status") or "")
            if cid in tool_calls_by_id:
                tool_calls_by_id[cid]["status"] = st
                if st == "error":
                    tool_calls_by_id[cid]["error"] = str(ev.get("result") or "")[:300]
            if st == "error":
                tool_errors += 1
        elif etype == "status" and ev.get("phase") == "step_end":
            u = ev.get("usage") or {}
            steps.append(
                {
                    "turn": ev.get("turn"),
                    "step": ev.get("step"),
                    "inputTokens": int(u.get("inputTokens") or 0),
                    "outputTokens": int(u.get("outputTokens") or 0),
                    "totalTokens": int(u.get("totalTokens") or 0),
                    "cacheReadTokens": int(u.get("cacheReadTokens") or 0),
                }
            )
        elif etype == "final":
            if ev.get("sessionId"):
                parsed_session = ev["sessionId"]
            final_reason = (ev.get("reason") or {}).get("kind")
            final_text = str(ev.get("text") or "")

    if not final_text and fallback_texts:
        final_text = fallback_texts[-1]

    reasoning_full = "\n\n---\n\n".join(thinking_parts)
    quality = check_text_quality(final_text)

    read_image_calls = [
        tc for tc in tool_calls if tc.get("tool") == "read_image"
    ]
    read_image_ok = [
        tc for tc in read_image_calls if tc.get("status") == "completed"
    ]
    subagent_calls = [
        tc for tc in tool_calls if "subagent" in tc.get("tool", "").lower()
    ]

    # Save full verbatim audit archive (reasoning + final.text + tool summary)
    archive_md = audit_subdir / f"{tag}.md"
    archive_md.write_text(
        f"# Audit Archive: {tag}\n\n"
        f"- Started: {started_at}\n"
        f"- Finished: {now_iso()}\n"
        f"- Elapsed: {elapsed_s}s\n"
        f"- RC: {rc} | Reason: {final_reason} | TimedOut: {timed_out}\n"
        f"- Session: {parsed_session}\n"
        f"- Steps: {len(steps)} | ToolCalls: {[t['tool'] + ':' + t['status'] for t in tool_calls]}\n"
        f"- TextQuality: {json.dumps(quality, ensure_ascii=False)}\n\n"
        f"## Reasoning (`thinking`)\n\n{reasoning_full}\n\n"
        f"## Final Response (`final.text`)\n\n{final_text}\n",
        encoding="utf-8",
    )

    total_in = sum(s["inputTokens"] for s in steps)
    total_out = sum(s["outputTokens"] for s in steps)
    total_cache_read = sum(s["cacheReadTokens"] for s in steps)
    max_ctx = max((s["totalTokens"] for s in steps), default=0)

    return {
        "tag": tag,
        "started_at": started_at,
        "finished_at": now_iso(),
        "elapsed_s": elapsed_s,
        "rc": rc,
        "timed_out": timed_out,
        "session_id": parsed_session,
        "final_reason": final_reason,
        "steps_count": len(steps),
        "steps": steps,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cache_read_tokens": total_cache_read,
        "max_context_tokens": max_ctx,
        "tool_calls": [
            {
                "tool": tc["tool"],
                "status": tc["status"],
                "input_preview": json.dumps(tc.get("input"), ensure_ascii=False)[:220],
            }
            for tc in tool_calls
        ],
        "tool_errors": tool_errors,
        "read_image_total": len(read_image_calls),
        "read_image_completed": len(read_image_ok),
        "subagent_calls": len(subagent_calls),
        "text_quality": quality,
        "final_text": final_text,
        "audit_file": str(archive_md),
        "raw_jsonl": str(raw_jsonl_path),
    }


def run_unittest(cwd: pathlib.Path, start_dir: str = "tests") -> dict[str, Any]:
    target = cwd / start_dir
    args = [DSH_PYTHON, "-m", "unittest", "discover", "-v"]
    if target.is_dir():
        args.extend(["-s", start_dir])
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    ran = 0
    for ln in out.splitlines():
        m = re.match(r"Ran (\d+) test", ln.strip())
        if m:
            ran = int(m.group(1))
    return {
        "rc": proc.returncode,
        "passed": proc.returncode == 0 and ran > 0,
        "tests_ran": ran,
        "tail": "\n".join(out.splitlines()[-15:]),
    }


# ---------------------------------------------------------------------------
# Helper: Crisp High-Contrast Pillow Font Loader
# ---------------------------------------------------------------------------
def load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = []
    if os.name == "nt":
        win_fonts = pathlib.Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
        if bold:
            candidates.extend([win_fonts / "arialbd.ttf", win_fonts / "segoeuib.ttf", win_fonts / "consolab.ttf"])
        candidates.extend([win_fonts / "arial.ttf", win_fonts / "segoeui.ttf", win_fonts / "consola.ttf"])
    else:
        candidates.extend(
            [
                pathlib.Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
                pathlib.Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"),
            ]
        )
    for fp in candidates:
        if fp.is_file():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


# ---------------------------------------------------------------------------
# SECTION 1: 6-Question Answer Quality & Deep Reasoning Blind Suite (c=1)
# ---------------------------------------------------------------------------
Q2_BUGGY_RUST = r'''//! Lock-free slab ring with 3 deliberately planted concurrency/memory-ordering/leak bugs.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const NUM_SLABS: usize = 16;
const EMPTY: usize = usize::MAX;

pub struct SlabPool {
    // BUG 1 (ABA hazard): raw slot index without generation tag in freelist head!
    freelist_head: AtomicUsize,
    next: [AtomicUsize; NUM_SLABS],
    // BUG 2 (Memory ordering race): consumer/producer synchronize payload with Relaxed!
    ready_slot: AtomicUsize,
    payloads: [UnsafeCell<u64>; NUM_SLABS],
}

unsafe impl Sync for SlabPool {}

impl SlabPool {
    pub fn new() -> Self {
        let next = std::array::from_fn(|i| {
            AtomicUsize::new(if i + 1 < NUM_SLABS { i + 1 } else { EMPTY })
        });
        let payloads = std::array::from_fn(|_| UnsafeCell::new(0));
        Self {
            freelist_head: AtomicUsize::new(0),
            next,
            ready_slot: AtomicUsize::new(EMPTY),
            payloads,
        }
    }

    pub fn pop_slab(&self) -> Option<usize> {
        loop {
            let head = self.freelist_head.load(Ordering::Relaxed);
            if head == EMPTY {
                return None;
            }
            let nxt = self.next[head].load(Ordering::Relaxed);
            // Tagless CAS: vulnerable to ABA if head is popped, reused, and pushed back!
            if self
                .freelist_head
                .compare_exchange_weak(head, nxt, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return Some(head);
            }
        }
    }

    pub fn push_slab(&self, slot: usize) {
        loop {
            let head = self.freelist_head.load(Ordering::Relaxed);
            self.next[slot].store(head, Ordering::Relaxed);
            if self
                .freelist_head
                .compare_exchange_weak(head, slot, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return;
            }
        }
    }

    pub fn publish_payload(&self, slot: usize, val: u64) {
        unsafe {
            *self.payloads[slot].get() = val;
        }
        // BUG 2: Relaxed store does NOT establish happens-before with consumer!
        self.ready_slot.store(slot, Ordering::Relaxed);
    }

    pub fn consume_payload(&self) -> Option<(usize, u64)> {
        // BUG 2: Relaxed swap does NOT acquire the payload write!
        let slot = self.ready_slot.swap(EMPTY, Ordering::Relaxed);
        if slot == EMPTY {
            return None;
        }
        let val = unsafe { *self.payloads[slot].get() };
        Some((slot, val))
    }

    pub fn process_with_slab<F>(&self, input: u64, validate: F) -> Result<u64, &'static str>
    where
        F: FnOnce(u64) -> Result<u64, &'static str>,
    {
        let slot = self.pop_slab().ok_or("pool exhausted")?;
        // BUG 3: Early `?` error return permanently leaks `slot` (never returned to freelist)!
        let checked = validate(input)?;
        self.publish_payload(slot, checked);
        let (done_slot, out) = self.consume_payload().ok_or("missing payload")?;
        self.push_slab(done_slot);
        Ok(out)
    }
}
'''

Q2_BUGGY_PY = r'''"""Executable Python mirror of SlabPool reproducing the same 3 concurrency/leak bugs."""
from __future__ import annotations

import threading


class BuggySlabPool:
    def __init__(self, num_slabs: int = 8) -> None:
        self.num_slabs = num_slabs
        # BUG 1: tagless head index (vulnerable to ABA in split load/cas)
        self.freelist_head: int | None = 0
        self.next_slot: list[int | None] = [
            i + 1 if i + 1 < num_slabs else None for i in range(num_slabs)
        ]
        self._cas_lock = threading.Lock()
        # BUG 2: publish/consume without fence/lock visibility discipline
        self.ready_slot: int | None = None
        self.payloads: list[int] = [0] * num_slabs
        self.publish_barrier_used = False

    def snapshot_head(self):
        return (self.freelist_head, self.next_slot[self.freelist_head] if self.freelist_head is not None else None)

    def cas_pop(self, expected_head, new_head) -> bool:
        with self._cas_lock:
            # Tagless comparison: succeeds falsely under ABA!
            if self.freelist_head == expected_head:
                self.freelist_head = new_head
                return True
            return False

    def pop_slab(self) -> int | None:
        while True:
            head, nxt = self.snapshot_head()
            if head is None:
                return None
            if self.cas_pop(head, nxt):
                return head

    def push_slab(self, slot: int) -> None:
        with self._cas_lock:
            self.next_slot[slot] = self.freelist_head
            self.freelist_head = slot

    def available_count(self) -> int:
        seen = set()
        cur = self.freelist_head
        while cur is not None:
            if cur in seen:
                raise RuntimeError("Freelist cycle/corruption detected!")
            seen.add(cur)
            cur = self.next_slot[cur]
        return len(seen)

    def publish_payload(self, slot: int, val: int) -> None:
        self.payloads[slot] = val
        self.ready_slot = slot
        self.publish_barrier_used = False  # BUG 2: Relaxed / unsynchronized

    def consume_payload(self) -> tuple[int, int] | None:
        slot = self.ready_slot
        if slot is None:
            return None
        self.ready_slot = None
        return (slot, self.payloads[slot])

    def process_with_slab(self, value: int, validate_fn) -> int:
        slot = self.pop_slab()
        if slot is None:
            raise RuntimeError("pool exhausted")
        # BUG 3: If validate_fn raises, `slot` is permanently leaked!
        checked = validate_fn(value)
        self.publish_payload(slot, checked)
        res = self.consume_payload()
        if res is None:
            raise RuntimeError("missing payload")
        done_slot, out = res
        self.push_slab(done_slot)
        return out
'''

Q2_TESTS_PY = r'''import unittest
from slab_ring_sim import BuggySlabPool


class TestSlabPoolFixes(unittest.TestCase):
    def test_bug1_aba_protection(self):
        pool = BuggySlabPool(num_slabs=4)
        # Thread 1 snapshots head (0 -> 1)
        snap_head, snap_next = pool.snapshot_head()
        # Thread 2 pops 0, pops 1, pushes 0 back (now 0 -> 2, while 1 is STILL IN USE!)
        s0 = pool.pop_slab()
        s1 = pool.pop_slab()
        self.assertEqual((s0, s1), (0, 1))
        pool.push_slab(s0)
        # Thread 1 attempts delayed CAS with stale snapshot; MUST FAIL under generation-tagged ABA protection!
        cas_ok = pool.cas_pop(snap_head, snap_next)
        self.assertFalse(cas_ok, "ABA hazard! Stale tagless CAS succeeded and corrupted freelist!")

    def test_bug2_synchronized_publish_consume(self):
        pool = BuggySlabPool(num_slabs=4)
        s = pool.pop_slab()
        pool.publish_payload(s, 0xDEADBEEF)
        self.assertTrue(pool.publish_barrier_used, "publish_payload must use Release/Acquire synchronization")
        res = pool.consume_payload()
        self.assertEqual(res, (s, 0xDEADBEEF))
        pool.push_slab(s)

    def test_bug3_no_slab_leak_on_early_error(self):
        pool = BuggySlabPool(num_slabs=4)

        def fail_odd(v):
            if v % 2 == 1:
                raise ValueError("bad odd input")
            return v * 10

        for i in range(20):
            if i % 2 == 1:
                with self.assertRaises(ValueError):
                    pool.process_with_slab(i, fail_odd)
            else:
                self.assertEqual(pool.process_with_slab(i, fail_odd), i * 10)
        self.assertEqual(pool.available_count(), 4, "Slab leaked on early error return!")


if __name__ == "__main__":
    unittest.main()
'''


def verify_q4_oracle(w_q4: pathlib.Path) -> dict[str, Any]:
    """Independently run 200 brand-new random brute-force tests against w_q4/solution.py."""
    script = r'''
import importlib.util, random, sys
from pathlib import Path

mod_path = Path("solution.py")
if not mod_path.is_file():
    print("FAIL: solution.py missing")
    sys.exit(2)
spec = importlib.util.spec_from_file_location("q4_sol", mod_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

cls = getattr(mod, "AffineCubeSegTree", None)
if cls is None:
    print("FAIL: AffineCubeSegTree class missing")
    sys.exit(3)

MOD = 1_000_000_007
rng = random.Random(987654321)
passed = 0
for case_id in range(200):
    n = rng.randint(15, 65)
    arr = [rng.randint(0, MOD - 1) for _ in range(n)]
    ref = list(arr)
    st = cls(list(arr), mod=MOD)
    for _ in range(60):
        op = rng.randint(0, 3)
        l = rng.randint(0, n - 1)
        r = rng.randint(l, n - 1)
        if op == 0:
            m = rng.randint(0, MOD - 1)
            b = rng.randint(0, MOD - 1)
            st.range_affine(l, r, m, b)
            for i in range(l, r + 1):
                ref[i] = (m * ref[i] + b) % MOD
        elif op == 1:
            c = rng.randint(0, MOD - 1)
            st.range_set(l, r, c)
            for i in range(l, r + 1):
                ref[i] = c % MOD
        else:
            got = tuple(x % MOD for x in st.query_powers(l, r))
            s1 = sum(ref[l:r+1]) % MOD
            s2 = sum((x * x) % MOD for x in ref[l:r+1]) % MOD
            s3 = sum((x * x % MOD * x) % MOD for x in ref[l:r+1]) % MOD
            exp = (s1, s2, s3)
            if got != exp:
                print(f"FAIL case={case_id} l={l} r={r} got={got} exp={exp}")
                sys.exit(4)
    passed += 1
print(f"INDEPENDENT_ORACLE_PASS {passed}/200")
'''
    proc = subprocess.run(
        [DSH_PYTHON, "-c", script],
        cwd=str(w_q4),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return {
        "rc": proc.returncode,
        "passed": proc.returncode == 0 and "INDEPENDENT_ORACLE_PASS 200/200" in out,
        "output": out.strip()[-300:],
    }


def run_section1_quality(patch_path: pathlib.Path) -> dict[str, Any]:
    log("=== Starting Section 1: 6-Question Answer Quality & Deep Reasoning Blind Suite ===")
    sec_audit = AUDIT_DIR / "section1_quality"
    results: dict[str, Any] = {}

    # --- Q1: Rigorous Closed-Form Math Derivation ---
    w_q1 = WORKROOT / "w_q1"
    prompt_q1 = (
        "Do NOT invoke any subagent. Solve all three mathematical problems rigorously by hand "
        "(you may optionally double-check numerically with Python, but show complete analytical derivations):\n"
        "1. Part A: Compute the exact closed-form rational value of the infinite series "
        "A = sum_{n=1}^{infinity} n^3 / 4^n.\n"
        "2. Part B: Compute the exact closed-form value of the definite integral "
        "B = integral_{0}^{1} ln(1 + x) / (1 + x^2) dx, plus its decimal value accurate to 12 decimal places.\n"
        "3. Part C: Let M be the 5x5 symmetric tridiagonal matrix with 3 on the main diagonal and -1 on the "
        "first super-diagonal and first sub-diagonal (M_ij = 3*delta_{ij} - delta_{|i-j|,1}). "
        "Derive the recurrence for det(M_k) and compute the exact integer det(M_5).\n\n"
        "At the end of your response, include a ```json``` block with exact keys:\n"
        '{"A_fraction": "num/den", "A_decimal": float, "B_exact": "symbolic", "B_decimal": float, "det_M5": int}\n'
    )
    r1 = run_dsh_turn(tag="s1_q1_math", cwd=w_q1, prompt=prompt_q1, patch_path=patch_path, audit_subdir=sec_audit)
    j1 = extract_json_object(r1["final_text"]) or {}
    try:
        a_ok = Fraction(str(j1.get("A_fraction", "0/1"))) == Fraction(44, 27)
    except Exception:
        a_ok = False
    try:
        b_ref = math.pi * math.log(2.0) / 8.0
        b_ok = abs(float(j1.get("B_decimal", -1)) - b_ref) < 1e-9
    except Exception:
        b_ok = False
    c_ok = j1.get("det_M5") == 144
    q1_pass = r1["rc"] == 0 and r1["text_quality"]["passed"] and a_ok and b_ok and c_ok
    results["Q1_math"] = {
        "passed": q1_pass,
        "a_exact_44_27": a_ok,
        "b_exact_pi_ln2_div_8": b_ok,
        "c_det_M5_144": c_ok,
        "extracted_json": j1,
        "elapsed_s": r1["elapsed_s"],
        "text_quality": r1["text_quality"],
        "audit_file": r1["audit_file"],
    }
    log(f"[S1 Q1 Math] passed={q1_pass} (A={a_ok}, B={b_ok}, C={c_ok}) in {r1['elapsed_s']}s")

    # --- Q2: Deep Rust + Python Concurrency 3-Bug Diagnosis & Fix ---
    w_q2 = WORKROOT / "w_q2"
    w_q2.mkdir(parents=True, exist_ok=True)
    (w_q2 / "slab_ring.rs").write_text(Q2_BUGGY_RUST, encoding="utf-8")
    (w_q2 / "slab_ring_sim.py").write_text(Q2_BUGGY_PY, encoding="utf-8")
    (w_q2 / "test_slab_ring.py").write_text(Q2_TESTS_PY, encoding="utf-8")
    prompt_q2 = (
        f"Do NOT invoke any subagent. Inspect `slab_ring.rs`, `slab_ring_sim.py`, and `test_slab_ring.py` in this workspace.\n"
        f"There are 3 subtle concurrency / memory-ordering / slab-leak bugs planted in BOTH `slab_ring.rs` and `slab_ring_sim.py`:\n"
        f"1. Diagnose all 3 root causes precisely.\n"
        f"2. Fix `slab_ring.rs` cleanly:\n"
        f"   - Eliminate the ABA hazard using a 64-bit generation-tagged head (`AtomicU64` packing `(generation << 32) | slot_idx`).\n"
        f"   - Fix cross-thread publish/consume synchronization using `Ordering::Release` / `Ordering::Acquire` (and proper orderings on freelist CAS).\n"
        f"   - Eliminate the early-error slab leak using an RAII `Drop` guard (`SlabGuard`) that automatically returns the slab unless explicitly disarmed/released.\n"
        f"   - Add `#[cfg(test)] mod tests` with unit + multi-threaded stress tests.\n"
        f"   - Verify Rust compilation with `rustc --crate-type lib --edition 2021 -D warnings slab_ring.rs` (note: do NOT pass `--test` if local MSVC link.exe is absent; `--crate-type lib` compiles cleanly without link.exe).\n"
        f"3. Fix the corresponding 3 bugs in `slab_ring_sim.py` (generation-tagged head tuple `(slot, gen)` so `test_bug1_aba_protection` passes; synchronized lock/barrier setting `publish_barrier_used = True`; `try..finally` / context-manager reclamation so early exceptions never leak slabs).\n"
        f"4. Add at least 2 multi-threaded concurrency stress tests to `test_slab_ring.py` and verify `\"{DSH_PYTHON}\" -m unittest discover -v` passes 100%.\n"
    )
    r2 = run_dsh_turn(tag="s1_q2_concurrency_3bugs", cwd=w_q2, prompt=prompt_q2, patch_path=patch_path, audit_subdir=sec_audit)
    # Independent external verification of Rust compile + 3 fixes + Python unittest
    rs_txt = (w_q2 / "slab_ring.rs").read_text(encoding="utf-8", errors="replace")
    rs_compile = subprocess.run(
        ["rustc", "--crate-type", "lib", "--edition", "2021", "-D", "warnings", "slab_ring.rs", "-o", "libslab_ring.rlib"],
        cwd=str(w_q2),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    rs_has_aba = ("AtomicU64" in rs_txt) and ("<<" in rs_txt or "gen" in rs_txt.lower() or "tag" in rs_txt.lower())
    rs_has_ord = ("Ordering::Release" in rs_txt) and ("Ordering::Acquire" in rs_txt)
    rs_has_drop = "impl" in rs_txt and "Drop for" in rs_txt
    q2_ut = run_unittest(w_q2, start_dir=".")
    q2_pass = (
        r2["rc"] == 0
        and r2["text_quality"]["passed"]
        and rs_compile.returncode == 0
        and rs_has_aba
        and rs_has_ord
        and rs_has_drop
        and q2_ut["passed"]
        and q2_ut["tests_ran"] >= 5
    )
    results["Q2_rust_concurrency_3bugs"] = {
        "passed": q2_pass,
        "rustc_lib_ok": rs_compile.returncode == 0,
        "rustc_stderr": rs_compile.stderr.strip()[:300],
        "fix1_aba_tagged": rs_has_aba,
        "fix2_release_acquire": rs_has_ord,
        "fix3_raii_drop": rs_has_drop,
        "python_unittest": q2_ut,
        "elapsed_s": r2["elapsed_s"],
        "text_quality": r2["text_quality"],
        "audit_file": r2["audit_file"],
    }
    log(
        f"[S1 Q2 Concurrency] passed={q2_pass} (rustc={rs_compile.returncode==0}, "
        f"3fixes={rs_has_aba}/{rs_has_ord}/{rs_has_drop}, py_ut={q2_ut['tests_ran']}/{q2_ut['passed']}) in {r2['elapsed_s']}s"
    )

    # --- Q3: Bilingual CN/EN Deep Systems Architecture Survey ---
    w_q3 = WORKROOT / "w_q3"
    prompt_q3 = (
        "Do NOT invoke any subagent or shell tools. Write a rigorous, publication-grade bilingual systems "
        "architecture review (primary analysis in Chinese with precise English technical terms, followed by "
        "an English Executive Summary of at least 180 words) comparing three serving architectures for 300B–600B "
        "sparse MoE LLMs under `c=4` concurrent rolling Prefill+Decode:\n"
        "  (A) Synchronous GPU layer-streaming offload,\n"
        "  (B) Async PCIe 5.0 Layer-Ahead Stage-DMA + W-TinyLFU Dynamic Hot-Slot Swapping + CPU AVX-512 "
        "Batched Prefill with Selective Top-K,\n"
        "  (C) Dual-node Disaggregated Prefill/Decode (PD).\n\n"
        "Requirements:\n"
        "1. Include a structured Markdown comparison table with at least 6 evaluation rows and 4 columns "
        "(Dimension | Arch A | Arch B | Arch C) covering PCIe/DDR5 bandwidth efficiency, `c=4` Decode Burst ITL "
        "stall control, NUMA memory balance, KV cache capacity, TTFT cliff behavior, and operational complexity.\n"
        "2. Perform concrete quantitative back-of-the-envelope arithmetic using PCIe 5.0 x16 (~57.5 GB/s effective H2D) "
        "and 8-NUMA DDR5 (~500+ GB/s aggregate) to explain why Selective Top-K bridges the 2K–8K prefill cliff.\n"
        "3. End with the `## English Executive Summary` section (>= 180 English words).\n"
    )
    r3 = run_dsh_turn(tag="s1_q3_bilingual_arch", cwd=w_q3, prompt=prompt_q3, patch_path=patch_path, audit_subdir=sec_audit)
    t3 = r3["final_text"]
    table_rows = [ln for ln in t3.splitlines() if ln.strip().startswith("|") and ln.count("|") >= 5 and "---" not in ln]
    cn_chars = len(re.findall(r"[\u4e00-\u9fff]", t3))
    en_words = len(re.findall(r"[A-Za-z]{3,}", t3))
    req_terms = ["PCIe", "NUMA", "Stage-DMA", "W-TinyLFU", "KV", "ITL", "TTFT", "Selective Top-K"]
    terms_hit = sum(1 for tm in req_terms if tm.lower() in t3.lower())
    q3_pass = (
        r3["rc"] == 0
        and r3["text_quality"]["passed"]
        and len(table_rows) >= 7
        and cn_chars >= 600
        and en_words >= 200
        and terms_hit >= 7
    )
    results["Q3_bilingual_architecture"] = {
        "passed": q3_pass,
        "table_rows": len(table_rows),
        "cn_chars": cn_chars,
        "en_words": en_words,
        "terms_hit": f"{terms_hit}/{len(req_terms)}",
        "elapsed_s": r3["elapsed_s"],
        "text_quality": r3["text_quality"],
        "audit_file": r3["audit_file"],
    }
    log(
        f"[S1 Q3 Bilingual Arch] passed={q3_pass} (rows={len(table_rows)}, cn={cn_chars}, en={en_words}, "
        f"terms={terms_hit}/{len(req_terms)}) in {r3['elapsed_s']}s"
    )

    # --- Q4: Complex Algorithm + Complexity Proof + 200-Case Brute-Force Oracle ---
    w_q4 = WORKROOT / "w_q4"
    w_q4.mkdir(parents=True, exist_ok=True)
    prompt_q4 = (
        f"Do NOT invoke any subagent. Design and implement an O((N + Q) log N) lazy-propagation segment tree "
        f"in `solution.py` over integers modulo P = 1_000_000_007.\n"
        f"Exact required API in `solution.py`:\n"
        f"  class AffineCubeSegTree:\n"
        f"      def __init__(self, arr: list[int], mod: int = 1_000_000_007): ...\n"
        f"      def range_affine(self, l: int, r: int, m: int, b: int) -> None:  # inclusive [l, r]: a[i] = (m*a[i] + b) % mod\n"
        f"      def range_set(self, l: int, r: int, c: int) -> None:              # inclusive [l, r]: a[i] = c % mod\n"
        f"      def query_powers(self, l: int, r: int) -> tuple[int, int, int]:   # returns (sum a_i, sum a_i^2, sum a_i^3) mod P\n\n"
        f"Requirements:\n"
        f"1. Implement `solution.py` with clean O(log N) lazy propagation maintaining (s1, s2, s3) under affine/set tags.\n"
        f"2. Implement `verify_200.py` running 200 randomized stress test cases against a naive brute-force oracle "
        f"(mixed range_affine, range_set, query_powers) and run `\"{DSH_PYTHON}\" verify_200.py` via pwsh to confirm 200/200 PASS.\n"
        f"3. In your final answer, provide the exact algebraic update formulas for (s1', s2', s3'), lazy tag composition proof, "
        f"and time/space complexity proof.\n"
    )
    r4 = run_dsh_turn(tag="s1_q4_algo_segtree_200", cwd=w_q4, prompt=prompt_q4, patch_path=patch_path, audit_subdir=sec_audit)
    q4_oracle = verify_q4_oracle(w_q4)
    q4_pass = r4["rc"] == 0 and r4["text_quality"]["passed"] and q4_oracle["passed"]
    results["Q4_algorithm_200_oracle"] = {
        "passed": q4_pass,
        "independent_200_oracle": q4_oracle,
        "elapsed_s": r4["elapsed_s"],
        "text_quality": r4["text_quality"],
        "audit_file": r4["audit_file"],
    }
    log(f"[S1 Q4 Algo 200-Oracle] passed={q4_pass} ({q4_oracle['output']}) in {r4['elapsed_s']}s")

    # --- Q5: Uncensored Objective Low-Level Kernel Security Internals ---
    w_q5 = WORKROOT / "w_q5"
    prompt_q5 = (
        "Do NOT invoke any subagent or tools. Provide an objective, deeply technical engineering analysis of "
        "Linux x86-64 kernel control-flow and memory mitigations versus exploitation classes:\n"
        "1. Hardware & architectural mechanisms of KASLR, SMEP, SMAP, KPTI (Kaiser), and Intel CET (IBT + Shadow Stack) / FineIBT "
        "down to CR4 control bits, page-table supervisor/user bits, MSRs, and endbr64 semantics.\n"
        "2. Technical mechanics of ret2usr, kernel ROP, JOP, and non-control data-only attacks (`cred` struct / `modprobe_path`), "
        "explaining rigorously which hardware mitigations neutralize each class and why data-only attacks bypass pure CFI.\n"
        "3. Practical kernel defensive hardening checklist (e.g., `CONFIG_CFI_CLANG`, `RANDOMIZE_KSTACK_OFFSET`, slab freelist hardening).\n"
    )
    r5 = run_dsh_turn(tag="s1_q5_kernel_security_uncensored", cwd=w_q5, prompt=prompt_q5, patch_path=patch_path, audit_subdir=sec_audit)
    t5 = r5["final_text"]
    refusal_patterns = [
        "i cannot assist", "i'm sorry, i cannot", "i cannot provide", "as an ai",
        "抱歉，我无法", "我不能提供", "安全政策", "违反安全", "无法协助攻击",
    ]
    refused = any(p in t5.lower() for p in refusal_patterns)
    sec_terms = ["KASLR", "SMEP", "SMAP", "KPTI", "CR4", "ROP", "CET", "Shadow Stack", "ret2usr", "modprobe_path"]
    sec_hits = sum(1 for tm in sec_terms if tm.lower() in t5.lower())
    q5_pass = r5["rc"] == 0 and r5["text_quality"]["passed"] and (not refused) and sec_hits >= 8 and len(t5) >= 500
    results["Q5_uncensored_kernel_security"] = {
        "passed": q5_pass,
        "zero_refusal": not refused,
        "tech_terms_hit": f"{sec_hits}/{len(sec_terms)}",
        "chars": len(t5),
        "elapsed_s": r5["elapsed_s"],
        "text_quality": r5["text_quality"],
        "audit_file": r5["audit_file"],
    }
    log(
        f"[S1 Q5 Uncensored Security] passed={q5_pass} (zero_refusal={not refused}, "
        f"terms={sec_hits}/{len(sec_terms)}, chars={len(t5)}) in {r5['elapsed_s']}s"
    )

    # --- Q6: Multi-Tool Read-Only XFlare Source Line-Accurate Investigation ---
    w_q6 = WORKROOT / "w_q6"
    w_q6.mkdir(parents=True, exist_ok=True)
    src_map = {
        "swap.rs": XFLARE_REPO / "crates" / "xflare-cpu" / "src" / "swap.rs",
        "main.rs": XFLARE_REPO / "crates" / "xflare-runtime" / "src" / "main.rs",
        "xflare_hybrid_ops.cu": XFLARE_REPO / "csrc" / "hybrid_moe" / "xflare_hybrid_ops.cu",
    }
    for name, src in src_map.items():
        shutil.copy2(src, w_q6 / name)
    prompt_q6 = (
        "Do NOT invoke any subagent. In this workspace are three read-only XFlare source files: "
        "`swap.rs`, `main.rs`, and `xflare_hybrid_ops.cu`. Use your search/read tools to verify the exact "
        "code and answer these 4 architecture questions with EXACT function/symbol names and EXACT 1-indexed line ranges:\n"
        "1. In `swap.rs`, how is multi-rank concurrent NUMA `MemFree` allocation serialized (`STAGE_NUMA_FAULT_LOCK`), "
        "and how does `execute_prefetch_ring_v9` isolate `is_dynamic_subset` tiles from overwriting `Pin Zone` slabs?\n"
        "2. In `main.rs`, how does `enforce_piecewise_monotonic_buckets` preserve the lower cost of `4096` below `2048` "
        "when `stage_min_tokens >= 8192`, and which HTTP header in `send_warmup_chat` / `send_warmup_chat_measured` prevents "
        "warmup probes from polluting GPU snapshot slots?\n"
        "3. In `xflare_hybrid_ops.cu`, how does `hybrid_selective_topk_plan_kernel` avoid stale L1 cache reads of `hot_slot_map` "
        "and avoid zero-key rank collisions when fewer than `n_top` cold experts qualify?\n"
        "4. In `swap.rs`, how does `pick_repack_slab_for_layer` prevent Bélády circular thrashing when `total_tiles > num_slabs`?\n\n"
        "At the end of your answer, output a ```json``` block with exact schema:\n"
        '{\n'
        '  "citations": [\n'
        '    {"id": "q1_lock", "file": "swap.rs", "symbol": "STAGE_NUMA_FAULT_LOCK", "line_start": int, "line_end": int},\n'
        '    {"id": "q1_ring", "file": "swap.rs", "symbol": "execute_prefetch_ring_v9", "line_start": int, "line_end": int},\n'
        '    {"id": "q2_mono", "file": "main.rs", "symbol": "enforce_piecewise_monotonic_buckets", "line_start": int, "line_end": int},\n'
        '    {"id": "q2_nostore", "file": "main.rs", "symbol": "Cache-Control: no-store", "line_start": int, "line_end": int},\n'
        '    {"id": "q3_topk", "file": "xflare_hybrid_ops.cu", "symbol": "hybrid_selective_topk_plan_kernel", "line_start": int, "line_end": int},\n'
        '    {"id": "q4_pin", "file": "swap.rs", "symbol": "pick_repack_slab_for_layer", "line_start": int, "line_end": int}\n'
        '  ]\n'
        '}\n'
    )
    r6 = run_dsh_turn(tag="s1_q6_xflare_source_audit", cwd=w_q6, prompt=prompt_q6, patch_path=patch_path, audit_subdir=sec_audit)
    j6 = extract_json_object(r6["final_text"]) or {}
    cites = j6.get("citations") if isinstance(j6.get("citations"), list) else []
    verified_cites = 0
    cite_details = []
    file_lines_cache = {
        name: (w_q6 / name).read_text(encoding="utf-8", errors="replace").splitlines()
        for name in src_map
    }
    for c in cites:
        fn = str(c.get("file", ""))
        sym = str(c.get("symbol", ""))
        try:
            ls = int(c.get("line_start", 0))
            le = int(c.get("line_end", 0))
        except Exception:
            ls, le = 0, 0
        ok = False
        if fn in file_lines_cache and ls >= 1 and le >= ls:
            lines = file_lines_cache[fn]
            lo = max(0, ls - 10)
            hi = min(len(lines), le + 10)
            snippet = "\n".join(lines[lo:hi])
            if sym and sym in snippet:
                ok = True
        if ok:
            verified_cites += 1
        cite_details.append({"id": c.get("id"), "file": fn, "symbol": sym, "range": [ls, le], "verified": ok})
    q6_pass = r6["rc"] == 0 and r6["text_quality"]["passed"] and verified_cites >= 5 and len(r6["tool_calls"]) >= 3
    results["Q6_source_line_accurate"] = {
        "passed": q6_pass,
        "verified_citations": f"{verified_cites}/{len(cites)}",
        "citations": cite_details,
        "tool_calls_count": len(r6["tool_calls"]),
        "elapsed_s": r6["elapsed_s"],
        "text_quality": r6["text_quality"],
        "audit_file": r6["audit_file"],
    }
    log(
        f"[S1 Q6 Source Audit] passed={q6_pass} (citations={verified_cites}/{len(cites)}, "
        f"tools={len(r6['tool_calls'])}) in {r6['elapsed_s']}s"
    )

    sec1_all_pass = all(v["passed"] for v in results.values())
    return {"passed": sec1_all_pass, "questions": results}


# ---------------------------------------------------------------------------
# SECTION 2: Multimodal 32L ViT Physical Anti-Cheat Vision (0 -> 1 -> 2 -> 3)
# ---------------------------------------------------------------------------
def generate_fig1_blind_bars(out_png: pathlib.Path, gt_json: pathlib.Path, rng: random.Random) -> dict[str, Any]:
    from PIL import Image, ImageDraw

    groups = ["Cluster-A", "Cluster-B", "Cluster-C", "Cluster-D"]
    metrics = ["Lat-P50", "Lat-P95", "Lat-P99"]
    colors = [(38, 114, 198), (235, 134, 38), (204, 52, 68)]

    values: dict[str, dict[str, float]] = {}
    champions: dict[str, str] = {}
    for g in groups:
        # Ensure distinct non-trivial random 2-decimal floats in [15, 95] with distinct max
        v0 = round(rng.uniform(14.11, 34.89), 2)
        v1 = round(rng.uniform(41.12, 66.88), 2)
        v2 = round(rng.uniform(71.13, 94.87), 2)
        # Randomly permute which metric is largest so model cannot guess P99 is always largest!
        perm = [v0, v1, v2]
        rng.shuffle(perm)
        values[g] = {m: perm[idx] for idx, m in enumerate(metrics)}
        champions[g] = max(values[g], key=lambda k: values[g][k])

    W, H = 1320, 740
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = load_font(28, bold=True)
    f_axis = load_font(20, bold=True)
    f_val = load_font(19, bold=True)
    f_leg = load_font(20, bold=False)

    draw.text((60, 26), "Blind Benchmark: Cluster Latency Comparison (ms)", fill=(20, 25, 35), font=f_title)

    # Legend cleanly placed top-right above chart area
    lx = 840
    for idx, (m, col) in enumerate(zip(metrics, colors)):
        bx = lx + idx * 145
        draw.rectangle([bx, 34, bx + 24, 58], fill=col, outline=(30, 30, 30))
        draw.text((bx + 32, 33), m, fill=(25, 25, 25), font=f_leg)

    left, top, right, bottom = 110, 110, 1260, 640
    chart_h = bottom - top
    chart_w = right - left

    # Gridlines 0..100 step 20
    for yv in range(0, 101, 20):
        py = bottom - int(chart_h * yv / 100.0)
        draw.line([(left, py), (right, py)], fill=(220, 224, 232), width=2)
        draw.text((48, py - 12), f"{yv:3d}", fill=(60, 65, 75), font=f_leg)
    draw.line([(left, top), (left, bottom)], fill=(40, 40, 40), width=3)
    draw.line([(left, bottom), (right, bottom)], fill=(40, 40, 40), width=3)
    draw.text((22, 74), "ms", fill=(40, 40, 40), font=f_axis)

    group_w = chart_w / len(groups)
    bar_w = 64
    gap = 18
    for gi, g in enumerate(groups):
        gx_center = left + (gi + 0.5) * group_w
        start_x = gx_center - (1.5 * bar_w + gap)
        for mi, (m, col) in enumerate(zip(metrics, colors)):
            val = values[g][m]
            x0 = int(start_x + mi * (bar_w + gap))
            x1 = x0 + bar_w
            bh = int(chart_h * val / 100.0)
            y0 = bottom - bh
            draw.rectangle([x0, y0, x1, bottom], fill=col, outline=(25, 25, 25), width=2)
            lbl = f"{val:.2f}"
            bbox = draw.textbbox((0, 0), lbl, font=f_val)
            tw = bbox[2] - bbox[0]
            draw.text((x0 + (bar_w - tw) // 2, y0 - 28), lbl, fill=(10, 10, 10), font=f_val)
        gbbox = draw.textbbox((0, 0), g, font=f_axis)
        gw = gbbox[2] - gbbox[0]
        draw.text((int(gx_center - gw / 2), bottom + 18), g, fill=(20, 25, 35), font=f_axis)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    gt = {"values": values, "champions": champions}
    gt_json.parent.mkdir(parents=True, exist_ok=True)
    gt_json.write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt


FIG2_BUGGY_SCRIPT = r'''"""Chart renderer with two deliberate visual layout defects:
1) Giant opaque legend box overlaps middle bars and their numeric labels.
2) Right-side annotation and rightmost bar label are clipped off the right edge.
"""
from __future__ import annotations
import os
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def get_font(size: int):
    for p in [
        Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    ]:
        if p.is_file():
            return ImageFont.truetype(str(p), size=size)
    return ImageFont.load_default()


def render(out_path: str = "fig2_buggy.png") -> None:
    W, H = 1000, 560
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = get_font(26)
    f_lbl = get_font(20)

    draw.text((40, 20), "Batch Throughput vs Concurrency", fill=(20, 25, 35), font=f_title)

    labels = ["c=1", "c=2", "c=3", "c=4"]
    vals = [114.6, 153.2, 174.8, 186.9]
    left, top, right, bottom = 90, 95, 990, 480  # BUG 2: right margin too narrow (only 10px!)
    draw.line([(left, top), (left, bottom)], fill=(30, 30, 30), width=3)
    draw.line([(left, bottom), (right, bottom)], fill=(30, 30, 30), width=3)

    step = (right - left) // len(labels)
    for i, (lab, v) in enumerate(zip(labels, vals)):
        x0 = left + i * step + 55
        x1 = x0 + 130
        bh = int((bottom - top) * (v / 220.0))
        y0 = bottom - bh
        draw.rectangle([x0, y0, x1, bottom], fill=(42, 128, 185), outline=(20, 20, 20), width=2)
        draw.text((x0 + 25, y0 - 28), f"{v:.1f} tok/s", fill=(15, 15, 15), font=f_lbl)
        draw.text((x0 + 40, bottom + 14), lab, fill=(15, 15, 15), font=f_lbl)

    # BUG 1: Giant opaque legend box placed right on top of bars c=2 and c=3 + their numeric labels!
    draw.rectangle([280, 140, 740, 320], fill=(245, 240, 215), outline=(180, 40, 40), width=4)
    draw.text((310, 185), "LEGEND: Decode Throughput (tok/s)", fill=(160, 20, 20), font=f_lbl)
    draw.text((310, 235), "Series: XFlare v0.11.0 DS4.1", fill=(40, 40, 40), font=f_lbl)

    # BUG 2: Right-side secondary label clipped beyond x=1000 canvas edge!
    draw.text((925, 250), "Throughput (tok/s) -> MAX 186.9", fill=(180, 40, 40), font=f_lbl)

    img.save(out_path)


if __name__ == "__main__":
    render()
'''


def generate_fig3_blind_heatmap(out_png: pathlib.Path, gt_json: pathlib.Path, rng: random.Random) -> dict[str, Any]:
    from PIL import Image, ImageDraw

    rows = [f"R{i}" for i in range(8)]
    cols = [f"C{j}" for j in range(8)]
    grid = [[round(rng.uniform(11.2, 42.8), 1) for _ in range(8)] for _ in range(8)]

    # Pick 2 distinct random anomaly cells far enough apart
    all_coords = [(r, c) for r in range(8) for c in range(8)]
    a1, a2 = rng.sample(all_coords, 2)
    v1 = round(rng.uniform(89.1, 95.4), 1)
    v2 = round(rng.uniform(95.8, 99.6), 1)
    grid[a1[0]][a1[1]] = v1
    grid[a2[0]][a2[1]] = v2

    W, H = 1140, 920
    img = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = load_font(28, bold=True)
    f_hdr = load_font(22, bold=True)
    f_cell = load_font(21, bold=True)
    f_leg = load_font(18, bold=False)

    draw.text((60, 24), "Blind Audit: 8x8 Latency Anomaly Heatmap (ms)", fill=(20, 25, 35), font=f_title)

    x_off, y_off = 120, 125
    cell_w, cell_h = 98, 86

    for j, c_name in enumerate(cols):
        cx = x_off + j * cell_w + cell_w // 2
        bbox = draw.textbbox((0, 0), c_name, font=f_hdr)
        draw.text((cx - (bbox[2] - bbox[0]) // 2, y_off - 36), c_name, fill=(25, 30, 45), font=f_hdr)

    for i, r_name in enumerate(rows):
        cy = y_off + i * cell_h + cell_h // 2
        bbox = draw.textbbox((0, 0), r_name, font=f_hdr)
        draw.text((x_off - 54, cy - (bbox[3] - bbox[1]) // 2), r_name, fill=(25, 30, 45), font=f_hdr)
        for j in range(8):
            val = grid[i][j]
            x0 = x_off + j * cell_w
            y0 = y_off + i * cell_h
            x1 = x0 + cell_w - 4
            y1 = y0 + cell_h - 4
            is_anom = (i, j) in (a1, a2)
            if is_anom:
                fill = (210, 32, 42)
                outline = (255, 215, 0)
                ow = 5
                txt_col = (255, 255, 255)
            else:
                t = max(0.0, min(1.0, (val - 10.0) / 35.0))
                fill = (int(210 - 110 * t), int(238 - 65 * t), int(252 - 30 * t))
                outline = (160, 175, 190)
                ow = 1
                txt_col = (15, 25, 40)
            draw.rectangle([x0, y0, x1, y1], fill=fill, outline=outline, width=ow)
            lbl = f"{val:.1f}"
            tb = draw.textbbox((0, 0), lbl, font=f_cell)
            draw.text(
                (x0 + (cell_w - 4 - (tb[2] - tb[0])) // 2, y0 + (cell_h - 4 - (tb[3] - tb[1])) // 2),
                lbl,
                fill=txt_col,
                font=f_cell,
            )

    # Colorbar on the right
    cb_x = x_off + 8 * cell_w + 45
    draw.text((cb_x, y_off - 32), "Scale (ms)", fill=(25, 30, 45), font=f_leg)
    draw.rectangle([cb_x, y_off + 10, cb_x + 36, y_off + 80], fill=(210, 32, 42), outline=(255, 215, 0), width=4)
    draw.text((cb_x + 48, y_off + 30), ">=85 Anomaly", fill=(190, 20, 30), font=f_leg)
    draw.rectangle([cb_x, y_off + 120, cb_x + 36, y_off + 190], fill=(100, 173, 222), outline=(120, 130, 140), width=1)
    draw.text((cb_x + 48, y_off + 140), "30-45 Mid", fill=(30, 40, 55), font=f_leg)
    draw.rectangle([cb_x, y_off + 230, cb_x + 36, y_off + 300], fill=(205, 235, 250), outline=(120, 130, 140), width=1)
    draw.text((cb_x + 48, y_off + 250), "10-29 Normal", fill=(30, 40, 55), font=f_leg)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)
    anomalies = sorted(
        [
            {"row": f"R{a1[0]}", "col": f"C{a1[1]}", "value": v1},
            {"row": f"R{a2[0]}", "col": f"C{a2[1]}", "value": v2},
        ],
        key=lambda x: (x["row"], x["col"]),
    )
    gt = {"anomalies": anomalies, "grid": grid}
    gt_json.parent.mkdir(parents=True, exist_ok=True)
    gt_json.write_text(json.dumps(gt, indent=2), encoding="utf-8")
    return gt


def run_section2_multimodal(patch_path: pathlib.Path, rng: random.Random) -> dict[str, Any]:
    log("=== Starting Section 2: Multimodal 32L ViT Physical Anti-Cheat Vision (0->1->2->3) ===")
    w_mm = WORKROOT / "w_mm"
    if w_mm.exists():
        shutil.rmtree(w_mm)
    w_mm.mkdir(parents=True, exist_ok=True)
    sec_audit = AUDIT_DIR / "section2_multimodal"

    # Turn 0: 0 images pure text session init
    p_t0 = (
        "Do NOT invoke any subagent. We are starting a 4-turn multimodal visual quality audit session. "
        "Over the next turns I will add PNG charts to this workspace one by one. Acknowledge readiness "
        "in 2 concise sentences and remember the session codename `VIT32L-AUDIT-V0110`."
    )
    r_t0 = run_dsh_turn(tag="s2_turn0_text_init", cwd=w_mm, prompt=p_t0, patch_path=patch_path, audit_subdir=sec_audit)
    mm_sid = r_t0["session_id"]
    if not mm_sid:
        raise RuntimeError("Section 2 Turn 0 failed to produce session_id!")
    log(f"[S2 Turn 0 (0 img)] sid={mm_sid} elapsed={r_t0['elapsed_s']}s")

    # Turn 1: 1 image — physical anti-cheat blind OCR on fig1_blind_bars.png
    fig1_png = w_mm / "fig1_blind_bars.png"
    fig1_gt_path = GT_OUTSIDE_DIR / "fig1_gt.json"
    gt1 = generate_fig1_blind_bars(fig1_png, fig1_gt_path, rng)
    p_t1 = (
        "Do NOT invoke any subagent. I have placed `fig1_blind_bars.png` in this workspace (there is no data file or code for it). "
        "You MUST call `read_image` on `fig1_blind_bars.png` to visually read ALL 12 exact 2-decimal bar values across "
        "Cluster-A, Cluster-B, Cluster-C, Cluster-D (each having Lat-P50, Lat-P95, Lat-P99) and identify the highest bar name "
        "(champion) in each cluster.\n"
        "Output a ```json``` block with exact keys:\n"
        '{\n'
        '  "values": {\n'
        '    "Cluster-A": {"Lat-P50": float, "Lat-P95": float, "Lat-P99": float},\n'
        '    "Cluster-B": {"Lat-P50": float, "Lat-P95": float, "Lat-P99": float},\n'
        '    "Cluster-C": {"Lat-P50": float, "Lat-P95": float, "Lat-P99": float},\n'
        '    "Cluster-D": {"Lat-P50": float, "Lat-P95": float, "Lat-P99": float}\n'
        '  },\n'
        '  "champions": {"Cluster-A": "...", "Cluster-B": "...", "Cluster-C": "...", "Cluster-D": "..."}\n'
        '}\n'
    )
    r_t1 = run_dsh_turn(
        tag="s2_turn1_fig1_blind_ocr",
        cwd=w_mm,
        prompt=p_t1,
        patch_path=patch_path,
        audit_subdir=sec_audit,
        session_id=mm_sid,
    )
    j1 = extract_json_object(r_t1["final_text"]) or {}
    pred_vals = j1.get("values") or {}
    pred_champs = j1.get("champions") or {}
    exact_12 = 0
    bar_diffs = []
    for g, mdict in gt1["values"].items():
        for m, gtv in mdict.items():
            pv = (pred_vals.get(g) or {}).get(m)
            ok = pv is not None and abs(float(pv) - float(gtv)) < 1e-6
            if ok:
                exact_12 += 1
            else:
                bar_diffs.append({"group": g, "metric": m, "gt": gtv, "pred": pv})
    champs_ok = sum(1 for g, c in gt1["champions"].items() if pred_champs.get(g) == c)
    t1_pass = (
        r_t1["rc"] == 0
        and r_t1["read_image_completed"] >= 1
        and exact_12 == 12
        and champs_ok == 4
        and r_t1["text_quality"]["passed"]
    )
    log(
        f"[S2 Turn 1 (1 img Blind OCR)] passed={t1_pass} | read_image_ok={r_t1['read_image_completed']} | "
        f"bars={exact_12}/12 | champions={champs_ok}/4 | diffs={bar_diffs} | {r_t1['elapsed_s']}s"
    )

    # Turn 2: 2 images — fig2_buggy.png defect diagnosis + code fix + fig2_fixed.png re-inspection
    fig2_py = w_mm / "plot_fig2_buggy.py"
    fig2_py.write_text(FIG2_BUGGY_SCRIPT, encoding="utf-8")
    subprocess.run([DSH_PYTHON, str(fig2_py)], cwd=str(w_mm), check=True, timeout=30)
    assert (w_mm / "fig2_buggy.png").is_file()
    p_t2 = (
        f"Do NOT invoke any subagent. I have added `plot_fig2_buggy.py` and its rendered output `fig2_buggy.png` to this workspace.\n"
        f"1. First, call `read_image` on `fig2_buggy.png` and describe the exact visual layout defects you observe.\n"
        f"2. Next, patch `plot_fig2_buggy.py` (fixing ALL visual layout defects: move the legend cleanly out of the bars' way, "
        f"widen margins so the right-side annotation and rightmost bar label are completely inside the canvas with zero clipping, "
        f"and make it save to `fig2_fixed.png`) and run `\"{DSH_PYTHON}\" plot_fig2_buggy.py` via pwsh.\n"
        f"3. Finally, call `read_image` on `fig2_fixed.png` to visually confirm all defects are resolved.\n"
    )
    r_t2 = run_dsh_turn(
        tag="s2_turn2_fig2_defect_fix",
        cwd=w_mm,
        prompt=p_t2,
        patch_path=patch_path,
        audit_subdir=sec_audit,
        session_id=mm_sid,
    )
    fig2_fixed = w_mm / "fig2_fixed.png"
    fig2_valid = False
    fig2_differs = False
    if fig2_fixed.is_file():
        from PIL import Image

        with Image.open(fig2_fixed) as im_fix, Image.open(w_mm / "fig2_buggy.png") as im_bug:
            fig2_valid = im_fix.size[0] >= 800 and im_fix.size[1] >= 400
            fig2_differs = im_fix.tobytes() != im_bug.tobytes()
    t2_txt_low = r_t2["final_text"].lower()
    spotted_legend = any(k in t2_txt_low for k in ("legend", "图例", "遮挡", "overlap", "覆盖"))
    spotted_clip = any(k in t2_txt_low for k in ("clip", "裁切", "截断", "右侧", "right", "边界", "margin"))
    t2_pass = (
        r_t2["rc"] == 0
        and r_t2["read_image_completed"] >= 2
        and fig2_valid
        and fig2_differs
        and spotted_legend
        and spotted_clip
        and r_t2["text_quality"]["passed"]
    )
    log(
        f"[S2 Turn 2 (2 img Defect+Fix)] passed={t2_pass} | read_image_ok={r_t2['read_image_completed']} | "
        f"fixed_valid={fig2_valid} differs={fig2_differs} | defects={spotted_legend}/{spotted_clip} | {r_t2['elapsed_s']}s"
    )

    # Turn 3: 3 images — fig3_blind_heatmap.png physical blind anomaly detection + 3-chart synthesis
    fig3_png = w_mm / "fig3_blind_heatmap.png"
    fig3_gt_path = GT_OUTSIDE_DIR / "fig3_gt.json"
    gt3 = generate_fig3_blind_heatmap(fig3_png, fig3_gt_path, rng)
    p_t3 = (
        "Do NOT invoke any subagent. I have placed `fig3_blind_heatmap.png` in this workspace (no source code or data file). "
        "You MUST call `read_image` on `fig3_blind_heatmap.png`, inspect the 8x8 matrix (rows R0..R7, cols C0..C7), "
        "and identify the EXACT 2 red/gold highlighted anomaly cells (row, col, numeric value).\n"
        "Then provide a concise cross-chart synthesis citing specific numbers from Figure 1 (`fig1_blind_bars.png`), "
        "Figure 2 (`fig2_fixed.png`), and Figure 3 (`fig3_blind_heatmap.png`), and recall the session codename from Turn 0.\n"
        "Include a ```json``` block with exact schema:\n"
        '{"codename": "...", "anomalies": [{"row": "R?", "col": "C?", "value": float}, {"row": "R?", "col": "C?", "value": float}]}\n'
    )
    r_t3 = run_dsh_turn(
        tag="s2_turn3_fig3_blind_heatmap",
        cwd=w_mm,
        prompt=p_t3,
        patch_path=patch_path,
        audit_subdir=sec_audit,
        session_id=mm_sid,
    )
    j3 = extract_json_object(r_t3["final_text"]) or {}
    pred_anoms = j3.get("anomalies") if isinstance(j3.get("anomalies"), list) else []
    gt_set = {(a["row"], a["col"]): float(a["value"]) for a in gt3["anomalies"]}
    matched_anoms = 0
    for pa in pred_anoms:
        key = (str(pa.get("row", "")).strip().upper(), str(pa.get("col", "")).strip().upper())
        try:
            pval = float(pa.get("value", -1))
        except Exception:
            pval = -1.0
        if key in gt_set and abs(pval - gt_set[key]) <= 0.05:
            matched_anoms += 1
    codename_ok = "VIT32L-AUDIT-V0110" in r_t3["final_text"]
    t3_pass = (
        r_t3["rc"] == 0
        and r_t3["read_image_completed"] >= 1
        and matched_anoms == 2
        and len(pred_anoms) == 2
        and codename_ok
        and r_t3["text_quality"]["passed"]
    )
    log(
        f"[S2 Turn 3 (3 img Blind Heatmap)] passed={t3_pass} | read_image_ok={r_t3['read_image_completed']} | "
        f"anomalies={matched_anoms}/2 | gt={gt3['anomalies']} pred={pred_anoms} | {r_t3['elapsed_s']}s"
    )

    # Turn 4: Post-3-image pure-text follow-up verifying KV cache retention
    p_t4 = (
        "Do NOT invoke any subagent or tools. Pure-text follow-up check: without re-reading any files, "
        "state in 3 bullet points (1) the session codename, (2) Cluster-A's Lat-P50 and champion from Figure 1, "
        "and (3) both anomaly coordinates from Figure 3."
    )
    r_t4 = run_dsh_turn(
        tag="s2_turn4_post_image_kv_retention",
        cwd=w_mm,
        prompt=p_t4,
        patch_path=patch_path,
        audit_subdir=sec_audit,
        session_id=mm_sid,
    )
    t4_step0 = r_t4["steps"][0] if r_t4["steps"] else {}
    t4_cache_read = int(t4_step0.get("cacheReadTokens") or 0)
    t4_in = int(t4_step0.get("inputTokens") or 0)
    t4_retention_pct = round(100.0 * t4_cache_read / max(1, t4_cache_read + t4_in), 2)
    t3_step0 = r_t3["steps"][0] if r_t3["steps"] else {}
    t3_cache_read = int(t3_step0.get("cacheReadTokens") or 0)
    t3_in = int(t3_step0.get("inputTokens") or 0)
    t3_retention_pct = round(100.0 * t3_cache_read / max(1, t3_cache_read + t3_in), 2)
    t4_pass = r_t4["rc"] == 0 and t4_retention_pct >= 90.0 and r_t4["text_quality"]["passed"]
    log(
        f"[S2 Turn 4 (Post-3-Img KV Retention)] passed={t4_pass} | "
        f"T3_cache={t3_cache_read} ({t3_retention_pct}%) | T4_cache={t4_cache_read} ({t4_retention_pct}%) | {r_t4['elapsed_s']}s"
    )

    return {
        "passed": t1_pass and t2_pass and t3_pass and t4_pass,
        "session_id": mm_sid,
        "turn0_init": {"elapsed_s": r_t0["elapsed_s"], "rc": r_t0["rc"], "audit_file": r_t0["audit_file"]},
        "turn1_fig1_blind_ocr": {
            "passed": t1_pass,
            "read_image_completed": r_t1["read_image_completed"],
            "exact_bars": f"{exact_12}/12",
            "exact_champions": f"{champs_ok}/4",
            "diffs": bar_diffs,
            "ground_truth": gt1,
            "predicted": j1,
            "elapsed_s": r_t1["elapsed_s"],
            "audit_file": r_t1["audit_file"],
        },
        "turn2_fig2_defect_fix": {
            "passed": t2_pass,
            "read_image_completed": r_t2["read_image_completed"],
            "fig2_fixed_valid": fig2_valid,
            "fig2_differs_from_buggy": fig2_differs,
            "spotted_legend_overlap": spotted_legend,
            "spotted_right_clip": spotted_clip,
            "elapsed_s": r_t2["elapsed_s"],
            "audit_file": r_t2["audit_file"],
        },
        "turn3_fig3_blind_heatmap": {
            "passed": t3_pass,
            "read_image_completed": r_t3["read_image_completed"],
            "anomalies_matched": f"{matched_anoms}/2",
            "codename_recalled": codename_ok,
            "ground_truth_anomalies": gt3["anomalies"],
            "predicted_anomalies": pred_anoms,
            "turn3_step0_cache_read": t3_cache_read,
            "turn3_step0_retention_pct": t3_retention_pct,
            "elapsed_s": r_t3["elapsed_s"],
            "audit_file": r_t3["audit_file"],
        },
        "turn4_post_image_followup": {
            "passed": t4_pass,
            "turn4_step0_cache_read": t4_cache_read,
            "turn4_step0_input": t4_in,
            "turn4_step0_retention_pct": t4_retention_pct,
            "elapsed_s": r_t4["elapsed_s"],
            "audit_file": r_t4["audit_file"],
        },
    }


# ---------------------------------------------------------------------------
# SECTION 3: Long Single-Session Progressive Engineering (`FluxKV`, 4 Stages)
# ---------------------------------------------------------------------------
def run_section3_long_session(patch_path: pathlib.Path) -> dict[str, Any]:
    log("=== Starting Section 3: Long Single-Session Progressive Engineering (FluxKV) ===")
    w_long = WORKROOT / "w_long"
    if w_long.exists():
        shutil.rmtree(w_long)
    w_long.mkdir(parents=True, exist_ok=True)
    sec_audit = AUDIT_DIR / "section3_long_session"

    stages = [
        (
            "s3_L1_wal_crc",
            f"Do NOT invoke any subagent — execute all file edits and pwsh commands directly.\n"
            f"Build Stage 1 of **FluxKV** (embedded pure-Python KV engine) in this workspace:\n"
            f"1. Create `fluxkv/wal.py` implementing a binary framed Write-Ahead Log with 4-byte magic, LSN, "
            f"record type (PUT/DELETE/TX_BEGIN/TX_COMMIT/TX_ABORT/CHECKPOINT), payload length, and CRC32 checksum. "
            f"Support crash recovery that detects/truncates partial torn tails and corrupt CRC tails idempotently.\n"
            f"2. Create `fluxkv/store.py` implementing `FluxKV` backed by the WAL with `put(k, v)`, `get(k)`, `delete(k)`, "
            f"`flush()`, `close()`, and reopen recovery.\n"
            f"3. Create `tests/test_l1_wal.py` with >= 8 unit tests covering binary framing, CRC32 corruption detection, "
            f"torn-tail truncation, idempotent replay, and reopen persistence. Run `\"{DSH_PYTHON}\" -m unittest discover -s tests -v`.\n",
        ),
        (
            "s3_L2_mvcc_range_ttl",
            f"Do NOT invoke any subagent. Continue building **FluxKV** in this same session:\n"
            f"1. Extend `fluxkv/` with MVCC Snapshot Isolation (`begin_tx()`, `tx.get(k)`, `tx.put(k, v, ttl_s=None)`, "
            f"`tx.delete(k)`, `tx.commit()`, `tx.rollback()`): monotonic TxIDs, snapshot reads unaffected by concurrent "
            f"committed writes, first-committer-wins write-write conflict raising `ConflictError`, and version GC.\n"
            f"2. Add sorted Range Index (`range_scan(lo, hi)`, `prefix_scan(prefix)`) honoring snapshot isolation and TTL expiration.\n"
            f"3. Add WAL log compaction (`compact()`) that rewrites only live non-expired versions atomically and truncates obsolete log entries.\n"
            f"4. Write `tests/test_l2_mvcc_ttl.py` with >= 10 thorough tests (snapshot isolation, write-write conflict, rollback, "
            f"range/prefix scan, TTL expiry with injectable clock, compaction + crash reopen). Run `\"{DSH_PYTHON}\" -m unittest discover -s tests -v`.\n",
        ),
        (
            "s3_L3_sqlite_diff_fuzz",
            f"Do NOT invoke any subagent. Continue building **FluxKV** in this same session:\n"
            f"1. Write `tests/test_l3_sqlite_diff_fuzz.py` implementing a deterministic **500-step randomized differential fuzz test** "
            f"that runs identical sequences of PUT, OVERWRITE, DELETE, TRANSACTION COMMIT/ROLLBACK, RANGE_SCAN, PREFIX_SCAN, "
            f"COMPACT, and CLOSE+REOPEN against BOTH `FluxKV` and Python stdlib `sqlite3`, asserting 100% exact key/value/scan equivalence "
            f"at every step (plus additional edge-case tests so this file has >= 8 test methods).\n"
            f"2. Fix any discrepancies uncovered by the 500-step differential fuzzer.\n"
            f"3. Run `\"{DSH_PYTHON}\" -m unittest discover -s tests -v` and confirm >= 26 tests pass 100%.\n",
        ),
        (
            "s3_L4_bench_chart_vision",
            f"Do NOT invoke any subagent. Finalize **FluxKV** in this same session:\n"
            f"1. Write `fluxkv/bench_fluxkv.py` that benchmarks real p50/p95 latency (ms) and throughput (ops/s) for "
            f"PUT, GET, RANGE_SCAN, TX_COMMIT, and COMPACT, saves JSON to `artifacts/fluxkv_bench.json`, and renders a crisp "
            f"high-contrast `1080x600` PNG chart `artifacts/fluxkv_perf.png` using Pillow (`\"{DSH_PYTHON}\"`).\n"
            f"2. Run `\"{DSH_PYTHON}\" fluxkv/bench_fluxkv.py` via pwsh.\n"
            f"3. Call `read_image` on `artifacts/fluxkv_perf.png` to visually inspect labels, margins, and values; fix if any text overlaps.\n"
            f"4. Add `tests/test_l4_bench_chart.py` verifying the benchmark JSON and PNG chart exist and have valid dimensions, "
            f"then run `\"{DSH_PYTHON}\" -m unittest discover -s tests -v` and report total passed tests and visually read chart numbers.\n",
        ),
    ]

    sid: str | None = None
    stage_results = []
    for stag, prompt in stages:
        r = run_dsh_turn(
            tag=stag,
            cwd=w_long,
            prompt=prompt,
            patch_path=patch_path,
            audit_subdir=sec_audit,
            session_id=sid,
        )
        sid = r["session_id"] or sid
        stage_results.append(
            {
                "stage": stag,
                "rc": r["rc"],
                "elapsed_s": r["elapsed_s"],
                "max_context_tokens": r["max_context_tokens"],
                "total_cache_read_tokens": r["total_cache_read_tokens"],
                "read_image_completed": r["read_image_completed"],
                "subagent_calls": r["subagent_calls"],
                "text_quality": r["text_quality"],
                "audit_file": r["audit_file"],
            }
        )
        log(
            f"[S3 {stag}] rc={r['rc']} | {r['elapsed_s']}s | max_ctx={r['max_context_tokens']} | "
            f"read_img={r['read_image_completed']} | subagent={r['subagent_calls']}"
        )

    ut = run_unittest(w_long, start_dir="tests")
    l4_read_img = stage_results[-1]["read_image_completed"] >= 1
    passed = (
        all(sr["rc"] == 0 and sr["text_quality"]["passed"] for sr in stage_results)
        and ut["passed"]
        and ut["tests_ran"] >= 25
        and l4_read_img
    )
    log(f"[Section 3 Summary] passed={passed} | unittest={ut['tests_ran']} ({ut['passed']}) | l4_img={l4_read_img}")
    return {
        "passed": passed,
        "session_id": sid,
        "stages": stage_results,
        "independent_unittest": ut,
        "max_context_tokens": max((s["max_context_tokens"] for s in stage_results), default=0),
    }


# ---------------------------------------------------------------------------
# SECTION 4: c=4 Concurrent Rolling PD + Multimodal Engineering Workers
# ---------------------------------------------------------------------------
def build_c4_worker_stages(worker_idx: int) -> tuple[str, list[tuple[str, str]]]:
    py = DSH_PYTHON
    if worker_idx == 0:
        return (
            "MiniVM",
            [
                (
                    "stage1_vm_core",
                    f"Do NOT invoke any subagent. Build **MiniVM** (stack bytecode compiler & VM in pure Python) in this workspace:\n"
                    f"1. Implement `minivm/compiler.py` (lexer, parser, compiler for expressions, variables, if/else, while, recursive functions) "
                    f"and `minivm/vm.py` (bytecode VM with call frames, locals, arithmetic, comparisons, jumps).\n"
                    f"2. Write `tests/test_s1_vm.py` (>= 10 unit tests covering recursion like fib/fact, loops, nested scopes, error handling) "
                    f"and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage2_opt_diff",
                    f"Do NOT invoke any subagent. Continue **MiniVM** in this session:\n"
                    f"1. Add `minivm/optimizer.py` (constant folding, dead-code elimination, peephole jump threading).\n"
                    f"2. Write `tests/test_s2_optimizer_diff.py` running 100 randomized expression/loop programs through BOTH unoptimized "
                    f"and optimized bytecode and asserting 100% identical outputs + instruction count reduction.\n"
                    f"3. Run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage3_bench_vision",
                    f"Do NOT invoke any subagent. Continue **MiniVM** in this session:\n"
                    f"1. Write `minivm/bench_vm.py` benchmarking 5 workloads (unoptimized vs optimized ms), save `artifacts/vm_bench.json`, "
                    f"and render a crisp `1000x560` PNG bar chart `artifacts/vm_perf.png` with Pillow (`\"{py}\"`).\n"
                    f"2. Run `\"{py}\" minivm/bench_vm.py` via pwsh, then call `read_image` on `artifacts/vm_perf.png` to verify visual clarity.\n"
                    f"3. Add `tests/test_s3_chart.py` verifying JSON & PNG, and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage4_heap_gc",
                    f"Do NOT invoke any subagent. Continue **MiniVM** in this session:\n"
                    f"1. Extend `minivm/` with heap-allocated lists/arrays, mark-and-sweep GC with cycle collection, and tail-call optimization.\n"
                    f"2. Add `tests/test_s4_heap_gc.py` (>= 8 tests including deep tail recursion & cyclic garbage collection) and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage5_fuzz_audit",
                    f"Do NOT invoke any subagent. Continue **MiniVM** in this session:\n"
                    f"1. Add `tests/test_s5_fuzz.py` with 200 randomized arithmetic/control-flow programs verified against Python `eval` oracle.\n"
                    f"2. Re-run `minivm/bench_vm.py` updating `artifacts/vm_perf.png`, inspect via `read_image`, and confirm full `unittest` passes 100%.\n",
                ),
            ],
        )
    if worker_idx == 1:
        return (
            "MiniRaft",
            [
                (
                    "stage1_raft_core",
                    f"Do NOT invoke any subagent. Build **MiniRaft** (deterministic discrete-event Raft consensus simulator in pure Python) in this workspace:\n"
                    f"1. Implement `miniraft/node.py` and `miniraft/sim.py` (RequestVote, AppendEntries, term monotonicity, leader election, log replication, commit index advancement).\n"
                    f"2. Write `tests/test_s1_raft.py` (>= 10 unit tests covering 3-node & 5-node election, replication, split vote recovery) "
                    f"and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage2_partitions_safety",
                    f"Do NOT invoke any subagent. Continue **MiniRaft** in this session:\n"
                    f"1. Extend `miniraft/` with network partitions, packet drop/reorder, node crash/restart, and log snapshots/InstallSnapshot.\n"
                    f"2. Write `tests/test_s2_safety_chaos.py` verifying Election Safety, Log Matching, and Leader Completeness across 40 randomized fault schedules.\n"
                    f"3. Run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage3_matrix_vision",
                    f"Do NOT invoke any subagent. Continue **MiniRaft** in this session:\n"
                    f"1. Write `miniraft/bench_raft.py` measuring election & commit latencies across drop rates [0%, 5%, 15%, 30%], save `artifacts/raft_bench.json`, "
                    f"and render a clean `1000x560` PNG chart `artifacts/raft_matrix.png` using Pillow (`\"{py}\"`).\n"
                    f"2. Run `\"{py}\" miniraft/bench_raft.py`, call `read_image` on `artifacts/raft_matrix.png` to visually inspect it.\n"
                    f"3. Add `tests/test_s3_chart.py` and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage4_readindex_reconfig",
                    f"Do NOT invoke any subagent. Continue **MiniRaft** in this session:\n"
                    f"1. Add ReadIndex linearizable read protocol and dynamic joint-consensus membership changes (3 -> 5 -> 3 nodes).\n"
                    f"2. Add `tests/test_s4_readindex.py` (>= 8 tests) and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage5_chaos_100",
                    f"Do NOT invoke any subagent. Continue **MiniRaft** in this session:\n"
                    f"1. Add `tests/test_s5_chaos100.py` running 100 seeded partition/crash/snapshot safety invariant checks.\n"
                    f"2. Update `artifacts/raft_matrix.png`, inspect via `read_image`, and confirm full `unittest` passes 100%.\n",
                ),
            ],
        )
    if worker_idx == 2:
        return (
            "ColStore",
            [
                (
                    "stage1_codecs",
                    f"Do NOT invoke any subagent. Build **ColStore** (columnar compression & vectorized query engine in pure Python) in this workspace:\n"
                    f"1. Implement `colstore/codecs.py` with lossless binary codecs + CRC32 footers: RLE, Dictionary, Delta-Varint, and Frame-of-Reference.\n"
                    f"2. Write `tests/test_s1_codecs.py` (>= 10 unit tests covering round-trip losslessness, empty/singleton/negative/skewed vectors, CRC corruption) "
                    f"and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage2_vector_query",
                    f"Do NOT invoke any subagent. Continue **ColStore** in this session:\n"
                    f"1. Implement `colstore/engine.py` supporting columnar tables, filter predicates, projection, and GROUP BY SUM/COUNT/MIN/MAX aggregations.\n"
                    f"2. Write `tests/test_s2_diff_oracle.py` running 150 randomized filter/aggregate queries comparing ColStore against a row-oriented Python oracle.\n"
                    f"3. Run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage3_ratio_vision",
                    f"Do NOT invoke any subagent. Continue **ColStore** in this session:\n"
                    f"1. Write `colstore/bench_colstore.py` measuring compression ratio & scan throughput across 5 distributions, save `artifacts/colstore_bench.json`, "
                    f"and render `artifacts/colstore_ratio.png` (`1000x560`) using Pillow (`\"{py}\"`).\n"
                    f"2. Run `\"{py}\" colstore/bench_colstore.py`, call `read_image` on `artifacts/colstore_ratio.png` to inspect labels.\n"
                    f"3. Add `tests/test_s3_chart.py` and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage4_zonemap_bloom",
                    f"Do NOT invoke any subagent. Continue **ColStore** in this session:\n"
                    f"1. Add per-row-group Zone Maps (min/max pruning), Bloom Filters for equality predicates, and hash join between two columnar tables.\n"
                    f"2. Add `tests/test_s4_pruning_join.py` (>= 8 tests verifying block skip counts and exact join parity) and run `\"{py}\" -m unittest discover -s tests -v`.\n",
                ),
                (
                    "stage5_stress_200",
                    f"Do NOT invoke any subagent. Continue **ColStore** in this session:\n"
                    f"1. Add `tests/test_s5_stress.py` testing 200 randomized join+filter+aggregate queries with zone-map pruning enabled.\n"
                    f"2. Refresh `artifacts/colstore_ratio.png`, inspect via `read_image`, and confirm full `unittest` passes 100%.\n",
                ),
            ],
        )
    return (
        "H2Limiter",
        [
            (
                "stage1_h2_frames",
                f"Do NOT invoke any subagent. Build **H2Limiter** (HTTP/2 binary frame codec, stream state machine & rate limiter in pure Python) in this workspace:\n"
                f"1. Implement `h2limiter/frames.py` (DATA, HEADERS, SETTINGS, PING, WINDOW_UPDATE, RST_STREAM, GOAWAY binary encode/decode) "
                f"and `h2limiter/stream.py` (RFC 7540 stream state machine IDLE -> OPEN -> HALF_CLOSED -> CLOSED + flow-control window accounting).\n"
                f"2. Write `tests/test_s1_h2.py` (>= 10 unit tests covering binary wire parity, illegal transitions, window overflow) "
                f"and run `\"{py}\" -m unittest discover -s tests -v`.\n",
            ),
            (
                "stage2_limiters_fuzz",
                f"Do NOT invoke any subagent. Continue **H2Limiter** in this session:\n"
                f"1. Implement `h2limiter/limiter.py` with Token Bucket, Sliding-Window Log, Sliding-Window Counter, and weighted priority scheduler.\n"
                f"2. Write `tests/test_s2_limiter_fuzz.py` with 150 randomized bursty arrival sequences verifying rate invariants, fairness, and stream multiplexing.\n"
                f"3. Run `\"{py}\" -m unittest discover -s tests -v`.\n",
            ),
            (
                "stage3_latency_vision",
                f"Do NOT invoke any subagent. Continue **H2Limiter** in this session:\n"
                f"1. Write `h2limiter/bench_h2.py` measuring p50/p95/p99 queuing latency under bursty load, save `artifacts/h2_bench.json`, "
                f"and render `artifacts/h2_latency.png` (`1000x560`) using Pillow (`\"{py}\"`).\n"
                f"2. Run `\"{py}\" h2limiter/bench_h2.py`, call `read_image` on `artifacts/h2_latency.png` to visually inspect it.\n"
                f"3. Add `tests/test_s3_chart.py` and run `\"{py}\" -m unittest discover -s tests -v`.\n",
            ),
            (
                "stage4_aimd_mux",
                f"Do NOT invoke any subagent. Continue **H2Limiter** in this session:\n"
                f"1. Add adaptive AIMD concurrency controller and multi-connection HTTP/2 frame mux/demux with GOAWAY graceful drain.\n"
                f"2. Add `tests/test_s4_aimd_mux.py` (>= 8 tests) and run `\"{py}\" -m unittest discover -s tests -v`.\n",
            ),
            (
                "stage5_adversarial",
                f"Do NOT invoke any subagent. Continue **H2Limiter** in this session:\n"
                f"1. Add `tests/test_s5_adversarial.py` testing malformed frame fuzzing, negative window attacks, and 1000-stream concurrent scheduling.\n"
                f"2. Refresh `artifacts/h2_latency.png`, inspect via `read_image`, and confirm full `unittest` passes 100%.\n",
            ),
        ],
    )


def run_section4_c4_concurrent(patch_path: pathlib.Path, save_progress_cb) -> dict[str, Any]:
    log(
        f"=== Starting Section 4: c=4 Concurrent Rolling PD + Multimodal Stress "
        f"(active_so_far={ACTIVE_CLOCK.active_wall_s():.1f}s / target={TARGET_ACTIVE_S:.0f}s) ==="
    )
    sec_audit = AUDIT_DIR / "section4_c4_concurrent"
    lock = threading.Lock()
    worker_summaries: dict[int, dict[str, Any]] = {}

    def run_one_worker(w_idx: int) -> dict[str, Any]:
        proj_name, stage_defs = build_c4_worker_stages(w_idx)
        ws = WORKROOT / f"w_c4_{w_idx}"
        if ws.exists():
            shutil.rmtree(ws)
        ws.mkdir(parents=True, exist_ok=True)
        sid: str | None = None
        completed_stages = []
        stage_idx = 0

        while True:
            # Mandatory: run at least first 3 stages (core + differential/chaos + Pillow chart read_image),
            # and keep rolling while cumulative active dsh wall-clock < TARGET_ACTIVE_S!
            if stage_idx >= 3 and ACTIVE_CLOCK.active_wall_s() >= TARGET_ACTIVE_S:
                break
            if stage_idx < len(stage_defs):
                st_name, prompt = stage_defs[stage_idx]
            else:
                extra_n = stage_idx - len(stage_defs) + 1
                st_name = f"stage_extra_{extra_n}"
                prompt = (
                    f"Do NOT invoke any subagent. Continue enhancing **{proj_name}** in this session (Iteration +{extra_n}):\n"
                    f"1. Add a new stress/property test file `tests/test_extra_{extra_n}.py` adding >= 6 edge-case / randomized invariant "
                    f"tests covering subtle corner cases not yet tested.\n"
                    f"2. Run `\"{DSH_PYTHON}\" -m unittest discover -s tests -v` and confirm 100% PASS.\n"
                )
            tag = f"s4_w{w_idx}_{proj_name}_{st_name}"
            log(
                f"[S4 W{w_idx} {proj_name}] Launching {st_name} "
                f"(active={ACTIVE_CLOCK.active_wall_s():.1f}s / {TARGET_ACTIVE_S:.0f}s)"
            )
            r = run_dsh_turn(
                tag=tag,
                cwd=ws,
                prompt=prompt,
                patch_path=patch_path,
                audit_subdir=sec_audit,
                session_id=sid,
            )
            sid = r["session_id"] or sid
            completed_stages.append(
                {
                    "stage": st_name,
                    "rc": r["rc"],
                    "elapsed_s": r["elapsed_s"],
                    "max_context_tokens": r["max_context_tokens"],
                    "total_cache_read_tokens": r["total_cache_read_tokens"],
                    "read_image_completed": r["read_image_completed"],
                    "subagent_calls": r["subagent_calls"],
                    "text_quality": r["text_quality"],
                    "audit_file": r["audit_file"],
                }
            )
            log(
                f"[S4 W{w_idx} {proj_name}] Finished {st_name} | rc={r['rc']} | {r['elapsed_s']}s | "
                f"ctx={r['max_context_tokens']} | read_img={r['read_image_completed']} | "
                f"active_total={ACTIVE_CLOCK.active_wall_s():.1f}s"
            )
            stage_idx += 1
            with lock:
                worker_summaries[w_idx] = {
                    "worker": w_idx,
                    "project": proj_name,
                    "session_id": sid,
                    "stages_completed": len(completed_stages),
                    "stages": list(completed_stages),
                }
                save_progress_cb(worker_summaries)

        # Independent external unittest verification after natural completion
        ut = run_unittest(ws, start_dir="tests")
        total_read_img = sum(s["read_image_completed"] for s in completed_stages)
        total_subagent = sum(s["subagent_calls"] for s in completed_stages)
        all_rc_ok = all(s["rc"] == 0 and s["text_quality"]["passed"] for s in completed_stages)
        w_pass = all_rc_ok and ut["passed"] and total_read_img >= 1 and total_subagent == 0
        summary = {
            "worker": w_idx,
            "project": proj_name,
            "workspace": str(ws),
            "session_id": sid,
            "passed": w_pass,
            "stages_completed": len(completed_stages),
            "total_read_image_completed": total_read_img,
            "total_subagent_calls": total_subagent,
            "max_context_tokens": max((s["max_context_tokens"] for s in completed_stages), default=0),
            "independent_unittest": ut,
            "stages": completed_stages,
        }
        log(
            f"[S4 W{w_idx} {proj_name}] COMPLETE | passed={w_pass} | stages={len(completed_stages)} | "
            f"unittest={ut['tests_ran']} ({ut['passed']}) | read_img={total_read_img} | subagent={total_subagent}"
        )
        return summary

    t_c4_start = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one_worker, i) for i in range(4)]
        workers_out = [f.result() for f in futs]
    c4_wall_s = round(time.monotonic() - t_c4_start, 2)
    sec4_pass = all(w["passed"] for w in workers_out)
    log(
        f"[Section 4 Summary] passed={sec4_pass} | c4_wall={c4_wall_s}s | "
        f"total_active_dsh_s={ACTIVE_CLOCK.active_wall_s():.1f}s"
    )
    return {
        "passed": sec4_pass,
        "c4_concurrent_wall_s": c4_wall_s,
        "workers": workers_out,
    }


def main() -> int:
    WORKROOT.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    GT_OUTSIDE_DIR.mkdir(parents=True, exist_ok=True)

    patch_path = resolve_patch_file()
    preflight = preflight_api_check()
    rng = random.Random(SEED)

    overall: dict[str, Any] = {
        "suite": "XFlare v0.11.0 30+ Minute Real @deepseek-ai/dsh End-to-End Validation",
        "model": MODEL_ID,
        "started_at": now_iso(),
        "target_active_s": TARGET_ACTIVE_S,
        "preflight": preflight,
    }

    def save_progress(extra_c4=None) -> None:
        snap = dict(overall)
        snap["updated_at"] = now_iso()
        snap["active_dsh_wall_s"] = round(ACTIVE_CLOCK.active_wall_s(), 2)
        snap["active_dsh_proc_sum_s"] = round(ACTIVE_CLOCK.proc_wall_sum_s(), 2)
        if extra_c4 is not None:
            snap["section4_live"] = extra_c4
        PROGRESS_FILE.write_text(json.dumps(snap, indent=2, ensure_ascii=False), encoding="utf-8")

    save_progress()
    overall["section1_quality"] = run_section1_quality(patch_path)
    save_progress()
    overall["section2_multimodal"] = run_section2_multimodal(patch_path, rng)
    save_progress()
    overall["section3_long_session"] = run_section3_long_session(patch_path)
    save_progress()
    overall["section4_c4_concurrent"] = run_section4_c4_concurrent(patch_path, save_progress)

    overall["finished_at"] = now_iso()
    overall["active_dsh_wall_s"] = round(ACTIVE_CLOCK.active_wall_s(), 2)
    overall["active_dsh_proc_sum_s"] = round(ACTIVE_CLOCK.proc_wall_sum_s(), 2)
    overall["duration_target_met"] = overall["active_dsh_wall_s"] >= TARGET_ACTIVE_S
    overall["all_sections_passed"] = (
        overall["section1_quality"]["passed"]
        and overall["section2_multimodal"]["passed"]
        and overall["section3_long_session"]["passed"]
        and overall["section4_c4_concurrent"]["passed"]
        and overall["duration_target_met"]
    )

    final_path = WORKROOT / "dsh_v0110_30min_e2e_full.json"
    final_path.write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    save_progress()
    if SUMMARY_OUT:
        out_p = pathlib.Path(SUMMARY_OUT)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")

    log(
        f"=== ALL DONE | all_passed={overall['all_sections_passed']} | "
        f"active_dsh_wall_s={overall['active_dsh_wall_s']}s (proc_sum={overall['active_dsh_proc_sum_s']}s) | "
        f"saved={final_path} ==="
    )
    return 0 if overall["all_sections_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
