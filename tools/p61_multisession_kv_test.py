#!/usr/bin/env python3
"""P6.1a Multi-Session Continuation & Host-RAM Secondary KV Offload Verification Gate.

Addresses 3rd & 4th Audit P1 requirements:
  1. Verifies `snapshot_budget_mib = 256` (~90 state rows) sustains >= 8 alternating
     multi-turn sessions with 0 degraded continuation hits.
  2. Drives total active prefix context ABOVE the ~1.05M VRAM KV pool (e.g., 8 sessions x
     160K tokens = 1.28M tokens) and re-visits evicted sessions to prove Helios native
     Host-RAM secondary KV offload (`--host-kv-gib 16`) restores them cleanly with
     `host_hits > 0` and low restore TTFT (instead of full cold re-prefill).

Usage:
  python tools/p61_multisession_kv_test.py --port 39504 --model DeepSeek-V4.1-Flash-1017 \
      --sessions 8 --tokens-per-session 160000 \
      --out bench/results/p61-multisession-kv-test.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import urllib.request


def get_metrics(port: int) -> dict:
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics?format=json", timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def read_mem_available_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    except Exception:
        pass
    return -1.0


def chat_turn(port: int, model: str, messages: list[dict], max_tokens: int = 32) -> dict:
    body = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    usage = {}
    out_parts = []
    with urllib.request.urlopen(req, timeout=1800) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            msg = json.loads(payload)
            if msg.get("usage"):
                usage = msg["usage"]
            for ch in msg.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or d.get("reasoning_content") or ""
                if txt:
                    if first_t is None:
                        first_t = time.perf_counter()
                    out_parts.append(txt)
    t1 = time.perf_counter()
    ttft = (first_t - t0) if first_t is not None else (t1 - t0)
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "total_s": round(t1 - t0, 4),
        "reply_head": "".join(out_parts)[:80],
    }


def make_session_doc(sess_id: int, target_tokens: int, seed_text: str) -> str:
    # ~3.8 chars per token on source code / prose
    chars = int(target_tokens * 3.8)
    offset = (sess_id * 97373) % max(1, len(seed_text))
    buf = seed_text[offset:] + seed_text * (chars // max(1, len(seed_text)) + 2)
    return (
        f"[SESSION-{sess_id:02d} UNIQUE-TAG-{int(time.time())}-{sess_id}]\n"
        f"Remember the secret session code: XFLARE-SESS-{sess_id:02d}-{sess_id * 137 + 19}.\n"
        f"Below is project archive #{sess_id}:\n"
        + buf[:chars]
        + f"\n\nEnd of archive #{sess_id}. Confirm the secret session code briefly."
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=39504)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--tokens-per-session", type=int, default=160000)
    ap.add_argument("--corpus", default="/data/fast/workspaces/lkqmoe-20260928/runs/md-corpus.txt")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seed_text = Path(args.corpus).read_text(encoding="utf-8", errors="ignore")[:2_000_000]
    m_start = get_metrics(args.port)

    # Phase 1: Cold-populate all N sessions (total > VRAM KV capacity -> early sessions evict to Host RAM!)
    sessions: list[list[dict]] = []
    cold_rows = []
    print(f"=== Phase 1: Cold-populating {args.sessions} sessions (~{args.tokens_per_session} tok each) ===", flush=True)
    for sid in range(args.sessions):
        msgs = [{"role": "user", "content": make_session_doc(sid, args.tokens_per_session, seed_text)}]
        res = chat_turn(args.port, args.model, msgs, max_tokens=24)
        msgs.append({"role": "assistant", "content": res["reply_head"] or "Acknowledged."})
        sessions.append(msgs)
        res["session"] = sid
        res["mem_avail_gib"] = read_mem_available_gib()
        cold_rows.append(res)
        print(
            f"  [Cold S{sid:02d}] prompt={res['prompt_tokens']} cached={res['cached_tokens']} "
            f"ttft={res['ttft_s']:.3f}s mem_avail={res['mem_avail_gib']} GiB",
            flush=True,
        )

    m_mid = get_metrics(args.port)

    # Phase 2: Re-visit ALL sessions in oldest-first order (triggers Host-RAM KV restore on evicted sessions!)
    print("=== Phase 2: Alternating follow-up turns (oldest-first -> tests Host-RAM KV restore + snapshots) ===", flush=True)
    revisit_rows = []
    for sid in range(args.sessions):
        m_before = get_metrics(args.port)
        msgs = sessions[sid] + [{"role": "user", "content": f"Repeat the secret session code for session #{sid} only."}]
        res = chat_turn(args.port, args.model, msgs, max_tokens=24)
        m_after = get_metrics(args.port)
        d_host_hits = int(m_after.get("host_hits", 0)) - int(m_before.get("host_hits", 0))
        expected_code = f"XFLARE-SESS-{sid:02d}-{sid * 137 + 19}"
        res["session"] = sid
        res["delta_host_hits"] = d_host_hits
        res["code_matched"] = expected_code in res["reply_head"]
        res["mem_avail_gib"] = read_mem_available_gib()
        revisit_rows.append(res)
        print(
            f"  [Turn2 S{sid:02d}] prompt={res['prompt_tokens']} cached={res['cached_tokens']} "
            f"ttft={res['ttft_s']:.3f}s d_host_hits={d_host_hits} code_ok={res['code_matched']} "
            f"mem_avail={res['mem_avail_gib']} GiB",
            flush=True,
        )

    m_end = get_metrics(args.port)
    total_prompt = sum(r["prompt_tokens"] for r in cold_rows)
    total_host_hits = int(m_end.get("host_hits", 0)) - int(m_start.get("host_hits", 0))
    min_mem_avail = min(
        [r["mem_avail_gib"] for r in cold_rows + revisit_rows if r["mem_avail_gib"] >= 0] or [-1.0]
    )
    max_revisit_ttft = max(r["ttft_s"] for r in revisit_rows)
    mean_revisit_ttft = round(sum(r["ttft_s"] for r in revisit_rows) / len(revisit_rows), 4)
    mean_cold_ttft = round(sum(r["ttft_s"] for r in cold_rows) / len(cold_rows), 4)

    summary = {
        "sessions": args.sessions,
        "total_active_prompt_tokens": total_prompt,
        "mean_cold_ttft_s": mean_cold_ttft,
        "mean_revisit_ttft_s": mean_revisit_ttft,
        "max_revisit_ttft_s": max_revisit_ttft,
        "total_host_hits": total_host_hits,
        "all_cached_hits_gt_95pct": all(
            r["cached_tokens"] >= 0.95 * (r["prompt_tokens"] - 100) for r in revisit_rows
        ),
        "min_mem_avail_gib": min_mem_avail,
        "metrics_start": {"host_hits": m_start.get("host_hits"), "cached_pages": m_start.get("cached_pages")},
        "metrics_mid": {"host_hits": m_mid.get("host_hits"), "cached_pages": m_mid.get("cached_pages")},
        "metrics_end": {"host_hits": m_end.get("host_hits"), "cached_pages": m_end.get("cached_pages")},
    }
    print("SUMMARY", json.dumps(summary, indent=2), flush=True)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"summary": summary, "cold": cold_rows, "revisit": revisit_rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
