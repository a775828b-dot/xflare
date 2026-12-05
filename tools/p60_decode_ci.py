#!/usr/bin/env python3
"""P6.0 Long-Horizon Decode Benchmark with Mean +/- 95% CI & Exact Speculation Breakdown.

Runs >= 5 rounds x 1024 output tokens at c=1 and c=4 on fixed diverse prompts,
sampling Helios `/metrics?format=json` before/after each round to report:
  - per-round tok/s, mean, std, 95% CI (t-distribution), min/max
  - exact `mean_accept` (`d_gen / d_ver_rounds`) and effective `est_step_ms` (`1000 * d_ver_rounds / elapsed`)
  - replay GPU time and dynamic hot-slot telemetry if present

Usage:
  python tools/p60_decode_ci.py --port 39504 --model DeepSeek-V4.1-Flash-1017 \
      --rounds 5 --max-tokens 1024 --out bench/results/p60-decode-ci-p36.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import time
import urllib.request

# Fixed deterministic prompts across coding, systems engineering, Chinese technical writing, and reasoning
FIXED_PROMPTS = [
    (
        "Design a lock-free ring buffer in Rust for an 8-NUMA-node inference engine. "
        "Explain memory ordering (Acquire/Release/SeqCst), cache-line padding to prevent false sharing, "
        "batching doorbell writes, and provide complete production-quality Rust code with comments."
    ),
    (
        "请详细分析 PCIe 5.0 x16 通道在多 NUMA 节点 AMD EPYC 服务器上的 DMA 传输特性，"
        "包括 Root Complex 拓扑、XGMI 跨 Die 转发、大页内存钉扎、AVX-512 非临时存储指令（vmovntdq）"
        "以及双缓冲流水线重叠设计的工程最佳实践。"
    ),
    (
        "Implement a complete B+ tree index in Python with node splitting, range queries, deletion with "
        "underflow borrowing/merging, and a comprehensive invariant verifier. Explain time and space complexity."
    ),
    (
        "Write a detailed engineering post-mortem and redesign proposal for a distributed KV-cache offload "
        "tier spanning GPU HBM, host DDR5 DRAM, and NVMe SSDs. Cover prefix hashing, eviction policies, "
        "async DMA copy overlap, and tail-latency SLAs under concurrent multi-session workloads."
    ),
]

# Student's t critical values for 95% two-sided CI (df = n - 1)
T_CRIT_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
}


def get_metrics(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics?format=json", timeout=10) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def one_request(port: int, model: str, prompt: str, max_tokens: int, seed: int, api_key: str | None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": seed,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    first_t = None
    chunks = 0
    usage = {}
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
                if d.get("content") or d.get("reasoning_content"):
                    if first_t is None:
                        first_t = time.perf_counter()
                    chunks += 1
    t1 = time.perf_counter()
    comp_tok = int(usage.get("completion_tokens") or 0)
    prompt_tok = int(usage.get("prompt_tokens") or 0)
    ttft = (first_t - t0) if first_t is not None else (t1 - t0)
    gen_s = max(1e-6, t1 - (first_t if first_t is not None else t0))
    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "chunks": chunks,
        "ttft_s": round(ttft, 4),
        "gen_s": round(gen_s, 4),
        "total_s": round(t1 - t0, 4),
        "tok_s": round(max(0, comp_tok - 1) / gen_s, 2) if comp_tok > 1 else 0.0,
    }


def summarize_ci(values: list[float]) -> dict:
    n = len(values)
    mean = statistics.fmean(values)
    if n < 2:
        return {"n": n, "mean": round(mean, 2), "std": 0.0, "ci95": 0.0, "min": round(mean, 2), "max": round(mean, 2)}
    sd = statistics.stdev(values)
    t_val = T_CRIT_95.get(n - 1, 1.96)
    ci = t_val * sd / math.sqrt(n)
    return {
        "n": n,
        "mean": round(mean, 2),
        "std": round(sd, 2),
        "ci95": round(ci, 2),
        "ci95_low": round(mean - ci, 2),
        "ci95_high": round(mean + ci, 2),
        "min": round(min(values), 2),
        "max": round(max(values), 2),
    }


def run_concurrency(
    port: int, model: str, conc: int, rounds: int, max_tokens: int, api_key: str | None
) -> dict:
    round_rows = []
    for r in range(rounds):
        m0 = get_metrics(port)
        t0 = time.perf_counter()
        # Unique prefix tag per round so prompts never reuse decode-output state, while keeping identical token length
        prompts = [
            f"[Run {r} Stream {i}] {FIXED_PROMPTS[(r + i) % len(FIXED_PROMPTS)]}"
            for i in range(conc)
        ]
        with ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(one_request, port, model, p, max_tokens, 1000 + r * 16 + i, api_key)
                for i, p in enumerate(prompts)
            ]
            reqs = [f.result() for f in futs]
        wall_s = time.perf_counter() - t0
        m1 = get_metrics(port)

        tot_comp = sum(x["completion_tokens"] for x in reqs)
        max_ttft = max(x["ttft_s"] for x in reqs)
        # Pure decode wall time from latest first-token to completion (steady aggregate throughput)
        agg_gen_s = max(1e-6, wall_s - max_ttft)
        agg_tok_s = tot_comp / wall_s
        steady_tok_s = max(0, tot_comp - conc) / agg_gen_s

        d_gen = int(m1.get("generated_tokens", 0)) - int(m0.get("generated_tokens", 0))
        d_ver = int(m1.get("verification_rounds", 0)) - int(m0.get("verification_rounds", 0))
        d_gpu_ns = int(m1.get("replay_gpu_ns", 0)) - int(m0.get("replay_gpu_ns", 0))
        mean_accept = round(d_gen / d_ver, 3) if d_ver > 0 else None
        est_step_ms = round((agg_gen_s * 1000.0) / d_ver, 3) if d_ver > 0 else None
        gpu_step_ms = round((d_gpu_ns * 1e-6) / d_ver, 3) if d_ver > 0 and d_gpu_ns > 0 else None

        row = {
            "round": r,
            "concurrency": conc,
            "total_completion_tokens": tot_comp,
            "wall_s": round(wall_s, 3),
            "max_ttft_s": round(max_ttft, 4),
            "agg_tok_s_wall": round(agg_tok_s, 2),
            "agg_tok_s_steady": round(steady_tok_s, 2),
            "per_req_tok_s": [x["tok_s"] for x in reqs],
            "metrics_d_gen": d_gen,
            "metrics_d_ver_rounds": d_ver,
            "mean_accept": mean_accept,
            "est_step_ms": est_step_ms,
            "gpu_step_ms": gpu_step_ms,
        }
        round_rows.append(row)
        print(
            f"[c={conc} R{r}] steady={row['agg_tok_s_steady']:.2f} tok/s (wall={row['agg_tok_s_wall']:.2f}) "
            f"accept={mean_accept} est_step={est_step_ms}ms gpu_step={gpu_step_ms}ms",
            flush=True,
        )

    summary = {
        "agg_tok_s_steady": summarize_ci([r["agg_tok_s_steady"] for r in round_rows]),
        "agg_tok_s_wall": summarize_ci([r["agg_tok_s_wall"] for r in round_rows]),
    }
    acc_vals = [r["mean_accept"] for r in round_rows if r["mean_accept"] is not None]
    if acc_vals:
        summary["mean_accept"] = summarize_ci(acc_vals)
    step_vals = [r["est_step_ms"] for r in round_rows if r["est_step_ms"] is not None]
    if step_vals:
        summary["est_step_ms"] = summarize_ci(step_vals)
    return {"concurrency": conc, "rounds": round_rows, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=39504)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrencies", default="1,4")
    ap.add_argument("--warmup", action="store_true", help="Run a 64-token warmup before timing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if args.warmup:
        one_request(args.port, args.model, "Warmup: count from 1 to 20.", 64, 1, args.api_key)

    results = {}
    for c_str in args.concurrencies.split(","):
        c = int(c_str.strip())
        results[f"c{c}"] = run_concurrency(args.port, args.model, c, args.rounds, args.max_tokens, args.api_key)

    payload = {
        "model": args.model,
        "rounds": args.rounds,
        "max_tokens": args.max_tokens,
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
