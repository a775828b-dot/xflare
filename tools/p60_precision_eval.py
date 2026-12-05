#!/usr/bin/env python3
"""P6.0 Precision Evaluator (NLL / PPL / Top-K Logprobs + Pairwise KL) for XFlare / Helios.

Mirrors `xtier/bench/ppl_eval.py` and `xtier/bench/kl_compare.py` token-for-token on the
EXACT same 3 fixed corpora (`docs`, `agent`, `zh`), using Helios's native `/v1/completions`
`prompt=<token_ids>, max_tokens=0, prompt_logprobs=<top>` endpoint.

Usage:
  python tools/p60_precision_eval.py --port 39504 --model DeepSeek-V4.1-Flash-1017 \
      --tokenizer /data/fast/cold1/models/DeepSeek-V4.1-Flash-1017 \
      --tag xflare-p60-ref-s56-bf16 --top 5 \
      --out /data/fast/workspaces/xflare/bench/results/ppl

  # Compare two runs (reference vs candidate):
  python tools/p60_precision_eval.py --compare REF.top.json TEST.top.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_CORPORA = {
    "docs": "/data/fast/workspaces/lkqmoe-20260928/runs/md-corpus.txt",
    "agent": "/data/fast/workspaces/lkqmoe-20260928/runs/dsh-corpus-all.txt",
    "zh": "/data/fast/workspaces/qwen-runtime/docs/qwen38-flash-next-opt-20260923.md",
}


def kl_div(p_top: list[list[float]], q_top: list[list[float]]) -> float:
    p = {int(t): float(lp) for t, lp in p_top}
    q = {int(t): float(lp) for t, lp in q_top}
    both = [t for t in p if t in q]
    pk = [math.exp(p[t]) for t in both]
    qk = [math.exp(q[t]) for t in both]
    rest_p = max(1e-9, 1.0 - sum(pk))
    rest_q = max(1e-9, 1.0 - sum(qk))
    return sum(a * (math.log(a) - math.log(b)) for a, b in zip(pk, qk)) + rest_p * (
        math.log(rest_p) - math.log(rest_q)
    )


def compare_dumps(ref_path: str, test_path: str) -> int:
    ref = json.loads(Path(ref_path).read_text(encoding="utf-8"))
    test = json.loads(Path(test_path).read_text(encoding="utf-8"))
    r_sig = [(s["corpus"], s["seg"], len(s["lp"])) for s in ref["segments"]]
    t_sig = [(s["corpus"], s["seg"], len(s["lp"])) for s in test["segments"]]
    if r_sig != t_sig:
        print(f"ERROR: segment mismatch: {r_sig} != {t_sig}", file=sys.stderr)
        return 1
    kls: list[float] = []
    flips = 0
    dnll = 0.0
    n = 0
    per: dict[str, list[float]] = {}
    for a, b in zip(ref["segments"], test["segments"]):
        seg_kls = []
        for lp_a, lp_b, ta, tb in zip(a["lp"], b["lp"], a["top"], b["top"]):
            seg_kls.append(max(0.0, kl_div(ta, tb)))
            top1_a = max(ta, key=lambda x: x[1])[0]
            top1_b = max(tb, key=lambda x: x[1])[0]
            flips += int(top1_a != top1_b)
            # NLL_test - NLL_ref = (-lp_b) - (-lp_a) = lp_a - lp_b
            dnll += lp_a - lp_b
            n += 1
        kls.extend(seg_kls)
        c = per.setdefault(a["corpus"], [0.0, 0.0])
        c[0] += sum(seg_kls)
        c[1] += len(seg_kls)
    kls.sort()
    out = {
        "ref": ref["tag"],
        "test": test["tag"],
        "positions": n,
        "kl_mean": round(sum(kls) / n, 6),
        "kl_p99": round(kls[int(0.99 * (n - 1))], 5),
        "top1_changed": round(flips / n, 5),
        "nll_diff": round(dnll / n, 6),
        "kl_by_corpus": {c: round(s / m, 6) for c, (s, m) in per.items()},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def post_completions(port: int, model: str, tokens: list[int], top: int, api_key: str | None) -> dict:
    body = {
        "model": model,
        "prompt": tokens,
        "max_tokens": 0,
        "prompt_logprobs": max(1, top),
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compare", nargs=2, metavar=("REF_TOP_JSON", "TEST_TOP_JSON"))
    ap.add_argument("--port", type=int, default=39504)
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--tokenizer", default="/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--tag", default="xflare-ppl")
    ap.add_argument("--segments", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--corpus", action="append", help="NAME=PATH, repeatable")
    ap.add_argument("--top", type=int, default=5, help="Top-K logprobs per scored position")
    ap.add_argument("--out", default="/data/fast/workspaces/xflare/bench/results/ppl")
    ap.add_argument("--sanity-only", action="store_true", help="Score a single 256-token smoke slice first")
    args = ap.parse_args()

    if args.compare:
        return compare_dumps(args.compare[0], args.compare[1])

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    corpora = dict(c.split("=", 1) for c in args.corpus) if args.corpus else DEFAULT_CORPORA

    segs: list[tuple[str, int, list[int]]] = []
    for name, path in corpora.items():
        text = open(path, encoding="utf-8", errors="ignore").read()
        ids = tok.encode(text[:4_000_000], add_special_tokens=False)
        if args.sanity_only:
            segs.append((name, 0, ids[:256]))
            break
        n = min(args.segments, max(1, len(ids) // args.tokens))
        stride = max(args.tokens, (len(ids) - args.tokens) // max(1, n))
        for i in range(n):
            s = ids[i * stride : i * stride + args.tokens]
            if len(s) == args.tokens:
                segs.append((name, i, s))

    rows = []
    tops = []
    t_all = time.monotonic()
    for name, seg_idx, token_ids in segs:
        t0 = time.monotonic()
        res = post_completions(args.port, args.model, token_ids, args.top, args.api_key)
        dt = time.monotonic() - t0
        choice = res["choices"][0]
        scores = choice["prompt_logprobs"]
        if len(scores) != len(token_ids):
            raise RuntimeError(f"Expected {len(token_ids)} scores, got {len(scores)}")
        if scores[0] is not None:
            raise RuntimeError(f"Expected scores[0] is None, got {scores[0]!r}")

        lps: list[float] = []
        seg_tops: list[list[list[float]]] = []
        for pos in range(1, len(token_ids)):
            tid = token_ids[pos]
            entry_map = scores[pos]
            tid_key = str(tid)
            if tid_key not in entry_map:
                raise RuntimeError(f"Target token {tid} missing at pos {pos}: keys={list(entry_map.keys())}")
            lp = float(entry_map[tid_key]["logprob"])
            if not math.isfinite(lp):
                raise RuntimeError(f"Non-finite logprob at pos {pos}: {lp}")
            lps.append(lp)
            if args.top > 0:
                ordered = sorted(
                    ((int(k), float(v["logprob"])) for k, v in entry_map.items()),
                    key=lambda kv: kv[1],
                    reverse=True,
                )[: args.top]
                seg_tops.append([[k, round(v, 6)] for k, v in ordered])

        nll = -sum(lps) / len(lps)
        row = {
            "corpus": name,
            "seg": seg_idx,
            "n": len(lps),
            "nll": nll,
            "elapsed_s": round(dt, 3),
        }
        rows.append(row)
        if args.top > 0:
            tops.append(
                {
                    "corpus": name,
                    "seg": seg_idx,
                    "lp": [round(x, 6) for x in lps],
                    "top": seg_tops,
                }
            )
        print(json.dumps(row), flush=True)

    summary = {}
    for name in list(corpora) + ["all"]:
        sel = [r for r in rows if name == "all" or r["corpus"] == name]
        if sel:
            nll = sum(r["nll"] * r["n"] for r in sel) / sum(r["n"] for r in sel)
            summary[name] = {
                "segments": len(sel),
                "tokens": sum(r["n"] for r in sel),
                "nll": round(nll, 5),
                "ppl": round(math.exp(nll), 4),
            }
    summary["elapsed_s"] = round(time.monotonic() - t_all, 2)
    print("SUMMARY", json.dumps(summary), flush=True)

    if not args.sanity_only:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f"{args.tag}.json").write_text(
            json.dumps({"tag": args.tag, "rows": rows, "summary": summary}, indent=2) + "\n",
            encoding="utf-8",
        )
        if args.top > 0:
            (out_dir / f"{args.tag}.top.json").write_text(
                json.dumps({"tag": args.tag, "top": args.top, "segments": tops}),
                encoding="utf-8",
            )
        print(f"Saved {out_dir / (args.tag + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
