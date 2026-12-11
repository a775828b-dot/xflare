#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.3 prompt-NLL gate on a fixed corpus.

Scores deterministic segments on a fixed corpus, using
``/v1/completions`` with ``prompt=<token_ids>``, ``max_tokens=0`` and
``prompt_logprobs=5``.  The Core must be exported with ``--prompt-logprobs``.

Capture a baseline (once, from the reference engine)::

    python tools/verify_glm_nll.py --tokenizer /models/GLM-5.3-NVFP4 \
        --write-baseline tools/glm53_nll_baseline.json --tag glm53-reference

Gate a candidate Core against it::

    python tools/verify_glm_nll.py --tokenizer /models/GLM-5.3-NVFP4 \
        --baseline tools/glm53_nll_baseline.json --max-dnll 0.20 --repeats 3
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_CORPUS = HERE / "data" / "glm53_nll_corpus.txt"
DEFAULT_BASELINE = HERE / "glm53_nll_baseline.json"


def load_segments(tokenizer: str, corpus: Path, segments: int, tokens: int):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer, trust_remote_code=True)
    text = corpus.read_text(encoding="utf-8", errors="ignore")
    ids = tok.encode(text[:4_000_000], add_special_tokens=False)
    count = min(segments, max(1, len(ids) // tokens))
    stride = max(tokens, (len(ids) - tokens) // max(1, count))
    out = []
    for i in range(count):
        seg = ids[i * stride : i * stride + tokens]
        if len(seg) == tokens:
            out.append((corpus.stem, i, seg))
    if not out:
        raise SystemExit(f"corpus {corpus} is too short for {tokens} tokens")
    return tok, out


def post_prompt_logprobs(base_url: str, model: str, token_ids: list[int], api_key: str | None) -> dict:
    body = {
        "model": model,
        "prompt": token_ids,
        "max_tokens": 0,
        "prompt_logprobs": 5,
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read().decode("utf-8"))


def nll_of(choice: dict, token_ids: list[int]) -> tuple[float, int]:
    scores = choice["prompt_logprobs"]
    if len(scores) != len(token_ids):
        raise RuntimeError(f"expected {len(token_ids)} prompt scores, got {len(scores)}")
    if scores[0] is not None:
        raise RuntimeError("the first prompt position must be unscored")
    lps: list[float] = []
    for pos in range(1, len(token_ids)):
        tid = token_ids[pos]
        entry = scores[pos].get(str(tid))
        if entry is None:
            raise RuntimeError(f"target token {tid} missing at position {pos}")
        lp = float(entry["logprob"])
        if not math.isfinite(lp):
            raise RuntimeError(f"non-finite logprob at position {pos}: {lp}")
        lps.append(lp)
    return -sum(lps) / len(lps), len(lps)


def summarize(rows: list[dict], corpus: str) -> dict:
    nll = sum(r["nll"] * r["n"] for r in rows) / sum(r["n"] for r in rows)
    return {
        "segments": len(rows),
        "tokens": sum(r["n"] for r in rows),
        "nll": round(nll, 6),
        "ppl": round(math.exp(nll), 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:30000")
    ap.add_argument("--model", default="GLM-5.3")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    ap.add_argument("--segments", type=int, default=6)
    ap.add_argument("--tokens", type=int, default=2048)
    ap.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    ap.add_argument("--max-dnll", type=float, default=0.20)
    ap.add_argument("--repeats", type=int, default=3, help="average this many requests per segment")
    ap.add_argument("--tag", default="xflare-glm53")
    ap.add_argument("--write-baseline", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    corpus = args.corpus
    if not corpus.is_file():
        raise SystemExit(f"missing corpus: {corpus}")
    _, segments = load_segments(args.tokenizer, corpus, args.segments, args.tokens)

    rows: list[dict] = []
    started = time.monotonic()
    for name, idx, ids in segments:
        values: list[float] = []
        n = 0
        for _ in range(max(1, args.repeats)):
            res = post_prompt_logprobs(args.base_url, args.model, ids, args.api_key)
            nll, n = nll_of(res["choices"][0], ids)
            values.append(nll)
        row = {"corpus": name, "seg": idx, "n": n, "nll": sum(values) / len(values),
               "repeats": len(values)}
        rows.append(row)
        print(json.dumps(row), flush=True)

    summary = summarize(rows, segments[0][0])
    result = {
        "tag": args.tag,
        "base_url": args.base_url,
        "model": args.model,
        "corpus": str(corpus),
        "segments": args.segments,
        "tokens": args.tokens,
        "rows": rows,
        "summary": summary,
        "elapsed_s": round(time.monotonic() - started, 2),
    }

    if args.write_baseline is not None:
        baseline = {
            "tag": args.tag,
            "source": "reference engine prompt-NLL baseline",
            "tokenizer": args.tokenizer,
            "corpus": str(corpus),
            "segments": args.segments,
            "tokens": args.tokens,
            "rows": rows,
            "summary": summary,
        }
        args.write_baseline.write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
        print(f"wrote baseline {args.write_baseline}", flush=True)

    if args.baseline.is_file():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        ref_rows = {(r["corpus"], r["seg"]): r for r in baseline.get("rows", [])}
        missing = [k for k in ((r["corpus"], r["seg"]) for r in rows) if k not in ref_rows]
        if missing:
            raise SystemExit(f"baseline is missing segments: {missing}")
        dnll_num = 0.0
        dnll_den = 0
        for row in rows:
            ref = ref_rows[(row["corpus"], row["seg"])]
            if ref["n"] != row["n"]:
                raise SystemExit(
                    f"segment {row['corpus']}/{row['seg']} length mismatch: "
                    f"baseline {ref['n']} != candidate {row['n']}"
                )
            dnll_num += (row["nll"] - ref["nll"]) * row["n"]
            dnll_den += row["n"]
        dnll = dnll_num / dnll_den
        result["baseline"] = str(args.baseline)
        result["baseline_tag"] = baseline.get("tag")
        result["nll_diff"] = round(dnll, 6)
        result["max_dnll"] = args.max_dnll
        result["pass"] = abs(dnll) <= args.max_dnll
        print(f"SUMMARY {json.dumps(result['summary'], ensure_ascii=False)}", flush=True)
        print(
            f"DELTA {result['nll_diff']:+.6f} (baseline {baseline.get('tag')}, "
            f"limit ±{args.max_dnll}) -> {'PASS' if result['pass'] else 'FAIL'}",
            flush=True,
        )
    else:
        result["pass"] = None
        print(f"SUMMARY {json.dumps(result['summary'], ensure_ascii=False)}", flush=True)
        print(f"no baseline at {args.baseline}; capture mode only", flush=True)

    if args.out_json is not None:
        args.out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out_json}", flush=True)
    return 0 if result["pass"] is not False else 1


if __name__ == "__main__":
    raise SystemExit(main())
