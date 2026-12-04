#!/usr/bin/env python3
"""T1.5 End-to-End Verification & Phase 1 Decode Benchmark for Pure-Rust `xflare-serve`.

Runs against a live `xflare-serve` OpenAI-compatible endpoint (default http://127.0.0.1:39504):
  1. Model discovery (`/v1/models`)
  2. Greedy accuracy & coherence suite (math, Python code, Chinese explanation, exact copy)
  3. Fresh decode speed probe (`c=1, 2, 4`, 256 tokens) measuring TTFT, tok/s, and ms/tok
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
import urllib.request


def post_json(url: str, payload: dict, timeout: float = 180.0) -> tuple[dict, float]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return body, time.perf_counter() - t0


def get_json(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_chat(base_url: str, model: str, messages: list[dict], max_tokens: int) -> dict:
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = None
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            item = line[5:].strip()
            if item == "[DONE]":
                break
            obj = json.loads(item)
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                txt = delta.get("content") or delta.get("reasoning_content") or ""
                if txt:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(txt)
    t_end = time.perf_counter()
    ttft_s = (t_first - t0) if t_first is not None else (t_end - t0)
    gen_s = max(t_end - (t_first or t0), 1e-6)
    comp_toks = (usage or {}).get("completion_tokens", len(chunks))
    prompt_toks = (usage or {}).get("prompt_tokens", 0)
    return {
        "text": "".join(chunks),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "total_s": round(t_end - t0, 3),
        "ttft_ms": round(ttft_s * 1e3, 1),
        "decode_tok_s": round(max(comp_toks - 1, 1) / gen_s, 2),
        "overall_tok_s": round(comp_toks / max(t_end - t0, 1e-6), 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:39504")
    ap.add_argument("--model", default="DeepSeek-V4.1-Flash-1017")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--out", default="/data/fast/workspaces/xflare/bench/results/t15-phase1-e2e-20261205.json")
    args = ap.parse_args()

    models = get_json(f"{args.base_url}/v1/models")
    print(f"[T1.5] /v1/models -> {[m['id'] for m in models.get('data', [])]}", flush=True)

    # 1. Greedy accuracy & coherence tests
    prompts = [
        ("math_480", "Compute 17 * 23 + 89. Output the final integer clearly.", 128),
        ("python_fib", "Write a concise Python function `def fib(n: int) -> int:` returning the n-th Fibonacci number.", 160),
        ("zh_moe", "用简洁的中文解释什么是混合专家模型（MoE），不超过80字。", 160),
        ("exact_copy", "Repeat this exact token verbatim and nothing else: XFLARE-SM120-734GBS-OK", 48),
    ]
    sanity = {}
    for name, prompt, mt in prompts:
        r = stream_chat(args.base_url, args.model, [{"role": "user", "content": prompt}], mt)
        sanity[name] = r
        preview = r["text"].replace("\n", " ")[:140]
        print(
            f"[T1.5 SANITY {name:10s}] tok={r['completion_tokens']:3d} ttft={r['ttft_ms']:6.1f}ms "
            f"dec={r['decode_tok_s']:6.2f} tok/s | {preview}",
            flush=True,
        )

    math_ok = "480" in sanity["math_480"]["text"]
    copy_ok = "XFLARE-SM120-734GBS-OK" in sanity["exact_copy"]["text"]
    code_ok = "def fib" in sanity["python_fib"]["text"]
    print(f"[T1.5 CHECKS] math_480={math_ok} exact_copy={copy_ok} python_fib={code_ok}", flush=True)

    # 2. Decode speed sweep (c=1, c=2, c=4)
    speed = {}
    bench_prompt = "Write a detailed technical explanation of how modern NVMe SSDs use PCIe Gen5 lanes, queues, and flash translation layers."
    for conc in (1, 2, 4):
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as ex:
            futs = [
                ex.submit(stream_chat, args.base_url, args.model, [{"role": "user", "content": f"[req {i}] {bench_prompt}"}], args.max_tokens)
                for i in range(conc)
            ]
            runs = [f.result() for f in futs]
        wall = time.perf_counter() - t0
        tot_toks = sum(r["completion_tokens"] for r in runs)
        agg_tok_s = round(tot_toks / max(wall, 1e-6), 2)
        mean_dec = round(sum(r["decode_tok_s"] for r in runs) / len(runs), 2)
        speed[f"c{conc}"] = {
            "wall_s": round(wall, 3),
            "total_completion_tokens": tot_toks,
            "aggregate_tok_s": agg_tok_s,
            "mean_per_req_decode_tok_s": mean_dec,
            "runs": [{k: v for k, v in r.items() if k != "text"} for r in runs],
        }
        print(f"[T1.5 SPEED c={conc}] wall={wall:.2f}s tot_tok={tot_toks} agg={agg_tok_s} tok/s per_req={mean_dec} tok/s", flush=True)

    payload = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "base_url": args.base_url,
        "model": args.model,
        "checks": {"math_480": math_ok, "exact_copy": copy_ok, "python_fib": code_ok},
        "sanity": sanity,
        "speed": speed,
        "status": "PASS" if (math_ok and copy_ok and code_ok) else "FAIL",
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(f"[T1.5] Saved report to {out_p} (status={payload['status']})", flush=True)
    return 0 if payload["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
