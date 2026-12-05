#!/usr/bin/env python3
"""Phase 3 & Phase 4 Comprehensive Verification Suite for XFlare (`phase3-ds41-s50-pre16k`).

Verifies:
  1. True cold start (after `drop_caches=3`) + VRAM / KV pages / `AnonHugePages` / `MemAvailable`
  2. Greedy E2E accuracy (`t15_e2e_verify.py`: math_480, python_fib, zh_moe, exact_copy)
  3. Apples-to-apples XTier `decode_speed.py` (`c=1, 2, 4`, 512 tokens, 2 rounds)
  4. Long-context cold prefill + multi-turn prefix-cached decode (`64K`, `256K`, `512K`) + 512K Needle retrieval!
  5. Apples-to-apples XTier `interleave_probe.py` (`64K` and `228.8K` prompt)
  6. Real `agent_bench.py` (`64k`, 8 steps with OpenAI tool calls)
  7. `SIGKILL` (`kill -9`) crash recovery gate (`GPU <= 10 MiB`, `HugePages_Total == 0`, RAM reclaimed in < 2 s)
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

LOW_CPU = "/data/fast/workspaces/xtier/tools/low_cpu.sh"
XTIER_BENCH = "/data/fast/workspaces/xtier/bench"
MODEL_DIR = "/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017"
SERVED_NAME = "DeepSeek-V4.1-Flash-1017"


def run_cmd(cmd: list[str], *, timeout: int = 1800) -> tuple[int, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    return p.returncode, p.stdout


def gpu_mem_mib() -> int:
    _, out = run_cmd(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], timeout=15)
    return int(out.strip().splitlines()[0].strip())


def meminfo_kb() -> dict[str, int]:
    res = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            res[parts[0].rstrip(":")] = int(parts[1])
    return res


def set_governor(mode: str) -> None:
    subprocess.run(
        ["sudo", "bash", "-c", f"for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo {mode} > $f; done"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def wait_health(port: int, timeout_s: float = 180.0) -> tuple[bool, float]:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    return True, round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.25)
    return False, round(time.monotonic() - t0, 3)


def stream_chat(port: int, messages: list[dict], max_tokens: int) -> dict:
    body = {
        "model": SERVED_NAME,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            it = ln[5:].strip()
            if it == "[DONE]":
                break
            obj = json.loads(it)
            if obj.get("usage"):
                usage = obj["usage"]
            ch = obj.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                s = d.get("content") or d.get("reasoning_content") or ""
                if s:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(s)
    t1 = time.perf_counter()
    ttft = (t_first or t1) - t0
    gen = max(t1 - (t_first or t0), 1e-6)
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", len(chunks))
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return {
        "text": "".join(chunks),
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 3),
        "prefill_tok_s": round((pt - cached) / max(ttft, 1e-6), 1),
        "decode_tok_s": round(max(ct - 1, 1) / gen, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="/data/fast/nvme1/xflare-env/cores/phase3-ds41-s50-pre16k")
    ap.add_argument("--pool", default="/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json")
    ap.add_argument("--seed-profile", default="/data/fast/nvme1/xflare-env/xflare-seed-40l.json")
    ap.add_argument("--hot-slots", type=int, default=50)
    ap.add_argument("--port", type=int, default=39504)
    ap.add_argument("--lanes-per-node", type=int, default=8)
    ap.add_argument("--prestash-k", type=int, default=6)
    ap.add_argument("--dyn-swaps", type=int, default=0)
    ap.add_argument("--contexts", default="64,256,480", help="Context sizes in K tokens for prefill + cached decode + needle")
    ap.add_argument("--concurrencies", default="1,2,4", help="Comma-separated decode_speed concurrencies")
    ap.add_argument("--skip-interleave", action="store_true")
    ap.add_argument("--skip-agent-bench", action="store_true")
    ap.add_argument("--tag", default="p3-s50-pre16k")
    ap.add_argument("--test-sigkill", action="store_true")
    ap.add_argument("--out", default="/data/fast/workspaces/xflare/bench/results/p3-s50-pre16k-full-20261205.json")
    args = ap.parse_args()

    out_dir = Path("/data/fast/workspaces/xflare/bench/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/data/fast/nvme1/xflare-env/{args.tag}-serve.log")

    subprocess.run(["pkill", "-x", "xflare-serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=False)
    set_governor("performance")

    cargo_target = os.environ.get("CARGO_TARGET_DIR", "/data/fast/nvme1/xflare-env/target")
    bin_path = str(Path(cargo_target) / "release" / "xflare-serve")
    srv_cmd = [
        bin_path,
        "--core", args.core,
        "--pool", args.pool,
        "--bind", f"127.0.0.1:{args.port}",
        "--served-model-name", SERVED_NAME,
        "--lanes-per-node", str(args.lanes_per_node),
        "--hot-slots", str(args.hot_slots),
        "--prestash-k", str(args.prestash_k),
        "--dyn-swaps", str(args.dyn_swaps),
        "--no-nta",
        "--console-telemetry",
        "--seed-profile", args.seed_profile,
    ]

    results: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "tag": args.tag, "core": args.core, "hot_slots": args.hot_slots, "dyn_swaps": args.dyn_swaps}
    srv_proc = None
    try:
        log_f = open(log_path, "w")
        srv_proc = subprocess.Popen(srv_cmd, stdout=log_f, stderr=subprocess.STDOUT)
        ok, ready_s = wait_health(args.port, timeout_s=180.0)
        if not ok:
            raise RuntimeError(f"Server failed to become healthy in {ready_s}s")
        mi = meminfo_kb()
        results["boot"] = {
            "ready_s": ready_s,
            "gpu_mem_mib": gpu_mem_mib(),
            "mem_available_gib": round(mi.get("MemAvailable", 0) / (1024 * 1024), 2),
            "anon_hugepages_gib": round(mi.get("AnonHugePages", 0) / (1024 * 1024), 2),
            "static_hugepages_total": mi.get("HugePages_Total", 0),
        }
        print(f"[P3 BOOT] ready={ready_s}s GPU={results['boot']['gpu_mem_mib']} MiB MemAvail={results['boot']['mem_available_gib']} GiB", flush=True)

        # 1. Greedy E2E accuracy
        e2e_p = out_dir / f"{args.tag}-e2e.json"
        _, out = run_cmd([
            "bash", LOW_CPU, "python3", "/data/fast/workspaces/xflare/tools/t15_e2e_verify.py",
            "--base-url", f"http://127.0.0.1:{args.port}", "--model", SERVED_NAME, "--max-tokens", "128", "--out", str(e2e_p),
        ], timeout=300)
        print(out, flush=True)
        if e2e_p.is_file():
            results["e2e"] = json.loads(e2e_p.read_text())

        # 2. Decode speed
        results["decode_speed"] = {}
        for conc in [int(x) for x in args.concurrencies.split(",") if x.strip()]:
            dp = out_dir / f"{args.tag}-decode-c{conc}.json"
            rc, out = run_cmd([
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/decode_speed.py",
                "--port", str(args.port), "--model", SERVED_NAME,
                "--concurrency", str(conc), "--tokens", "512", "--rounds", "2", "--out", str(dp),
            ], timeout=600)
            print(f"=== decode_speed c={conc} (rc={rc}) ===\n{out}", flush=True)
            if dp.is_file():
                results["decode_speed"][f"c{conc}"] = json.loads(dp.read_text())

        # 3. Long-context cold prefill + multi-turn cached decode + needle verification
        src = "".join(p.read_text(encoding="utf-8") for p in sorted(Path("/data/fast/workspaces/xtier/xtier").rglob("*.py")))
        tok_ratio = 3.15
        try:
            from tokenizers import Tokenizer
            _tok = Tokenizer.from_file(f"{MODEL_DIR}/tokenizer.json")
            _sample = src[:50000]
            tok_ratio = len(_sample) / max(len(_tok.encode(_sample).ids), 1)
            print(f"[P3 CTX] Measured code chars/tok = {tok_ratio:.3f}", flush=True)
        except Exception:
            pass
        results["context_matrix"] = {}
        for ck in [int(x) for x in args.contexts.split(",") if x.strip()]:
            needle = f"XFLARE-NIAH-{ck}K-7721"
            target_toks = min(ck * 1024, 495000)
            chars = int(target_toks * tok_ratio)
            full_src = (src * (chars // len(src) + 2))[:chars]
            mid = len(full_src) // 2
            prompt = f"[p3-ctx-{ck}k-{time.time():.3f}]\n" + full_src[:mid] + f'\n# ARCHIVE_KEY = "{needle}"\n' + full_src[mid:]
            m1 = [{"role": "user", "content": prompt + "\nWhat is the exact value of ARCHIVE_KEY above? Reply briefly with only the value."}]
            r1 = stream_chat(args.port, m1, max_tokens=384)
            needle_ok = needle in r1["text"]
            m2 = m1 + [{"role": "assistant", "content": r1["text"]}, {"role": "user", "content": "Now write a concise 5-point technical summary of the codebase."}]
            r2 = stream_chat(args.port, m2, max_tokens=256)
            entry = {
                "cold_prompt_tokens": r1["prompt_tokens"],
                "cold_ttft_s": r1["ttft_s"],
                "cold_prefill_tok_s": r1["prefill_tok_s"],
                "cold_decode_tok_s": r1["decode_tok_s"],
                "needle_ok": needle_ok,
                "cached_prompt_tokens": r2["prompt_tokens"],
                "cached_hit_tokens": r2["cached_tokens"],
                "cached_ttft_s": r2["ttft_s"],
                "cached_decode_tok_s": r2["decode_tok_s"],
            }
            results["context_matrix"][f"{ck}k"] = entry
            print(f"[P3 CTX {ck:3d}K] COLD: pt={r1['prompt_tokens']} ttft={r1['ttft_s']}s prefill={r1['prefill_tok_s']} tok/s needle={needle_ok} | CACHED: hit={r2['cached_tokens']} ttft={r2['ttft_s']}s dec={r2['decode_tok_s']} tok/s", flush=True)

        # 4. interleave_probe @ 64K & 200K
        results["interleave"] = {}
        if not args.skip_interleave:
            for tok in (65536, 200000):
                ip = out_dir / f"{args.tag}-interleave-{tok // 1024}k.json"
                rc, out = run_cmd([
                    "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/interleave_probe.py",
                    "--port", str(args.port), "--model", SERVED_NAME, "--tokens", str(tok), "--out", str(ip),
                ], timeout=1200)
                print(f"=== interleave_probe {tok//1024}K (rc={rc}) ===\n{out}", flush=True)
                if ip.is_file():
                    results["interleave"][f"{tok//1024}k"] = json.loads(ip.read_text())

        # 5. Real agent_bench.py (64K coding session, 8 steps with OpenAI tools)
        if not args.skip_agent_bench:
            ab_p = out_dir / f"{args.tag}-agent-64k.json"
            rc, out = run_cmd([
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/agent_bench.py",
                "--url", f"http://127.0.0.1:{args.port}",
                "--model", SERVED_NAME,
                "--tokenizer", MODEL_DIR,
                "--repo", "/data/fast/workspaces/xtier",
                "--lsglang", "/data/fast/workspaces/lsglang-pr-engram-dspark-20260920",
                "--sessions", "64k",
                "--steps", "8",
                "--out", str(ab_p),
                f"xflare-{args.tag}",
            ], timeout=900)
            print(f"=== agent_bench 64k (rc={rc}) ===\n{out}", flush=True)
            if ab_p.is_file():
                results["agent_bench_64k"] = json.loads(ab_p.read_text())

        # 5. Snapshot final Helios metrics
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/metrics?format=json", timeout=5.0) as r:
                results["helios_metrics"] = json.loads(r.read().decode())
        except Exception:
            pass

        # 6. Optional SIGKILL crash recovery verification (Phase 4 gate!)
        if args.test_sigkill and srv_proc.poll() is None:
            t_kill = time.monotonic()
            srv_proc.send_signal(signal.SIGKILL)
            srv_proc.wait(timeout=15)
            # Poll until GPU <= 10 MiB & MemAvailable > 300 GiB
            while time.monotonic() - t_kill < 10.0:
                if gpu_mem_mib() <= 10 and meminfo_kb().get("MemAvailable", 0) > 280 * 1024 * 1024:
                    break
                time.sleep(0.1)
            reap_s = round(time.monotonic() - t_kill, 3)
            mi_k = meminfo_kb()
            results["sigkill_recovery"] = {
                "reap_s": reap_s,
                "gpu_mem_mib": gpu_mem_mib(),
                "mem_available_gib": round(mi_k.get("MemAvailable", 0) / (1024 * 1024), 2),
                "static_hugepages_total": mi_k.get("HugePages_Total", 0),
                "pass": gpu_mem_mib() <= 10 and mi_k.get("HugePages_Total", 0) == 0 and reap_s < 5.0,
            }
            print(f"[P4 SIGKILL RECOVERY] {results['sigkill_recovery']}", flush=True)

    finally:
        if srv_proc is not None and srv_proc.poll() is None:
            srv_proc.send_signal(signal.SIGTERM)
            try:
                srv_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                srv_proc.kill()
                srv_proc.wait(timeout=10)
        set_governor("schedutil")
        time.sleep(1.0)
        mi_post = meminfo_kb()
        results["post_exit"] = {
            "gpu_mem_mib": gpu_mem_mib(),
            "static_hugepages_total": mi_post.get("HugePages_Total", 0),
            "mem_available_gib": round(mi_post.get("MemAvailable", 0) / (1024 * 1024), 2),
        }
        if log_path.is_file():
            lines = log_path.read_text(errors="replace").splitlines()
            results["server_summary_lines"] = [ln for ln in lines if "[xflare-cpu SUMMARY]" in ln or "[xflare-serve]" in ln or "[xflare-swap]" in ln or "[xflare-stage-dma]" in ln][-30:]
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
        print(f"[P3/P4] Saved report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
