#!/usr/bin/env python3
"""Phase 2 Apples-to-Apples Full Benchmark Suite for XFlare (`phase2-ds41-s68-tuned`).

Runs against a fresh pure-Rust `xflare-serve` instance (after `drop_caches=3` for true cold boot):
  1. Cold boot time to `/v1/models` ready, VRAM usage, `MemAvailable`, `HugePages_Total`
  2. Greedy E2E accuracy (`tools/t15_e2e_verify.py`: math_480, python_fib, zh_moe, exact_copy)
  3. Apples-to-apples XTier `decode_speed.py` (`c=1, 2, 4`, 512 tokens, 2 rounds) via `low_cpu.sh`
  4. Apples-to-apples XTier `context_speed.py` (`64K, 256K, 512K`) via `low_cpu.sh`
  5. Apples-to-apples XTier `interleave_probe.py` (`228.8K`) via `low_cpu.sh`
  6. Clean SIGTERM shutdown + GPU/HugePage cleanup verification + `[xflare-cpu SUMMARY]` flamegraph extraction
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
import urllib.request


LOW_CPU = "/data/fast/workspaces/xtier/tools/low_cpu.sh"
XTIER_BENCH = "/data/fast/workspaces/xtier/bench"
MODEL_DIR = "/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017"
SERVED_NAME = "DeepSeek-V4.1-Flash-1017"


def run_cmd(cmd: list[str], *, timeout: int = 1800, check: bool = False) -> tuple[int, str]:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {cmd}\n{p.stdout[-2000:]}")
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


def wait_models(port: int, timeout_s: float = 180.0) -> tuple[bool, float]:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode())
                    if data.get("data"):
                        return True, round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.25)
    return False, round(time.monotonic() - t0, 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default="/data/fast/nvme1/xflare-env/cores/phase2-ds41-s68-tuned")
    ap.add_argument("--pool", default="/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json")
    ap.add_argument("--seed-profile", default="/data/fast/nvme1/xflare-env/xflare-seed-40l.json")
    ap.add_argument("--hot-slots", type=int, default=68)
    ap.add_argument("--port", type=int, default=39504)
    ap.add_argument("--lanes-per-node", type=int, default=8)
    ap.add_argument("--prestash-k", type=int, default=5)
    ap.add_argument("--drop-caches", action="store_true", help="Drop page caches before boot for true cold start")
    ap.add_argument("--skip-context", action="store_true")
    ap.add_argument("--skip-interleave", action="store_true")
    ap.add_argument("--tag", default="p2-s68-tuned")
    ap.add_argument("--out", default="/data/fast/workspaces/xflare/bench/results/phase2-s68-tuned-bench-20261205.json")
    args = ap.parse_args()

    out_dir = Path("/data/fast/workspaces/xflare/bench/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = Path(f"/data/fast/nvme1/xflare-env/{args.tag}-serve.log")

    # Ensure clean environment
    subprocess.run(["pkill", "-x", "xflare-serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    if args.drop_caches:
        subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=False)

    set_governor("performance")
    srv_proc = None
    results: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "tag": args.tag,
        "core": args.core,
        "hot_slots": args.hot_slots,
        "lanes_per_node": args.lanes_per_node,
        "prestash_k": args.prestash_k,
        "drop_caches": args.drop_caches,
    }

    try:
        cargo_target = os.environ.get("CARGO_TARGET_DIR", "/data/fast/nvme1/xflare-env/cargo-target")
        bin_path = str(Path(cargo_target) / "release" / "xflare-serve")
        if not Path(bin_path).is_file():
            bin_path = "/data/fast/workspaces/xflare/crates/xflare-runtime/target/release/xflare-serve"
        srv_cmd = [
            bin_path,
            "--core", args.core,
            "--pool", args.pool,
            "--bind", f"127.0.0.1:{args.port}",
            "--served-model-name", SERVED_NAME,
            "--lanes-per-node", str(args.lanes_per_node),
            "--hot-slots", str(args.hot_slots),
            "--prestash-k", str(args.prestash_k),
            "--no-nta",
        ]
        if Path(args.seed_profile).is_file():
            srv_cmd += ["--seed-profile", args.seed_profile]

        print(f"[P2] Launching: {' '.join(srv_cmd)}", flush=True)
        log_f = open(log_path, "w")
        t_boot0 = time.monotonic()
        srv_proc = subprocess.Popen(srv_cmd, stdout=log_f, stderr=subprocess.STDOUT)
        ok, ready_s = wait_models(args.port, timeout_s=180.0)
        if not ok:
            raise RuntimeError(f"xflare-serve failed to become ready in {ready_s}s; check {log_path}")

        mi = meminfo_kb()
        results["boot"] = {
            "ready_s": ready_s,
            "gpu_mem_mib": gpu_mem_mib(),
            "mem_available_gib": round(mi.get("MemAvailable", 0) / (1024 * 1024), 2),
            "anon_hugepages_gib": round(mi.get("AnonHugePages", 0) / (1024 * 1024), 2),
            "static_hugepages_total": mi.get("HugePages_Total", 0),
        }
        print(f"[P2 BOOT] ready={ready_s}s GPU={results['boot']['gpu_mem_mib']} MiB MemAvail={results['boot']['mem_available_gib']} GiB AnonHuge={results['boot']['anon_hugepages_gib']} GiB", flush=True)

        # 1. Greedy accuracy & coherence check
        e2e_json = out_dir / f"{args.tag}-e2e.json"
        rc, out = run_cmd([
            "bash", LOW_CPU, "python3", "/data/fast/workspaces/xflare/tools/t15_e2e_verify.py",
            "--base-url", f"http://127.0.0.1:{args.port}",
            "--model", SERVED_NAME,
            "--max-tokens", "128",
            "--out", str(e2e_json),
        ], timeout=300)
        print(out, flush=True)
        if e2e_json.is_file():
            results["e2e"] = json.loads(e2e_json.read_text())

        # 2. Apples-to-apples XTier decode_speed.py (c=1, 2, 4; 512 tokens, 2 rounds)
        results["decode_speed"] = {}
        for conc in (1, 2, 4):
            dec_json = out_dir / f"{args.tag}-decode-c{conc}.json"
            rc, out = run_cmd([
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/decode_speed.py",
                "--port", str(args.port),
                "--model", SERVED_NAME,
                "--concurrency", str(conc),
                "--tokens", "512",
                "--rounds", "2",
                "--out", str(dec_json),
            ], timeout=600)
            print(f"=== decode_speed c={conc} (rc={rc}) ===\n{out}", flush=True)
            if dec_json.is_file():
                results["decode_speed"][f"c{conc}"] = json.loads(dec_json.read_text())

        # 3. Apples-to-apples context_speed.py (64K, 256K, 512K)
        if not args.skip_context:
            ctx_json = out_dir / f"{args.tag}-context.json"
            rc, out = run_cmd([
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/context_speed.py",
                "--port", str(args.port),
                "--model", SERVED_NAME,
                "--tokenizer", MODEL_DIR,
                "--contexts", "65536,262144,524288",
                "--out", str(ctx_json),
            ], timeout=1800)
            print(f"=== context_speed (rc={rc}) ===\n{out}", flush=True)
            if ctx_json.is_file():
                results["context_speed"] = json.loads(ctx_json.read_text())

        # 4. Apples-to-apples interleave_probe.py (228.8K)
        if not args.skip_interleave:
            int_json = out_dir / f"{args.tag}-interleave.json"
            rc, out = run_cmd([
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/interleave_probe.py",
                "--port", str(args.port),
                "--model", SERVED_NAME,
                "--out", str(int_json),
            ], timeout=1200)
            print(f"=== interleave_probe (rc={rc}) ===\n{out}", flush=True)
            if int_json.is_file():
                results["interleave_probe"] = json.loads(int_json.read_text())

        # Snapshot Helios /metrics?format=json before shutdown (exact DSpark accept len & step timings!)
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/metrics?format=json", timeout=5.0) as r:
                results["helios_metrics"] = json.loads(r.read().decode())
                print("[P2 METRICS]", json.dumps(results["helios_metrics"])[:600], flush=True)
        except Exception as exc:
            print(f"[P2 METRICS] skipped: {exc}", flush=True)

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
            log_txt = log_path.read_text(errors="replace")
            summaries = [ln for ln in log_txt.splitlines() if "[xflare-cpu SUMMARY]" in ln or "[xflare-serve]" in ln or "KV cache" in ln]
            results["server_summary_lines"] = summaries[-30:]
            print("\n=== Server Summary Lines ===", flush=True)
            for ln in summaries[-15:]:
                print(" ", ln, flush=True)

        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
        print(f"\n[P2] Saved full benchmark report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
