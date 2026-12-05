#!/usr/bin/env python3
"""ABI v5 Unified Super-Core Production Endurance, Multi-Scale Agent Bench (64K + 256K) & SIGKILL Gate."""
from __future__ import annotations

import json
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

LOW_CPU = "/data/fast/workspaces/xtier/tools/low_cpu.sh"
XTIER_BENCH = "/data/fast/workspaces/xtier/bench"
MODEL_DIR = "/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017"
SERVED = "DeepSeek-V4.1-Flash-1017"
PORT = 39504
LOG = Path("/data/fast/nvme1/xflare-env/logs/p4-v5-endurance-serve.log")
OUT = Path("/data/fast/workspaces/xflare/bench/results/p4-v5-endurance-20261205.json")


def gpu_mem_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    )
    return int(out.strip().splitlines()[0].strip())


def meminfo_kb() -> dict[str, int]:
    res = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        p = ln.split()
        if len(p) >= 2:
            res[p[0].rstrip(":")] = int(p[1])
    return res


def set_governor(mode: str) -> None:
    subprocess.run(
        ["sudo", "bash", "-c", f"for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo {mode} > $f; done"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> int:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pkill", "-x", "xflare-serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)
    subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=False)
    set_governor("performance")

    cmd = [
        "/data/fast/nvme1/xflare-env/target/release/xflare-serve",
        "--core", "/data/fast/nvme1/xflare-env/cores/phase35-ds41-s50-pre16k-dyn",
        "--pool", "/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json",
        "--bind", f"127.0.0.1:{PORT}",
        "--served-model-name", SERVED,
        "--lanes-per-node", "8",
        "--hot-slots", "50",
        "--prestash-k", "6",
        "--dyn-swaps", "4",
        "--no-nta",
        "--console-telemetry",
        "--seed-profile", "/data/fast/nvme1/xflare-env/xflare-seed-40l.json",
    ]
    res: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "core": "phase35-ds41-s50-pre16k-dyn"}
    proc = None
    try:
        lf = open(LOG, "w")
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 180.0:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2.0) as r:
                    if r.status == 200:
                        break
            except Exception:
                pass
            time.sleep(0.25)
        ready_s = round(time.monotonic() - t0, 3)
        mi0 = meminfo_kb()
        res["boot"] = {
            "ready_s": ready_s,
            "gpu_mem_mib": gpu_mem_mib(),
            "mem_available_mib": mi0.get("MemAvailable", 0) // 1024,
            "static_hugepages_total": mi0.get("HugePages_Total", 0),
        }
        print("[ENDURANCE BOOT]", res["boot"], flush=True)

        # 1. Sustained c=4 x 5 rounds under ABI v5 dynamic hot-slot swap
        dp = Path("/data/fast/workspaces/xflare/bench/results/p4-v5-c4-5rounds-20261205.json")
        out = subprocess.check_output(
            [
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/decode_speed.py",
                "--port", str(PORT), "--model", SERVED,
                "--concurrency", "4", "--tokens", "512", "--rounds", "5", "--out", str(dp),
            ],
            text=True,
            timeout=600,
        )
        print("=== c=4 x 5 rounds ===\n" + out, flush=True)
        mi1 = meminfo_kb()
        res["c4_5rounds"] = json.loads(dp.read_text())
        res["mem_after_c4_mib"] = mi1.get("MemAvailable", 0) // 1024

        # 2. Multi-scale coding agent_bench (64K + 256K, 8 steps each, OpenAI tools)
        ab_p = Path("/data/fast/workspaces/xflare/bench/results/p4-v5-agent-64k-256k-20261205.json")
        out = subprocess.check_output(
            [
                "bash", LOW_CPU, "python3", f"{XTIER_BENCH}/agent_bench.py",
                "--url", f"http://127.0.0.1:{PORT}",
                "--model", SERVED,
                "--tokenizer", MODEL_DIR,
                "--repo", "/data/fast/workspaces/xtier",
                "--lsglang", "/data/fast/workspaces/lsglang-pr-engram-dspark-20260920",
                "--sessions", "64k,256k",
                "--steps", "8",
                "--out", str(ab_p),
                "xflare-v5-64k-256k",
            ],
            text=True,
            timeout=1200,
        )
        print("=== agent_bench 64k,256k ===\n" + out, flush=True)
        mi2 = meminfo_kb()
        res["agent_bench_64k_256k"] = json.loads(ab_p.read_text())
        res["mem_after_agent_mib"] = mi2.get("MemAvailable", 0) // 1024

        # 3. SIGKILL recovery directly under active ABI v5 swapper
        t_kill = time.monotonic()
        proc.send_signal(signal.SIGKILL)
        proc.wait(timeout=15)
        while time.monotonic() - t_kill < 12.0:
            if gpu_mem_mib() <= 10 and meminfo_kb().get("MemAvailable", 0) > 300 * 1024 * 1024:
                break
            time.sleep(0.1)
        reap_s = round(time.monotonic() - t_kill, 3)
        mi_k = meminfo_kb()
        res["sigkill_v5"] = {
            "reap_s": reap_s,
            "gpu_mem_mib": gpu_mem_mib(),
            "mem_available_gib": round(mi_k.get("MemAvailable", 0) / (1024 * 1024), 2),
            "static_hugepages_total": mi_k.get("HugePages_Total", 0),
            "pass": gpu_mem_mib() <= 10 and mi_k.get("HugePages_Total", 0) == 0 and reap_s < 5.0,
        }
        print("[SIGKILL V5]", res["sigkill_v5"], flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
        set_governor("schedutil")
        if LOG.is_file():
            lines = LOG.read_text(errors="replace").splitlines()
            res["swap_log_tail"] = [ln for ln in lines if "dyn_swaps=" in ln or "[xflare-swap]" in ln][-12:]
        OUT.write_text(json.dumps(res, indent=2) + "\n")
        print("[ENDURANCE] Saved ->", OUT, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
