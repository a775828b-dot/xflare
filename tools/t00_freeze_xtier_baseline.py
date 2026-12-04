#!/usr/bin/env python3
"""T0.0: Freeze live XTier v0.1.15 baseline on the target RTX PRO 5000 host using exact WebUI console defaults.
Never modifies /data/fast/workspaces/xtier or /data/fast/workspaces/qwen-runtime.
All benchmark clients run via /data/fast/workspaces/xtier/tools/low_cpu.sh (CPUWeight=1).
"""
import json, os, signal, subprocess, sys, time, urllib.request
from pathlib import Path

sys.path.insert(0, "/data/fast/workspaces/qwen-runtime")
sys.path.insert(0, "/data/fast/workspaces/xtier")
import xtier_launcher

PORT = 18190
MODEL_DIR = "/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017"
SERVED = "DeepSeek-V4.1-Flash-1017"
LOW_CPU = "/data/fast/workspaces/xtier/tools/low_cpu.sh"
XTIER_PY = "/data/fast/workspaces/xtier-dev/env/bin/python"
BENCH_DIR = "/data/fast/workspaces/xtier/bench"
OUT_DIR = Path("/data/fast/nvme1/xflare-env/tmp/t00_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FINAL_JSON = Path("/data/fast/workspaces/xflare/bench/baselines/xtier-v0115-20261205.json")
FINAL_JSON.parent.mkdir(parents=True, exist_ok=True)

def sh(cmd, timeout=1200):
    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {"rc": p.returncode, "elapsed_s": round(time.monotonic() - t0, 3),
            "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:]}

def gpu_mem_mib():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return int(out.splitlines()[0])

def wait_ready(timeout_s=480):
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{PORT}/v1/models"
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(1.0)
    raise RuntimeError("XTier server did not become ready in time")

def main():
    m = xtier_launcher.MODELS["ds41"]
    defaults = {opt["key"]: opt["default"] for opt in m["options"]}
    env, cmd = m["build"](defaults, PORT)
    full_env = os.environ.copy()
    full_env.update(env)

    # Drop page cache first for true cold-start timing
    subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=True)
    log_path = OUT_DIR / "xtier_server.log"
    log_f = open(log_path, "wb")

    # Launch inside a high-weight systemd user scope matching production isolation
    launch_cmd = [
        "systemd-run", "--user", "--scope", "--unit=xflare-t00-baseline",
        "-p", "CPUWeight=10000", *cmd
    ]
    print(f"[T0.0] Launching XTier DS4.1 on :{PORT} ...", flush=True)
    t_start = time.monotonic()
    proc = subprocess.Popen(launch_cmd, env=full_env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)

    results = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "defaults": defaults,
        "cmd": cmd,
        "env_subset": {k: env[k] for k in sorted(env) if k.startswith(("XTIER","SGLANG","DSPARK","BATCH","CONTEXT","KV_POOL"))},
    }
    try:
        cold_s = wait_ready(480)
        results["cold_start_s"] = cold_s
        results["gpu_mib_loaded"] = gpu_mem_mib()
        print(f"[T0.0] READY in {cold_s:.2f}s, GPU={results['gpu_mib_loaded']} MiB", flush=True)

        # 1. decode_speed (c=1, 2, 4; 512 tokens, 2 rounds)
        results["decode_speed"] = {}
        for c in (1, 2, 4):
            out_f = OUT_DIR / f"decode_c{c}.json"
            print(f"[T0.0] Running decode_speed c={c} ...", flush=True)
            r = sh([LOW_CPU, XTIER_PY, f"{BENCH_DIR}/decode_speed.py",
                    "--port", str(PORT), "--model", SERVED,
                    "--tokens", "512", "--concurrency", str(c), "--rounds", "2",
                    "--out", str(out_f)], timeout=600)
            data = json.loads(out_f.read_text()) if out_f.exists() else None
            results["decode_speed"][f"c{c}"] = {"run": r, "data": data}
            print(f"  c={c} rc={r['rc']} elapsed={r['elapsed_s']}s", flush=True)

        # 2. context_speed (64K, 256K, 500K cold prefill + cached non-Recall decode!)
        ctx_out = OUT_DIR / "context_speed.json"
        print("[T0.0] Running context_speed 64K,256K,500K ...", flush=True)
        r_ctx = sh([LOW_CPU, XTIER_PY, f"{BENCH_DIR}/context_speed.py",
                    "--port", str(PORT), "--model", SERVED, "--tokenizer", MODEL_DIR,
                    "--contexts", "65536,262144,512000", "--output", "256",
                    "--warmup", "16384", "--repeats", "1",
                    "--out", str(ctx_out)], timeout=900)
        results["context_speed"] = {
            "run": r_ctx,
            "data": json.loads(ctx_out.read_text()) if ctx_out.exists() else None,
        }
        print(f"  context_speed rc={r_ctx['rc']} elapsed={r_ctx['elapsed_s']}s", flush=True)

        # 3. interleave_probe (48K chunk / interval 72 preemption pause)
        il_out = OUT_DIR / "interleave.json"
        print("[T0.0] Running interleave_probe ...", flush=True)
        r_il = sh([LOW_CPU, XTIER_PY, f"{BENCH_DIR}/interleave_probe.py",
                   "--port", str(PORT), "--model", SERVED,
                   "--tokens", "200000", "--out", str(il_out)], timeout=600)
        results["interleave_probe"] = {
            "run": r_il,
            "data": json.loads(il_out.read_text()) if il_out.exists() else None,
        }
        print(f"  interleave_probe rc={r_il['rc']} elapsed={r_il['elapsed_s']}s", flush=True)

        # 4. agent_bench (1 full round across 64K..500K sessions)
        ag_out = OUT_DIR / "agent_bench_r1.json"
        print("[T0.0] Running agent_bench (1 round, 64K..500K) ...", flush=True)
        r_ag = sh([LOW_CPU, XTIER_PY, f"{BENCH_DIR}/agent_bench.py",
                   "t00-r1", "--url", f"http://127.0.0.1:{PORT}",
                   "--model", SERVED, "--tokenizer", MODEL_DIR,
                   "--repo", "/data/fast/workspaces/xtier",
                   "--context-limit", "524288",
                   "--out", str(ag_out)], timeout=1200)
        results["agent_bench_r1"] = {
            "run": r_ag,
            "data": json.loads(ag_out.read_text()) if ag_out.exists() else None,
        }
        print(f"  agent_bench rc={r_ag['rc']} elapsed={r_ag['elapsed_s']}s", flush=True)
        results["gpu_mib_peak_end"] = gpu_mem_mib()

    finally:
        print("[T0.0] Stopping XTier server cleanly ...", flush=True)
        subprocess.run(["systemctl", "--user", "stop", "xflare-t00-baseline.scope"], capture_output=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        time.sleep(3)
        rel = sh(["sudo", "/usr/local/sbin/home-server-release-model-memory"], timeout=60)
        results["cleanup"] = rel
        results["gpu_mib_after"] = gpu_mem_mib()
        FINAL_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
        print(f"[T0.0] Saved frozen baseline to {FINAL_JSON} (GPU after={results['gpu_mib_after']} MiB)", flush=True)

if __name__ == "__main__":
    main()
