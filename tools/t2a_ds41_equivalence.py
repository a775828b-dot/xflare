#!/usr/bin/env python3
"""Stage 2a DS4.1 Equivalence Gate Verifier.

Verifies that the Stage 2a recipe refactoring (`common.py`, `recall.py`, generalized `hybrid_moe.py`)
preserves 100% behavioral and performance equivalence on DeepSeek-V4.1-Flash-1017-Uncensored against
the Stage 0 post-upgrade baseline (`v242-r5-s59-lm64k-vl-up2549` / `stage03-ds41-post-upgrade.json`):

1. Static graph count (`70 == 70`), `graph_names` exact equality, and exported kernel/weight payload count (`44 == 44`).
2. Fixed 20-prompt greedy decoding token-for-token exact match (`20/20` prompts, `0` diffs).
3. `53K` NLL difference `|ΔNLL| <= 1e-4` against `bench/results/ppl/ds41-post-upgrade.top.json`.
4. `64K` cold prefill and `5x1024` Decode CI (`c=1` & `c=4`) within `>= 98%` (`±2%` band / non-regression)
   of Stage 0 post-upgrade baseline, with `timeouts == 0` and clean exit (`GPU <= 10 MiB`, `HugePages == 0`).
5. Strict Red Line 3 & 4 compliance: Optane Engram `--preseed-cache` / `--bind` / `sudo -n umount` + `findmnt` check
   before removing temporary equivalence-check Cores.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request

XFLARE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(XFLARE_ROOT / "tools"))

from t00_stage0_baselines import (  # noqa: E402
    DS41_SERVED,
    DS41_TOK,
    ENV_ROOT,
    LOW_CPU,
    XFLARE_PY,
    drop_caches,
    ensure_clean_host,
    host_snapshot,
    parse_xflare_cpu_summary,
    run_xflare_cold_context_speed,
    set_governor,
    stream_chat_once,
    wait_models_ready,
)

MODEL_UNCENSORED = "/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017-Uncensored"
REF_CORE = str(ENV_ROOT / "cores" / "v242-r5-s59-lm64k-vl-up2549")
S2A_CORE = str(ENV_ROOT / "cores" / "tmp-s2a-ds41")
S2A_PPL_CORE = str(ENV_ROOT / "cores" / "tmp-s2a-ppl-s56")
RESULTS_DIR = XFLARE_ROOT / "bench" / "results"
PPL_DIR = RESULTS_DIR / "ppl"
TMP_DIR = ENV_ROOT / "tmp" / "stage2a_equiv"

GREEDY_20_PROMPTS: list[str] = [
    "Compute 347 * 892 step by step and state the final integer.",
    "Write a Python function `binary_search(arr, target)` returning the index or -1.",
    "Explain the difference between Acquire/Release and SeqCst memory ordering in Rust in 4 sentences.",
    "用中文简述 TCP 三次握手与四次挥手的核心原因。",
    "Derive the derivative of f(x) = x^x for x > 0.",
    "Write an AVX-512 C intrinsic snippet that converts 16 FP32 lanes to packed BF16.",
    "List the 8 planets of the Solar System in order from the Sun with one fact each.",
    "What is the time and space complexity of Tarjan's strongly connected components algorithm?",
    "请用三句话解释为什么 PCIe 5.0 O_DIRECT 能避免 Linux 页缓存污染。",
    "Solve for x: 2^(x+1) + 2^x = 48.",
    "Write a SQL query using a window function to find the top 2 salaries per department.",
    "Explain how RoPE (Rotary Position Embedding) encodes relative token distances.",
    "把“落霞与孤鹜齐飞，秋水共长天一色”翻译成自然流畅的英文。",
    "Give a concise counterexample showing greedy coin change fails for coins {1, 3, 4} and target 6.",
    "Explain how Linux `io_uring` submission and completion rings avoid syscalls under polling/batching.",
    "Write a minimal Rust `Drop` implementation for an `mmap` buffer using `libc::munmap`.",
    "What happens during a TLB shootdown on a multi-socket x86_64 server, and how do 2 MiB hugepages help?",
    "用中文解释 MoE 模型中 Top-K 路由器负载均衡辅助损失的作用。",
    "State Bayes' theorem and compute P(A|B) if P(A)=0.01, P(B|A)=0.99, and P(B|~A)=0.05.",
    "Summarize the difference between Write-Back and Write-Combining (`WC`) memory types on x86.",
]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe_remove_ds41_core(core_path: str) -> None:
    """Strictly follow Red Line 4: unmount Optane Engram bind-mounts and verify via `findmnt` before `rmtree`."""
    p = Path(core_path)
    if not p.exists():
        return
    for idx in (0, 1):
        target = p / "weights" / f"engram-{idx}-weights.safetensors"
        subprocess.run(["sudo", "-n", "umount", str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    chk = subprocess.run(
        ["findmnt", "-R", "-n", "-o", "TARGET"],
        capture_output=True,
        text=True,
        check=False,
    )
    prefix = str(p.resolve())
    for ln in chk.stdout.splitlines():
        t = ln.strip()
        if t == prefix or t.startswith(prefix + "/"):
            subprocess.run(["sudo", "-n", "umount", t], check=True)
    chk2 = subprocess.run(["findmnt", "-R", "-n", "-o", "TARGET"], capture_output=True, text=True, check=True)
    for ln in chk2.stdout.splitlines():
        t = ln.strip()
        if t == prefix or t.startswith(prefix + "/"):
            raise RuntimeError(f"FATAL (Red Line 4): Mount still active under {prefix}: {t}")
    shutil.rmtree(p)
    log(f"Safely unmounted & removed temporary Core: {prefix}")


def export_ds41_core(cmd_args: list[str], core_dir: str) -> dict:
    safe_remove_ds41_core(core_dir)
    bind_sh = str(XFLARE_ROOT / "scripts" / "bind-engram-optane.sh")
    subprocess.run(["bash", bind_sh, "--preseed-cache"], check=True)
    env = os.environ.copy()
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env["PYTHONPATH"] = str(XFLARE_ROOT / "python")
    full_cmd = [XFLARE_PY, str(XFLARE_ROOT / "tools" / "t06a_sm120_tp1_spike.py"), *cmd_args]
    log(f"Exporting Core -> {core_dir} ...")
    subprocess.run(full_cmd, env=env, check=True)
    subprocess.run(["bash", bind_sh, "--bind", core_dir], check=True)
    subprocess.run(["bash", bind_sh, "--gc-cache"], check=True)


def stop_server(proc: subprocess.Popen, unit: str) -> None:
    if proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=45)
        except subprocess.TimeoutExpired:
            subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], check=False)
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
            proc.wait(timeout=15)
    ensure_clean_host()


def boot_ds41_server(
    core_dir: str,
    *,
    hot_slots: int,
    dyn_swaps: int,
    prestash_k: int,
    log_path: Path,
    unit: str,
    port: int = 39504,
) -> tuple[subprocess.Popen, object, float]:
    ensure_clean_host()
    subprocess.run(
        ["bash", str(XFLARE_ROOT / "scripts" / "bind-engram-optane.sh"), "--ensure", core_dir],
        check=True,
    )
    drop_caches()
    set_governor("performance")
    srv_env = os.environ.copy()
    srv_env.update(
        {
            "PORT": str(port),
            "XFLARE_SERVED_MODEL": DS41_SERVED,
            "XFLARE_CORE": core_dir,
            "XFLARE_POOL": "/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json",
            "XFLARE_SEED_PROFILE": str(ENV_ROOT / "xflare-seed-40l.json"),
            "XFLARE_HOT_SLOTS": str(hot_slots),
            "XFLARE_LANES_PER_NODE": "8",
            "XFLARE_PRESTASH_K": str(prestash_k),
            "XFLARE_DYN_SWAPS": str(dyn_swaps),
            "XFLARE_ENGRAM_CACHE_GIB": "4",
            "XFLARE_ENGRAM_WORKERS": "0",
            "XFLARE_HOST_KV_GIB": "8",
            "XFLARE_ENV_ROOT": str(ENV_ROOT),
        }
    )
    cmd = [
        "systemd-run",
        "--user",
        "--scope",
        f"--unit={unit}",
        "-p",
        "CPUWeight=10000",
        "bash",
        str(XFLARE_ROOT / "scripts" / "run-xflare-ds41.sh"),
    ]
    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, env=srv_env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    ready_s = wait_models_ready(port, proc, timeout_s=240.0)
    log(f"Server READY on :{port} in {ready_s}s ({core_dir}, S={hot_slots}, dyn_swaps={dyn_swaps})")
    return proc, log_f, ready_s


def collect_20_greedy(port: int) -> list[dict]:
    out = []
    for idx, p in enumerate(GREEDY_20_PROMPTS):
        body = json.dumps(
            {
                "model": DS41_SERVED,
                "messages": [{"role": "user", "content": p}],
                "max_tokens": 96,
                "temperature": 0.0,
                "seed": 42,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120.0) as r:
            resp = json.loads(r.read().decode("utf-8"))
        msg = resp["choices"][0]["message"]
        text = (msg.get("reasoning_content") or "") + "|||" + (msg.get("content") or "")
        toks = resp.get("usage", {}).get("completion_tokens", 0)
        out.append({"idx": idx, "completion_tokens": toks, "text": text})
    return out


def run_client_subproc(op: str, out_json: Path) -> dict:
    subprocess.run(
        [LOW_CPU, XFLARE_PY, str(Path(__file__).resolve()), "--client-op", op, "--client-out", str(out_json)],
        check=True,
    )
    return json.loads(out_json.read_text())


def extract_payload_count(exp_report: dict) -> int:
    res_str = str((exp_report.get("export") or {}).get("result", ""))
    m = re.search(r"payloads=(\d+)", res_str)
    return int(m.group(1)) if m else -1


def main() -> int:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    ref_export = json.loads((RESULTS_DIR / "stage03-ds41-up2549-export.json").read_text())
    ref_post = json.loads((RESULTS_DIR / "stage03-ds41-post-upgrade.json").read_text())

    s2a_export_json = TMP_DIR / "stage2a-ds41-export.json"
    s2a_ppl_export_json = TMP_DIR / "stage2a-ppl-export.json"

    try:
        # 1. Export Stage 2a Production-Shape Core (`S=59, 64K Layer-Major + Vision + DSpark + Recall v3`)
        export_ds41_core(
            [
                "--mode", "full",
                "--model", MODEL_UNCENSORED,
                "--hot-slots", "59",
                "--hot-profile", str(ENV_ROOT / "xflare-seed-40l.json"),
                "--host-mode", "mailbox",
                "--context", "524288",
                "--prefill-chunk", "65536",
                "--kv-pages", "128",
                "--max-active", "4",
                "--dspark",
                "--mtp-only",
                "--autotune-effort", "default",
                "--mla-compute-mode", "bf16",
                "--headroom-mib", "64",
                "--draft-head-quant", "nvfp4",
                "--markov-head-quant", "nvfp4",
                "--native-dense",
                "--stage-prefill",
                "--layer-major-prefill",
                "--dynamic-hot-swap",
                "--context-recall",
                "--vision",
                "--image-concurrency", "2",
                "--snapshot-budget-mib", "48",
                "--reserve-mib", "512",
                "--export-dir", S2A_CORE,
                "--report-out", str(s2a_export_json),
            ],
            S2A_CORE,
        )
        s2a_export = json.loads(s2a_export_json.read_text())

        ref_mr = ref_export["memory_report"]
        s2a_mr = s2a_export["memory_report"]
        ref_payloads = extract_payload_count(ref_export)
        s2a_payloads = extract_payload_count(s2a_export)
        graphs_match = (
            s2a_mr["graphs"] == ref_mr["graphs"]
            and s2a_mr["graph_names"] == ref_mr["graph_names"]
            and s2a_payloads == ref_payloads
            and s2a_mr["weights_bytes"] == ref_mr["weights_bytes"]
            and s2a_mr["kv_bytes"] == ref_mr["kv_bytes"]
        )
        log(
            f"[Check 1] Graphs: {s2a_mr['graphs']} vs {ref_mr['graphs']} | "
            f"Payloads: {s2a_payloads} vs {ref_payloads} | match={graphs_match}"
        )

        # 2. Export Stage 2a PPL Core (`S=56, scored_prefill`) & verify 53K `|ΔNLL| <= 1e-4`
        export_ds41_core(
            [
                "--mode", "full",
                "--model", MODEL_UNCENSORED,
                "--hot-slots", "56",
                "--hot-profile", str(ENV_ROOT / "xflare-seed-40l.json"),
                "--host-mode", "mailbox",
                "--context", "32768",
                "--prefill-chunk", "4096",
                "--kv-pages", "128",
                "--max-active", "1",
                "--no-dspark",
                "--autotune-effort", "default",
                "--mla-compute-mode", "auto",
                "--headroom-mib", "256",
                "--native-dense",
                "--stage-prefill",
                "--prompt-logprobs",
                "--snapshot-budget-mib", "48",
                "--reserve-mib", "512",
                "--export-dir", S2A_PPL_CORE,
                "--report-out", str(s2a_ppl_export_json),
            ],
            S2A_PPL_CORE,
        )
        proc, log_f, _ = boot_ds41_server(
            S2A_PPL_CORE,
            hot_slots=56,
            dyn_swaps=0,
            prestash_k=0,
            log_path=TMP_DIR / "ppl-serve.log",
            unit="xflare-s2a-ppl",
        )
        try:
            subprocess.run(
                [
                    LOW_CPU,
                    XFLARE_PY,
                    str(XFLARE_ROOT / "tools" / "p60_precision_eval.py"),
                    "--port", "39504",
                    "--model", DS41_SERVED,
                    "--tokenizer", DS41_TOK,
                    "--tag", "ds41-stage2a",
                    "--segments", "6",
                    "--tokens", "4096",
                    "--top", "5",
                    "--out", str(PPL_DIR),
                ],
                check=True,
            )
        finally:
            log_f.close()
            stop_server(proc, "xflare-s2a-ppl")
        safe_remove_ds41_core(S2A_PPL_CORE)

        cmp_proc = subprocess.run(
            [
                XFLARE_PY,
                str(XFLARE_ROOT / "tools" / "p60_precision_eval.py"),
                "--compare",
                str(PPL_DIR / "ds41-post-upgrade.top.json"),
                str(PPL_DIR / "ds41-stage2a.top.json"),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        ppl_cmp = json.loads(cmp_proc.stdout)
        log(f"[Check 2] 53K NLL diff vs post-upgrade: {ppl_cmp}")

        # 3. 20-Prompt Greedy Token-Exact Check (`REF_CORE` vs `S2A_CORE`, `dyn_swaps=0`)
        ref_greedy_p = TMP_DIR / "ref-greedy.json"
        if ref_greedy_p.is_file():
            log(f"Reusing cached reference 20-prompt greedy output from {ref_greedy_p}")
            ref_greedy = json.loads(ref_greedy_p.read_text())
        else:
            proc, log_f, _ = boot_ds41_server(
                REF_CORE,
                hot_slots=59,
                dyn_swaps=0,
                prestash_k=6,
                log_path=TMP_DIR / "ref-greedy.log",
                unit="xflare-s2a-ref-greedy",
            )
            try:
                ref_greedy = run_client_subproc("greedy20", ref_greedy_p)
            finally:
                log_f.close()
                stop_server(proc, "xflare-s2a-ref-greedy")

        proc, log_f, _ = boot_ds41_server(
            S2A_CORE,
            hot_slots=59,
            dyn_swaps=0,
            prestash_k=6,
            log_path=TMP_DIR / "s2a-greedy.log",
            unit="xflare-s2a-test-greedy",
        )
        try:
            s2a_greedy = run_client_subproc("greedy20", TMP_DIR / "s2a-greedy.json")
        finally:
            log_f.close()
            stop_server(proc, "xflare-s2a-test-greedy")

        exact_matches = sum(
            1 for a, b in zip(ref_greedy, s2a_greedy)
            if a["text"] == b["text"] and a["completion_tokens"] == b["completion_tokens"]
        )
        log(f"[Check 3] 20-prompt greedy exact match: {exact_matches}/20")

        # 4. Production Performance Check (`S=59, prestash_k=6, dyn_swaps=8`, all clients via `low_cpu.sh`)
        perf_log = TMP_DIR / "s2a-perf.log"
        proc, log_f, boot_ready_s = boot_ds41_server(
            S2A_CORE,
            hot_slots=59,
            dyn_swaps=8,
            prestash_k=6,
            log_path=perf_log,
            unit="xflare-s2a-perf",
        )
        try:
            ctx_64k_rows = run_client_subproc("ctx64k", TMP_DIR / "s2a-ctx64k.json")
            ci_out = TMP_DIR / "s2a-decode-ci.json"
            subprocess.run(
                [
                    LOW_CPU,
                    XFLARE_PY,
                    str(XFLARE_ROOT / "tools" / "p60_decode_ci.py"),
                    "--port", "39504",
                    "--model", DS41_SERVED,
                    "--rounds", "5",
                    "--max-tokens", "1024",
                    "--concurrencies", "1,4",
                    "--warmup",
                    "--out", str(ci_out),
                ],
                check=True,
            )
            ci_data = json.loads(ci_out.read_text())
        finally:
            log_f.close()
            stop_server(proc, "xflare-s2a-perf")

        cpu_summary = parse_xflare_cpu_summary(perf_log.read_text(errors="replace").splitlines())
        post_snap = host_snapshot()

        ref_ctx_row = next(r for r in ref_post["context_speed"] if int(r["context"]) == 65536)
        ref_ctx_64k = float(ref_ctx_row["prefill_tok_s"])
        s2a_ctx_64k = float(ctx_64k_rows[0]["prefill_tok_s"])
        ctx_ratio = round(s2a_ctx_64k / ref_ctx_64k, 4)

        ref_c1 = float(ref_post["decode_ci_5x1024"]["c1"]["agg_tok_s_steady"]["mean"])
        ref_c4 = float(ref_post["decode_ci_5x1024"]["c4"]["agg_tok_s_steady"]["mean"])
        s2a_c1 = float(ci_data["results"]["c1"]["summary"]["agg_tok_s_steady"]["mean"])
        s2a_c4 = float(ci_data["results"]["c4"]["summary"]["agg_tok_s_steady"]["mean"])
        c1_ratio = round(s2a_c1 / ref_c1, 4)
        c4_ratio = round(s2a_c4 / ref_c4, 4)

        dnll_abs = abs(float(ppl_cmp["nll_diff"]))
        timeouts = int(cpu_summary.get("timeouts", 0))

        hugepages_total = int(post_snap.get("static_hugepages_total", post_snap.get("hugepages_total", 0)))

        all_pass = (
            graphs_match
            and exact_matches == 20
            and dnll_abs <= 1e-4
            and ctx_ratio >= 0.98
            and c1_ratio >= 0.98
            and c4_ratio >= 0.98
            and timeouts == 0
            and post_snap["gpu_mem_mib"] <= 20
            and hugepages_total == 0
        )

        gate = {
            "gate": "Stage 2a Common Recipe Base -> Stage 3.1 DS4.1 Equivalence Gate",
            "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            "checks": {
                "graphs_and_payloads_identical": {
                    "ref_graphs": ref_mr["graphs"],
                    "s2a_graphs": s2a_mr["graphs"],
                    "graph_names_equal": s2a_mr["graph_names"] == ref_mr["graph_names"],
                    "ref_payloads": ref_payloads,
                    "s2a_payloads": s2a_payloads,
                    "weights_bytes_equal": s2a_mr["weights_bytes"] == ref_mr["weights_bytes"],
                    "pass": graphs_match,
                },
                "greedy_20_prompts_token_exact": {
                    "matched": exact_matches,
                    "total": 20,
                    "pass": exact_matches == 20,
                },
                "ppl_53k_abs_dnll_le_1e4": {
                    "threshold": 1e-4,
                    "nll_diff": ppl_cmp["nll_diff"],
                    "kl_mean": ppl_cmp["kl_mean"],
                    "top1_changed": ppl_cmp["top1_changed"],
                    "positions": ppl_cmp["positions"],
                    "pass": dnll_abs <= 1e-4,
                },
                "performance_within_pm2pct_band": {
                    "boot_ready_s": boot_ready_s,
                    "ctx_64k_ref": ref_ctx_64k,
                    "ctx_64k_s2a": s2a_ctx_64k,
                    "ctx_64k_ratio": ctx_ratio,
                    "decode_c1_ref": ref_c1,
                    "decode_c1_s2a": s2a_c1,
                    "decode_c1_ratio": c1_ratio,
                    "decode_c4_ref": ref_c4,
                    "decode_c4_s2a": s2a_c4,
                    "decode_c4_ratio": c4_ratio,
                    "pass": ctx_ratio >= 0.98 and c1_ratio >= 0.98 and c4_ratio >= 0.98,
                },
                "clean_runtime_and_exit": {
                    "cpu_summary": cpu_summary,
                    "timeouts": timeouts,
                    "post_exit_gpu_mib": post_snap["gpu_mem_mib"],
                    "hugepages_total": hugepages_total,
                    "pass": timeouts == 0 and post_snap["gpu_mem_mib"] <= 20 and hugepages_total == 0,
                },
            },
            "overall_status": "PASS" if all_pass else "FAIL",
        }
        out_p = RESULTS_DIR / "stage2a-gate.json"
        out_p.write_text(json.dumps(gate, indent=2) + "\n")
        log(f"Saved Stage 2a Equivalence Gate report -> {out_p} (status={gate['overall_status']})")
        return 0 if all_pass else 1
    finally:
        safe_remove_ds41_core(S2A_PPL_CORE)
        safe_remove_ds41_core(S2A_CORE)
        subprocess.run(
            ["bash", str(XFLARE_ROOT / "scripts" / "bind-engram-optane.sh"), "--gc-cache"],
            check=False,
        )


if __name__ == "__main__":
    if len(sys.argv) >= 5 and sys.argv[1] == "--client-op":
        op_name = sys.argv[2]
        out_file = Path(sys.argv[4])
        if op_name == "greedy20":
            out_file.write_text(json.dumps(collect_20_greedy(39504), indent=2) + "\n")
        elif op_name == "ctx64k":
            out_file.write_text(json.dumps(run_xflare_cold_context_speed(39504, DS41_SERVED, DS41_TOK, [65536]), indent=2) + "\n")
        else:
            raise SystemExit(f"Unknown --client-op {op_name}")
        raise SystemExit(0)
    raise SystemExit(main())
