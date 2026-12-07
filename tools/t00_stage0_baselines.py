#!/usr/bin/env python3
"""Stage 0.0 Unified Baseline Freezer for XFlare Generalization Audit (v3.1).

Freezes three authoritative baselines into `bench/baselines/` on the target SM120 host,
with 100% client isolation via `/data/fast/workspaces/xtier/tools/low_cpu.sh` (CPUWeight=1)
and zero modifications to `/data/fast/workspaces/xtier` or `/data/fast/workspaces/qwen-runtime`:

  1. `baseline-ds41-pre-upgrade.json`
     Pre-upgrade XFlare DS4.1 (`v242-r5-s59-lm64k-vl`, S=59, Vision, Recall v3, 8 GiB Host KV):
       - True cold boot (`drop_caches=3`), VRAM/RAM/THP telemetry (`HugePages_Total == 0`)
       - Greedy E2E (`t15_e2e_verify.py`) + Vision 4/4 (`mm_check_flex.py`) + 16K multimodal
       - Full 53K Precision Gate (`p60_precision_eval.py`, 6x4096 = 13 segments, top-5 logprobs)
       - Cold prefill (`64K, 256K, 480K` on `dsh-corpus-all.txt`) + `64K/256K` NIAH (`8472915`)
       - Decode short-prompt (`decode_speed.py` c=1,2,4), 5x1024 CI (`p60_decode_ci.py` c=1,4),
         and 16K code-recall (`decode_profile5.py --window 0` one/pair + `steps.py`),
         with exact Helios `/metrics?format=json` & `[xflare-cpu SUMMARY]` step decomposition.

  2. `baseline-ds41u-xtier-decode.json` (Audit R10)
     Apples-to-apples XTier `ds41uncensored` (exact same Uncensored checkpoint) decode comparison
     on the identical `decode_speed.py` (c=1,2,4) and 16K code-recall `speed4` (one/pair) suites,
     recording `(tok/s, ms/step, accept_len, gpu_hit%)`.

  3. `baseline-xtier-inkling2.json` (Audit B3.2, D10, D11)
     Apples-to-apples XTier `inkling2` (`Inkling-2-Small`, Plan A+ WebUI defaults) Tier 3 baseline:
       - True cold boot (`drop_caches=3`), VRAM/RAM telemetry
       - 6x4096 PPL/NLL (`ppl_eval.py --top 5`, 13 segments)
       - Exact Copy (`copy_test.py` 8 chunks at c=1 & c=2, `--reasoning-effort low --temperature 0.01`)
       - Vision 4/4 (`mm_check_flex.py` inkling2 mode) + 16K multimodal + peak multi-image VRAM
       - Cold prefill (`context_speed.py` 64K/262K/500K) + `64K/262K` NIAH (`8472915`)
       - Decode (`bs=1` & `bs=2`) across `decode_speed.py`, `reasoning_effort=low` short stream,
         and 16K code-recall `speed4` (`one` & `pair`), with SGLang metrics & XTier cache telemetry.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import io
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request


XFLARE_ROOT = Path("/data/fast/workspaces/xflare")
XTIER_ROOT = Path("/data/fast/workspaces/xtier")
XTIER_DEV = Path("/data/fast/workspaces/xtier-dev")
QWEN_RUNTIME = Path("/data/fast/workspaces/qwen-runtime")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")

LOW_CPU = str(XTIER_ROOT / "tools" / "low_cpu.sh")
XTIER_PY = str(XTIER_DEV / "env" / "bin" / "python")
XFLARE_PY = str(ENV_ROOT / "venv" / "bin" / "python")
XTIER_BENCH = XTIER_ROOT / "bench"
PROF_DIR = XTIER_DEV / "prof-20261111"
MM_CHECK = XTIER_DEV / "sglang-upgrade-20261201" / "mm_check_flex.py"

BASELINES_DIR = XFLARE_ROOT / "bench" / "baselines"
PPL_DIR = BASELINES_DIR / "ppl"
TMP_ROOT = ENV_ROOT / "tmp" / "stage00_baselines"

DS41_TOK = "/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017"
DS41_SERVED = "DeepSeek-V4.1-Flash-1017"
INKLING_TOK = "/data/fast/cold1/models/Inkling-2-Small"
INKLING_SERVED = "Inkling-2-Small"
DSH_CORPUS = "/data/fast/workspaces/lkqmoe-20260928/runs/dsh-corpus-all.txt"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 1800,
) -> dict:
    t0 = time.monotonic()
    p = subprocess.run(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout,
    )
    return {
        "rc": p.returncode,
        "elapsed_s": round(time.monotonic() - t0, 3),
        "output_tail": (p.stdout or "")[-4000:],
    }


def gpu_mem_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
        timeout=15,
    ).strip()
    return int(out.splitlines()[0].strip())


def meminfo_kb() -> dict[str, int]:
    res: dict[str, int] = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            res[parts[0].rstrip(":")] = int(parts[1])
    return res


def host_snapshot() -> dict:
    mi = meminfo_kb()
    return {
        "gpu_mem_mib": gpu_mem_mib(),
        "mem_available_gib": round(mi.get("MemAvailable", 0) / (1024 * 1024), 2),
        "anon_hugepages_gib": round(mi.get("AnonHugePages", 0) / (1024 * 1024), 2),
        "static_hugepages_total": mi.get("HugePages_Total", 0),
    }


def set_governor(mode: str) -> None:
    subprocess.run(
        [
            "sudo",
            "-n",
            "bash",
            "-c",
            f"for f in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo {mode} > $f; done",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def drop_caches() -> None:
    subprocess.run(
        ["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"],
        check=False,
    )


def ensure_clean_host(wait_s: int = 90) -> None:
    subprocess.run(["pkill", "-x", "xflare-serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait_s:
        snap = host_snapshot()
        if snap["gpu_mem_mib"] < 500 and snap["mem_available_gib"] > 300:
            return
        time.sleep(2.0)
    snap = host_snapshot()
    raise RuntimeError(f"Host not clean before benchmark: {snap}")


def wait_models_ready(port: int, proc: subprocess.Popen, timeout_s: float = 600.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("data"):
                        return round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Server on :{port} did not become ready within {timeout_s}s")


def get_helios_metrics(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics?format=json", timeout=5.0) as r:
            return json.loads(r.read().decode("utf-8"))
    except Exception:
        return {}


def helios_delta(m0: dict, m1: dict, wall_s: float) -> dict:
    d_gen = int(m1.get("generated_tokens", 0)) - int(m0.get("generated_tokens", 0))
    d_ver = int(m1.get("verification_rounds", 0)) - int(m0.get("verification_rounds", 0))
    d_gpu_ns = int(m1.get("replay_gpu_ns", 0)) - int(m0.get("replay_gpu_ns", 0))
    return {
        "d_gen": d_gen,
        "d_ver_rounds": d_ver,
        "mean_accept": round(d_gen / d_ver, 3) if d_ver > 0 else None,
        "est_step_ms": round((wall_s * 1000.0) / d_ver, 3) if d_ver > 0 else None,
        "gpu_step_ms": round((d_gpu_ns * 1e-6) / d_ver, 3) if d_ver > 0 and d_gpu_ns > 0 else None,
    }


def get_sglang_metrics(port: int) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5.0) as r:
            txt = r.read().decode("utf-8", errors="replace")
        for ln in txt.splitlines():
            if not ln or ln.startswith("#"):
                continue
            if "spec" in ln or "decode" in ln or "token" in ln:
                parts = ln.split()
                if len(parts) == 2:
                    try:
                        out[parts[0]] = float(parts[1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def sglang_spec_delta(m0: dict[str, float], m1: dict[str, float]) -> dict:
    def sum_prefix(m: dict[str, float], substr: str) -> float:
        return sum(v for k, v in m.items() if substr in k)

    acc_tok = sum_prefix(m1, "spec_accept_tokens_total") - sum_prefix(m0, "spec_accept_tokens_total")
    draft_ct = sum_prefix(m1, "spec_verify_ct_total") - sum_prefix(m0, "spec_verify_ct_total")
    gen_tok = sum_prefix(m1, "generation_tokens_total") - sum_prefix(m0, "generation_tokens_total")
    res: dict = {
        "d_generation_tokens": round(gen_tok, 1),
        "d_spec_accept_tokens": round(acc_tok, 1),
        "d_spec_verify_ct": round(draft_ct, 1),
    }
    if draft_ct > 0:
        res["mean_accept_from_metrics"] = round((gen_tok if gen_tok > 0 else acc_tok) / draft_ct, 3)
    return res


def flush_sglang_cache(port: int) -> None:
    for _ in range(15):
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/flush_cache", data=b"", method="POST")
            with urllib.request.urlopen(req, timeout=30.0) as r:
                r.read()
            return
        except Exception:
            time.sleep(0.25)


def stream_chat_once(
    port: int,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    ignore_eos: bool = False,
    chat_template_kwargs: dict | None = None,
) -> dict:
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if ignore_eos:
        body["ignore_eos"] = True
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    chunks: list[str] = []
    usage: dict = {}
    with urllib.request.urlopen(req, timeout=1800.0) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data:"):
                continue
            payload = ln[5:].strip()
            if payload == "[DONE]":
                break
            msg = json.loads(payload)
            if msg.get("usage"):
                usage = msg["usage"]
            for ch in msg.get("choices") or []:
                d = ch.get("delta") or {}
                txt = d.get("content") or d.get("reasoning_content") or ""
                if txt:
                    now = time.perf_counter()
                    if first_t is None:
                        first_t = now
                    last_t = now
                    chunks.append(txt)
    t1 = time.perf_counter()
    pt = int(usage.get("prompt_tokens") or 0)
    ct = int(usage.get("completion_tokens") or len(chunks))
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    ttft = (first_t - t0) if first_t is not None else (t1 - t0)
    span = (last_t - first_t) if (first_t and last_t and last_t > first_t) else max(t1 - t0, 1e-6)
    return {
        "text": "".join(chunks),
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "completion_tokens": ct,
        "ttft_s": round(ttft, 4),
        "prefill_tok_s": round(max(pt - cached, 0) / max(ttft, 1e-6), 1),
        "decode_tok_s": round(max(ct - 1, 1) / max(span, 1e-6), 2),
        "first_t": first_t or t0,
        "last_t": last_t or t1,
    }


def make_split_jpeg_b64(top_rgb: tuple[int, int, int], bot_rgb: tuple[int, int, int], size=(1024, 1024)) -> str:
    from PIL import Image

    im = Image.new("RGB", size, top_rgb)
    bot = Image.new("RGB", (size[0], size[1] // 2), bot_rgb)
    im.paste(bot, (0, size[1] // 2))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run_vision_checks(
    port: int,
    model: str,
    mode: str,
    chat_kwargs: dict | None,
    tmp_dir: Path,
) -> dict:
    peak_gpu = [gpu_mem_mib()]
    stop_flag = [False]

    def poll_vram() -> None:
        while not stop_flag[0]:
            try:
                g = gpu_mem_mib()
                if g > peak_gpu[0]:
                    peak_gpu[0] = g
            except Exception:
                pass
            time.sleep(0.25)

    t = threading.Thread(target=poll_vram, daemon=True)
    t.start()
    out: dict = {}
    try:
        # 1. Official XTier 4/4 JPEG test via low_cpu.sh
        r_mm = run_cmd([LOW_CPU, XTIER_PY, str(MM_CHECK), str(port), model, mode], timeout=600)
        mm_out = r_mm["output_tail"]
        m = re.search(r"MM-SUMMARY\s+(\d+)/4\s+in\s+([0-9.]+)s", mm_out)
        out["mm_4of4"] = {
            "rc": r_mm["rc"],
            "passed": int(m.group(1)) if m else 0,
            "elapsed_s": float(m.group(2)) if m else r_mm["elapsed_s"],
            "pass": r_mm["rc"] == 0 and bool(m and int(m.group(1)) == 4),
            "raw": mm_out.strip(),
        }

        # 2. Split-color short vision check
        b64_short = make_split_jpeg_b64((220, 30, 30), (30, 70, 220))
        r_short = stream_chat_once(
            port,
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_short}"}},
                        {
                            "type": "text",
                            "text": "What color is the top half and what color is the bottom half of this image? Answer concisely in English.",
                        },
                    ],
                }
            ],
            max_tokens=192,
            temperature=0.01 if mode == "inkling2" else 0.0,
            chat_template_kwargs=chat_kwargs,
        )
        low_s = r_short["text"].lower()
        out["vision_split_short"] = {
            "pass": ("red" in low_s) and ("blue" in low_s),
            "ttft_s": r_short["ttft_s"],
            "decode_tok_s": r_short["decode_tok_s"],
            "prompt_tokens": r_short["prompt_tokens"],
            "text": r_short["text"][:200],
        }

        # 3. 16K Long-context multimodal check
        b64_long = make_split_jpeg_b64((30, 180, 60), (240, 210, 30))
        filler = ("Telemetry verification block for multimodal long-context memory stability audit. " * 900)
        r_long = stream_chat_once(
            port,
            model,
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"[mm-long-{time.time():.3f}]\n" + filler},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_long}"}},
                        {
                            "type": "text",
                            "text": "\nIgnore the telemetry log above. What color is the top half and what color is the bottom half of the attached image? Answer concisely in English.",
                        },
                    ],
                }
            ],
            max_tokens=192,
            temperature=0.01 if mode == "inkling2" else 0.0,
            chat_template_kwargs=chat_kwargs,
        )
        low_l = r_long["text"].lower()
        out["vision_long_16k"] = {
            "pass": ("green" in low_l) and ("yellow" in low_l),
            "prompt_tokens": r_long["prompt_tokens"],
            "ttft_s": r_long["ttft_s"],
            "text": r_long["text"][:200],
        }
    finally:
        stop_flag[0] = True
        t.join(timeout=2.0)
    out["peak_gpu_mib"] = peak_gpu[0]
    return out


def run_needle_checks(
    port: int,
    model: str,
    tokenizer_dir: str,
    target_contexts: list[int],
    *,
    is_sglang: bool,
    chat_kwargs: dict | None,
) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    unit = "Distributed inference telemetry log entry for verification and memory pooling validation. "
    unit_toks = len(tok.encode(unit, add_special_tokens=False))
    needle_code = "8472915"
    needle_line = f"\n[CATALOG RECORD] The archive catalog ID for Observation-2026 is {needle_code}.\n"
    question = "\nQuestion: According to the catalog record above, what is the 7-digit archive catalog ID for Observation-2026? Reply with ONLY the 7 digits."

    results: dict = {}
    for ctx_toks in target_contexts:
        if is_sglang:
            flush_sglang_cache(port)
        half_reps = max(100, (ctx_toks - 128) // (2 * max(unit_toks, 1)))
        tag = f"[niah-{ctx_toks}-{time.time():.3f}]\n"
        prompt = tag + (unit * half_reps) + needle_line + (unit * half_reps) + question
        r = stream_chat_once(
            port,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=192,
            temperature=0.0,
            chat_template_kwargs=chat_kwargs,
        )
        passed = needle_code in r["text"]
        results[f"{ctx_toks // 1024}K"] = {
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tok_s": r["prefill_tok_s"],
            "pass": passed,
            "answer": r["text"][:120],
        }
        log(
            f"  NIAH {ctx_toks // 1024}K: pt={r['prompt_tokens']} cached={r['cached_tokens']} "
            f"ttft={r['ttft_s']}s ({r['prefill_tok_s']} tok/s) pass={passed}"
        )
    return results


def run_xflare_cold_context_speed(
    port: int,
    model: str,
    tokenizer_dir: str,
    contexts: list[int],
) -> list[dict]:
    """Mirrors `xtier/bench/context_speed.py` on `dsh-corpus-all.txt` without requiring `/flush_cache`."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    ids = tok.encode(Path(DSH_CORPUS).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    task = (
        "\n\n---\nThe text above is a log of earlier coding-agent sessions. Write a detailed review for a new team "
        "member: what the sessions worked on, the main problems and how they were solved, the decisions taken, and "
        "what is still open. Use sections and be thorough."
    )
    # Unmeasured 16K warmup from corpus tail (matching context_speed.py)
    w_txt = f"[warmup-{time.time():.3f}]\n" + tok.decode(ids[-16384:]) + task
    _ = stream_chat_once(port, model, [{"role": "user", "content": w_txt}], max_tokens=16, temperature=0.0)

    rows = []
    for n in contexts:
        unique_hdr = f"[cold-ctx-{n}-{time.time():.6f}]\n"
        body_txt = unique_hdr + tok.decode(ids[:n]) + task
        cold = stream_chat_once(port, model, [{"role": "user", "content": body_txt}], max_tokens=256, temperature=0.0)
        rep = stream_chat_once(port, model, [{"role": "user", "content": body_txt}], max_tokens=256, temperature=0.0)
        row = {
            "context": n,
            "prompt_tokens": cold["prompt_tokens"],
            "cold_cached_tokens": cold["cached_tokens"],
            "ttft_s": round(cold["ttft_s"], 2),
            "prefill_tok_s": cold["prefill_tok_s"],
            "decode_tok_s": round(statistics.median([cold["decode_tok_s"], rep["decode_tok_s"]]), 1),
            "decode_runs": [cold["decode_tok_s"], rep["decode_tok_s"]],
            "repeat_ttft_s": [round(rep["ttft_s"], 3)],
            "repeat_cached_tokens": rep["cached_tokens"],
        }
        rows.append(row)
        log(
            f"  XFlare context_speed {n}: pt={row['prompt_tokens']} (cold_cached={row['cold_cached_tokens']}) "
            f"ttft={row['ttft_s']}s prefill={row['prefill_tok_s']} tok/s repeat_ttft={row['repeat_ttft_s'][0]}s "
            f"dec={row['decode_tok_s']} tok/s"
        )
    return rows


def run_speed4_profile(
    port: int,
    model: str,
    tag: str,
    tmp_dir: Path,
    *,
    is_helios: bool,
) -> dict:
    """Runs XTier's `speed4.sh` (`decode_profile5.py --window 0` + `steps.py`) via `low_cpu.sh` for `one` and `pair`."""
    prof_script = str(PROF_DIR / "decode_profile5.py")
    steps_script = str(PROF_DIR / "steps.py")
    pdir = tmp_dir / f"speed4_{tag}"
    pdir.mkdir(parents=True, exist_ok=True)

    # 1. Warmup + `one` (16K prompt, 3000 tokens)
    run_cmd([LOW_CPU, XTIER_PY, prof_script, str(port), model, str(pdir / "warm"), "--window", "0", "--max-tokens", "1500"], timeout=900)

    m0 = get_helios_metrics(port) if is_helios else get_sglang_metrics(port)
    t0 = time.monotonic()
    run_cmd([LOW_CPU, XTIER_PY, prof_script, str(port), model, str(pdir / "one"), "--window", "0", "--max-tokens", "3000"], timeout=1200)
    wall_one = time.monotonic() - t0
    m1 = get_helios_metrics(port) if is_helios else get_sglang_metrics(port)
    st_one = run_cmd([XTIER_PY, steps_script, str(pdir / "one")], timeout=60)
    one_steps = None
    for ln in st_one["output_tail"].splitlines():
        if ln.startswith("STEPS "):
            one_steps = json.loads(ln[6:])

    # 2. `pair` (2 concurrent 16K distinct tree prompts, 3000 tokens each)
    for i in (0, 1):
        run_cmd(
            [
                LOW_CPU,
                XTIER_PY,
                prof_script,
                str(port),
                model,
                str(pdir / f"w{i}"),
                "--window",
                "0",
                "--max-tokens",
                "100",
                "--corpus",
                "tree",
                "--chars",
                "60000",
                "--skip",
                str(i * 60),
            ],
            timeout=600,
        )

    mp0 = get_helios_metrics(port) if is_helios else get_sglang_metrics(port)
    tp0 = time.monotonic()
    cmd_t1 = [
        LOW_CPU,
        XTIER_PY,
        prof_script,
        str(port),
        model,
        str(pdir / "t1"),
        "--window",
        "0",
        "--max-tokens",
        "3000",
        "--corpus",
        "tree",
        "--chars",
        "60000",
        "--skip",
        "60",
    ]
    cmd_t0 = [
        LOW_CPU,
        XTIER_PY,
        prof_script,
        str(port),
        model,
        str(pdir / "t0"),
        "--window",
        "0",
        "--max-tokens",
        "3000",
        "--corpus",
        "tree",
        "--chars",
        "60000",
        "--skip",
        "0",
    ]
    p_t1 = subprocess.Popen(cmd_t1, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    time.sleep(1.0)
    _ = run_cmd(cmd_t0, timeout=1800)
    p_t1.communicate(timeout=1800)
    wall_pair = time.monotonic() - tp0
    mp1 = get_helios_metrics(port) if is_helios else get_sglang_metrics(port)
    st_pair = run_cmd([XTIER_PY, steps_script, str(pdir / "t0"), str(pdir / "t1")], timeout=60)
    pair_steps = None
    for ln in st_pair["output_tail"].splitlines():
        if ln.startswith("STEPS "):
            pair_steps = json.loads(ln[6:])

    return {
        "one": {
            "wall_s": round(wall_one, 3),
            "steps": one_steps,
            "metrics_delta": helios_delta(m0, m1, wall_one) if is_helios else sglang_spec_delta(m0, m1),
        },
        "pair": {
            "wall_s": round(wall_pair, 3),
            "steps": pair_steps,
            "metrics_delta": helios_delta(mp0, mp1, wall_pair) if is_helios else sglang_spec_delta(mp0, mp1),
        },
    }


def run_short_decode_custom_kwargs(
    port: int,
    model: str,
    concurrencies: tuple[int, ...],
    chat_kwargs: dict,
    tokens: int = 512,
    rounds_n: int = 2,
) -> dict:
    """Identical 4 prompts & logic as `xtier/bench/decode_speed.py`, using model-native `chat_template_kwargs`."""
    prompts = [
        "Write a Python class implementing an LRU cache with get and put in O(1), with docstrings and a short usage example.",
        "Explain how a CPU branch predictor works, covering two-level adaptive predictors and why mispredictions are costly.",
        "用中文详细介绍一下长城的历史，包括修建的朝代、主要用途和今天的保护情况。",
        "Solve step by step: a train leaves at 9:15 at 84 km/h, another at 10:00 at 120 km/h on the same track. When does the second catch up?",
    ]
    out: dict = {}
    for conc in concurrencies:
        round_rows = []
        for r in range(rounds_n):
            ps = [prompts[(r * conc + i) % len(prompts)] for i in range(conc)]
            with cf.ThreadPoolExecutor(max_workers=conc) as ex:
                res = list(
                    ex.map(
                        lambda p: stream_chat_once(
                            port,
                            model,
                            [{"role": "user", "content": p}],
                            max_tokens=tokens,
                            temperature=0.0,
                            ignore_eos=True,
                            chat_template_kwargs=chat_kwargs,
                        ),
                        ps,
                    )
                )
            wall = max(x["last_t"] for x in res) - min(x["first_t"] for x in res)
            agg = sum(x["completion_tokens"] for x in res) / max(wall, 1e-6)
            round_rows.append(
                {
                    "aggregate": round(agg, 2),
                    "per_request": [x["decode_tok_s"] for x in res],
                    "tokens": [x["completion_tokens"] for x in res],
                    "ttft_s": [x["ttft_s"] for x in res],
                }
            )
        out[f"c{conc}"] = {
            "summary": {
                "concurrency": conc,
                "tokens": tokens,
                "per_request": round(statistics.mean(v for rr in round_rows for v in rr["per_request"]), 2),
                "aggregate": round(statistics.mean(rr["aggregate"] for rr in round_rows), 2),
                "round2_steady_aggregate": round_rows[-1]["aggregate"],
            },
            "rounds": round_rows,
        }
    return out


def parse_xflare_cpu_summary(lines: list[str]) -> dict:
    parsed: dict = {}
    for ln in reversed(lines):
        if "[xflare-cpu SUMMARY]" in ln:
            parsed["raw"] = ln
            for key, pat in (
                ("avg_cpu_us", r"avg_cpu=([0-9.]+)us"),
                ("p50_cpu_us", r"p50=([0-9.]+)"),
                ("p95_cpu_us", r"p95=([0-9.]+)"),
                ("gpu_inter_layer_us", r"gpu_inter_layer=([0-9.]+)us"),
                ("gpu_inter_step_us", r"gpu_inter_step=([0-9.]+)us"),
                ("est_step_ms", r"est_step=([0-9.]+)ms"),
                ("gpu_hit_pct", r"gpu_hit=([0-9.]+)%"),
                ("timeouts", r"timeouts=(\d+)"),
            ):
                m = re.search(pat, ln)
                if m:
                    parsed[key] = int(m.group(1)) if key == "timeouts" else float(m.group(1))
            break
    return parsed


def suite_xflare_ds41(
    core_override: str | None = None,
    out_override: str | None = None,
    skip_ppl: bool = False,
) -> Path:
    core_dir = core_override or str(ENV_ROOT / "cores" / "v242-r5-s59-lm64k-vl")
    log(f"=== Freezing XFlare DS4.1 (`{core_dir}`) ===")
    ensure_clean_host()
    tmp_dir = TMP_ROOT / "xflare_ds41"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    PPL_DIR.mkdir(parents=True, exist_ok=True)

    port = 39504
    pool_manifest = "/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json"
    seed_profile = str(ENV_ROOT / "xflare-seed-40l.json")
    log_path = tmp_dir / "xflare-ds41-serve.log"

    # Ensure Optane Engram bind-mounts are in place (Red Line #3)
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
            "XFLARE_POOL": pool_manifest,
            "XFLARE_SEED_PROFILE": seed_profile,
            "XFLARE_HOT_SLOTS": "59",
            "XFLARE_LANES_PER_NODE": "8",
            "XFLARE_PRESTASH_K": "6",
            "XFLARE_DYN_SWAPS": "8",
            "XFLARE_ENGRAM_CACHE_GIB": "4",
            "XFLARE_ENGRAM_WORKERS": "0",
            "XFLARE_HOST_KV_GIB": "8",
            "XFLARE_ENV_ROOT": str(ENV_ROOT),
        }
    )

    unit = "xflare-s00-ds41"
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
    results: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "engine": "xflare",
        "xflare_commit": subprocess.check_output(["git", "-C", str(XFLARE_ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "hyperflare_inference_commit": subprocess.check_output(
            ["git", "-C", str(ENV_ROOT / "src" / "hyperflare-inference"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "hyperflare_recipes_commit": subprocess.check_output(
            ["git", "-C", str(ENV_ROOT / "src" / "hyperflare-recipes"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "core": core_dir,
        "hot_slots": 59,
        "host_kv_gib": 8,
        "engram_cache_gib": 4,
    }

    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, env=srv_env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ready_s = wait_models_ready(port, proc, timeout_s=240.0)
        results["boot"] = {"ready_s": ready_s, **host_snapshot()}
        log(f"  READY in {ready_s}s: {results['boot']}")

        # 1. Greedy E2E
        e2e_out = tmp_dir / "e2e.json"
        run_cmd(
            [
                LOW_CPU,
                XFLARE_PY,
                str(XFLARE_ROOT / "tools" / "t15_e2e_verify.py"),
                "--base-url",
                f"http://127.0.0.1:{port}",
                "--model",
                DS41_SERVED,
                "--max-tokens",
                "128",
                "--out",
                str(e2e_out),
            ],
            timeout=300,
        )
        results["greedy_e2e"] = json.loads(e2e_out.read_text()) if e2e_out.is_file() else None
        log(f"  Greedy E2E status: {(results['greedy_e2e'] or {}).get('status')}")

        # 2. Vision checks (4/4 + split short + 16K long)
        results["vision"] = run_vision_checks(port, DS41_SERVED, "ds41", None, tmp_dir)
        log(
            f"  Vision: 4/4={results['vision']['mm_4of4']['pass']} "
            f"short={results['vision']['vision_split_short']['pass']} "
            f"long16k={results['vision']['vision_long_16k']['pass']} "
            f"peak_gpu={results['vision']['peak_gpu_mib']} MiB"
        )

        # 3. Full 53K Precision Eval (6x4096 = 13 segments, top-5) if Core has scored_prefill
        if not skip_ppl:
            log("  Running 53K Precision Eval (13 segments x 4096)...")
            run_cmd(
                [
                    LOW_CPU,
                    XFLARE_PY,
                    str(XFLARE_ROOT / "tools" / "p60_precision_eval.py"),
                    "--port",
                    str(port),
                    "--model",
                    DS41_SERVED,
                    "--tokenizer",
                    DS41_TOK,
                    "--tag",
                    "ds41-pre-upgrade",
                    "--segments",
                    "6",
                    "--tokens",
                    "4096",
                    "--top",
                    "5",
                    "--out",
                    str(PPL_DIR),
                ],
                timeout=1800,
            )
            ppl_json = PPL_DIR / "ds41-pre-upgrade.json"
            if ppl_json.is_file():
                results["ppl_53k"] = json.loads(ppl_json.read_text())["summary"]
                results["ppl_top_file"] = str(PPL_DIR / "ds41-pre-upgrade.top.json")
                log(f"  53K PPL summary: {results['ppl_53k'].get('all')}")

        # 4. Cold Prefill (64K, 256K, 480K) & NIAH (64K, 256K)
        log("  Running NIAH (64K, 256K) & cold context_speed (64K, 256K, 480K)...")
        results["niah"] = run_needle_checks(
            port, DS41_SERVED, DS41_TOK, [65536, 262144], is_sglang=False, chat_kwargs=None
        )
        results["context_speed"] = run_xflare_cold_context_speed(
            port, DS41_SERVED, DS41_TOK, [65536, 262144, 491520]
        )

        # 5. Short-prompt decode_speed.py (c=1, 2, 4) with Helios metrics delta
        log("  Running XTier decode_speed.py (c=1, 2, 4; 512 tokens, 2 rounds)...")
        results["decode_speed"] = {}
        for conc in (1, 2, 4):
            dec_out = tmp_dir / f"decode_c{conc}.json"
            m0 = get_helios_metrics(port)
            t0 = time.monotonic()
            run_cmd(
                [
                    LOW_CPU,
                    XTIER_PY,
                    str(XTIER_BENCH / "decode_speed.py"),
                    "--port",
                    str(port),
                    "--model",
                    DS41_SERVED,
                    "--concurrency",
                    str(conc),
                    "--tokens",
                    "512",
                    "--rounds",
                    "2",
                    "--out",
                    str(dec_out),
                ],
                timeout=600,
            )
            dt = time.monotonic() - t0
            m1 = get_helios_metrics(port)
            d_data = json.loads(dec_out.read_text()) if dec_out.is_file() else {}
            results["decode_speed"][f"c{conc}"] = {
                **d_data,
                "helios_step_metrics": helios_delta(m0, m1, dt),
            }
            log(
                f"    decode_speed c={conc}: {(d_data.get('summary') or {}).get('aggregate')} tok/s "
                f"| metrics={results['decode_speed'][f'c{conc}']['helios_step_metrics']}"
            )

        # 6. 5x1024 Decode CI (`c=1, 4`)
        log("  Running p60_decode_ci.py (c=1,4; 5x1024)...")
        ci_out = tmp_dir / "decode_ci_5x1024.json"
        run_cmd(
            [
                LOW_CPU,
                XFLARE_PY,
                str(XFLARE_ROOT / "tools" / "p60_decode_ci.py"),
                "--port",
                str(port),
                "--model",
                DS41_SERVED,
                "--rounds",
                "5",
                "--max-tokens",
                "1024",
                "--concurrencies",
                "1,4",
                "--warmup",
                "--out",
                str(ci_out),
            ],
            timeout=1800,
        )
        if ci_out.is_file():
            ci_data = json.loads(ci_out.read_text())
            results["decode_ci_5x1024"] = {
                k: v.get("summary") for k, v in (ci_data.get("results") or {}).items()
            }

        # 7. 16K Code-Recall speed4 (`one` & `pair`)
        log("  Running 16K Code-Recall speed4 (`one` & `pair`, 3000 tokens)...")
        results["speed4_16k"] = run_speed4_profile(port, DS41_SERVED, "xflare_ds41", tmp_dir, is_helios=True)
        log(f"    speed4 one: {(results['speed4_16k']['one'].get('steps') or {}).get('requests')}")
        log(f"    speed4 pair: {(results['speed4_16k']['pair'].get('steps') or {}).get('window_tok_s')} tok/s")

        results["helios_metrics_final"] = get_helios_metrics(port)

    finally:
        log("  Stopping XFlare DS4.1 cleanly...")
        if proc.poll() is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except Exception:
                proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True)
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except Exception:
                    proc.kill()
                proc.wait(timeout=10)
        log_f.close()
        set_governor("schedutil")
        time.sleep(2.0)
        results["post_exit"] = host_snapshot()
        if log_path.is_file():
            lines = log_path.read_text(errors="replace").splitlines()
            summary_lines = [
                ln
                for ln in lines
                if any(
                    k in ln
                    for k in (
                        "[xflare-cpu SUMMARY]",
                        "[xflare-stage-dma SUMMARY]",
                        "[xflare-serve]",
                        "Allocate cache.",
                    )
                )
            ]
            results["server_summary_lines"] = summary_lines[-30:]
            results["cpu_telemetry"] = parse_xflare_cpu_summary(lines)

    out_path = Path(out_override) if out_override else (BASELINES_DIR / "baseline-ds41-pre-upgrade.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"=== Saved {out_path} (post_exit={results['post_exit']}) ===")
    return out_path


def launch_xtier_card(card_id: str, port: int, unit: str, log_path: Path) -> tuple[subprocess.Popen, object, dict]:
    sys.path.insert(0, str(QWEN_RUNTIME))
    sys.path.insert(0, str(XTIER_ROOT))
    import xtier_launcher

    m = xtier_launcher.MODELS[card_id]
    defaults = {opt["key"]: opt["default"] for opt in m["options"]}
    env_add, cmd = m["build"](defaults, port)
    full_env = os.environ.copy()
    full_env.update(env_add)

    launch_cmd = [
        "systemd-run",
        "--user",
        "--scope",
        f"--unit={unit}",
        "-p",
        "CPUWeight=10000",
        *cmd,
    ]
    log_f = log_path.open("wb")
    proc = subprocess.Popen(
        launch_cmd,
        env=full_env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    meta = {
        "card_id": card_id,
        "defaults": defaults,
        "cmd": cmd,
        "env_subset": {
            k: env_add[k]
            for k in sorted(env_add)
            if k.startswith(("XTIER", "SGLANG", "DSPARK", "BATCH", "CONTEXT", "KV_POOL"))
        },
    }
    return proc, log_f, meta


def stop_xtier_card(proc: subprocess.Popen, log_f: object, unit: str) -> dict:
    subprocess.run(["systemctl", "--user", "stop", f"{unit}.scope"], capture_output=True)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    try:
        proc.wait(timeout=25)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            pass
    try:
        log_f.close()  # type: ignore[attr-defined]
    except Exception:
        pass
    time.sleep(3.0)
    subprocess.run(["sudo", "-n", "/usr/local/sbin/home-server-release-model-memory"], capture_output=True, timeout=60)
    set_governor("schedutil")
    time.sleep(2.0)
    return host_snapshot()


def extract_xtier_log_stats(log_path: Path) -> dict:
    if not log_path.is_file():
        return {}
    txt = log_path.read_text(errors="replace")
    lines = txt.splitlines()
    cache_lines = [ln for ln in lines if "XTier cache:" in ln or "elastic cache:" in ln]
    decode_lines = [ln for ln in lines if "Decode batch" in ln]
    fatal_re = re.compile(r"Traceback|OutOfMemoryError|CUDA out of memory|FATAL|Scheduler hit")
    fatals = [ln for ln in lines if fatal_re.search(ln)]
    return {
        "fatal_count": len(fatals),
        "fatal_samples": fatals[:5],
        "xtier_cache_tail": cache_lines[-10:],
        "decode_batch_tail": decode_lines[-10:],
    }


def suite_xtier_ds41u() -> Path:
    log("=== [2/3] Freezing XTier `ds41uncensored` Apples-to-Apples Decode (Audit R10) ===")
    ensure_clean_host()
    tmp_dir = TMP_ROOT / "xtier_ds41u"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)

    port = 18190
    unit = "xflare-s00-xtier-ds41u"
    log_path = tmp_dir / "xtier-ds41u.log"
    drop_caches()
    set_governor("performance")

    proc, log_f, meta = launch_xtier_card("ds41uncensored", port, unit, log_path)
    results: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "engine": "xtier",
        "xtier_commit": subprocess.check_output(["git", "-C", str(XTIER_ROOT), "rev-parse", "HEAD"], text=True).strip(),
        **meta,
    }
    try:
        ready_s = wait_models_ready(port, proc, timeout_s=600.0)
        results["boot"] = {"ready_s": ready_s, **host_snapshot()}
        log(f"  XTier ds41uncensored READY in {ready_s}s: {results['boot']}")

        # 1. Exact same short-prompt decode_speed.py (c=1, 2, 4; 512 tokens, 2 rounds)
        results["decode_speed"] = {}
        for conc in (1, 2, 4):
            dec_out = tmp_dir / f"decode_c{conc}.json"
            m0 = get_sglang_metrics(port)
            run_cmd(
                [
                    LOW_CPU,
                    XTIER_PY,
                    str(XTIER_BENCH / "decode_speed.py"),
                    "--port",
                    str(port),
                    "--model",
                    DS41_SERVED,
                    "--concurrency",
                    str(conc),
                    "--tokens",
                    "512",
                    "--rounds",
                    "2",
                    "--out",
                    str(dec_out),
                ],
                timeout=600,
            )
            m1 = get_sglang_metrics(port)
            d_data = json.loads(dec_out.read_text()) if dec_out.is_file() else {}
            results["decode_speed"][f"c{conc}"] = {
                **d_data,
                "sglang_spec_metrics": sglang_spec_delta(m0, m1),
            }
            log(
                f"    XTier decode_speed c={conc}: {(d_data.get('summary') or {}).get('aggregate')} tok/s "
                f"| spec={results['decode_speed'][f'c{conc}']['sglang_spec_metrics']}"
            )

        # 2. Exact same 16K Code-Recall speed4 (`one` & `pair`, 3000 tokens)
        log("  Running XTier 16K Code-Recall speed4 (`one` & `pair`, 3000 tokens)...")
        results["speed4_16k"] = run_speed4_profile(port, DS41_SERVED, "xtier_ds41u", tmp_dir, is_helios=False)
        log(f"    XTier speed4 one: {(results['speed4_16k']['one'].get('steps') or {}).get('requests')}")
        log(f"    XTier speed4 pair: {(results['speed4_16k']['pair'].get('steps') or {}).get('window_tok_s')} tok/s")

    finally:
        log("  Stopping XTier ds41uncensored cleanly...")
        results["post_exit"] = stop_xtier_card(proc, log_f, unit)
        results["log_stats"] = extract_xtier_log_stats(log_path)

    out_path = BASELINES_DIR / "baseline-ds41u-xtier-decode.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"=== Saved {out_path} (post_exit={results['post_exit']}) ===")
    return out_path


def suite_xtier_inkling2() -> Path:
    log("=== [3/3] Freezing XTier `inkling2` (`Inkling-2-Small`) Tier 3 + Vision + Decode Baseline ===")
    ensure_clean_host()
    tmp_dir = TMP_ROOT / "xtier_inkling2"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    PPL_DIR.mkdir(parents=True, exist_ok=True)

    port = 18195
    unit = "xflare-s00-xtier-inkling2"
    log_path = tmp_dir / "xtier-inkling2.log"
    drop_caches()
    set_governor("performance")

    proc, log_f, meta = launch_xtier_card("inkling2", port, unit, log_path)
    results: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "engine": "xtier",
        "xtier_commit": subprocess.check_output(["git", "-C", str(XTIER_ROOT), "rev-parse", "HEAD"], text=True).strip(),
        **meta,
    }
    try:
        ready_s = wait_models_ready(port, proc, timeout_s=720.0)
        results["boot"] = {"ready_s": ready_s, **host_snapshot()}
        log(f"  XTier inkling2 READY in {ready_s}s: {results['boot']}")

        # 1. Exact Copy (8 chunks at c=1 & c=2, reasoning_effort=low, temperature=0.01)
        log("  Running Exact Copy (8 chunks, c=1 & c=2)...")
        results["copy_test"] = {}
        for conc in (1, 2):
            flush_sglang_cache(port)
            r_cp = run_cmd(
                [
                    LOW_CPU,
                    XTIER_PY,
                    str(XTIER_BENCH / "copy_test.py"),
                    "--port",
                    str(port),
                    "--model",
                    INKLING_SERVED,
                    "--chunks",
                    "8",
                    "--concurrency",
                    str(conc),
                    "--reasoning-effort",
                    "low",
                    "--temperature",
                    "0.01",
                    "--tag",
                    f"xtier-inkling2-s00",
                    "--out",
                    str(tmp_dir / "copy"),
                ],
                cwd=XTIER_ROOT,
                timeout=900,
            )
            cp_line = [ln for ln in r_cp["output_tail"].splitlines() if ln.startswith("COPY ")]
            results["copy_test"][f"c{conc}"] = {
                "rc": r_cp["rc"],
                "summary_line": cp_line[-1] if cp_line else r_cp["output_tail"][-200:],
            }
            log(f"    Copy c={conc}: {results['copy_test'][f'c{conc}']['summary_line']}")

        # 2. 6x4096 PPL / NLL (13 segments, top-5 logprobs saved for pairwise KL/dNLL)
        log("  Running 6x4096 PPL Eval (13 segments, top=5)...")
        r_ppl = run_cmd(
            [
                LOW_CPU,
                XTIER_PY,
                str(XTIER_BENCH / "ppl_eval.py"),
                "--port",
                str(port),
                "--tokenizer",
                INKLING_TOK,
                "--tag",
                "xtier-inkling2-pre",
                "--segments",
                "6",
                "--tokens",
                "4096",
                "--top",
                "5",
                "--out",
                str(PPL_DIR),
            ],
            cwd=XTIER_ROOT,
            timeout=1800,
        )
        ppl_summary = None
        ppl_rows = []
        for ln in r_ppl["output_tail"].splitlines():
            if ln.startswith('{"corpus":'):
                try:
                    ppl_rows.append(json.loads(ln))
                except Exception:
                    pass
            elif ln.startswith("SUMMARY "):
                ppl_summary = json.loads(ln[8:])
        results["ppl_6x4096"] = {
            "rc": r_ppl["rc"],
            "summary": ppl_summary,
            "rows": ppl_rows,
            "top_file": str(PPL_DIR / "xtier-inkling2-pre.top.json"),
        }
        log(f"    PPL 6x4096: {(ppl_summary or {}).get('all')}")

        # 3. Vision 4/4 + split short + 16K long + peak multi-image VRAM
        log("  Running Vision 4/4 + 16K multimodal + peak VRAM probe...")
        results["vision"] = run_vision_checks(
            port, INKLING_SERVED, "inkling2", {"reasoning_effort": "low"}, tmp_dir
        )
        log(
            f"    Vision: 4/4={results['vision']['mm_4of4']['pass']} ({results['vision']['mm_4of4']['elapsed_s']}s) "
            f"short={results['vision']['vision_split_short']['pass']} "
            f"long16k={results['vision']['vision_long_16k']['pass']} "
            f"peak_gpu={results['vision']['peak_gpu_mib']} MiB"
        )

        # 4. NIAH (64K & 262K) + Cold Prefill (`context_speed.py` 64K, 262K, 500K)
        log("  Running NIAH (64K, 262K)...")
        results["niah"] = run_needle_checks(
            port,
            INKLING_SERVED,
            INKLING_TOK,
            [65536, 262144],
            is_sglang=True,
            chat_kwargs={"reasoning_effort": "low"},
        )

        log("  Running context_speed.py (65536, 262144, 500000; output=256, warmup=32768, repeats=1)...")
        ctx_out = tmp_dir / "context_speed.json"
        r_ctx = run_cmd(
            [
                LOW_CPU,
                XTIER_PY,
                str(XTIER_BENCH / "context_speed.py"),
                "--port",
                str(port),
                "--model",
                INKLING_SERVED,
                "--tokenizer",
                INKLING_TOK,
                "--contexts",
                "65536,262144,500000",
                "--output",
                "256",
                "--warmup",
                "32768",
                "--repeats",
                "1",
                "--out",
                str(ctx_out),
            ],
            cwd=XTIER_ROOT,
            timeout=2400,
        )
        results["context_speed"] = json.loads(ctx_out.read_text()) if ctx_out.is_file() else {"rc": r_ctx["rc"]}
        log(f"    context_speed: {results['context_speed']}")

        # 5. Apples-to-Apples Decode (bs=1 and bs=2)
        log("  Running decode_speed.py (c=1, 2; 512 tokens, 2 rounds)...")
        results["decode_speed"] = {}
        for conc in (1, 2):
            flush_sglang_cache(port)
            dec_out = tmp_dir / f"decode_c{conc}.json"
            m0 = get_sglang_metrics(port)
            run_cmd(
                [
                    LOW_CPU,
                    XTIER_PY,
                    str(XTIER_BENCH / "decode_speed.py"),
                    "--port",
                    str(port),
                    "--model",
                    INKLING_SERVED,
                    "--concurrency",
                    str(conc),
                    "--tokens",
                    "512",
                    "--rounds",
                    "2",
                    "--out",
                    str(dec_out),
                ],
                timeout=900,
            )
            m1 = get_sglang_metrics(port)
            d_data = json.loads(dec_out.read_text()) if dec_out.is_file() else {}
            rounds_list = d_data.get("rounds") or []
            r2_steady = round(rounds_list[-1]["aggregate"], 2) if rounds_list else None
            results["decode_speed"][f"c{conc}"] = {
                **d_data,
                "round2_steady_aggregate": r2_steady,
                "sglang_spec_metrics": sglang_spec_delta(m0, m1),
            }
            log(
                f"    decode_speed c={conc}: mean={(d_data.get('summary') or {}).get('aggregate')} tok/s "
                f"(round2_steady={r2_steady}) | spec={results['decode_speed'][f'c{conc}']['sglang_spec_metrics']}"
            )

        log("  Running decode_speed with Inkling-native `reasoning_effort=low` (c=1, 2; 512 tokens, 2 rounds)...")
        flush_sglang_cache(port)
        results["decode_speed_reasoning_low"] = run_short_decode_custom_kwargs(
            port, INKLING_SERVED, (1, 2), {"reasoning_effort": "low"}, tokens=512, rounds_n=2
        )
        log(
            f"    decode_speed (reasoning_effort=low): "
            f"c1={results['decode_speed_reasoning_low']['c1']['summary']} "
            f"c2={results['decode_speed_reasoning_low']['c2']['summary']}"
        )

        log("  Running 16K Code-Recall speed4 (`one` & `pair`, 3000 tokens)...")
        flush_sglang_cache(port)
        results["speed4_16k"] = run_speed4_profile(port, INKLING_SERVED, "xtier_inkling2", tmp_dir, is_helios=False)
        log(f"    speed4 one: {(results['speed4_16k']['one'].get('steps') or {}).get('requests')}")
        log(f"    speed4 pair: {(results['speed4_16k']['pair'].get('steps') or {}).get('window_tok_s')} tok/s")

    finally:
        log("  Stopping XTier inkling2 cleanly...")
        results["post_exit"] = stop_xtier_card(proc, log_f, unit)
        results["log_stats"] = extract_xtier_log_stats(log_path)

    out_path = BASELINES_DIR / "baseline-xtier-inkling2.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"=== Saved {out_path} (post_exit={results['post_exit']}) ===")
    return out_path


def build_ds41_decode_comparison() -> None:
    """Appends R10 same-checkpoint XFlare vs XTier DS4.1 decode decomposition summary into baseline-ds41-pre-upgrade.json."""
    xf_p = BASELINES_DIR / "baseline-ds41-pre-upgrade.json"
    xt_p = BASELINES_DIR / "baseline-ds41u-xtier-decode.json"
    if not (xf_p.is_file() and xt_p.is_file()):
        return
    xf = json.loads(xf_p.read_text(encoding="utf-8"))
    xt = json.loads(xt_p.read_text(encoding="utf-8"))

    comp: dict = {"short_prompt_decode_speed": {}, "speed4_16k_code_recall": {}}
    for c in ("c1", "c2", "c4"):
        xf_s = ((xf.get("decode_speed") or {}).get(c) or {}).get("summary", {}).get("aggregate")
        xt_s = ((xt.get("decode_speed") or {}).get(c) or {}).get("summary", {}).get("aggregate")
        comp["short_prompt_decode_speed"][c] = {
            "xflare_tok_s": xf_s,
            "xtier_tok_s": xt_s,
            "ratio_xflare_over_xtier": round(xf_s / xt_s, 4) if (xf_s and xt_s) else None,
            "xflare_step_metrics": ((xf.get("decode_speed") or {}).get(c) or {}).get("helios_step_metrics"),
            "xtier_spec_metrics": ((xt.get("decode_speed") or {}).get(c) or {}).get("sglang_spec_metrics"),
        }

    xf_one_reqs = (((xf.get("speed4_16k") or {}).get("one") or {}).get("steps") or {}).get("requests") or [{}]
    xt_one_reqs = (((xt.get("speed4_16k") or {}).get("one") or {}).get("steps") or {}).get("requests") or [{}]
    xf_one_tps = xf_one_reqs[0].get("tok_s")
    xt_one_tps = xt_one_reqs[0].get("tok_s")
    comp["speed4_16k_code_recall"]["bs1_one"] = {
        "xflare_tok_s": xf_one_tps,
        "xtier_tok_s": xt_one_tps,
        "ratio_xflare_over_xtier": round(xf_one_tps / xt_one_tps, 4) if (xf_one_tps and xt_one_tps) else None,
        "xflare_metrics": ((xf.get("speed4_16k") or {}).get("one") or {}).get("metrics_delta"),
        "xtier_steps_row": xt_one_reqs[0],
    }

    xf_pair_tps = (((xf.get("speed4_16k") or {}).get("pair") or {}).get("steps") or {}).get("window_tok_s")
    xt_pair_tps = (((xt.get("speed4_16k") or {}).get("pair") or {}).get("steps") or {}).get("window_tok_s")
    comp["speed4_16k_code_recall"]["bs2_pair"] = {
        "xflare_tok_s": xf_pair_tps,
        "xtier_tok_s": xt_pair_tps,
        "ratio_xflare_over_xtier": round(xf_pair_tps / xt_pair_tps, 4) if (xf_pair_tps and xt_pair_tps) else None,
        "xflare_metrics": ((xf.get("speed4_16k") or {}).get("pair") or {}).get("metrics_delta"),
        "xtier_steps": ((xt.get("speed4_16k") or {}).get("pair") or {}).get("steps"),
    }
    comp["xflare_cpu_telemetry"] = xf.get("cpu_telemetry")
    comp["xtier_cache_tail"] = (xt.get("log_stats") or {}).get("xtier_cache_tail")

    xf["r10_ds41_same_checkpoint_vs_xtier"] = comp
    xf_p.write_text(json.dumps(xf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"Updated R10 DS4.1 comparison inside {xf_p}: {json.dumps(comp, ensure_ascii=False)[:600]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--suite",
        default="all",
        choices=["all", "xflare-ds41", "xtier-ds41u", "xtier-inkling2"],
    )
    ap.add_argument("--core", default=None, help="Override XFlare DS4.1 Core directory")
    ap.add_argument("--out", default=None, help="Override output JSON path for xflare-ds41")
    ap.add_argument("--skip-ppl", action="store_true", help="Skip in-suite PPL call if evaluated on dedicated PPL Core")
    args = ap.parse_args()

    # Clear proxy env vars for localhost RPC
    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(k, None)
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"

    if args.suite in ("all", "xflare-ds41"):
        suite_xflare_ds41(core_override=args.core, out_override=args.out, skip_ppl=args.skip_ppl)
    if args.suite in ("all", "xtier-ds41u"):
        suite_xtier_ds41u()
    if args.suite in ("all", "xflare-ds41", "xtier-ds41u") and not args.out:
        build_ds41_decode_comparison()
    if args.suite in ("all", "xtier-inkling2"):
        suite_xtier_inkling2()

    # Final Red-Line #1 verification: /data/fast/workspaces/xtier must be 100% untouched
    xt_status = subprocess.check_output(
        ["git", "-C", str(XTIER_ROOT), "status", "--porcelain"], text=True
    ).strip()
    log(f"Final check: xtier git status clean={xt_status == ''} | host={host_snapshot()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
