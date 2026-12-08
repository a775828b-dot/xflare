#!/usr/bin/env python3
"""Stage 3.4 Apples-to-Apples Inkling-2-Small Tier 3 + Vision + Decode A/B Benchmark (`XFlare` vs `XTier v0.1.16`).

Validates every hard gate in Audit v3.1 (`D8`, `D9`, `D10`, `D11`) on the production
SM120 TP1 Core (`inkling2-s42-lm64k-vl-dspark`, Vision `image_concurrency=2` active throughout):
  1. True cold boot (`drop_caches=3`), ready latency vs XTier `127.53s`, 8-NUMA `MemFree` (`all >= 2.0 GiB`),
     and `HugePages_Total == 0`.
  2. Exact Copy (`xtier/bench/copy_test.py` via `low_cpu.sh`, 8 chunks at `c=1` & `c=2`, `T=0.01`, `reasoning_effort=low`)
     -> `0/8` differences at both `c=1` and `c=2`.
  3. Multimodal Vision (`D11`, `image_concurrency=2`):
     - Official XTier `mm_check_flex.py` `4/4` JPEGs via `low_cpu.sh`
     - Split-color short vision check (`top=red, bottom=blue`)
     - `16K` long-context multimodal check (`top=green, bottom=yellow` after >12K text tokens)
     - Concurrent 2-image (`c=2`) multimodal stress check + 0.25s polling `peak_gpu_mib` (vs XTier `71,714 MiB`)
  4. Long-Context NIAH (`64K` & `262K`, 7-digit needle `8472915`) -> `100%` pass.
  5. Cold Prefill (`65,536`, `262,144`, `500,000` tokens on `dsh-corpus-all.txt`, `cold_cached_tokens == 0`, `output=256`)
     -> `D10` hard gate `>= 1.50x` XTier (`>= 5,975.0 / 3,688.5 / 2,411.9 tok/s`).
  6. Pure-Text Decode WITH Vision Active (`D10` + `D11`, `bs=1` and `bs=2`, all clients via `low_cpu.sh`):
     - `xtier/bench/decode_speed.py` (`c=1, 2`; 512 tokens, 2 rounds) vs XTier `70.0 / 75.0 tok/s`
     - `decode_speed_reasoning_low` (`c=1, 2`; 512 tokens, 2 rounds, `reasoning_effort=low`) vs XTier `68.13 / 76.50 tok/s`
     - `16K` Code-Recall `speed4` (`one` `bs=1` & `pair` `bs=2`, 3000 tokens) vs XTier `78.4 / 108.3 tok/s`
  7. Clean shutdown (`gpu_mem_mib <= 10`, `static_hugepages_total == 0`) + full CPU / Stage-DMA / NVMe `io_uring`
     cold-tier telemetry (`timeouts == 0`) + quantitative comparison against `baseline-xtier-inkling2.json`.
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
import urllib.request


XFLARE_ROOT = Path("/data/fast/workspaces/xflare")
XTIER_ROOT = Path("/data/fast/workspaces/xtier")
XTIER_DEV = Path("/data/fast/workspaces/xtier-dev")
ENV_ROOT = Path("/data/fast/nvme1/xflare-env")

LOW_CPU = str(XTIER_ROOT / "tools" / "low_cpu.sh")
XTIER_PY = str(XTIER_DEV / "env" / "bin" / "python")
XFLARE_PY = str(ENV_ROOT / "venv" / "bin" / "python")
XTIER_BENCH = XTIER_ROOT / "bench"
PROF_DIR = XTIER_DEV / "prof-20261111"
MM_CHECK = XTIER_DEV / "sglang-upgrade-20261201" / "mm_check_flex.py"

INKLING_TOK = "/data/fast/cold1/models/Inkling-2-Small"
INKLING_SERVED = "Inkling-2-Small"
DSH_CORPUS = "/data/fast/workspaces/lkqmoe-20260928/runs/dsh-corpus-all.txt"

XTIER_BASELINE_JSON = XFLARE_ROOT / "bench" / "baselines" / "baseline-xtier-inkling2.json"
S0_PPL_JSON = XFLARE_ROOT / "bench" / "results" / "stage3.2-s0-ppl.json"
S44_PPL_JSON = XFLARE_ROOT / "bench" / "results" / "stage3.2-s44-ppl.json"
DEFAULT_OUT = XFLARE_ROOT / "bench" / "results" / "stage3.4-inkling2-ab.json"
TMP_ROOT = ENV_ROOT / "tmp" / "stage34_inkling2_ab"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_cmd(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    timeout: int = 2400,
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
        "output_tail": (p.stdout or "")[-6000:],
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


def numa_memfree_gib() -> dict[str, float]:
    out: dict[str, float] = {}
    node_root = Path("/sys/devices/system/node")
    for p in sorted(node_root.glob("node[0-9]*"), key=lambda x: int(x.name[4:])):
        mf = p / "meminfo"
        if not mf.is_file():
            continue
        for ln in mf.read_text().splitlines():
            if "MemFree:" in ln:
                kb = int(ln.split()[-2])
                out[p.name] = round(kb / (1024.0 * 1024.0), 2)
                break
    return out


def disk_usage_cold_drives() -> dict[str, dict]:
    out: dict[str, dict] = {}
    p = subprocess.run(
        ["df", "-BG", "/data/fast/cold1", "/data/fast/cold2", "/data/fast/cold3", "/data/fast/cold4"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    for ln in (p.stdout or "").splitlines()[1:]:
        parts = ln.split()
        if len(parts) >= 6:
            out[parts[5]] = {
                "size": parts[1],
                "used": parts[2],
                "avail": parts[3],
                "use_pct": parts[4],
            }
    return out


def host_snapshot() -> dict:
    mi = meminfo_kb()
    numa_free = numa_memfree_gib()
    return {
        "gpu_mem_mib": gpu_mem_mib(),
        "mem_available_gib": round(mi.get("MemAvailable", 0) / (1024 * 1024), 2),
        "mem_free_gib": round(mi.get("MemFree", 0) / (1024 * 1024), 2),
        "anon_hugepages_gib": round(mi.get("AnonHugePages", 0) / (1024 * 1024), 2),
        "static_hugepages_total": mi.get("HugePages_Total", 0),
        "numa_mem_free_gib": numa_free,
        "min_numa_mem_free_gib": min(numa_free.values()) if numa_free else None,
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


def wait_models_ready(port: int, proc: subprocess.Popen, timeout_s: float = 360.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/models"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"xflare-serve exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3.0) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode("utf-8"))
                    if data.get("data"):
                        return round(time.monotonic() - t0, 3)
        except Exception:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"xflare-serve on :{port} did not become ready within {timeout_s}s")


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


def stream_chat_once(
    port: int,
    model: str,
    messages: list[dict],
    *,
    max_tokens: int = 256,
    temperature: float = 0.01,
    ignore_eos: bool = False,
    reasoning_effort: str | None = None,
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
    if reasoning_effort is not None:
        body["reasoning_effort"] = reasoning_effort
    if chat_template_kwargs is not None:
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
    content_chunks: list[str] = []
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
                rc_txt = d.get("reasoning_content") or ""
                c_txt = d.get("content") or ""
                txt = rc_txt + c_txt
                if c_txt:
                    content_chunks.append(c_txt)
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
        "final_content": "".join(content_chunks),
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


def run_vision_checks(port: int, model: str, send_chat_kwargs: bool) -> dict:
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
    ckw = {"reasoning_effort": "low"} if send_chat_kwargs else None
    out: dict = {}
    try:
        # 1. Official XTier 4/4 JPEG test via low_cpu.sh
        r_mm = run_cmd([LOW_CPU, XTIER_PY, str(MM_CHECK), str(port), model, "inkling2"], timeout=600)
        mm_out = r_mm["output_tail"]
        m = re.search(r"MM-SUMMARY\s+(\d+)/4\s+in\s+([0-9.]+)s", mm_out)
        out["mm_4of4"] = {
            "rc": r_mm["rc"],
            "passed": int(m.group(1)) if m else 0,
            "elapsed_s": float(m.group(2)) if m else r_mm["elapsed_s"],
            "pass": r_mm["rc"] == 0 and bool(m and int(m.group(1)) == 4),
            "raw": mm_out.strip(),
        }

        # 2. Split-color short vision check (top=red, bottom=blue)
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
            max_tokens=256,
            temperature=0.01,
            reasoning_effort="low",
            chat_template_kwargs=ckw,
        )
        low_s = r_short["text"].lower()
        out["vision_split_short"] = {
            "pass": ("red" in low_s) and ("blue" in low_s),
            "ttft_s": r_short["ttft_s"],
            "decode_tok_s": r_short["decode_tok_s"],
            "prompt_tokens": r_short["prompt_tokens"],
            "text": r_short["text"][:240],
        }

        # 3. 16K Long-context multimodal check (top=green, bottom=yellow)
        b64_long = make_split_jpeg_b64((30, 180, 60), (240, 210, 30))
        filler = "Telemetry verification block for multimodal long-context memory stability audit. " * 900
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
            max_tokens=256,
            temperature=0.01,
            reasoning_effort="low",
            chat_template_kwargs=ckw,
        )
        low_l = r_long["text"].lower()
        out["vision_long_16k"] = {
            "pass": ("green" in low_l) and ("yellow" in low_l),
            "prompt_tokens": r_long["prompt_tokens"],
            "ttft_s": r_long["ttft_s"],
            "decode_tok_s": r_long["decode_tok_s"],
            "text": r_long["text"][:240],
        }

        # 4. Concurrent 2-image (`image_concurrency=2`) multi-image peak VRAM & accuracy check
        b64_c0 = make_split_jpeg_b64((220, 30, 30), (240, 210, 30))  # red / yellow
        b64_c1 = make_split_jpeg_b64((30, 70, 220), (30, 180, 60))   # blue / green

        def _ask_img(b64_img: str) -> dict:
            return stream_chat_once(
                port,
                model,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                            {
                                "type": "text",
                                "text": "Name the color of the top half and the color of the bottom half in English.",
                            },
                        ],
                    }
                ],
                max_tokens=256,
                temperature=0.01,
                reasoning_effort="low",
                chat_template_kwargs=ckw,
            )

        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            rc0, rc1 = list(ex.map(_ask_img, [b64_c0, b64_c1]))
        ok_c0 = ("red" in rc0["text"].lower()) and ("yellow" in rc0["text"].lower())
        ok_c1 = ("blue" in rc1["text"].lower()) and ("green" in rc1["text"].lower())
        out["vision_concurrent_2img"] = {
            "pass": ok_c0 and ok_c1,
            "img0_ok": ok_c0,
            "img1_ok": ok_c1,
            "ttft_s": [rc0["ttft_s"], rc1["ttft_s"]],
            "texts": [rc0["text"][:160], rc1["text"][:160]],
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
    send_chat_kwargs: bool,
) -> dict:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    unit = "Distributed inference telemetry log entry for verification and memory pooling validation. "
    unit_toks = len(tok.encode(unit, add_special_tokens=False))
    needle_code = "8472915"
    needle_line = f"\n[CATALOG RECORD] The archive catalog ID for Observation-2026 is {needle_code}.\n"
    question = "\nQuestion: According to the catalog record above, what is the 7-digit archive catalog ID for Observation-2026? Reply with ONLY the 7 digits."
    ckw = {"reasoning_effort": "low"} if send_chat_kwargs else None

    results: dict = {}
    for ctx_toks in target_contexts:
        half_reps = max(100, (ctx_toks - 128) // (2 * max(unit_toks, 1)))
        tag = f"[niah-{ctx_toks}-{time.time():.6f}]\n"
        prompt = tag + (unit * half_reps) + needle_line + (unit * half_reps) + question
        r = stream_chat_once(
            port,
            model,
            [{"role": "user", "content": prompt}],
            max_tokens=256,
            temperature=0.01,
            reasoning_effort="low",
            chat_template_kwargs=ckw,
        )
        passed = needle_code in r["text"]
        results[f"{ctx_toks // 1024}K"] = {
            "prompt_tokens": r["prompt_tokens"],
            "cached_tokens": r["cached_tokens"],
            "ttft_s": r["ttft_s"],
            "prefill_tok_s": r["prefill_tok_s"],
            "pass": passed,
            "answer": r["text"][:180],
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
    """Mirrors `xtier/bench/context_speed.py` on `dsh-corpus-all.txt` (`65536, 262144, 500000`, `output=256`)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tokenizer_dir, trust_remote_code=True)
    ids = tok.encode(Path(DSH_CORPUS).read_text(encoding="utf-8", errors="ignore"), add_special_tokens=False)
    task = (
        "\n\n---\nThe text above is a log of earlier coding-agent sessions. Write a detailed review for a new team "
        "member: what the sessions worked on, the main problems and how they were solved, the decisions taken, and "
        "what is still open. Use sections and be thorough."
    )
    # Unmeasured 32K warmup from corpus tail (matching `suite_xtier_inkling2 --warmup 32768`)
    w_txt = f"[warmup-{time.time():.3f}]\n" + tok.decode(ids[-32768:]) + task
    _ = stream_chat_once(port, model, [{"role": "user", "content": w_txt}], max_tokens=16, temperature=0.01)

    rows = []
    for n in contexts:
        unique_hdr = f"[cold-ctx-{n}-{time.time():.6f}]\n"
        body_txt = unique_hdr + tok.decode(ids[:n]) + task
        m0 = get_helios_metrics(port)
        t_c0 = time.monotonic()
        cold = stream_chat_once(port, model, [{"role": "user", "content": body_txt}], max_tokens=256, temperature=0.01)
        wall_c = time.monotonic() - t_c0
        m1 = get_helios_metrics(port)
        rep = stream_chat_once(port, model, [{"role": "user", "content": body_txt}], max_tokens=256, temperature=0.01)
        m2 = get_helios_metrics(port)
        hd_cold = helios_delta(m0, m1, max(wall_c - cold["ttft_s"], 1e-3))
        hd_rep = helios_delta(m1, m2, max((rep["last_t"] - rep["first_t"]), 1e-3))
        row = {
            "context": n,
            "prompt_tokens": cold["prompt_tokens"],
            "cold_cached_tokens": cold["cached_tokens"],
            "output_tokens": cold["completion_tokens"],
            "ttft_s": round(cold["ttft_s"], 2),
            "prefill_tok_s": cold["prefill_tok_s"],
            "decode_tok_s": round(statistics.median([cold["decode_tok_s"], rep["decode_tok_s"]]), 1),
            "decode_runs": [cold["decode_tok_s"], rep["decode_tok_s"]],
            "repeat_ttft_s": [round(rep["ttft_s"], 3)],
            "repeat_cached_tokens": rep["cached_tokens"],
            "cold_step_metrics": hd_cold,
            "repeat_step_metrics": hd_rep,
        }
        rows.append(row)
        log(
            f"  XFlare context_speed {n}: pt={row['prompt_tokens']} (cold_cached={row['cold_cached_tokens']}) "
            f"ttft={row['ttft_s']}s prefill={row['prefill_tok_s']} tok/s repeat_ttft={row['repeat_ttft_s'][0]}s "
            f"(rep_cached={row['repeat_cached_tokens']}) dec={row['decode_tok_s']} tok/s"
        )
    return rows


def run_short_decode_reasoning_low(
    port: int,
    model: str,
    concurrencies: tuple[int, ...],
    send_chat_kwargs: bool,
    tokens: int = 512,
    rounds_n: int = 2,
) -> dict:
    prompts = [
        "Write a Python class implementing an LRU cache with get and put in O(1), with docstrings and a short usage example.",
        "Explain how a CPU branch predictor works, covering two-level adaptive predictors and why mispredictions are costly.",
        "用中文详细介绍一下长城的历史，包括修建的朝代、主要用途和今天的保护情况。",
        "Solve step by step: a train leaves at 9:15 at 84 km/h, another at 10:00 at 120 km/h on the same track. When does the second catch up?",
    ]
    ckw = {"reasoning_effort": "low"} if send_chat_kwargs else None
    out: dict = {}
    for conc in concurrencies:
        m0 = get_helios_metrics(port)
        t_all0 = time.monotonic()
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
                            temperature=0.01,
                            ignore_eos=True,
                            reasoning_effort="low",
                            chat_template_kwargs=ckw,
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
        dt_all = time.monotonic() - t_all0
        m1 = get_helios_metrics(port)
        out[f"c{conc}"] = {
            "summary": {
                "concurrency": conc,
                "tokens": tokens,
                "per_request": round(statistics.mean(v for rr in round_rows for v in rr["per_request"]), 2),
                "aggregate": round(statistics.mean(rr["aggregate"] for rr in round_rows), 2),
                "round2_steady_aggregate": round_rows[-1]["aggregate"],
            },
            "rounds": round_rows,
            "helios_step_metrics": helios_delta(m0, m1, dt_all),
        }
    return out


def run_speed4_profile(port: int, model: str, tag: str, tmp_dir: Path) -> dict:
    """Runs XTier's `speed4.sh` (`decode_profile5.py --window 0` + `steps.py`) via `low_cpu.sh` for `one` and `pair`."""
    prof_script = str(PROF_DIR / "decode_profile5.py")
    steps_script = str(PROF_DIR / "steps.py")
    pdir = tmp_dir / f"speed4_{tag}"
    pdir.mkdir(parents=True, exist_ok=True)

    # 1. Warmup + `one` (16K prompt, 3000 tokens)
    run_cmd(
        [LOW_CPU, XTIER_PY, prof_script, str(port), model, str(pdir / "warm"), "--window", "0", "--max-tokens", "1500"],
        timeout=900,
    )

    m0 = get_helios_metrics(port)
    t0 = time.monotonic()
    run_cmd(
        [LOW_CPU, XTIER_PY, prof_script, str(port), model, str(pdir / "one"), "--window", "0", "--max-tokens", "3000"],
        timeout=1200,
    )
    wall_one = time.monotonic() - t0
    m1 = get_helios_metrics(port)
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

    mp0 = get_helios_metrics(port)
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
    mp1 = get_helios_metrics(port)
    st_pair = run_cmd([XTIER_PY, steps_script, str(pdir / "t0"), str(pdir / "t1")], timeout=60)
    pair_steps = None
    for ln in st_pair["output_tail"].splitlines():
        if ln.startswith("STEPS "):
            pair_steps = json.loads(ln[6:])

    return {
        "one": {
            "wall_s": round(wall_one, 3),
            "steps": one_steps,
            "metrics_delta": helios_delta(m0, m1, wall_one),
        },
        "pair": {
            "wall_s": round(wall_pair, 3),
            "steps": pair_steps,
            "metrics_delta": helios_delta(mp0, mp1, wall_pair),
        },
    }


def parse_xflare_telemetry(lines: list[str]) -> dict:
    cpu_parsed: dict = {}
    cold_parsed: dict = {}
    stage_parsed: dict = {}
    for ln in reversed(lines):
        if not cpu_parsed and "[xflare-cpu SUMMARY]" in ln:
            cpu_parsed["raw"] = ln
            for key, pat, typ in (
                ("total_calls", r"total_calls=(\d+)", int),
                ("decode_calls", r"decode_calls=(\d+)", int),
                ("avg_tok", r"avg_tok=([0-9.]+)", float),
                ("avg_routes", r"avg_routes=([0-9.]+)", float),
                ("avg_uniq", r"avg_uniq=([0-9.]+)", float),
                ("avg_cpu_us", r"avg_cpu=([0-9.]+)us", float),
                ("p50_cpu_us", r"p50=([0-9.]+)", float),
                ("p95_cpu_us", r"p95=([0-9.]+)", float),
                ("p99_cpu_us", r"p99=([0-9.]+)", float),
                ("gpu_inter_layer_us", r"gpu_inter_layer=([0-9.]+)us", float),
                ("gpu_inter_step_us", r"gpu_inter_step=([0-9.]+)us", float),
                ("est_step_ms", r"est_step=([0-9.]+)ms", float),
                ("dyn_swaps", r"dyn_swaps=(\d+)", int),
                ("gpu_hit_pct", r"gpu_hit=([0-9.]+)%", float),
                ("timeouts", r"timeouts=(\d+)", int),
            ):
                m = re.search(pat, ln)
                if m:
                    cpu_parsed[key] = typ(m.group(1))
        if not cold_parsed and "[xflare-cold-tier SUMMARY]" in ln:
            cold_parsed["raw"] = ln
            for key, pat, typ in (
                ("direct_io", r"O_DIRECT=(true|false)", lambda s: s == "true"),
                ("fetches", r"fetches=(\d+)", int),
                ("evictions", r"evictions=(\d+)", int),
                ("read_mib", r"read=([0-9.]+)MiB", float),
                ("avg_wait_us", r"avg_wait=([0-9.]+)us", float),
                ("overlap_calls", r"overlap_calls=(\d+)", int),
                ("lookahead", r"lookahead=(\d+)", int),
            ):
                m = re.search(pat, ln)
                if m:
                    cold_parsed[key] = typ(m.group(1))
        if not stage_parsed and "[xflare-stage-dma SUMMARY]" in ln:
            stage_parsed["raw"] = ln
            for key, pat, typ in (
                ("total_tiles", r"total_tiles=(\d+)", int),
                ("lookahead_hits", r"lookahead_hits=(\d+)", int),
                ("early_signals", r"early_signals=(\d+)", int),
                ("trimmed_slots", r"trimmed_slots=(\d+)", int),
            ):
                m = re.search(pat, ln)
                if m:
                    stage_parsed[key] = typ(m.group(1))
    return {
        "cpu": cpu_parsed,
        "cold_tier": cold_parsed,
        "stage_dma": stage_parsed,
    }


def build_xtier_comparison(results: dict) -> dict:
    if not XTIER_BASELINE_JSON.is_file():
        return {"error": f"Missing {XTIER_BASELINE_JSON}"}
    xt = json.loads(XTIER_BASELINE_JSON.read_text(encoding="utf-8"))

    comp: dict = {}

    # 1. Boot
    xf_boot = (results.get("boot") or {}).get("ready_s")
    xt_boot = (xt.get("boot") or {}).get("ready_s")
    comp["boot"] = {
        "xflare_ready_s": xf_boot,
        "xtier_ready_s": xt_boot,
        "speedup_x": round(xt_boot / xf_boot, 2) if (xf_boot and xt_boot) else None,
        "min_numa_mem_free_gib": (results.get("boot") or {}).get("min_numa_mem_free_gib"),
        "static_hugepages_total": (results.get("boot") or {}).get("static_hugepages_total"),
    }

    # 2. PPL 6x4096 (from Stage 3.2 S=0 and S=44 scored_prefill Cores)
    xt_nll = (((xt.get("ppl_6x4096") or {}).get("summary") or {}).get("all") or {}).get("nll")
    ppl_comp: dict = {"xtier_nll": xt_nll}
    if S0_PPL_JSON.is_file():
        s0 = json.loads(S0_PPL_JSON.read_text(encoding="utf-8"))
        ppl_comp["xflare_s0_nll"] = s0.get("xflare_s0_nll_6x4096") or (
            ((s0.get("ppl_summary") or s0.get("s0_ppl_summary") or {}).get("all") or {}).get("nll")
        )
        ppl_comp["s0_vs_xtier_dnll"] = (
            s0.get("dnll_vs_xtier")
            if s0.get("dnll_vs_xtier") is not None
            else ((s0.get("vs_xtier") or s0.get("pairwise_xtier_vs_s0") or {}).get("nll_diff"))
        )
    if S44_PPL_JSON.is_file():
        s44 = json.loads(S44_PPL_JSON.read_text(encoding="utf-8"))
        ppl_comp["xflare_s44_nll"] = s44.get("xflare_s44_nll_6x4096") or (
            ((s44.get("ppl_summary") or s44.get("s44_ppl_summary") or {}).get("all") or {}).get("nll")
        )
        ppl_comp["s44_vs_xtier_dnll"] = (
            s44.get("dnll_vs_xtier")
            if s44.get("dnll_vs_xtier") is not None
            else ((s44.get("vs_xtier") or s44.get("pairwise_xtier_vs_s44") or {}).get("nll_diff"))
        )
        ppl_comp["s44_vs_s0_dnll"] = ((s44.get("vs_s0") or s44.get("pairwise_s0_vs_s44") or {}).get("nll_diff"))
    comp["ppl_6x4096"] = ppl_comp

    # 3. Copy & NIAH & Vision
    cp = results.get("copy_test") or {}
    cp_c1_ok = "0/8 copies differ" in ((cp.get("c1") or {}).get("summary_line") or "")
    cp_c2_ok = "0/8 copies differ" in ((cp.get("c2") or {}).get("summary_line") or "")
    comp["copy_test"] = {
        "c1_pass": cp_c1_ok,
        "c2_pass": cp_c2_ok,
        "c1_summary": (cp.get("c1") or {}).get("summary_line"),
        "c2_summary": (cp.get("c2") or {}).get("summary_line"),
    }

    vis = results.get("vision") or {}
    comp["vision"] = {
        "mm_4of4_pass": bool((vis.get("mm_4of4") or {}).get("pass")),
        "mm_4of4_elapsed_s": (vis.get("mm_4of4") or {}).get("elapsed_s"),
        "xtier_mm_4of4_elapsed_s": ((xt.get("vision") or {}).get("mm_4of4") or {}).get("elapsed_s"),
        "split_short_pass": bool((vis.get("vision_split_short") or {}).get("pass")),
        "long_16k_pass": bool((vis.get("vision_long_16k") or {}).get("pass")),
        "concurrent_2img_pass": bool((vis.get("vision_concurrent_2img") or {}).get("pass")),
        "xflare_peak_gpu_mib": vis.get("peak_gpu_mib"),
        "xtier_peak_gpu_mib": (xt.get("vision") or {}).get("peak_gpu_mib"),
    }

    niah = results.get("niah") or {}
    comp["niah"] = {
        "64K_pass": bool((niah.get("64K") or {}).get("pass")),
        "256K_pass": bool((niah.get("256K") or {}).get("pass")),
    }

    # 4. Prefill (`64K, 262K, 500K` >= 1.5x XTier)
    xt_ctx_map = {int(r["context"]): r for r in (xt.get("context_speed") or [])}
    prefill_rows = {}
    for row in results.get("context_speed") or []:
        c = int(row["context"])
        xt_r = xt_ctx_map.get(c) or {}
        xf_tps = row.get("prefill_tok_s")
        xt_tps = xt_r.get("prefill_tok_s")
        ratio = round(xf_tps / xt_tps, 4) if (xf_tps and xt_tps) else None
        prefill_rows[str(c)] = {
            "xflare_prefill_tok_s": xf_tps,
            "xtier_prefill_tok_s": xt_tps,
            "ratio_x": ratio,
            "xflare_ttft_s": row.get("ttft_s"),
            "xtier_ttft_s": xt_r.get("ttft_s"),
            "xflare_repeat_ttft_s": (row.get("repeat_ttft_s") or [None])[0],
            "xtier_repeat_ttft_s": (xt_r.get("repeat_ttft_s") or [None])[0],
            "pass_1_5x_gate": bool(ratio is not None and ratio >= 1.50),
        }
    comp["prefill"] = prefill_rows

    # 5. Decode (`bs=1` and `bs=2`)
    dec_comp: dict = {"decode_speed": {}, "decode_speed_reasoning_low": {}, "speed4_16k": {}}
    for c in ("c1", "c2"):
        xf_d = (((results.get("decode_speed") or {}).get(c) or {}).get("summary") or {}).get("aggregate")
        xt_d = (((xt.get("decode_speed") or {}).get(c) or {}).get("summary") or {}).get("aggregate")
        dec_comp["decode_speed"][c] = {
            "xflare_tok_s": xf_d,
            "xtier_tok_s": xt_d,
            "ratio_x": round(xf_d / xt_d, 4) if (xf_d and xt_d) else None,
            "beat_xtier": bool(xf_d and xt_d and xf_d > xt_d),
            "hit_1_1x_target": bool(xf_d and xt_d and (xf_d / xt_d) >= 1.10),
            "xflare_step_metrics": ((results.get("decode_speed") or {}).get(c) or {}).get("helios_step_metrics"),
        }

        xf_rl = (((results.get("decode_speed_reasoning_low") or {}).get(c) or {}).get("summary") or {}).get("aggregate")
        xt_rl = (((xt.get("decode_speed_reasoning_low") or {}).get(c) or {}).get("summary") or {}).get("aggregate")
        dec_comp["decode_speed_reasoning_low"][c] = {
            "xflare_tok_s": xf_rl,
            "xtier_tok_s": xt_rl,
            "ratio_x": round(xf_rl / xt_rl, 4) if (xf_rl and xt_rl) else None,
            "beat_xtier": bool(xf_rl and xt_rl and xf_rl > xt_rl),
            "hit_1_1x_target": bool(xf_rl and xt_rl and (xf_rl / xt_rl) >= 1.10),
            "xflare_step_metrics": ((results.get("decode_speed_reasoning_low") or {}).get(c) or {}).get("helios_step_metrics"),
        }

    xf_one = (((((results.get("speed4_16k") or {}).get("one") or {}).get("steps") or {}).get("requests") or [{}])[0]).get("tok_s")
    xt_one = (((((xt.get("speed4_16k") or {}).get("one") or {}).get("steps") or {}).get("requests") or [{}])[0]).get("tok_s")
    dec_comp["speed4_16k"]["bs1_one"] = {
        "xflare_tok_s": xf_one,
        "xtier_tok_s": xt_one,
        "ratio_x": round(xf_one / xt_one, 4) if (xf_one and xt_one) else None,
        "beat_xtier": bool(xf_one and xt_one and xf_one > xt_one),
        "hit_1_1x_target": bool(xf_one and xt_one and (xf_one / xt_one) >= 1.10),
        "xflare_metrics": ((results.get("speed4_16k") or {}).get("one") or {}).get("metrics_delta"),
    }

    xf_pair = ((((results.get("speed4_16k") or {}).get("pair") or {}).get("steps") or {}).get("window_tok_s"))
    xt_pair = ((((xt.get("speed4_16k") or {}).get("pair") or {}).get("steps") or {}).get("window_tok_s"))
    dec_comp["speed4_16k"]["bs2_pair"] = {
        "xflare_tok_s": xf_pair,
        "xtier_tok_s": xt_pair,
        "ratio_x": round(xf_pair / xt_pair, 4) if (xf_pair and xt_pair) else None,
        "beat_xtier": bool(xf_pair and xt_pair and xf_pair > xt_pair),
        "hit_1_1x_target": bool(xf_pair and xt_pair and (xf_pair / xt_pair) >= 1.10),
        "xflare_metrics": ((results.get("speed4_16k") or {}).get("pair") or {}).get("metrics_delta"),
    }
    comp["decode"] = dec_comp

    # 6. Gate Evaluation Summary (`D10` + `D11`)
    tel_cpu = ((results.get("telemetry") or {}).get("cpu") or {})
    post = results.get("post_exit") or {}
    gates = {
        "ppl_dnll_le_0_005": bool(
            ppl_comp.get("s44_vs_xtier_dnll") is not None and ppl_comp["s44_vs_xtier_dnll"] <= 0.005
        ),
        "copy_c1_c2_0of8": cp_c1_ok and cp_c2_ok,
        "vision_all_pass": bool(
            comp["vision"]["mm_4of4_pass"]
            and comp["vision"]["split_short_pass"]
            and comp["vision"]["long_16k_pass"]
            and comp["vision"]["concurrent_2img_pass"]
        ),
        "niah_64k_262k_100pct": bool(comp["niah"]["64K_pass"] and comp["niah"]["256K_pass"]),
        "prefill_64k_262k_500k_ge_1_5x": bool(
            prefill_rows and all(r["pass_1_5x_gate"] for r in prefill_rows.values())
        ),
        "decode_bs1_bs2_gt_xtier": bool(
            dec_comp["decode_speed"].get("c1", {}).get("beat_xtier")
            and dec_comp["decode_speed"].get("c2", {}).get("beat_xtier")
            and dec_comp["decode_speed_reasoning_low"].get("c1", {}).get("beat_xtier")
            and dec_comp["decode_speed_reasoning_low"].get("c2", {}).get("beat_xtier")
            and dec_comp["speed4_16k"].get("bs1_one", {}).get("beat_xtier")
            and dec_comp["speed4_16k"].get("bs2_pair", {}).get("beat_xtier")
        ),
        "numa_mem_free_ge_2gib": bool(
            comp["boot"]["min_numa_mem_free_gib"] is not None and comp["boot"]["min_numa_mem_free_gib"] >= 2.0
        ),
        "zero_timeouts": tel_cpu.get("timeouts", 0) == 0,
        "clean_post_exit": bool(
            post.get("gpu_mem_mib", 9999) <= 10 and post.get("static_hugepages_total", 1) == 0
        ),
    }
    comp["gates"] = gates
    comp["all_hard_gates_pass"] = all(gates.values())
    return comp


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", default=str(ENV_ROOT / "cores" / "inkling2-s31-lm67k-vl-dspark"))
    ap.add_argument("--port", type=int, default=18087)
    ap.add_argument("--hot-slots", type=int, default=31)
    ap.add_argument("--cold-tail-pct", default="1.04")
    ap.add_argument("--vram-exclusive", type=int, default=1)
    ap.add_argument("--lanes", type=int, default=12)
    ap.add_argument("--prestash-k", type=int, default=2)
    ap.add_argument("--dyn-swaps", type=int, default=16)
    ap.add_argument("--spec-fixed-width", default="0")
    ap.add_argument("--host-kv-gib", default="6")
    ap.add_argument("--adaptive-alpha", default="0.50")
    ap.add_argument("--send-chat-template-kwargs", action="store_true", help="Also include chat_template_kwargs in direct HTTP calls")
    ap.add_argument(
        "--only",
        default="all",
        help="Comma-separated subsets (`copy,vision,niah,prefill,decode,speed4`) or `all`",
    )
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(k, None)
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"

    subsets = (
        {"copy", "vision", "niah", "prefill", "decode", "speed4"}
        if args.only == "all"
        else {s.strip() for s in args.only.split(",") if s.strip()}
    )

    log(
        f"=== Stage 3.4 XFlare Inkling-2-Small A/B Suite (`{args.core}`, S={args.hot_slots}, "
        f"cold_tail={args.cold_tail_pct}%, dyn_swaps={args.dyn_swaps}, prestash_k={args.prestash_k}, "
        f"host_kv={args.host_kv_gib} GiB, subsets={sorted(subsets)}) ==="
    )
    ensure_clean_host()
    TMP_ROOT.mkdir(parents=True, exist_ok=True)
    log_path = TMP_ROOT / "xflare-inkling2-serve.log"

    drop_caches()
    set_governor("performance")

    srv_env = os.environ.copy()
    srv_env.update(
        {
            "PORT": str(args.port),
            "XFLARE_SERVED_MODEL": INKLING_SERVED,
            "XFLARE_CORE": args.core,
            "XFLARE_POOL": "/data/fast/cold1/xflare-pools/Inkling-2-Small/manifest.json",
            "XFLARE_SEED_PROFILE": "/data/fast/cold1/models/Inkling-2-Small/xtier-seed.json",
            "XFLARE_HOT_SLOTS": str(args.hot_slots),
            "XFLARE_COLD_TAIL_PCT": str(args.cold_tail_pct),
            "XFLARE_VRAM_EXCLUSIVE": str(args.vram_exclusive),
            "XFLARE_LANES_PER_NODE": str(args.lanes),
            "XFLARE_PRESTASH_K": str(args.prestash_k),
            "XFLARE_DYN_SWAPS": str(args.dyn_swaps),
            "XFLARE_SPEC_FIXED_WIDTH": str(args.spec_fixed_width),
            "XFLARE_HOST_KV_GIB": str(args.host_kv_gib),
            "XFLARE_ADAPTIVE_ALPHA": str(args.adaptive_alpha),
            "XFLARE_ENV_ROOT": str(ENV_ROOT),
        }
    )

    unit = "xflare-s34-inkling2"
    cmd = [
        "systemd-run",
        "--user",
        "--scope",
        f"--unit={unit}",
        "-p",
        "CPUWeight=10000",
        "bash",
        str(XFLARE_ROOT / "scripts" / "run-xflare-inkling2.sh"),
    ]

    results: dict = {
        "date": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "engine": "xflare",
        "model": INKLING_SERVED,
        "xflare_commit": subprocess.check_output(["git", "-C", str(XFLARE_ROOT), "rev-parse", "HEAD"], text=True).strip(),
        "hyperflare_inference_commit": subprocess.check_output(
            ["git", "-C", str(ENV_ROOT / "src" / "hyperflare-inference"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "hyperflare_recipes_commit": subprocess.check_output(
            ["git", "-C", str(ENV_ROOT / "src" / "hyperflare-recipes"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "config": {
            "core": args.core,
            "port": args.port,
            "hot_slots": args.hot_slots,
            "cold_tail_pct": float(args.cold_tail_pct),
            "vram_exclusive": bool(args.vram_exclusive),
            "lanes_per_node": args.lanes,
            "prestash_k": args.prestash_k,
            "dyn_swaps": args.dyn_swaps,
            "spec_fixed_width": args.spec_fixed_width or "adaptive",
            "host_kv_gib": float(args.host_kv_gib),
            "adaptive_alpha": args.adaptive_alpha or "auto(1.0)",
        },
        "cold_drives_df": disk_usage_cold_drives(),
    }

    log_f = log_path.open("w")
    proc = subprocess.Popen(cmd, env=srv_env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        ready_s = wait_models_ready(args.port, proc, timeout_s=300.0)
        results["boot"] = {"ready_s": ready_s, **host_snapshot()}
        log(f"  XFlare Inkling-2-Small READY in {ready_s}s: {results['boot']}")

        if "copy" in subsets:
            log("  [1/6] Running Exact Copy (`copy_test.py`, 8 chunks, c=1 & c=2, T=0.01, reasoning_effort=low)...")
            results["copy_test"] = {}
            for conc in (1, 2):
                r_cp = run_cmd(
                    [
                        LOW_CPU,
                        XTIER_PY,
                        str(XTIER_BENCH / "copy_test.py"),
                        "--port",
                        str(args.port),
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
                        f"xflare-inkling2-s34-c{conc}",
                        "--out",
                        str(TMP_ROOT / "copy"),
                    ],
                    cwd=XTIER_ROOT,
                    timeout=900,
                )
                cp_line = [ln for ln in r_cp["output_tail"].splitlines() if ln.startswith("COPY ")]
                results["copy_test"][f"c{conc}"] = {
                    "rc": r_cp["rc"],
                    "elapsed_s": r_cp["elapsed_s"],
                    "summary_line": cp_line[-1] if cp_line else r_cp["output_tail"][-240:],
                }
                log(f"    Copy c={conc}: {results['copy_test'][f'c{conc}']['summary_line']}")

        if "vision" in subsets:
            log("  [2/6] Running Vision 4/4 + Split Short + 16K Multimodal + Concurrent 2-Image Peak VRAM...")
            results["vision"] = run_vision_checks(args.port, INKLING_SERVED, args.send_chat_template_kwargs)
            log(
                f"    Vision: 4/4={results['vision']['mm_4of4']['pass']} ({results['vision']['mm_4of4']['elapsed_s']}s) "
                f"short={results['vision']['vision_split_short']['pass']} "
                f"long16k={results['vision']['vision_long_16k']['pass']} "
                f"conc2={results['vision']['vision_concurrent_2img']['pass']} "
                f"peak_gpu={results['vision']['peak_gpu_mib']} MiB"
            )

        if "niah" in subsets:
            log("  [3/6] Running NIAH (64K, 262K)...")
            results["niah"] = run_needle_checks(
                args.port,
                INKLING_SERVED,
                INKLING_TOK,
                [65536, 262144],
                args.send_chat_template_kwargs,
            )

        if "prefill" in subsets:
            log("  [4/6] Running Cold Context Prefill (`65536, 262144, 500000`, output=256)...")
            results["context_speed"] = run_xflare_cold_context_speed(
                args.port,
                INKLING_SERVED,
                INKLING_TOK,
                [65536, 262144, 500000],
            )

        if "decode" in subsets:
            log("  [5/6] Running decode_speed.py (c=1, 2; 512 tokens, 2 rounds) + reasoning_effort=low...")
            results["decode_speed"] = {}
            for conc in (1, 2):
                dec_out = TMP_ROOT / f"decode_c{conc}.json"
                if dec_out.is_file():
                    dec_out.unlink()
                m0 = get_helios_metrics(args.port)
                t0 = time.monotonic()
                run_cmd(
                    [
                        LOW_CPU,
                        XTIER_PY,
                        str(XTIER_BENCH / "decode_speed.py"),
                        "--port",
                        str(args.port),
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
                dt = time.monotonic() - t0
                m1 = get_helios_metrics(args.port)
                d_data = json.loads(dec_out.read_text()) if dec_out.is_file() else {}
                rounds_list = d_data.get("rounds") or []
                r2_steady = round(rounds_list[-1]["aggregate"], 2) if rounds_list else None
                results["decode_speed"][f"c{conc}"] = {
                    **d_data,
                    "round2_steady_aggregate": r2_steady,
                    "helios_step_metrics": helios_delta(m0, m1, dt),
                }
                log(
                    f"    decode_speed c={conc}: mean={(d_data.get('summary') or {}).get('aggregate')} tok/s "
                    f"(round2={r2_steady}) | step={results['decode_speed'][f'c{conc}']['helios_step_metrics']}"
                )

            results["decode_speed_reasoning_low"] = run_short_decode_reasoning_low(
                args.port,
                INKLING_SERVED,
                (1, 2),
                args.send_chat_template_kwargs,
                tokens=512,
                rounds_n=2,
            )
            log(
                f"    decode_speed (reasoning_effort=low): "
                f"c1={results['decode_speed_reasoning_low']['c1']['summary']} "
                f"c2={results['decode_speed_reasoning_low']['c2']['summary']}"
            )

        if "speed4" in subsets:
            log("  [6/6] Running 16K Code-Recall speed4 (`one` bs=1 & `pair` bs=2, 3000 tokens)...")
            results["speed4_16k"] = run_speed4_profile(args.port, INKLING_SERVED, "xflare_inkling2", TMP_ROOT)
            log(f"    speed4 one: {(results['speed4_16k']['one'].get('steps') or {}).get('requests')}")
            log(f"    speed4 pair: {(results['speed4_16k']['pair'].get('steps') or {}).get('window_tok_s')} tok/s")

        results["helios_metrics_final"] = get_helios_metrics(args.port)
        results["mid_run_snapshot"] = host_snapshot()

    finally:
        log("  Stopping XFlare Inkling-2-Small cleanly...")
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
            results["telemetry"] = parse_xflare_telemetry(lines)
            results["server_summary_lines"] = [
                ln
                for ln in lines
                if any(
                    k in ln
                    for k in (
                        "[xflare-cpu SUMMARY]",
                        "[xflare-cold-tier SUMMARY]",
                        "[xflare-stage-dma SUMMARY]",
                        "[xflare-serve]",
                        "Allocate cache.",
                    )
                )
            ][-40:]

    results["vs_xtier"] = build_xtier_comparison(results)
    results["xtier_git_clean"] = (
        subprocess.check_output(["git", "-C", str(XTIER_ROOT), "status", "--porcelain"], text=True).strip() == ""
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"=== Saved {out_path} ===")
    log(f"=== Gate Summary: {json.dumps((results.get('vs_xtier') or {}).get('gates'), ensure_ascii=False)} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
