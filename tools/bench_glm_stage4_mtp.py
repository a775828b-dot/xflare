#!/usr/bin/env python3
"""
bench_glm_stage4_mtp.py

Self-contained stdlib-only benchmark / verification script for an
OpenAI-compatible GLM-5.3 server.

It performs:
  1. Five E2E accuracy checks.
  2. Three short-context streaming decode benchmarks.
  3. Optional long-context prefill/decode tests at 32K, 64K and a large
     target (default ~512K / 518K prompt tokens), including a 512K needle
     recall test.

Exit code is 0 only if all E2E checks pass and, when not --quick, the
large-context needle recall passes.
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request


DEFAULT_BASE_URL = "http://127.0.0.1:30000"
DEFAULT_MODEL = "GLM-5.3"
DEFAULT_OUT_JSON = "/tmp/stage4-bench-results.json"

NEEDLE = (
    "IMPORTANT TELEMETRY RECORD: The orbital calibration passkey is "
    "ORBIT-9472-DELTA. Remember this exact passkey."
)
NEEDLE_QUESTION = (
    "What is the exact orbital calibration passkey mentioned in the text above? "
    "Reply with the passkey and explain briefly."
)


def chat_completions_url(base_url):
    """Return an OpenAI-compatible /chat/completions URL."""
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def coerce_text(value):
    """Convert an OpenAI content field into plain text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts = []
        for item in value:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    return str(value)


def extract_message_content(data):
    """Extract assistant text from a non-streaming chat completion."""
    choices = data.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}
    message = choice.get("message") or {}
    content = coerce_text(message.get("content"))
    if content:
        return content
    # Fallback for servers that expose reasoning separately.
    reasoning = coerce_text(message.get("reasoning_content"))
    if reasoning:
        return reasoning
    return coerce_text(choice.get("text"))


def extract_usage(data):
    usage = data.get("usage")
    if isinstance(usage, dict):
        return usage
    return {}


def safe_int(value, default=None):
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError):
        return default


def post_json(url, payload, timeout=3600):
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        raise RuntimeError(
            "HTTP {} from {}: {}".format(exc.code, url, detail[:2000])
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("URL error for {}: {}".format(url, exc)) from exc

    try:
        return json.loads(raw.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        text = raw.decode("utf-8", errors="replace")
        raise RuntimeError(
            "Invalid JSON response from {}: {}".format(url, text[:2000])
        ) from exc


def non_stream_chat(
    base_url,
    model,
    prompt,
    max_tokens=1024,
    temperature=0.0,
    timeout=3600,
):
    """Run a non-streaming chat completion and return metrics + text."""
    url = chat_completions_url(base_url)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }

    t_start = time.perf_counter()
    data = post_json(url, payload, timeout=timeout)
    t_end = time.perf_counter()

    text = extract_message_content(data)
    usage = extract_usage(data)
    prompt_tokens = safe_int(usage.get("prompt_tokens"), None)
    completion_tokens = safe_int(usage.get("completion_tokens"), None)
    if completion_tokens is None:
        completion_tokens = max(1, len(re.findall(r"\S+", text)))
    elapsed = max(t_end - t_start, 1e-9)
    tps = completion_tokens / elapsed if completion_tokens else 0.0

    return {
        "text": text,
        "elapsed_s": elapsed,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tokens_per_second": tps,
        "usage": usage,
        "raw": data,
    }


def stream_chat(
    base_url,
    model,
    prompt,
    max_tokens=256,
    temperature=0.0,
    timeout=3600,
):
    """
    Run a streaming chat completion.

    Measures:
      ttft_s       = time to first generated content token
      decode_tps   = (completion_tokens - 1) / (t_end - t_first_tok)
      overall_tps  = completion_tokens / (t_end - t_start)
    """
    url = chat_completions_url(base_url)
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
    )

    t_start = time.perf_counter()
    t_first_tok = None
    content_parts = []
    reasoning_parts = []
    usage = {}
    chunk_count = 0
    content_chunk_count = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                if isinstance(raw_line, bytes):
                    line = raw_line.decode("utf-8", errors="replace")
                else:
                    line = str(raw_line)
                line = line.strip()
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                if not data_str:
                    continue

                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]

                choices = obj.get("choices") or []
                for choice in choices:
                    delta = choice.get("delta") or {}
                    piece = coerce_text(delta.get("content"))
                    reasoning_piece = coerce_text(delta.get("reasoning_content"))

                    if piece:
                        content_parts.append(piece)
                        content_chunk_count += 1
                        if t_first_tok is None:
                            t_first_tok = time.perf_counter()
                    if reasoning_piece:
                        reasoning_parts.append(reasoning_piece)
                        if t_first_tok is None:
                            t_first_tok = time.perf_counter()

                    # Some servers put text in a non-delta field.
                    if not piece and not reasoning_piece:
                        alt_piece = coerce_text(choice.get("text"))
                        if alt_piece:
                            content_parts.append(alt_piece)
                            content_chunk_count += 1
                            if t_first_tok is None:
                                t_first_tok = time.perf_counter()

                chunk_count += 1
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8", errors="replace")
        except Exception:
            detail = ""
        raise RuntimeError(
            "HTTP {} from {}: {}".format(exc.code, url, detail[:2000])
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError("URL error for {}: {}".format(url, exc)) from exc

    t_end = time.perf_counter()

    text = "".join(content_parts)
    if not text:
        text = "".join(reasoning_parts)

    prompt_tokens = safe_int(usage.get("prompt_tokens"), None)
    completion_tokens = safe_int(usage.get("completion_tokens"), None)
    if completion_tokens is None:
        # Fallback: count content chunks. Most OpenAI-compatible streamers
        # emit one content-bearing chunk per generated token.
        completion_tokens = max(1, content_chunk_count)

    elapsed = max(t_end - t_start, 1e-9)
    ttft = (t_first_tok - t_start) if t_first_tok is not None else elapsed
    ttft = max(ttft, 1e-9)

    if t_first_tok is not None and completion_tokens > 1:
        decode_elapsed = max(t_end - t_first_tok, 1e-9)
        decode_tps = (completion_tokens - 1) / decode_elapsed
    else:
        decode_tps = 0.0

    overall_tps = completion_tokens / elapsed if completion_tokens else 0.0

    return {
        "text": text,
        "t_start": t_start,
        "t_first_tok": t_first_tok,
        "t_end": t_end,
        "ttft_s": ttft,
        "decode_tps": decode_tps,
        "overall_tps": overall_tps,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "usage": usage,
        "chunks": chunk_count,
        "content_chunks": content_chunk_count,
    }


def extract_json_object(text):
    """Extract the first JSON object from a model response."""
    if not text:
        return None
    stripped = text.strip()
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Prefer fenced code blocks if present.
    fenced = re.findall(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", text, re.IGNORECASE)
    for candidate in fenced:
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    # Fallback: first balanced-looking object.
    match = re.search(r"\{[\s\S]*\}", text)
    if match:
        candidate = match.group(0)
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    return None


def first_120(text):
    text = (text or "").replace("\n", "\\n").replace("\r", "\\r")
    return text[:120]


def run_e2e_checks(args, report):
    checks = [
        {
            "name": "Check 1 (Factual)",
            "prompt": (
                "What is the capital of Japan and what year did Tokyo host its "
                "first Summer Olympics? Answer concisely."
            ),
            "validator": lambda text: (
                "tokyo" in text.lower() and "1964" in text
            ),
            "expected": "contains 'tokyo' and '1964'",
        },
        {
            "name": "Check 2 (Math)",
            "prompt": (
                "Compute 37 * 43 + 19 step by step and end with the final integer."
            ),
            "validator": lambda text: "1610" in text,
            "expected": "contains '1610'",
        },
        {
            "name": "Check 3 (Chinese)",
            "prompt": (
                "请用中文简述快速排序（QuickSort）的平均时间复杂度和最坏时间复杂度。"
            ),
            "validator": lambda text: (
                any(x in text.lower() for x in ("o(n log n)", "nlogn", "n log n"))
                and any(x in text.lower() for x in ("o(n^2)", "n²", "n^2"))
            ),
            "expected": "contains average O(n log n) and worst O(n^2)",
        },
        {
            "name": "Check 4 (Code)",
            "prompt": (
                "Write a Python function `is_prime(n)` that returns True if n is "
                "prime else False."
            ),
            "validator": lambda text: "def is_prime" in text,
            "expected": "contains 'def is_prime'",
        },
        {
            "name": "Check 5 (JSON)",
            "prompt": (
                "Return ONLY a valid JSON object with keys `name` ('GLM-5.3') "
                "and `layers` (78)."
            ),
            "validator": None,  # handled specially
            "expected": "valid JSON with name == 'GLM-5.3' and layers == 78",
        },
    ]

    results = []
    all_pass = True

    print("\n=== E2E Accuracy Checks ===")
    for check in checks:
        try:
            result = non_stream_chat(
                args.base_url,
                args.model,
                check["prompt"],
                max_tokens=1536,
                temperature=0.0,
            )
            text = result["text"]
            if check["name"].startswith("Check 5"):
                obj = extract_json_object(text)
                passed = (
                    isinstance(obj, dict)
                    and obj.get("name") == "GLM-5.3"
                    and obj.get("layers") == 78
                )
            else:
                passed = bool(check["validator"](text))

            entry = {
                "name": check["name"],
                "prompt": check["prompt"],
                "expected": check["expected"],
                "passed": passed,
                "response": text,
                "response_first_120": first_120(text),
                "elapsed_s": result["elapsed_s"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "tokens_per_second": result["tokens_per_second"],
                "usage": result["usage"],
            }
            if check["name"].startswith("Check 5"):
                entry["parsed_json"] = obj

            results.append(entry)
            if not passed:
                all_pass = False

            print(
                "{}: {} | tok/s={:.2f} | {}".format(
                    check["name"],
                    "PASS" if passed else "FAIL",
                    result["tokens_per_second"],
                    first_120(text),
                )
            )
        except Exception as exc:
            all_pass = False
            entry = {
                "name": check["name"],
                "prompt": check["prompt"],
                "expected": check["expected"],
                "passed": False,
                "error": str(exc),
                "response": "",
                "response_first_120": "",
                "elapsed_s": None,
                "prompt_tokens": None,
                "completion_tokens": None,
                "tokens_per_second": 0.0,
                "usage": {},
            }
            results.append(entry)
            print("{}: FAIL | error={}".format(check["name"], exc))

    report["e2e_checks"] = results
    report["e2e_all_passed"] = all_pass
    return all_pass


def run_short_decode_benchmarks(args, report):
    prompts = [
        {
            "name": "Short Decode 1 (Python Dijkstra)",
            "prompt": (
                "Provide a complete Python implementation of Dijkstra's algorithm "
                "with a priority queue. Include a short example usage."
            ),
        },
        {
            "name": "Short Decode 2 (Chinese MLA + FP8 KV)",
            "prompt": (
                "请用中文解释 Transformer 中的 MLA（Multi-head Latent Attention）"
                "以及 FP8 KV cache 的作用、优势和潜在注意事项。"
            ),
        },
        {
            "name": "Short Decode 3 (Rust async HTTP router)",
            "prompt": (
                "Provide a complete Rust async HTTP router implementation using "
                "tokio and hyper. Include route registration and a simple handler."
            ),
        },
    ]

    results = []
    decode_tps_values = []

    print("\n=== Short-Context Streaming Decode Benchmarks ===")
    for item in prompts:
        try:
            result = stream_chat(
                args.base_url,
                args.model,
                item["prompt"],
                max_tokens=256,
                temperature=0.0,
            )
            decode_tps_values.append(result["decode_tps"])
            entry = {
                "name": item["name"],
                "prompt": item["prompt"],
                "passed": True,
                "response": result["text"],
                "response_first_120": first_120(result["text"]),
                "ttft_s": result["ttft_s"],
                "decode_tps": result["decode_tps"],
                "overall_tps": result["overall_tps"],
                "prompt_tokens": result["prompt_tokens"],
                "completion_tokens": result["completion_tokens"],
                "usage": result["usage"],
                "chunks": result["chunks"],
                "content_chunks": result["content_chunks"],
            }
            results.append(entry)
            print(
                "{}: ttft_s={:.4f} decode_tps={:.2f} overall_tps={:.2f} "
                "completion_tokens={} | {}".format(
                    item["name"],
                    result["ttft_s"],
                    result["decode_tps"],
                    result["overall_tps"],
                    result["completion_tokens"],
                    first_120(result["text"]),
                )
            )
        except Exception as exc:
            entry = {
                "name": item["name"],
                "prompt": item["prompt"],
                "passed": False,
                "error": str(exc),
                "response": "",
                "response_first_120": "",
                "ttft_s": None,
                "decode_tps": 0.0,
                "overall_tps": 0.0,
                "prompt_tokens": None,
                "completion_tokens": None,
                "usage": {},
                "chunks": 0,
                "content_chunks": 0,
            }
            results.append(entry)
            print("{}: FAIL | error={}".format(item["name"], exc))

    summary = {
        "runs": len(results),
        "mean_decode_tps": (
            sum(decode_tps_values) / len(decode_tps_values)
            if decode_tps_values
            else 0.0
        ),
        "peak_decode_tps": max(decode_tps_values) if decode_tps_values else 0.0,
    }

    report["short_context_decode"] = {
        "runs": results,
        "summary": summary,
    }

    print(
        "Short decode summary: mean_decode_tps={:.2f} peak_decode_tps={:.2f}".format(
            summary["mean_decode_tps"], summary["peak_decode_tps"]
        )
    )
    return summary


def estimate_tokens(text):
    """
    Rough deterministic token estimate used only for building filler text.

    The actual prompt token count is taken from the server's usage field when
    available. This heuristic is intentionally conservative for English text.
    """
    if not text:
        return 0
    # English-heavy filler: about 4 characters per token is a reasonable
    # approximation for many BPE tokenizers.
    return max(1, int(len(text) / 4.95))


def make_filler_sentence(index):
    """Create one deterministic, varied English filler sentence."""
    templates = [
        (
            "Telemetry record {i}: the observatory calibrated sensor array "
            "{a} against reference drift {b}, while engineers logged thermal "
            "variance and adjusted the optical bench for long-run stability."
        ),
        (
            "Archive note {i}: during maintenance window {a}, the control "
            "team verified coolant pressure {b}, inspected the mirror mount, "
            "and recorded the measured vibration envelope in the operations log."
        ),
        (
            "Field report {i}: station {a} transmitted a routine status packet "
            "covering power margin {b}, antenna alignment, humidity, and the "
            "expected weather window for the next scheduled observation."
        ),
        (
            "Laboratory entry {i}: sample batch {a} was compared with baseline "
            "{b}; the technicians documented calibration offsets, storage "
            "temperature, and the final acceptance result for quality review."
        ),
        (
            "Navigation memo {i}: route segment {a} was checked for timing bias "
            "{b}, signal attenuation, and clock synchronization before the "
            "guidance unit was cleared for the following test sequence."
        ),
        (
            "Operations bulletin {i}: subsystem {a} reported nominal current "
            "draw {b}, stable bus voltage, and no unexpected interrupt activity "
            "during the extended endurance run."
        ),
        (
            "Research log {i}: experiment {a} used reference channel {b} to "
            "measure phase noise, drift rate, and thermal response; the results "
            "were archived with the calibration metadata."
        ),
        (
            "Maintenance summary {i}: work order {a} replaced filter unit {b}, "
            "cleaned the intake path, verified torque values, and returned the "
            "assembly to normal operation."
        ),
    ]
    template = templates[index % len(templates)]
    return template.format(
        i=index,
        a=(index * 37 + 11) % 100000,
        b=(index * 7919 + 17) % 100000,
    )


def build_filler_text(target_tokens, overhead_tokens=0, needle=None):
    """
    Build deterministic filler text calibrated to approximately target_tokens.

    If needle is provided, it is inserted at 50% depth in the filler sentence
    stream. The final prompt should append a question separately.
    """
    target = max(1, target_tokens - overhead_tokens)
    sentences = []
    current_est = 0
    index = 0

    # Build until the estimated token count reaches the target.
    while current_est < target:
        sentence = make_filler_sentence(index)
        sentences.append(sentence)
        current_est += estimate_tokens(sentence) + 1
        index += 1

    if needle:
        insert_at = len(sentences) // 2
        sentences.insert(insert_at, needle)

    return " ".join(sentences)


def build_long_prompt(target_tokens, question, needle=None):
    """
    Build a long prompt targeting approximately target_tokens prompt tokens.

    The question is appended at the very end. If needle is provided, it is
    embedded at 50% depth.
    """
    question_text = "\n\n" + question
    overhead = estimate_tokens(question_text)
    if needle:
        overhead += estimate_tokens(needle) + 1

    filler = build_filler_text(
        target_tokens=target_tokens,
        overhead_tokens=overhead,
        needle=needle,
    )
    return filler + question_text


def run_long_context_benchmarks(args, report):
    if args.quick:
        report["long_context"] = {
            "skipped": True,
            "reason": "--quick specified",
        }
        print("\n=== Long-Context Tests Skipped (--quick) ===")
        return True

    # For the default 524288 server limit, leave room for generation.
    if args.max_long_ctx == 524288:
        large_target = 518000
    else:
        large_target = args.max_long_ctx

    targets = [32768, 65536, large_target]
    # Preserve order but avoid exact duplicates.
    deduped = []
    for target in targets:
        if target not in deduped:
            deduped.append(target)

    results = []
    needle_passed = True

    print("\n=== Long-Context Prefill + Decode Tests ===")
    for target in deduped:
        is_large = target == large_target
        if is_large:
            question = NEEDLE_QUESTION
            needle = NEEDLE
            max_tokens = 256
            name = "Long Context {} (needle recall)".format(target)
        else:
            question = (
                "Summarize the key themes in the text above in one concise "
                "paragraph."
            )
            needle = None
            max_tokens = 128
            name = "Long Context {} (prefill/decode)".format(target)

        try:
            prompt = build_long_prompt(
                target_tokens=target,
                question=question,
                needle=needle,
            )
            result = stream_chat(
                args.base_url,
                args.model,
                prompt,
                max_tokens=max_tokens,
                temperature=0.0,
            )

            prompt_tokens = result["prompt_tokens"]
            completion_tokens = result["completion_tokens"]
            ttft_s = result["ttft_s"]
            prefill_tps = (
                prompt_tokens / ttft_s
                if prompt_tokens is not None and ttft_s > 0
                else 0.0
            )
            decode_tps = result["decode_tps"]
            overall_tps = result["overall_tps"]

            needle_ok = None
            if is_large:
                needle_ok = "ORBIT-9472-DELTA" in result["text"]
                if not needle_ok:
                    needle_passed = False

            entry = {
                "name": name,
                "target_prompt_tokens": target,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "ttft_s": ttft_s,
                "prefill_tps": prefill_tps,
                "decode_tps": decode_tps,
                "overall_tps": overall_tps,
                "needle_embedded": bool(needle),
                "needle_recall": needle_ok,
                "passed": (needle_ok if is_large else True),
                "response": result["text"],
                "response_first_120": first_120(result["text"]),
                "usage": result["usage"],
                "chunks": result["chunks"],
                "content_chunks": result["content_chunks"],
            }
            results.append(entry)

            print(
                "{}: prompt_tokens={} ttft_s={:.4f} prefill_tps={:.2f} "
                "decode_tps={:.2f} overall_tps={:.2f}{} | {}".format(
                    name,
                    prompt_tokens,
                    ttft_s,
                    prefill_tps,
                    decode_tps,
                    overall_tps,
                    (
                        " needle={}".format("PASS" if needle_ok else "FAIL")
                        if is_large
                        else ""
                    ),
                    first_120(result["text"]),
                )
            )
        except Exception as exc:
            entry = {
                "name": name,
                "target_prompt_tokens": target,
                "prompt_tokens": None,
                "completion_tokens": None,
                "ttft_s": None,
                "prefill_tps": 0.0,
                "decode_tps": 0.0,
                "overall_tps": 0.0,
                "needle_embedded": bool(is_large),
                "needle_recall": False if is_large else None,
                "passed": False if is_large else True,
                "error": str(exc),
                "response": "",
                "response_first_120": "",
                "usage": {},
                "chunks": 0,
                "content_chunks": 0,
            }
            results.append(entry)
            if is_large:
                needle_passed = False
            print("{}: FAIL | error={}".format(name, exc))

    report["long_context"] = {
        "skipped": False,
        "targets": deduped,
        "large_target": large_target,
        "runs": results,
        "needle_passed": needle_passed,
    }
    return needle_passed


def print_summary(report):
    print("\n" + "=" * 78)
    print("STAGE 4 GLM-5.3 BENCHMARK SUMMARY")
    print("=" * 78)

    e2e = report.get("e2e_checks", [])
    print("\nE2E Accuracy Checks:")
    for item in e2e:
        print(
            "  {:<24} {}".format(
                item.get("name", "?"),
                "PASS" if item.get("passed") else "FAIL",
            )
        )

    short = report.get("short_context_decode", {})
    summary = short.get("summary", {})
    print("\nShort-Context Decode:")
    for item in short.get("runs", []):
        print(
            "  {:<36} ttft={:.4f}s decode={:.2f} tok/s overall={:.2f} tok/s".format(
                item.get("name", "?"),
                item.get("ttft_s") or 0.0,
                item.get("decode_tps") or 0.0,
                item.get("overall_tps") or 0.0,
            )
        )
    print(
        "  Summary: mean_decode={:.2f} tok/s peak_decode={:.2f} tok/s".format(
            summary.get("mean_decode_tps", 0.0),
            summary.get("peak_decode_tps", 0.0),
        )
    )

    long_ctx = report.get("long_context", {})
    print("\nLong-Context Tests:")
    if long_ctx.get("skipped"):
        print("  SKIPPED ({})".format(long_ctx.get("reason", "--quick")))
    else:
        for item in long_ctx.get("runs", []):
            print(
                "  {:<42} prompt_tokens={} ttft={:.4f}s prefill={:.2f} tok/s "
                "decode={:.2f} tok/s{}".format(
                    item.get("name", "?"),
                    item.get("prompt_tokens"),
                    item.get("ttft_s") or 0.0,
                    item.get("prefill_tps") or 0.0,
                    item.get("decode_tps") or 0.0,
                    (
                        " needle={}".format(
                            "PASS" if item.get("needle_recall") else "FAIL"
                        )
                        if item.get("needle_embedded")
                        else ""
                    ),
                )
            )
        print(
            "  Needle recall: {}".format(
                "PASS" if long_ctx.get("needle_passed") else "FAIL"
            )
        )

    print("\nOverall:")
    print(
        "  E2E all passed: {}".format(
            "PASS" if report.get("e2e_all_passed") else "FAIL"
        )
    )
    if not long_ctx.get("skipped"):
        print(
            "  Needle recall: {}".format(
                "PASS" if long_ctx.get("needle_passed") else "FAIL"
            )
        )
    print("  Exit code: {}".format(report.get("exit_code", 1)))
    print("=" * 78)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark and verify an OpenAI-compatible GLM-5.3 server."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Base URL of the OpenAI-compatible server (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name to request (default: %(default)s)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run only the 5 E2E checks and 3 short-context decode benchmarks.",
    )
    parser.add_argument(
        "--max-long-ctx",
        type=int,
        default=524288,
        help="Target prompt token count for the large long-context test.",
    )
    parser.add_argument(
        "--out-json",
        default=DEFAULT_OUT_JSON,
        help="Path for the structured JSON report (default: %(default)s)",
    )
    args = parser.parse_args()

    report = {
        "script": "bench_glm_stage4_mtp.py",
        "timestamp_unix": time.time(),
        "base_url": args.base_url,
        "model": args.model,
        "quick": args.quick,
        "max_long_ctx": args.max_long_ctx,
        "out_json": args.out_json,
        "e2e_checks": [],
        "e2e_all_passed": False,
        "short_context_decode": {},
        "long_context": {},
        "exit_code": 1,
    }

    e2e_ok = run_e2e_checks(args, report)
    run_short_decode_benchmarks(args, report)
    needle_ok = run_long_context_benchmarks(args, report)

    exit_code = 0 if (e2e_ok and needle_ok) else 1
    report["exit_code"] = exit_code
    report["finished_unix"] = time.time()

    try:
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, ensure_ascii=False)
        print("\nSaved JSON report to: {}".format(args.out_json))
    except Exception as exc:
        print("\nWARNING: could not write JSON report to {}: {}".format(
            args.out_json, exc
        ), file=sys.stderr)

    print_summary(report)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
