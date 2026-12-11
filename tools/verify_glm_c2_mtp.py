#!/usr/bin/env python3
"""Verify 2-concurrency behavior for a GLM OpenAI-compatible endpoint.

Checks:
  1. Asymmetric concurrency: a short factual stream and a longer
     reasoning/code stream run at the same time.
  2. Symmetric concurrency: two equal-length streams measure aggregate
     concurrent throughput.

Only the Python standard library is used.
"""

import argparse
import concurrent.futures
import json
import sys
import time
import urllib.request


DEFAULT_BASE_URL = "http://127.0.0.1:30000"
DEFAULT_MODEL = "GLM-5.3"
DEFAULT_MAX_TOKENS = 256
REQUEST_TIMEOUT_SECONDS = 900


def _endpoint(base_url):
    return base_url.rstrip("/") + "/v1/chat/completions"


def _post_stream(base_url, model, messages, max_tokens):
    """POST one streaming chat-completions request and collect the SSE stream."""
    url = _endpoint(base_url)
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0.0,
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    started = time.perf_counter()
    status = None
    error = None
    content_parts = []
    reasoning_parts = []
    usage = None
    finish_reason = None
    chunks = 0

    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            status = getattr(response, "status", None)
            if status is None:
                status = response.getcode()

            if status != 200:
                raw = response.read()
                error = "HTTP %s: %s" % (status, raw[:500].decode("utf-8", "replace"))
            else:
                for raw_line in response:
                    if isinstance(raw_line, bytes):
                        line = raw_line.decode("utf-8", "replace")
                    else:
                        line = raw_line
                    line = line.strip()
                    if not line:
                        continue
                    if not line.startswith("data:"):
                        continue

                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    if not data:
                        continue

                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    if isinstance(event, dict) and event.get("error") is not None:
                        error = "SSE error: %s" % json.dumps(
                            event.get("error"), ensure_ascii=False
                        )
                        continue

                    if isinstance(event, dict) and event.get("usage") is not None:
                        usage = event.get("usage")

                    choices = event.get("choices") if isinstance(event, dict) else None
                    if not choices:
                        continue

                    chunks += 1
                    for choice in choices:
                        if not isinstance(choice, dict):
                            continue
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice.get("finish_reason")
                        delta = choice.get("delta") or {}
                        if not isinstance(delta, dict):
                            continue

                        content = delta.get("content")
                        if isinstance(content, str):
                            content_parts.append(content)

                        reasoning = delta.get("reasoning_content")
                        if reasoning is None:
                            reasoning = delta.get("reasoning")
                        if isinstance(reasoning, str):
                            reasoning_parts.append(reasoning)

    except Exception as exc:  # urllib raises HTTPError / URLError / timeout
        code = getattr(exc, "code", None)
        if code is not None:
            status = code
        raw = b""
        try:
            raw = exc.read()
        except Exception:
            pass
        error = "%s: %s" % (type(exc).__name__, exc)
        if raw:
            error += " body=%s" % raw[:500].decode("utf-8", "replace")

    ended = time.perf_counter()
    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)
    text = content
    if reasoning:
        text = (content + "\n" + reasoning).strip() if content else reasoning

    return {
        "ok": status == 200 and error is None,
        "status": status,
        "error": error,
        "content": content,
        "reasoning": reasoning,
        "text": text,
        "usage": usage,
        "finish_reason": finish_reason,
        "chunks": chunks,
        "start": started,
        "end": ended,
        "duration": ended - started,
    }


def _usage_total_tokens(usage):
    if not isinstance(usage, dict):
        return None
    total = usage.get("total_tokens")
    if isinstance(total, int):
        return total
    prompt = usage.get("prompt_tokens")
    completion = usage.get("completion_tokens")
    if isinstance(prompt, int) and isinstance(completion, int):
        return prompt + completion
    return None


def _usage_completion_tokens(usage):
    if not isinstance(usage, dict):
        return None
    completion = usage.get("completion_tokens")
    if isinstance(completion, int):
        return completion
    return None


def _fmt_int(value):
    return "-" if value is None else str(value)


def _fmt_float(value):
    return "-" if value is None else "%.2f" % value


def _check_asymmetric(args):
    """Run one short and one long stream concurrently."""
    messages_a = [
        {
            "role": "user",
            "content": "What is the capital of France? Answer in one short factual sentence.",
        }
    ]
    messages_b = [
        {
            "role": "user",
            "content": (
                "Write a short Python function that returns the nth Fibonacci number. "
                "Include a brief explanation and a code block."
            ),
        }
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        future_a = pool.submit(
            _post_stream, args.base_url, args.model, messages_a, 32
        )
        future_b = pool.submit(
            _post_stream, args.base_url, args.model, messages_b, 256
        )
        result_a = future_a.result()
        result_b = future_b.result()

    failures = []

    for label, result in (("A", result_a), ("B", result_b)):
        if result["status"] != 200:
            failures.append(
                "Stream %s returned HTTP %s" % (label, result["status"])
            )
        if result["error"]:
            failures.append("Stream %s error: %s" % (label, result["error"]))
        if not result["text"].strip():
            failures.append("Stream %s returned an empty output" % label)

    text_a = result_a["text"].strip()
    text_b = result_b["text"].strip()

    if text_a and "paris" not in text_a.lower():
        failures.append(
            "Stream A output does not look like a coherent Paris answer"
        )
    if len(text_b) < 20:
        failures.append("Stream B output is too short to be coherent")

    code_markers = ("def ", "```", "python", "fib", "return")
    if text_b and not any(marker in text_b.lower() for marker in code_markers):
        failures.append(
            "Stream B output does not look like code/reasoning output"
        )

    overlap = max(
        0.0,
        min(result_a["end"], result_b["end"])
        - max(result_a["start"], result_b["start"]),
    )

    print("=" * 78)
    print("Check 1: asymmetric 2-concurrency")
    print("endpoint: %s" % _endpoint(args.base_url))
    print("model:    %s" % args.model)
    print(
        "%-8s %-8s %-10s %-18s %-8s %s"
        % ("stream", "status", "wall_s", "completion_tokens", "chars", "error")
    )
    for label, result in (("A", result_a), ("B", result_b)):
        print(
            "%-8s %-8s %-10s %-18s %-8s %s"
            % (
                label,
                result["status"],
                "%.3f" % result["duration"],
                _fmt_int(_usage_completion_tokens(result["usage"])),
                len(result["text"]),
                result["error"] or "",
            )
        )

    print("overlap: %.3fs" % overlap)
    print("A finished before B: %s" % (result_a["end"] <= result_b["end"]))
    print("A preview: %s" % text_a[:160].replace("\n", " "))
    print("B preview: %s" % text_b[:160].replace("\n", " "))

    if overlap <= 0.0:
        print("WARNING: streams did not overlap in time")

    return failures, {
        "stream_a": result_a,
        "stream_b": result_b,
        "overlap_seconds": overlap,
        "a_finished_before_b": result_a["end"] <= result_b["end"],
        "failures": failures,
    }


def _check_symmetric(args):
    """Run two equal-length streams concurrently and measure throughput."""
    messages = [
        {
            "role": "user",
            "content": (
                "Explain how a hash table works in detail, including collision "
                "handling and a small Python example."
            ),
        }
    ]

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        start_wall = time.perf_counter()
        future_1 = pool.submit(
            _post_stream,
            args.base_url,
            args.model,
            messages,
            args.max_tokens,
        )
        future_2 = pool.submit(
            _post_stream,
            args.base_url,
            args.model,
            messages,
            args.max_tokens,
        )
        result_1 = future_1.result()
        result_2 = future_2.result()
        total_wall = time.perf_counter() - start_wall

    failures = []
    tokens_1 = _usage_total_tokens(result_1["usage"])
    tokens_2 = _usage_total_tokens(result_2["usage"])
    completion_1 = _usage_completion_tokens(result_1["usage"])
    completion_2 = _usage_completion_tokens(result_2["usage"])

    for label, result in (("1", result_1), ("2", result_2)):
        if result["status"] != 200:
            failures.append(
                "Stream %s returned HTTP %s" % (label, result["status"])
            )
        if result["error"]:
            failures.append("Stream %s error: %s" % (label, result["error"]))
        if not result["text"].strip():
            failures.append("Stream %s returned an empty output" % label)

    if tokens_1 is None:
        failures.append("Stream 1 is missing usage token counts")
    if tokens_2 is None:
        failures.append("Stream 2 is missing usage token counts")
    if completion_1 is None or completion_1 < 10:
        failures.append(
            "Stream 1 returned fewer than 10 completion tokens: %s"
            % _fmt_int(completion_1)
        )
    if completion_2 is None or completion_2 < 10:
        failures.append(
            "Stream 2 returned fewer than 10 completion tokens: %s"
            % _fmt_int(completion_2)
        )

    tok_s_1 = (
        completion_1 / result_1["duration"]
        if completion_1 is not None and result_1["duration"] > 0
        else None
    )
    tok_s_2 = (
        completion_2 / result_2["duration"]
        if completion_2 is not None and result_2["duration"] > 0
        else None
    )
    aggregate_tok_s = (
        (completion_1 + completion_2) / total_wall
        if completion_1 is not None and completion_2 is not None and total_wall > 0
        else None
    )

    print()
    print("=" * 78)
    print("Check 2: symmetric 2-concurrency throughput")
    print("endpoint:   %s" % _endpoint(args.base_url))
    print("model:      %s" % args.model)
    print("max_tokens: %s" % args.max_tokens)
    print(
        "%-8s %-8s %-10s %-12s %-14s %-12s %-10s"
        % (
            "stream",
            "status",
            "wall_s",
            "prompt_tok",
            "completion_tok",
            "total_tok",
            "tok/s",
        )
    )

    for label, result, tokens, completion, tok_s in (
        ("1", result_1, tokens_1, completion_1, tok_s_1),
        ("2", result_2, tokens_2, completion_2, tok_s_2),
    ):
        prompt_tokens = None
        if isinstance(result["usage"], dict):
            value = result["usage"].get("prompt_tokens")
            if isinstance(value, int):
                prompt_tokens = value
        print(
            "%-8s %-8s %-10s %-12s %-14s %-12s %-10s"
            % (
                label,
                result["status"],
                "%.3f" % result["duration"],
                _fmt_int(prompt_tokens),
                _fmt_int(completion),
                _fmt_int(tokens),
                _fmt_float(tok_s),
            )
        )

    print(
        "aggregate concurrent tok/s: %s = (%s + %s) / %.3fs"
        % (
            _fmt_float(aggregate_tok_s),
            _fmt_int(completion_1),
            _fmt_int(completion_2),
            total_wall,
        )
    )
    print("total wall (submit -> both finished): %.3fs" % total_wall)

    return failures, {
        "stream_1": result_1,
        "stream_2": result_2,
        "tokens_1": tokens_1,
        "tokens_2": tokens_2,
        "completion_tokens_1": completion_1,
        "completion_tokens_2": completion_2,
        "tok_s_1": tok_s_1,
        "tok_s_2": tok_s_2,
        "aggregate_tok_s": aggregate_tok_s,
        "total_wall_seconds": total_wall,
        "failures": failures,
    }


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Verify 2-concurrency behavior for a GLM OpenAI-compatible API."
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Base URL, e.g. http://127.0.0.1:30000 (default: %(default)s)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model name (default: %(default)s)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="max_tokens for the symmetric benchmark (default: %(default)s)",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional path to write a JSON summary.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)

    if args.max_tokens <= 0:
        print("error: --max-tokens must be positive", file=sys.stderr)
        return 2

    asymmetric_failures, asymmetric_summary = _check_asymmetric(args)
    symmetric_failures, symmetric_summary = _check_symmetric(args)

    failures = asymmetric_failures + symmetric_failures
    summary = {
        "base_url": args.base_url,
        "endpoint": _endpoint(args.base_url),
        "model": args.model,
        "max_tokens": args.max_tokens,
        "asymmetric": asymmetric_summary,
        "symmetric": symmetric_summary,
        "failures": failures,
        "passed": not failures,
    }

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)

    print()
    print("=" * 78)
    if failures:
        print("FAIL")
        for failure in failures:
            print(" - %s" % failure)
        return 1

    print("PASS: both 2-concurrency checks completed successfully")
    return 0


if __name__ == "__main__":
    sys.exit(main())
