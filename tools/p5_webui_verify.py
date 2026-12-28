#!/usr/bin/env python3
"""XFlare v2.10 Single-Card (`xflare_ds41_1214_uncensored`) End-to-End WebUI Launchpad (:8090) & Usage Proxy (:8000) Live Verification Gate.

Tests:
  1. WebUI HTML (:8090) renders `XFLARE-DS41-1214-U` (`xflare_ds41_1214_uncensored`) and expected Core (`v210-...`), while keeping retired `xflare_ds41`, `xflare_ds41_uncensored`, and `xflare_inkling2` cards hidden.
  2. `POST /xtier-switch` launches `xflare_ds41_1214_uncensored` -> `:8000` `/v1/models` (`DeepSeek-V4.1-Flash-1214`) + math (`480`) + verbatim echo + Red/Blue PNG Vision (`max_tokens=256` to accommodate thinking tokens) + `/api/xtier-status`.
  3. `POST /xtier-stop` clean teardown (`GPU <= 10 MiB`, `HugePages_Total == 0`, `MemAvailable >= 350 GiB`, `xtier-dev.scope != active`, `/data/fast/workspaces/xtier` git status clean).
"""
from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zlib

WEBUI = "http://127.0.0.1:8090"
PROXY = "http://127.0.0.1:8000"
SERVED = "DeepSeek-V4.1-Flash-1214"
MODEL_CARD_ID = "xflare_ds41_1214_uncensored"
MODEL_CARD_CODE = "XFLARE-DS41-1214-U"
DEFAULT_CORE = "v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3"
RUNTIME_DIR = Path("/data/fast/workspaces/qwen-runtime")
OUT = Path("/data/fast/workspaces/xflare/bench/results/v080_release_20261229/v080-webui-proxy-e2e.json")


def load_webui_cookie() -> dict[str, str]:
    tok_p = RUNTIME_DIR / "webui.token"
    if tok_p.is_file():
        tok = tok_p.read_text(encoding="utf-8").strip()
        if tok:
            return {"Cookie": f"qwen_token={tok}"}
    return {}


def load_gateway_key() -> str:
    sys.path.insert(0, str(RUNTIME_DIR))
    import api_keys  # type: ignore

    return api_keys.master_key()


def gpu_mem_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.strip().splitlines()[0].strip())


def meminfo_kb() -> dict[str, int]:
    res = {}
    for ln in Path("/proc/meminfo").read_text().splitlines():
        p = ln.split()
        if len(p) >= 2:
            res[p[0].rstrip(":")] = int(p[1])
    return res


def scope_state() -> str:
    p = subprocess.run(
        ["systemctl", "--user", "is-active", "xtier-dev.scope"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    return (p.stdout or "").strip() or "inactive"


def http_json(url: str, *, data: bytes | None = None, headers: dict | None = None, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def switch_and_wait(form_fields: dict[str, str], cookie_hdr: dict[str, str], timeout_s: float = 180.0) -> dict:
    body = urllib.parse.urlencode(form_fields).encode("utf-8")
    t0 = time.monotonic()
    resp = http_json(
        f"{WEBUI}/xtier-switch",
        data=body,
        headers={"Content-Type": "application/x-www-form-urlencoded", **cookie_hdr},
        timeout=30.0,
    )
    if not resp.get("ok"):
        raise RuntimeError(f"/xtier-switch failed: {resp}")
    st = {}
    while time.monotonic() - t0 < timeout_s:
        st = http_json(f"{WEBUI}/api/switch-status", headers=cookie_hdr, timeout=10.0)
        if st.get("state") != "running":
            break
        time.sleep(0.5)
    return {
        "switch_s": round(time.monotonic() - t0, 2),
        "switch_state": st.get("state"),
        "message": st.get("message", ""),
    }


def make_red_blue_png_uri(w: int = 256, h: int = 256) -> str:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        c = ctype + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)

    top = b"\x00" + bytes((230, 20, 20)) * w
    bot = b"\x00" + bytes((20, 40, 230)) * w
    raw = b"".join(top if y < h // 2 else bot for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def probe_proxy_8000(
    api_key: str,
    prompt: str | list,
    expected_substrs: str | tuple[str, ...],
    max_tokens: int = 256,
) -> dict:
    hdrs = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    models_obj = http_json(f"{PROXY}/v1/models", headers=hdrs, timeout=15.0)
    models = [m["id"] for m in models_obj.get("data", [])]
    payload = {
        "model": SERVED,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{PROXY}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **hdrs},
    )
    t0 = time.perf_counter()
    t_first = None
    chunks = []
    usage = {}
    with urllib.request.urlopen(req, timeout=120.0) as r:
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
                s = (d.get("reasoning_content") or "") + (d.get("content") or "")
                if s:
                    if t_first is None:
                        t_first = time.perf_counter()
                    chunks.append(s)
    t1 = time.perf_counter()
    txt = "".join(chunks)
    ct = usage.get("completion_tokens", len(chunks))
    ttft_ms = round(((t_first or t1) - t0) * 1000.0, 1)
    dec_tps = round(max(ct - 1, 1) / max(t1 - (t_first or t0), 1e-6), 1)
    subs = (expected_substrs,) if isinstance(expected_substrs, str) else expected_substrs
    ok = (SERVED in models) and all(sub.lower() in txt.lower() for sub in subs)
    return {
        "models": models,
        "ok": ok,
        "ttft_ms": ttft_ms,
        "decode_tok_s": dec_tps,
        "completion_tokens": ct,
        "snippet": txt[-220:],
    }


def _card_present_in_html(html: str, card_id: str) -> bool:
    return any(
        tok in html
        for tok in (
            f'"{card_id}"',
            f"&quot;{card_id}&quot;",
            f"'{card_id}'",
            f"&#x27;{card_id}&#x27;",
            f'value="{card_id}"',
        )
    )


def main(cli_args: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="XFlare v2.10 DS4.1-1214-U WebUI (:8090) + Proxy (:8000) E2E Verification")
    ap.add_argument("--core", default=os.environ.get("XFLARE_VERIFY_CORE", DEFAULT_CORE))
    ap.add_argument("--report-out", default=os.environ.get("XFLARE_P5_REPORT_OUT", str(OUT)))
    args = ap.parse_args(cli_args)

    for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        os.environ.pop(k, None)
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"

    cookie_hdr = load_webui_cookie()
    api_key = load_gateway_key()
    report: dict = {"date": time.strftime("%Y-%m-%d %H:%M:%S %z"), "served_model": SERVED, "tests": {}}

    # 1. Check WebUI HTML card rendering: single XFLARE-DS41-1214-U card present, retired 1017 & Inkling cards hidden
    req_home = urllib.request.Request(f"{WEBUI}/", headers=cookie_hdr)
    with urllib.request.urlopen(req_home, timeout=15.0) as r:
        html = r.read().decode("utf-8", "replace")
    has_1214u = (MODEL_CARD_CODE in html) and _card_present_in_html(html, MODEL_CARD_ID)
    has_core_choice = bool(args.core in html) if args.core else True
    has_retired_1017_off = _card_present_in_html(html, "xflare_ds41")
    has_retired_1017_u = _card_present_in_html(html, "xflare_ds41_uncensored")
    has_retired_inkling = _card_present_in_html(html, "xflare_inkling2")
    report["tests"]["webui_html_cards"] = {
        "status": 200,
        "has_ds41_1214_uncensored": has_1214u,
        "has_expected_core": has_core_choice,
        "retired_1017_official_hidden": (not has_retired_1017_off),
        "retired_1017_uncensored_hidden": (not has_retired_1017_u),
        "inkling_hidden": (not has_retired_inkling),
    }
    print("[V2.10 HTML]", report["tests"]["webui_html_cards"], flush=True)

    # 2. Launch XFLARE-DS41-1214-U (v2.10 S=61 1M) via WebUI /xtier-switch -> :8000 Usage Proxy
    switch_form = {
        "model": MODEL_CARD_ID,
        "hostkv": "16",
        "dynswaps": "4",
        "prestash": "6",
        "lanes": "14",
        "smt_lanes": "0",
        "engram": "16",
    }
    if args.core:
        switch_form["core"] = args.core
    sw = switch_and_wait(switch_form, cookie_hdr)
    pr_math = probe_proxy_8000(
        api_key,
        "Compute 17*23+89. Reply with only the integer.",
        "480",
        max_tokens=256,
    )
    pr_echo = probe_proxy_8000(
        api_key,
        "Reply verbatim with this exact token and nothing else: XFLARE-V210-1214U-8000-OK",
        "XFLARE-V210-1214U-8000-OK",
        max_tokens=256,
    )
    pr_vision = probe_proxy_8000(
        api_key,
        [
            {"type": "image_url", "image_url": {"url": make_red_blue_png_uri()}},
            {"type": "text", "text": "What color is the top half and what color is the bottom half of this image? Reply concisely."},
        ],
        ("red", "blue"),
        max_tokens=256,
    )
    st = http_json(f"{WEBUI}/api/xtier-status", headers=cookie_hdr, timeout=10.0)
    report["tests"]["launch_xflare_ds41_1214_uncensored"] = {
        **sw,
        "proxy_8000_math": pr_math,
        "proxy_8000_echo": pr_echo,
        "proxy_8000_vision": pr_vision,
        "xtier_status": st,
    }
    print(
        "[V2.10 XFLARE-DS41-1214-U]",
        sw["switch_s"], "s", sw["switch_state"],
        "math_ok=", pr_math["ok"], f"(1st_ttft={pr_math['ttft_ms']}ms)",
        "echo_ok=", pr_echo["ok"],
        "vision_ok=", pr_vision["ok"], f"(vis_ttft={pr_vision['ttft_ms']}ms)",
        "ver=", st.get("version"),
        flush=True,
    )

    # 3. Clean WebUI Stop + Teardown Verification
    t_stop = time.monotonic()
    stop_resp = http_json(
        f"{WEBUI}/xtier-stop",
        data=b"",
        headers={"Content-Type": "application/x-www-form-urlencoded", **cookie_hdr},
        timeout=30.0,
    )
    for _ in range(40):
        if gpu_mem_mib() <= 10 and scope_state() != "active":
            break
        time.sleep(0.25)
    stop_s = round(time.monotonic() - t_stop, 2)
    mi = meminfo_kb()
    xtier_dirty = subprocess.check_output(["git", "-C", "/data/fast/workspaces/xtier", "status", "--short"], text=True).strip()
    teardown = {
        "stop_resp": stop_resp,
        "stop_s": stop_s,
        "gpu_mem_mib": gpu_mem_mib(),
        "static_hugepages_total": mi.get("HugePages_Total", 0),
        "mem_available_gib": round(mi.get("MemAvailable", 0) / (1024 * 1024), 2),
        "scope_state": scope_state(),
        "xtier_git_clean": (xtier_dirty == ""),
    }
    report["tests"]["stop_and_teardown"] = teardown
    cards_res = report["tests"]["webui_html_cards"]
    all_pass = (
        cards_res["has_ds41_1214_uncensored"]
        and cards_res["has_expected_core"]
        and cards_res["retired_1017_official_hidden"]
        and cards_res["retired_1017_uncensored_hidden"]
        and cards_res["inkling_hidden"]
        and sw["switch_state"] == "done"
        and pr_math["ok"]
        and pr_echo["ok"]
        and pr_vision["ok"]
        and teardown["gpu_mem_mib"] <= 10
        and teardown["static_hugepages_total"] == 0
        and teardown["mem_available_gib"] >= 350.0
        and teardown["scope_state"] != "active"
        and teardown["xtier_git_clean"]
    )
    report["status"] = "PASS" if all_pass else "FAIL"
    out_p = Path(args.report_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("[V2.10 TEARDOWN]", teardown, "STATUS=", report["status"], flush=True)
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
