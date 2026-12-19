# XFlare Standalone Sticky Gateway & WebUI Ops Console

Engine-independent sticky-routing OpenAI API gateway (`HyperFlareRouter/1.2`) and zero-dependency WebUI operations console (`:8100`).

> This directory is intentionally decoupled from the inference engine (`crates/` and `python/xflare_recipes/`). It talks to any OpenAI-compatible HTTP inference backends (such as single-instance TP2/TP4/TP8 or dual-instance 4+4 `xflare-serve` clusters) exclusively over standard HTTP (`/v1/*`, `/health`, `/metrics`).

## Components

| File | Responsibility |
| --- | --- |
| `standalone_4x2_router.py` | Production OpenAI sticky-routing gateway (`HyperFlareRouter/1.2`): HTTP/1.1 Keep-Alive + `TCP_NODELAY`, streaming SSE pass-through, hot-reloadable multi-key Bearer auth (`router.key` + `router.key.keys.json`), `/healthz`, `/status`, `/metrics`, live backend queue telemetry polling, retry/failover on upstream connect errors. |
| `xflare_dual_proxy.py` | Prefix-sticky affinity cache (`HyperFlareDualRouter`), backend mode probe (`BackendModeProbe`), load-skew protection (`--max-skew`), and per-backend keep-alive connection pool. |
| `xflare_ops_console.py` | Loopback WebUI operations console backend (`:8100`): launchpad, 2s background throughput/queue monitor with daily JSONL export, API benchmark & matrix comparison, multi-key management, server hardware/GPU/NUMA telemetry, E2E smoke tests, and report browser. |
| `xflare_ops_console_ui.py` | Single-file zero-dependency HTML/CSS/JS frontend served directly by `xflare_ops_console.py`. |
| `xflare_ops_console_cards.py` | Launchpad deployment card and Core profile registry (configurable for 4+4 dual-TP4 or custom backends). |
| `xflare_proxy_keys.py` | Atomic multi-key store managing the master key (`router.key`, locked) and hot-reloaded extra keys (`router.key.keys.json`). |
| `start_router.sh` | One-command `tmux` launcher for the sticky gateway (`:8000`). |
| `start_console.sh` | One-command `tmux` launcher for the loopback WebUI console (`127.0.0.1:8100`). |
| `tests/test_console_and_proxy.py` | Unit & integration regression suite covering sticky affinity, keep-alive pooling, multi-key hot reload, failover, and console API endpoints. |

## Quick Start

### 1. Start the Sticky Gateway (`:8000`)

```bash
XFLARE_BACKEND_PORTS=30001,30002 \
XFLARE_RUN_DIR=/path/to/run \
./start_router.sh
```

- Health & telemetry: `GET http://127.0.0.1:8000/healthz`, `GET http://127.0.0.1:8000/status`, `GET http://127.0.0.1:8000/metrics`
- OpenAI API: `POST http://<host>:8000/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `GET /v1/models`
- Multi-key hot reload: add or revoke keys via the WebUI Console or by updating `router.key.keys.json`; changes take effect immediately without restarting the gateway.

### 2. Start the WebUI Console (`127.0.0.1:8100`)

```bash
XFLARE_ENV=/path/to/xflare-env \
XFLARE_REPO=/path/to/xflare \
HYPERFLARE_ROOT=/path/to/console-root \
XFLARE_RUN_DIR=/path/to/run \
XFLARE_CONSOLE_NO_AUTH=1 \
./start_console.sh
```

Access securely via an SSH local port forward:

```bash
ssh -N -L 28941:127.0.0.1:8100 user@your-gpu-host
# Open http://127.0.0.1:28941 in your browser
```

Set `XFLARE_CONSOLE_NO_AUTH=0` to enforce token (`xfc_*`) + `HttpOnly; SameSite=Strict` cookie login with brute-force lockout.

## Running Tests

```bash
python3 -m unittest discover -s gateway_console/tests -v
```
