# XFlare Standalone Sticky Gateway & WebUI Ops Console

Engine-independent sticky-routing OpenAI API gateway (`HyperFlareRouter/1.2`, `:8000`) and zero-dependency WebUI operations console (`XFlare Ops Console`, `:8100`).

> This directory is intentionally decoupled from the inference engine (`crates/` and `python/xflare_recipes/`). It talks to any OpenAI-compatible HTTP inference backends (such as single-instance TP2/TP4/TP8 or dual-instance 4+4 `xflare-serve` clusters) exclusively over standard HTTP (`/v1/*`, `/health`, `/metrics`).

## Components

| File | Responsibility |
| --- | --- |
| `standalone_4x2_router.py` | Production OpenAI sticky-routing gateway (`HyperFlareRouter/1.2`): HTTP/1.1 Keep-Alive + `TCP_NODELAY`, streaming SSE pass-through, fail-closed hot-reloadable multi-key Bearer auth (`router.key` + `router.key.keys.json`) with per-key `max_requests` quota enforcement, `/health` & `/healthz`, loopback/auth-gated `/status`, `/metrics`, and `/admin/{status,drain,undrain}`, live backend queue telemetry polling, and retry/failover across surviving backends. |
| `xflare_dual_proxy.py` | Prefix-sticky affinity cache (`HyperFlareDualRouter`, `XFLARE_PROXY_STICKY_*` tunables), single-flight stale-while-revalidate backend mode probe (`BackendModeProbe`), load-skew protection (`--max-skew`), and safe JSON-escaped model aliasing (`LineBufferedModelRewriter`). |
| `xflare_ops_console.py` | Loopback WebUI operations console backend (`:8100`, auth ON by default, DNS-rebinding `Host` guard & Same-Origin JSON `POST` CSRF protection): launchpad, 2s background throughput/queue monitor with dynamic daily JSONL rotation & streaming export, API benchmark & matrix comparison, multi-key management, server hardware/GPU/NUMA telemetry, E2E smoke tests, and report browser. |
| `xflare_ops_console_ui.py` | Single-file zero-dependency HTML/CSS/JS frontend served directly by `xflare_ops_console.py`. |
| `xflare_ops_console_cards.py` | Launchpad deployment card and Core profile registry (configurable for XFlare 4+4 Cluster or custom backends). |
| `xflare_proxy_keys.py` | Atomic `0600` multi-key store managing the master key (`router.key`, locked) and hot-reloaded extra keys (`router.key.keys.json`). |
| `start_router.sh` | One-command `tmux` launcher for the sticky gateway (`:8000`). |
| `start_console.sh` | One-command `tmux` launcher for the loopback WebUI console (`127.0.0.1:8100`). |
| `tests/test_console_and_proxy.py` | Unit & integration regression suite covering sticky affinity, keep-alive pooling, fail-closed multi-key hot reload & quotas, failover, framing/XSS/CSRF/DNS-rebinding guards, and console API endpoints. |

## Quick Start

### 1. Start the Sticky Gateway (`:8000`)

```bash
XFLARE_BACKEND_PORTS=30001,30002 \
XFLARE_RUN_DIR=/path/to/run \
./start_router.sh
```

- Liveness: `GET http://127.0.0.1:8000/health` (or `/healthz`)
- Loopback + Bearer-gated telemetry & admin: `GET http://127.0.0.1:8000/status`, `GET http://127.0.0.1:8000/metrics`, `GET http://127.0.0.1:8000/admin/status`, `POST /admin/drain`, `POST /admin/undrain`
- OpenAI API: `POST http://<host>:8000/v1/chat/completions`, `/v1/responses`, `/v1/completions`, `GET /v1/models`
- Multi-key hot reload: add or revoke keys via the WebUI Console or by updating `router.key.keys.json`; changes take effect immediately without restarting the gateway.

### 2. Start the WebUI Ops Console (`127.0.0.1:8100`)

```bash
XFLARE_ENV=/path/to/xflare-env \
XFLARE_REPO=/path/to/xflare \
HYPERFLARE_ROOT=/path/to/console-root \
XFLARE_RUN_DIR=/path/to/run \
./start_console.sh
```

Authentication (`xfc_*` token + `HttpOnly; SameSite=Strict` cookie login with brute-force rate limiting) is **enabled by default** (`XFLARE_CONSOLE_NO_AUTH=0`); retrieve the generated token from `${XFLARE_RUN_DIR}/console-auth-token`.

Access securely via an SSH local port forward:

```bash
ssh -N -L 28941:127.0.0.1:8100 user@your-gpu-host
# Open http://127.0.0.1:28941 in your browser
```

## Running Tests

```bash
python3 -m unittest discover -s gateway_console/tests -v
```
