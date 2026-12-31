#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
# SPDX-License-Identifier: Apache-2.0
#
# Launch pure-Rust `xflare-gateway` in front of one or more `xflare-serve` backends.
# Provides out-of-the-box community protection for OpenAI Chat (/v1/chat/completions),
# Anthropic Messages (/v1/messages), and OpenAI Responses (/v1/responses):
#   - MCP / namespaced tool-name alias alignment & /v1/responses parallel function_call coalescing
#   - developer->system role & [512k]/[1m] model suffix sanitization
#   - CanonicalImageLru (PNG re-encoding 100% KV cache hit across protocols)
#   - True zero-buffer streaming with Double-Parse Guard and instant disconnect cancellation
#
# Environment variables:
#   XFLARE_GATEWAY_HOST          Listen host (default: 0.0.0.0)
#   XFLARE_GATEWAY_PORT          Listen port (default: 8000)
#   XFLARE_GATEWAY_BACKENDS      Comma-separated host:port list (default: 127.0.0.1:39504)
#   XFLARE_GATEWAY_PROFILE       Stream profile: auto | deepseek | glm | passthrough (default: auto)
#   XFLARE_GATEWAY_PRIMARY_MODEL Optional forced upstream model name
#   XFLARE_GATEWAY_ALIASES       Optional comma-separated extra aliases on /v1/models
#   XFLARE_GATEWAY_API_KEY       Optional inline master API key
#   XFLARE_GATEWAY_API_KEY_FILE  Optional path to master API key file
#   XFLARE_GATEWAY_KEYS_FILE        Optional path to proxy-keys.json
#   XFLARE_GATEWAY_IMAGE_CACHE_MIB  Optional CanonicalImageLru MiB budget (e.g. 1024)
#   XFLARE_GATEWAY_IMAGE_CACHE_MAX  Optional CanonicalImageLru max entries (e.g. 512 or 1024)
#   XFLARE_GATEWAY_MAX_INFLIGHT     Optional per-backend inflight spill threshold (e.g. 24)
#   XFLARE_GATEWAY_MAX_SKEW         Optional cross-backend inflight skew threshold (e.g. 10)
#   XFLARE_GATEWAY_BIN              Override xflare-gateway binary path
#   XFLARE_ENV_ROOT              Toolchain/runtime root (default: /opt/llm/xflare-env or /data/fast/nvme1/xflare-env)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ -n "${XFLARE_ENV_ROOT:-}" ]]; then
  ENV_ROOT="${XFLARE_ENV_ROOT}"
elif [[ -d "/opt/llm/xflare-env" ]]; then
  ENV_ROOT="/opt/llm/xflare-env"
else
  ENV_ROOT="/data/fast/nvme1/xflare-env"
fi

if [[ -n "${XFLARE_GATEWAY_BIN:-}" ]]; then
  BIN="${XFLARE_GATEWAY_BIN}"
elif [[ -x "${ENV_ROOT}/target/release/xflare-gateway" ]]; then
  BIN="${ENV_ROOT}/target/release/xflare-gateway"
elif [[ -x "${REPO_ROOT}/target/release/xflare-gateway" ]]; then
  BIN="${REPO_ROOT}/target/release/xflare-gateway"
else
  echo "[xflare-gateway] FATAL: xflare-gateway binary not found; build with: cargo build --release -p xflare-gateway" >&2
  exit 1
fi

HOST="${XFLARE_GATEWAY_HOST:-0.0.0.0}"
PORT="${XFLARE_GATEWAY_PORT:-8000}"
BACKENDS="${XFLARE_GATEWAY_BACKENDS:-127.0.0.1:39504}"
PROFILE="${XFLARE_GATEWAY_PROFILE:-auto}"

ARGS=(
  --host "${HOST}"
  --port "${PORT}"
  --backends "${BACKENDS}"
  --model-profile "${PROFILE}"
)

if [[ -n "${XFLARE_GATEWAY_PRIMARY_MODEL:-}" ]]; then
  ARGS+=(--primary-model "${XFLARE_GATEWAY_PRIMARY_MODEL}")
fi
if [[ -n "${XFLARE_GATEWAY_ALIASES:-}" ]]; then
  ARGS+=(--aliases "${XFLARE_GATEWAY_ALIASES}")
fi
if [[ -n "${XFLARE_GATEWAY_API_KEY:-}" ]]; then
  ARGS+=(--api-key "${XFLARE_GATEWAY_API_KEY}")
fi
if [[ -n "${XFLARE_GATEWAY_API_KEY_FILE:-}" ]]; then
  ARGS+=(--api-key-file "${XFLARE_GATEWAY_API_KEY_FILE}")
fi
if [[ -n "${XFLARE_GATEWAY_KEYS_FILE:-}" ]]; then
  ARGS+=(--keys-file "${XFLARE_GATEWAY_KEYS_FILE}")
fi
if [[ -n "${XFLARE_GATEWAY_IMAGE_CACHE_MIB:-}" ]]; then
  ARGS+=(--image-cache-mib "${XFLARE_GATEWAY_IMAGE_CACHE_MIB}")
fi
if [[ -n "${XFLARE_GATEWAY_IMAGE_CACHE_MAX:-}" ]]; then
  ARGS+=(--image-cache-max "${XFLARE_GATEWAY_IMAGE_CACHE_MAX}")
fi
if [[ -n "${XFLARE_GATEWAY_MAX_INFLIGHT:-}" ]]; then
  ARGS+=(--max-inflight "${XFLARE_GATEWAY_MAX_INFLIGHT}")
fi
if [[ -n "${XFLARE_GATEWAY_MAX_SKEW:-}" ]]; then
  ARGS+=(--max-skew "${XFLARE_GATEWAY_MAX_SKEW}")
fi

echo "[xflare-gateway] Starting ${BIN} on http://${HOST}:${PORT} -> backends=${BACKENDS} (profile=${PROFILE})"
exec "${BIN}" "${ARGS[@]}" "$@"
