#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start XFlare Ops Console (:8100, loopback-only, auth ON by default) in tmux without touching GPU inference.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XFLARE_ENV="${XFLARE_ENV:-/data1/xflare-env}"
XFLARE_REPO="${XFLARE_REPO:-/data1/xflare}"
HYPERFLARE_ROOT="${HYPERFLARE_ROOT:-/data1/xflare-console}"
CONSOLE_HOST="${XFLARE_CONSOLE_HOST:-127.0.0.1}"
CONSOLE_PORT="${XFLARE_CONSOLE_PORT:-8100}"
PROXY_HOST="${XFLARE_PROXY_BIND_HOST:-0.0.0.0}"
PROXY_PORT="${XFLARE_PROXY_PORT:-8000}"
CONSOLE_NO_AUTH="${XFLARE_CONSOLE_NO_AUTH:-0}"

if [ -n "${XFLARE_RUN_DIR:-}" ]; then
  RUN_DIR="${XFLARE_RUN_DIR}"
elif [ -n "${XFLARE_CONSOLE_RUN_DIR:-}" ]; then
  RUN_DIR="${XFLARE_CONSOLE_RUN_DIR}"
elif { [ -d "/data1/xflare-console" ] && [ -w "/data1/xflare-console" ]; } || { [ -d "/data1" ] && [ -w "/data1" ]; }; then
  RUN_DIR="/data1/xflare-console/run"
else
  RUN_DIR="${SCRIPT_DIR}/run"
fi
ROUTER_API_KEY_FILE="${ROUTER_API_KEY_FILE:-${RUN_DIR}/router.key}"

mkdir -p -- "${RUN_DIR}" "$(dirname "${ROUTER_API_KEY_FILE}")"
if [ ! -s "${ROUTER_API_KEY_FILE}" ]; then
  (
    umask 077
    python3 -c 'import secrets; print("xfk_" + secrets.token_urlsafe(48))' > "${ROUTER_API_KEY_FILE}.tmp.$$"
    mv -f -- "${ROUTER_API_KEY_FILE}.tmp.$$" "${ROUTER_API_KEY_FILE}"
  )
fi
chmod 600 -- "${ROUTER_API_KEY_FILE}"

# Stop ONLY previous console tmux session (never touch live 4+4 inference or :8000 router)
tmux kill-session -t xflare_console 2>/dev/null || true
sleep 0.6

printf -v CONSOLE_CMD \
  'exec env ROUTER_API_KEY_FILE=%q XFLARE_CONSOLE_NO_AUTH=%q XFLARE_HANDOVER_DIR=%q python3 %q --host %q --port %q --proxy-host %q --proxy-port %q --env-dir %q --xflare-repo %q --hyperflare-root %q --run-dir %q 2>&1 | tee -a %q' \
  "${ROUTER_API_KEY_FILE}" \
  "${CONSOLE_NO_AUTH}" \
  "${HYPERFLARE_ROOT}/docs" \
  "${SCRIPT_DIR}/xflare_ops_console.py" \
  "${CONSOLE_HOST}" \
  "${CONSOLE_PORT}" \
  "${PROXY_HOST}" \
  "${PROXY_PORT}" \
  "${XFLARE_ENV}" \
  "${XFLARE_REPO}" \
  "${HYPERFLARE_ROOT}" \
  "${RUN_DIR}" \
  "${RUN_DIR}/console.log"

tmux new-session -d -s xflare_console "${CONSOLE_CMD}"

sleep 1.5
echo "XFlare Ops Console listening on http://${CONSOLE_HOST}:${CONSOLE_PORT} (router=${PROXY_HOST}:${PROXY_PORT}, no_auth=${CONSOLE_NO_AUTH}, tmux=xflare_console)"
echo "Console auth token file: ${RUN_DIR}/console-auth-token"
echo "Gateway master key file: ${ROUTER_API_KEY_FILE}"
