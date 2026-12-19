#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start XFlare DS4.1 4+4 (TP4+TP4) WebUI Console (:8100, loopback-only) in tmux without touching GPU inference.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XFLARE_ENV="${XFLARE_ENV:-/data1/xflare-env}"
XFLARE_REPO="${XFLARE_REPO:-/data1/xflare}"
HYPERFLARE_ROOT="${HYPERFLARE_ROOT:-/data1/xflare-console}"
CONSOLE_HOST="${XFLARE_CONSOLE_HOST:-127.0.0.1}"
CONSOLE_PORT="${XFLARE_CONSOLE_PORT:-8100}"
PROXY_PORT="${XFLARE_PROXY_PORT:-8000}"
RUN_DIR="${XFLARE_RUN_DIR:-/data1/xflare-console/run}"
ROUTER_API_KEY_FILE="${ROUTER_API_KEY_FILE:-${RUN_DIR}/router.key}"
CONSOLE_NO_AUTH="${XFLARE_CONSOLE_NO_AUTH:-1}"

mkdir -p "$RUN_DIR"
if [ ! -f "$ROUTER_API_KEY_FILE" ]; then
  python3 -c 'import secrets; print("sk-xf-" + secrets.token_urlsafe(36))' > "$ROUTER_API_KEY_FILE"
  chmod 600 "$ROUTER_API_KEY_FILE"
fi

# Stop ONLY previous console tmux session (never touch live 4+4 inference or :8000 router)
tmux kill-session -t xflare_console 2>/dev/null || true
sleep 0.6

tmux new-session -d -s xflare_console \
  "exec env ROUTER_API_KEY_FILE=${ROUTER_API_KEY_FILE} XFLARE_CONSOLE_NO_AUTH=${CONSOLE_NO_AUTH} XFLARE_HANDOVER_DIR=${HYPERFLARE_ROOT}/docs python3 ${SCRIPT_DIR}/xflare_ops_console.py --host ${CONSOLE_HOST} --port ${CONSOLE_PORT} --proxy-port ${PROXY_PORT} --env-dir ${XFLARE_ENV} --xflare-repo ${XFLARE_REPO} --hyperflare-root ${HYPERFLARE_ROOT} --run-dir ${RUN_DIR} 2>&1 | tee -a ${RUN_DIR}/console.log"

sleep 1.5
echo "XFlare DS4.1 4+4 WebUI Console listening on http://${CONSOLE_HOST}:${CONSOLE_PORT} (router=:${PROXY_PORT}, no_auth=${CONSOLE_NO_AUTH}, tmux=xflare_console)"
echo "Gateway master key file: ${ROUTER_API_KEY_FILE}"
