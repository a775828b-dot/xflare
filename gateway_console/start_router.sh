#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start the standalone HyperFlareRouter/1.2 sticky-routing OpenAI API gateway (:8000) in tmux.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_DIR="${XFLARE_RUN_DIR:-${SCRIPT_DIR}/run}"
ROUTER_HOST="${XFLARE_ROUTER_HOST:-0.0.0.0}"
ROUTER_PORT="${XFLARE_ROUTER_PORT:-8000}"
BACKEND_HOST="${XFLARE_BACKEND_HOST:-127.0.0.1}"
BACKEND_PORTS="${XFLARE_BACKEND_PORTS:-30001,30002}"
MAX_INFLIGHT="${XFLARE_ROUTER_MAX_INFLIGHT:-24}"
MAX_SKEW="${XFLARE_ROUTER_MAX_SKEW:-4}"
ROUTER_API_KEY_FILE="${ROUTER_API_KEY_FILE:-${RUN_DIR}/router.key}"
TMUX_SESSION="${XFLARE_ROUTER_TMUX:-xf_router_8000}"

mkdir -p "$RUN_DIR"
if [ ! -f "$ROUTER_API_KEY_FILE" ]; then
  python3 -c 'import secrets; print("sk-xf-" + secrets.token_urlsafe(36))' > "$ROUTER_API_KEY_FILE"
  chmod 600 "$ROUTER_API_KEY_FILE"
fi

tmux kill-session -t "$TMUX_SESSION" 2>/dev/null || true
sleep 0.5

tmux new-session -d -s "$TMUX_SESSION" \
  "exec python3 ${SCRIPT_DIR}/standalone_4x2_router.py --host ${ROUTER_HOST} --port ${ROUTER_PORT} --backend-host ${BACKEND_HOST} --ports ${BACKEND_PORTS} --max-inflight ${MAX_INFLIGHT} --max-skew ${MAX_SKEW} --api-key-file ${ROUTER_API_KEY_FILE} 2>&1 | tee -a ${RUN_DIR}/router-${ROUTER_PORT}.log"

sleep 1.0
echo "HyperFlareRouter/1.2 listening on http://${ROUTER_HOST}:${ROUTER_PORT}/v1 -> ${BACKEND_HOST}:[${BACKEND_PORTS}] (tmux=${TMUX_SESSION})"
echo "Master API key file: ${ROUTER_API_KEY_FILE} (hot-reload multi-keys: ${ROUTER_API_KEY_FILE}.keys.json)"
