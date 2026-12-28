#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Start the standalone XFlare sticky-routing OpenAI API gateway (:8000) in tmux.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROUTER_HOST="${XFLARE_ROUTER_HOST:-0.0.0.0}"
ROUTER_PORT="${XFLARE_ROUTER_PORT:-8000}"
BACKEND_HOST="${XFLARE_BACKEND_HOST:-127.0.0.1}"
BACKEND_PORTS="${XFLARE_BACKEND_PORTS:-30001,30002}"
MAX_INFLIGHT="${XFLARE_ROUTER_MAX_INFLIGHT:-24}"
MAX_SKEW="${XFLARE_ROUTER_MAX_SKEW:-4}"
TMUX_SESSION="${XFLARE_ROUTER_TMUX:-xf_router_8000}"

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

tmux kill-session -t "${TMUX_SESSION}" 2>/dev/null || true
if [ "${TMUX_SESSION}" != "xf_4x2_router" ]; then
  tmux kill-session -t "xf_4x2_router" 2>/dev/null || true
fi
sleep 0.5

ENV_ROOT="${XFLARE_ENV_ROOT:-/data/fast/nvme1/xflare-env}"
RUST_GW_BIN="${XFLARE_GATEWAY_BIN:-}"
if [ -z "${RUST_GW_BIN}" ]; then
  if [ -x "${ENV_ROOT}/target/release/xflare-gateway" ]; then
    RUST_GW_BIN="${ENV_ROOT}/target/release/xflare-gateway"
  elif [ -x "${SCRIPT_DIR}/../target/release/xflare-gateway" ]; then
    RUST_GW_BIN="${SCRIPT_DIR}/../target/release/xflare-gateway"
  fi
fi

if [ "${XFLARE_GATEWAY_BACKEND:-rust}" != "python" ] && [ -n "${RUST_GW_BIN}" ] && [ -x "${RUST_GW_BIN}" ]; then
  IFS=',' read -r -a _p_arr <<< "${BACKEND_PORTS}"
  _backends=""
  for _p in "${_p_arr[@]}"; do
    _p="${_p// /}"
    [ -z "${_p}" ] && continue
    [ -n "${_backends}" ] && _backends="${_backends},"
    _backends="${_backends}${BACKEND_HOST}:${_p}"
  done
  printf -v ROUTER_CMD \
    'exec %q --host %q --port %q --backends %q --max-inflight %q --max-skew %q --api-key-file %q --keys-file %q 2>&1 | tee -a %q' \
    "${RUST_GW_BIN}" \
    "${ROUTER_HOST}" \
    "${ROUTER_PORT}" \
    "${_backends}" \
    "${MAX_INFLIGHT}" \
    "${MAX_SKEW}" \
    "${ROUTER_API_KEY_FILE}" \
    "${ROUTER_API_KEY_FILE}.keys.json" \
    "${RUN_DIR}/router-${ROUTER_PORT}.log"
  GW_MODE="rust-xflare-gateway (${RUST_GW_BIN})"
else
  printf -v ROUTER_CMD \
    'exec python3 %q --host %q --port %q --backend-host %q --ports %q --max-inflight %q --max-skew %q --api-key-file %q 2>&1 | tee -a %q' \
    "${SCRIPT_DIR}/standalone_4x2_router.py" \
    "${ROUTER_HOST}" \
    "${ROUTER_PORT}" \
    "${BACKEND_HOST}" \
    "${BACKEND_PORTS}" \
    "${MAX_INFLIGHT}" \
    "${MAX_SKEW}" \
    "${ROUTER_API_KEY_FILE}" \
    "${RUN_DIR}/router-${ROUTER_PORT}.log"
  GW_MODE="python-standalone-router"
fi

tmux new-session -d -s "${TMUX_SESSION}" "${ROUTER_CMD}"

sleep 1.0
echo "XFlare sticky gateway [${GW_MODE}] listening on http://${ROUTER_HOST}:${ROUTER_PORT}/v1 -> ${BACKEND_HOST}:[${BACKEND_PORTS}] (tmux=${TMUX_SESSION})"
echo "Master API key file: ${ROUTER_API_KEY_FILE} (hot-reload multi-keys: ${ROUTER_API_KEY_FILE}.keys.json)"
