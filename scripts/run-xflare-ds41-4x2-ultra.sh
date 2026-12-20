#!/usr/bin/env bash
# XFlare 4+4 Ultra (2 x NUMA-Isolated TP4) launcher for DeepSeek-V4.1-Flash-1214
# - Instance A (port 30001): Socket 0 / NUMA 0 + GPUs 0,1,2,3 (intra-socket NODE P2P, zero cross-CPU xGMI)
# - Instance B (port 30002): Socket 1 / NUMA 1 + GPUs 4,5,6,7 (intra-socket NODE P2P, zero cross-CPU xGMI)
# - Local RAM Engram + Local XFW1 pool per socket + S=264 hot slots + Double-Bank 2x4 ring8 prefetch (or ring4)
# - 24+24 = 48 total concurrency, ~12.66M–13.17M pure-VRAM KV/group (~25.3M–26.3M total)
# - 480 GiB/socket ZKV1 CPU-compressed Host KV (~420 GiB slab x 2 = 840 GiB total, ~4.97x lossless)
# - Full-encoder pinned Stage-DMA slab cache (XFLARE_STAGE_SLABS=96 -> 100% hit, 0 ms repack)
# - Optional prefix-sticky OpenAI router on :8000 (pass ROUTER_SCRIPT & ROUTER_API_KEY_FILE)
set -euo pipefail

ulimit -Sn 65536 2>/dev/null || true

ENV_ROOT="${XFLARE_ENV_ROOT:-/path/to/xflare-env}"
BIN="${XFLARE_BIN:-${ENV_ROOT}/bin/xflare-serve}"
PER_GROUP_CONCURRENCY="${PER_GROUP_CONCURRENCY:-24}"
if [ "${PER_GROUP_CONCURRENCY}" -gt 16 ]; then
  DEFAULT_CORE="${ENV_ROOT}/cores/ds41-1214-tp4-s264-c24-16k-ring8db-vl"
  DEFAULT_HOT_SLOTS=264
else
  DEFAULT_CORE="${ENV_ROOT}/cores/ds41-1214-tp4-s276-c16-16k-ring4-vl"
  DEFAULT_HOT_SLOTS=276
fi
CORE="${XFLARE_4X2_CORE:-${DEFAULT_CORE}}"
PUB_KEY="${XFLARE_PUB_KEY:-${ENV_ROOT}/cores/_ignition_cache/development-publisher.json}"
POOL="${XFLARE_POOL:-${ENV_ROOT}/pools/ds41-1214-1n/manifest.json}"
LOG_DIR="${XFLARE_LOG_DIR:-${ENV_ROOT}/logs}"
PORT_A="${PORT_A:-30001}"
PORT_B="${PORT_B:-30002}"
ROUTER_PORT="${ROUTER_PORT:-8000}"
HOST_KV_GIB="${HOST_KV_GIB:-480}"
LANES="${LANES:-60}"
PRESTASH_K="${PRESTASH_K:-4}"
HOT_SLOTS="${HOT_SLOTS:-${DEFAULT_HOT_SLOTS}}"
DYN_SWAPS="${DYN_SWAPS:-8}"
STAGE_SLABS="${STAGE_SLABS:-96}"
SWAP_DOORKEEPER="${SWAP_DOORKEEPER:-0}"
SWAP_BURST_RESET_LFU="${SWAP_BURST_RESET_LFU:-1}"
GPU_RESERVE_GIB="${GPU_RESERVE_GIB:-1.5}"
GPU_RESERVE_GIB_A="${GPU_RESERVE_GIB_A:-${GPU_RESERVE_GIB}}"
GPU_RESERVE_GIB_B="${GPU_RESERVE_GIB_B:-${GPU_RESERVE_GIB}}"
ROUTER_PYTHON="${ROUTER_PYTHON:-python3}"
ROUTER_SCRIPT="${ROUTER_SCRIPT:-}"
ROUTER_MAX_SKEW="${ROUTER_MAX_SKEW:-4}"
ROUTER_SKEW_EXEMPT_TOKENS="${ROUTER_SKEW_EXEMPT_TOKENS:-16000}"
ROUTER_API_KEY_FILE="${ROUTER_API_KEY_FILE:-}"

mkdir -p "${LOG_DIR}"

COMMON_ARGS=(
  --core "${CORE}"
  --publisher-keys "${PUB_KEY}"
  --pool "${POOL}"
  --max-concurrency "${PER_GROUP_CONCURRENCY}"
  --served-model-name DeepSeek-V4.1-Flash-1214
  --lanes-per-node "${LANES}"
  --hot-slots "${HOT_SLOTS}"
  --prestash-k "${PRESTASH_K}"
  --dyn-swaps "${DYN_SWAPS}"
  --engram-storage ram
  --host-kv-gib "${HOST_KV_GIB}"
  --kv-compression cpu
  --prefix-cache-bg-batch-mib 16
  --scheduler-policy balanced
  --no-nta
)

ENV_VARS="XFLARE_STAGE_SLABS=${STAGE_SLABS} XFLARE_SWAP_DOORKEEPER=${SWAP_DOORKEEPER} XFLARE_SWAP_BURST_RESET_LFU=${SWAP_BURST_RESET_LFU}"
if [ -n "${XFLARE_EXTRA_ENV:-}" ]; then
  ENV_VARS="${ENV_VARS} ${XFLARE_EXTRA_ENV}"
fi

for _sess in xf_4x2_a xf_4x2_b xf_4x2_router xf_router_8000; do
  if tmux has-session -t "${_sess}" 2>/dev/null; then
    tmux kill-session -t "${_sess}" 2>/dev/null || true
  fi
done
sleep 1

echo "[xflare-4x2] Launching Instance A (NUMA 0, GPUs 0,1,2,3 -> :${PORT_A}, c=${PER_GROUP_CONCURRENCY}, host_kv=${HOST_KV_GIB}G, reserve=${GPU_RESERVE_GIB_A}G)"
tmux new-session -d -s xf_4x2_a \
  "ulimit -Sn 65536; env ${ENV_VARS} numactl --cpunodebind=0 --membind=0 ${BIN} ${COMMON_ARGS[*]} --gpu-reserve-gib ${GPU_RESERVE_GIB_A} --devices 0,1,2,3 --bind 127.0.0.1:${PORT_A} 2>&1 | tee ${LOG_DIR}/xflare_4x2_node0.log"

echo "[xflare-4x2] Launching Instance B (NUMA 1, GPUs 4,5,6,7 -> :${PORT_B}, c=${PER_GROUP_CONCURRENCY}, host_kv=${HOST_KV_GIB}G, reserve=${GPU_RESERVE_GIB_B}G)"
tmux new-session -d -s xf_4x2_b \
  "ulimit -Sn 65536; env ${ENV_VARS} numactl --cpunodebind=1 --membind=1 ${BIN} ${COMMON_ARGS[*]} --gpu-reserve-gib ${GPU_RESERVE_GIB_B} --devices 4,5,6,7 --bind 127.0.0.1:${PORT_B} 2>&1 | tee ${LOG_DIR}/xflare_4x2_node1.log"

if [ -n "${ROUTER_SCRIPT}" ] && [ -f "${ROUTER_SCRIPT}" ]; then
  ROUTER_EXTRA=""
  if [ -n "${ROUTER_API_KEY_FILE}" ] && [ -f "${ROUTER_API_KEY_FILE}" ]; then
    ROUTER_EXTRA="--api-key-file ${ROUTER_API_KEY_FILE}"
  fi
  echo "[xflare-4x2] Launching Prefix-Sticky Router (:${ROUTER_PORT} -> ${PORT_A},${PORT_B}, max-inflight=${PER_GROUP_CONCURRENCY}/group, max-skew=${ROUTER_MAX_SKEW}, exempt=${ROUTER_SKEW_EXEMPT_TOKENS})"
  tmux new-session -d -s xf_4x2_router \
    "XFLARE_PROXY_STICKY_SKEW_EXEMPT_TOKENS=${ROUTER_SKEW_EXEMPT_TOKENS} ${ROUTER_PYTHON} -u ${ROUTER_SCRIPT} --host 0.0.0.0 --port ${ROUTER_PORT} --ports ${PORT_A},${PORT_B} --max-inflight ${PER_GROUP_CONCURRENCY} --max-skew ${ROUTER_MAX_SKEW} ${ROUTER_EXTRA} 2>&1 | tee ${LOG_DIR}/xflare_4x2_router.log"
fi
