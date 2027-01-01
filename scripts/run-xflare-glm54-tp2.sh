#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
# SPDX-License-Identifier: Apache-2.0
#
# Launch pure-Rust XFlare (`xflare-serve` v0.11.0+) for GLM-5.4-NVFP4 in symmetric 2x 72GB GPU TP2 mode
# (e.g. 2x RTX PRO 5000 72GB = 144 GiB total VRAM: S=80..96 hot experts/layer + NVFP4 MLA KV + DFlash2 d=7).
#
# Notes on memory & multi-GPU TP2:
#   - Multi-GPU TP>1 uses online-sliced full-width XFW2 RAM pools (`--vram-exclusive` is NOT used in TP>1).
#   - XFLARE_COLD_TAIL_PCT defaults to `auto`:
#       * Host MemTotal >= 460 GiB: 0% NVMe cold-tail (100% DDR5 resident, maximum prefill & decode speed!)
#       * Host MemTotal <  460 GiB (e.g. 384 GiB .23): 15.0% NVMe cold-tail (~268 GiB RAM pool + 16 GiB
#         Host-KV + auto symmetric Stage-DMA slabs => >= 40 GiB MemAvailable headroom, 0 B Swap!).
#   - XFLARE_STAGE_SLABS defaults to `auto` -> symmetric `(MemAvailable - 18 GiB) / tp_world` per rank.
#
# Scheduler presets (passed via XFLARE_SCHED_* env vars):
#   - Unified default G0 (best overall throughput & balanced PD):
#       XFLARE_SCHED_DECODE_AGE_PRICE=0.02 XFLARE_SCHED_TTFT_TARGET_MS=200.0 XFLARE_SCHED_TTFT_DECODE_INTERLEAVE=2
#   - Optional low-latency background-decode preset G2 (cuts Exp-5 Burst ITL p90 from ~2.1s -> ~711ms):
#       XFLARE_SCHED_DECODE_AGE_PRICE=0.08 XFLARE_SCHED_TTFT_TARGET_MS=400.0 XFLARE_SCHED_TTFT_DECODE_INTERLEAVE=8
set -euo pipefail

ulimit -Sn 65536 2>/dev/null || true
ulimit -c 0 || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${XFLARE_ENV_ROOT:-}" ]]; then
  ENV_ROOT="${XFLARE_ENV_ROOT}"
elif [[ -d "/opt/llm/xflare-env" ]]; then
  ENV_ROOT="/opt/llm/xflare-env"
else
  ENV_ROOT="/data/fast/nvme1/xflare-env"
fi

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

BIN="${XFLARE_BIN:-${ENV_ROOT}/target/release/xflare-serve}"
CORE="${XFLARE_TP2_CORE:-${XFLARE_CORE:-}}"
if [[ -z "${CORE}" ]]; then
  echo "[xflare-glm54-tp2] FATAL: Set XFLARE_TP2_CORE (or XFLARE_CORE) to an exported GLM-5.4 TP2 Ignition Core directory" >&2
  exit 1
fi
if [[ ! -x "${BIN}" ]]; then
  echo "[xflare-glm54-tp2] FATAL: xflare-serve binary not found at ${BIN}" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare-glm54-tp2] FATAL: GLM-5.4 TP2 Core directory not found at ${CORE}" >&2
  exit 1
fi

if [[ -n "${XFLARE_POOL:-}" ]]; then
  POOL="${XFLARE_POOL}"
elif [[ -f "/data/fast/cold1/xflare-pools/GLM-5.4-NVFP4/manifest.json" ]]; then
  POOL="/data/fast/cold1/xflare-pools/GLM-5.4-NVFP4/manifest.json"
else
  POOL="${ENV_ROOT}/pools/GLM-5.4-NVFP4/manifest.json"
fi
if [[ ! -f "${POOL}" ]]; then
  echo "[xflare-glm54-tp2] FATAL: XFW2 pool manifest not found at ${POOL}" >&2
  exit 1
fi

DEVICES="${DEVICES:-0,1}"
BIND="${BIND:-127.0.0.1:${PORT:-39504}}"
SERVED="${XFLARE_SERVED_MODEL:-GLM-5.4-NVFP4}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-80}"
LANES="${XFLARE_LANES_PER_NODE:-14}"
PRESTASH_K="${XFLARE_PRESTASH_K:-6}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-8}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-16}"
GPU_RESERVE_GIB="${XFLARE_GPU_RESERVE_GIB:-0.5}"
STAGE_SLABS="${XFLARE_STAGE_SLABS:-auto}"
SCHEDULER_POLICY="${XFLARE_SCHEDULER_POLICY:-balanced}"
PUB_KEY="${XFLARE_PUB_KEY:-}"
SEED="${XFLARE_SEED_PROFILE:-}"
DRAFT_TOKENS="${XFLARE_MTP_DRAFT_TOKENS:-}"

export XFLARE_SWAP_BURST_MAX="${XFLARE_SWAP_BURST_MAX:-12}"
export XFLARE_SWAP_BURST_MAX_TOKENS="${XFLARE_SWAP_BURST_MAX_TOKENS:-12}"
export XFLARE_SWAP_DOORKEEPER="${XFLARE_SWAP_DOORKEEPER:-1}"
export XFLARE_SWAP_MIN_STRIKES="${XFLARE_SWAP_MIN_STRIKES:-2}"
export XFLARE_SWAP_RATIO="${XFLARE_SWAP_RATIO:-1.5}"
export XFLARE_SWAP_DECAY="${XFLARE_SWAP_DECAY:-0.97}"
export XFLARE_SWAP_COOLDOWN="${XFLARE_SWAP_COOLDOWN:-12}"
export XFLARE_SWAP_SUBLINEAR="${XFLARE_SWAP_SUBLINEAR:-1}"

if [[ "${STAGE_SLABS}" =~ ^[0-9]+$ ]]; then
  export XFLARE_STAGE_SLABS="${STAGE_SLABS}"
else
  unset XFLARE_STAGE_SLABS 2>/dev/null || true
fi

# Adaptive COLD_TAIL_PCT based on host MemTotal / MemAvailable so 384 GiB hosts never swap
# while >=512 GiB hosts run 0% NVMe cold-tail (100% DDR5 resident).
MEM_TOTAL_GIB="$(awk '/^MemTotal:/ { printf "%.0f", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo 384)"
MEM_AVAIL_GIB="$(awk '/^MemAvailable:/ { printf "%.0f", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo 340)"
if [[ -z "${XFLARE_COLD_TAIL_PCT:+x}" || "${XFLARE_COLD_TAIL_PCT}" == "auto" ]]; then
  if [[ "${MEM_TOTAL_GIB}" -ge 460 && "${MEM_AVAIL_GIB}" -ge 360 ]]; then
    COLD_TAIL_PCT="0"
  else
    COLD_TAIL_PCT="15.0"
  fi
else
  COLD_TAIL_PCT="${XFLARE_COLD_TAIL_PCT}"
fi

# Optional scheduler override passthrough
[[ -n "${XFLARE_SCHED_DECODE_AGE_PRICE:-}" ]] && export XFLARE_SCHED_DECODE_AGE_PRICE
[[ -n "${XFLARE_SCHED_TTFT_TARGET_MS:-}" ]] && export XFLARE_SCHED_TTFT_TARGET_MS
[[ -n "${XFLARE_SCHED_TTFT_DECODE_INTERLEAVE:-}" ]] && export XFLARE_SCHED_TTFT_DECODE_INTERLEAVE
[[ -n "${XFLARE_SCHED_TTFT_MAX_CHUNK:-}" ]] && export XFLARE_SCHED_TTFT_MAX_CHUNK
[[ -n "${XFLARE_SCHED_TTFT_ORDER:-}" ]] && export XFLARE_SCHED_TTFT_ORDER
[[ -n "${XFLARE_ESTIMATE_TTL_MS:-}" ]] && export XFLARE_ESTIMATE_TTL_MS

if [[ "${XFLARE_DROP_CACHES:-1}" == "1" ]] && sudo -n true 2>/dev/null; then
  sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

EXTRA_ARGS=()
if [[ -n "${PUB_KEY}" ]]; then
  EXTRA_ARGS+=(--publisher-keys "${PUB_KEY}")
fi
if [[ -n "${SEED}" && -f "${SEED}" ]]; then
  EXTRA_ARGS+=(--seed-profile "${SEED}")
fi
if [[ -n "${COLD_TAIL_PCT}" && "${COLD_TAIL_PCT}" != "0" ]]; then
  EXTRA_ARGS+=(--cold-tail-pct "${COLD_TAIL_PCT}")
fi
if [[ -n "${HOST_KV_GIB}" && "${HOST_KV_GIB}" != "0" ]]; then
  EXTRA_ARGS+=(--host-kv-gib "${HOST_KV_GIB}")
fi
KV_COMP="${XFLARE_KV_COMPRESSION:-cpu}"
if [[ -n "${KV_COMP}" && "${KV_COMP}" != "off" ]]; then
  EXTRA_ARGS+=(--kv-compression "${KV_COMP}")
fi
if [[ -n "${DRAFT_TOKENS}" && "${DRAFT_TOKENS}" != "0" ]]; then
  EXTRA_ARGS+=(--mtp-draft-tokens "${DRAFT_TOKENS}")
fi
if [[ "${XFLARE_CONSOLE_TELEMETRY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--console-telemetry)
fi
if [[ "${XFLARE_NO_WARMUP:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-warmup)
fi

echo "[xflare-glm54-tp2] Starting GLM-5.4-NVFP4 TP2 (v0.11.0) on ${BIND} (devices=${DEVICES}, core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}/node, slabs=${STAGE_SLABS}, mem=${MEM_AVAIL_GIB}/${MEM_TOTAL_GIB}GiB, cold_tail=${COLD_TAIL_PCT}%, host_kv=${HOST_KV_GIB}GiB, policy=${SCHEDULER_POLICY})"
SERVE_CMD=(
  "${BIN}"
  --core "${CORE}"
  --pool "${POOL}"
  --devices "${DEVICES}"
  --max-concurrency "${MAX_CONCURRENCY}"
  --bind "${BIND}"
  --served-model-name "${SERVED}"
  --lanes-per-node "${LANES}"
  --hot-slots "${HOT_SLOTS}"
  --prestash-k "${PRESTASH_K}"
  --dyn-swaps "${DYN_SWAPS}"
  --scheduler-policy "${SCHEDULER_POLICY}"
  --gpu-reserve-gib "${GPU_RESERVE_GIB}"
  --engram-cache-gib 0
  --no-nta
  "${EXTRA_ARGS[@]}"
)

if [[ -z "${XFLARE_GATEWAY_PORT:-}" || "${XFLARE_GATEWAY_PORT}" == "0" ]]; then
  exec "${SERVE_CMD[@]}"
fi

GW_HOST="${XFLARE_GATEWAY_HOST:-0.0.0.0}"
GW_PORT="${XFLARE_GATEWAY_PORT}"
SERVE_PID=""
GW_PID=""
cleanup_with_gateway() {
  local rc=$?
  trap - INT TERM EXIT
  [[ -n "${GW_PID}" ]] && kill -TERM "${GW_PID}" 2>/dev/null || true
  [[ -n "${SERVE_PID}" ]] && kill -TERM "${SERVE_PID}" 2>/dev/null || true
  wait 2>/dev/null || true
  exit "${rc}"
}
trap cleanup_with_gateway INT TERM EXIT
"${SERVE_CMD[@]}" &
SERVE_PID=$!
XFLARE_GATEWAY_HOST="${GW_HOST}" \
XFLARE_GATEWAY_PORT="${GW_PORT}" \
XFLARE_GATEWAY_BACKENDS="${BIND}" \
XFLARE_GATEWAY_PROFILE="glm" \
XFLARE_ENV_ROOT="${ENV_ROOT}" \
  "${SCRIPT_DIR}/run-xflare-gateway.sh" &
GW_PID=$!
wait "${SERVE_PID}"
