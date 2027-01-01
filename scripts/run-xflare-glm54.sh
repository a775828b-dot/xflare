#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
# SPDX-License-Identifier: Apache-2.0
#
# Launch pure-Rust XFlare (`xflare-serve` v0.11.0) for GLM-5.4-NVFP4 (`GlmLoopForConditionalGeneration`,
# 78 physical layers / 106 logical layers with L26..L53 Dual-Cycle Loop, 256 routed experts,
# native 24L BF16 Vision encoder, 368 B NVFP4 MLA KV + 12 GiB Host-RAM L2 KV, 1.88 GiB MXFP8
# DFlash2 d=7 parallel drafter, Context Recall v4, W4A16_NATIVE Stage-DMA).
#
# Environment variables:
#   PORT                      Listening port (default 39504, matching :8000 proxy / xflare-gateway)
#   XFLARE_SERVED_MODEL       Served OpenAI model name (default GLM-5.4-NVFP4)
#   XFLARE_CORE               Exported SM120 TP1 Ignition Core directory
#   XFLARE_POOL               4-drive striped XFW2 b12x_nvfp4 pool manifest.json
#   XFLARE_SEED_PROFILE       Optional hot/cold-tail seed profile JSON
#   XFLARE_HOT_SLOTS          Average GPU-resident hot slots/layer in Core (default 16; L26..53 avg 29.4)
#   XFLARE_GPU_RESERVE_GIB    GPU KV allocator safety reserve in GiB (default 0.25)
#   XFLARE_LANES_PER_NODE     CPU worker threads per NUMA node (default 14)
#   XFLARE_PRESTASH_K         L3 attention-window pre-stash experts/layer (default 6)
#   XFLARE_DYN_SWAPS          DynamicHotSwapper v2 async swaps/step (default 8)
#   XFLARE_VRAM_EXCLUSIVE     1 = enable Scheme A --vram-exclusive (default 1)
#   XFLARE_COLD_TAIL_PCT      NVMe cold-tail percentage (default 8.5 for 384 GiB host RAM + 12G Host-KV, MemAvailable >= 20 GiB)
#   XFLARE_HOST_KV_GIB        Helios Host-RAM L2 KV offload pool in GiB (default 12; 0 disables)
#   XFLARE_DECODE_MISS_GPU    Optional Decode Miss-GPU max steal (default 0)
#   XFLARE_MTP_DRAFT_TOKENS   Optional --mtp-draft-tokens override (empty = Core DFlash2 d=7)
#   XFLARE_SWAP_DOORKEEPER    1 = enable W-TinyLFU Doorkeeper anti-thrash filter (default 1)
#   XFLARE_SWAP_MIN_STRIKES   Minimum hot-miss strikes before promotion (default 2)
#   XFLARE_SWAP_RATIO         Promotion score ratio threshold (default 1.5)
#   XFLARE_SWAP_DECAY         Exponential decay factor (default 0.97)
#   XFLARE_SWAP_COOLDOWN      Per-slot swap cooldown in steps (default 12)
#   XFLARE_SWAP_SUBLINEAR     1 = sublinear promotion scoring (default 1)
#   XFLARE_BIN                xflare-serve binary (default ${XFLARE_ENV_ROOT}/target/release/xflare-serve)
#   XFLARE_ENV_ROOT           Toolchain/runtime root (default /opt/llm/xflare-env or /data/fast/nvme1/xflare-env)
#   XFLARE_CONSOLE_TELEMETRY  1 = add --console-telemetry for WebUI launchpad (default 0)
#   XFLARE_NO_WARMUP          1 = skip boot warmup (default 0)
#   XFLARE_DROP_CACHES        1 = best-effort sudo drop_caches=3 for 100% 2 MiB THP (default 0)
#   XFLARE_GATEWAY_PORT       Optional xflare-gateway sidecar port (default empty = disabled; e.g. 8000 for community standalone use)
#   XFLARE_GATEWAY_HOST       Optional xflare-gateway listen host when XFLARE_GATEWAY_PORT is set (default 0.0.0.0)
#   XFLARE_SCHED_*            Optional Helios scheduler overrides:
#                             - Unified default G0 (best overall PD & throughput): age=0.02, ttft_ms=200.0, ilv=2
#                             - Optional low-latency background-decode preset G2 (Exp-5 Burst ITL p90 ~711ms):
#                               XFLARE_SCHED_DECODE_AGE_PRICE=0.08 XFLARE_SCHED_TTFT_TARGET_MS=400.0 XFLARE_SCHED_TTFT_DECODE_INTERLEAVE=8

set -euo pipefail

if [[ -n "${XFLARE_ENV_ROOT:-}" ]]; then
  ENV_ROOT="${XFLARE_ENV_ROOT}"
elif [[ -d "/opt/llm/xflare-env" ]]; then
  ENV_ROOT="/opt/llm/xflare-env"
else
  ENV_ROOT="/data/fast/nvme1/xflare-env"
fi

BIN="${XFLARE_BIN:-${ENV_ROOT}/target/release/xflare-serve}"
PORT="${PORT:-39504}"
SERVED="${XFLARE_SERVED_MODEL:-GLM-5.4-NVFP4}"
if [[ -n "${XFLARE_CORE:-}" ]]; then
  CORE="${XFLARE_CORE}"
elif [[ -d "${ENV_ROOT}/cores/v0110-glm54-nvfp4-vl-512k-kv368-dflash2-c4-bp8k-r2" ]]; then
  CORE="${ENV_ROOT}/cores/v0110-glm54-nvfp4-vl-512k-kv368-dflash2-c4-bp8k-r2"
elif [[ -d "${ENV_ROOT}/cores/v0100-glm54-nvfp4-vl-512k-kv368-dflash2-r4" ]]; then
  CORE="${ENV_ROOT}/cores/v0100-glm54-nvfp4-vl-512k-kv368-dflash2-r4"
else
  CORE="${ENV_ROOT}/cores/v090-glm54-nvfp4-vl-512k-kv368-dflash2-r4"
fi
if [[ -n "${XFLARE_POOL:-}" ]]; then
  POOL="${XFLARE_POOL}"
elif [[ -f "/data/fast/cold1/xflare-pools/GLM-5.4-NVFP4/manifest.json" ]]; then
  POOL="/data/fast/cold1/xflare-pools/GLM-5.4-NVFP4/manifest.json"
else
  POOL="${ENV_ROOT}/pools/GLM-5.4-NVFP4/manifest.json"
fi

SEED="${XFLARE_SEED_PROFILE:-}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-16}"
GPU_RESERVE_GIB="${XFLARE_GPU_RESERVE_GIB:-0.25}"
LANES="${XFLARE_LANES_PER_NODE:-14}"
PRESTASH_K="${XFLARE_PRESTASH_K:-6}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-8}"
VRAM_EXCL="${XFLARE_VRAM_EXCLUSIVE:-1}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-12}"

export XFLARE_SWAP_BURST_MAX="${XFLARE_SWAP_BURST_MAX:-12}"
export XFLARE_SWAP_BURST_MAX_TOKENS="${XFLARE_SWAP_BURST_MAX_TOKENS:-12}"
export XFLARE_SWAP_DOORKEEPER="${XFLARE_SWAP_DOORKEEPER:-1}"
export XFLARE_SWAP_MIN_STRIKES="${XFLARE_SWAP_MIN_STRIKES:-2}"
export XFLARE_SWAP_RATIO="${XFLARE_SWAP_RATIO:-1.5}"
export XFLARE_SWAP_DECAY="${XFLARE_SWAP_DECAY:-0.97}"
export XFLARE_SWAP_COOLDOWN="${XFLARE_SWAP_COOLDOWN:-12}"
export XFLARE_SWAP_SUBLINEAR="${XFLARE_SWAP_SUBLINEAR:-1}"

if [[ -z "${XFLARE_COLD_TAIL_PCT:+x}" ]]; then
  if [[ "${HOST_KV_GIB}" != "0" && -n "${HOST_KV_GIB}" ]]; then
    COLD_TAIL_PCT="8.5"
  else
    COLD_TAIL_PCT="5.0"
  fi
else
  COLD_TAIL_PCT="${XFLARE_COLD_TAIL_PCT}"
fi

if [[ "${XFLARE_ALLOW_LOW_COLD_TAIL:-0}" != "1" ]]; then
  if awk -v hkv="${HOST_KV_GIB:-0}" -v ct="${COLD_TAIL_PCT:-}" 'BEGIN { exit !((hkv + 0.0) > 8.0 && (ct == "" || (ct + 0.0) < 5.0)) }'; then
    echo "[xflare] FATAL: XFLARE_HOST_KV_GIB=${HOST_KV_GIB} (> 8 GiB) requires XFLARE_COLD_TAIL_PCT >= 5.0 (got '${COLD_TAIL_PCT}') to guarantee 0 B swap on 384 GiB hosts; set XFLARE_ALLOW_LOW_COLD_TAIL=1 to override." >&2
    exit 1
  fi
fi

DRAFT_TOKENS="${XFLARE_MTP_DRAFT_TOKENS:-}"

if [[ ! -x "${BIN}" ]]; then
  echo "[xflare] FATAL: xflare-serve binary not found at ${BIN}" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare] FATAL: GLM-5.4 Core directory not found at ${CORE}" >&2
  exit 1
fi
if [[ ! -f "${POOL}" ]]; then
  echo "[xflare] FATAL: XFW2 pool manifest not found at ${POOL}" >&2
  exit 1
fi

ulimit -c 0 || true

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

if [[ "${XFLARE_DROP_CACHES:-1}" == "1" ]] && sudo -n true 2>/dev/null; then
  sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

EXTRA_ARGS=()
if [[ -n "${SEED}" && -f "${SEED}" ]]; then
  EXTRA_ARGS+=(--seed-profile "${SEED}")
fi
if [[ "${VRAM_EXCL}" == "1" ]]; then
  EXTRA_ARGS+=(--vram-exclusive)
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

echo "[xflare] Starting GLM-5.4-NVFP4 (v0.11.0) on 127.0.0.1:${PORT} (core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}/node, prestash_k=${PRESTASH_K}, dyn_swaps=${DYN_SWAPS}, vram_excl=${VRAM_EXCL}, host_kv=${HOST_KV_GIB}GiB, cold_tail=${COLD_TAIL_PCT}%, miss_gpu=${XFLARE_DECODE_MISS_GPU:-0}, draft=${DRAFT_TOKENS:-dflash2-d7})"
SERVE_CMD=(
  "${BIN}"
  --core "${CORE}"
  --pool "${POOL}"
  --bind "127.0.0.1:${PORT}"
  --served-model-name "${SERVED}"
  --lanes-per-node "${LANES}"
  --hot-slots "${HOT_SLOTS}"
  --prestash-k "${PRESTASH_K}"
  --dyn-swaps "${DYN_SWAPS}"
  --gpu-reserve-gib "${GPU_RESERVE_GIB}"
  --engram-cache-gib 0
  --no-nta
  "${EXTRA_ARGS[@]}"
)

if [[ -z "${XFLARE_GATEWAY_PORT:-}" || "${XFLARE_GATEWAY_PORT}" == "0" ]]; then
  exec "${SERVE_CMD[@]}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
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
XFLARE_GATEWAY_BACKENDS="127.0.0.1:${PORT}" \
XFLARE_GATEWAY_PROFILE="glm" \
XFLARE_ENV_ROOT="${ENV_ROOT}" \
  "${SCRIPT_DIR}/run-xflare-gateway.sh" &
GW_PID=$!
wait "${SERVE_PID}"
