#!/usr/bin/env bash
# Launch pure-Rust XFlare (`xflare-serve` v0.11.0) for DeepSeek-V4.1-Flash-1214 under WebUI / xtier-dev.scope.
#
# Environment variables (set by deploy/xflare_console_models.py or caller):
#   PORT                     Listening port (default 39504, matching :8000 Usage Proxy backend)
#   XFLARE_SERVED_MODEL      Served OpenAI model name (default DeepSeek-V4.1-Flash-1214)
#   XFLARE_CORE              Path to exported SM120 TP1 Ignition Core directory
#   XFLARE_POOL              Path to 4x9100 PRO striped XFW1 pool manifest.json
#   XFLARE_SEED_PROFILE      Path to 40-layer hot/cold-tail profile JSON
#   XFLARE_HOT_SLOTS         GPU-resident hot slots/layer in the Core (default 61)
#   XFLARE_LANES_PER_NODE    CPU worker threads per NUMA node (default 14 = 112 native threads; PrestashL3 auto-caps to 8 physical cores/node)
#   XFLARE_ELASTIC_SMT_LANES Dynamic SMT lanes/node when base lanes <= phys cores (default 0 = off with native 14 lanes/node)
#   XFLARE_SMT_ROUTE_THRESH  Cold-route threshold when elastic SMT is enabled (default 24)
#   XFLARE_SMT_PARK_MS       v2.6 SMT spin-before-futex-park timeout in ms (default 15, bridges ~4ms DSpark gap)
#   XFLARE_PRESTASH_K        L3 attention-window pre-stash experts/layer (default 6)
#   XFLARE_DYN_SWAPS         DynamicHotSwapper v2 async DMA swaps/step (default 4, fits inside DSpark gap)
#   XFLARE_SWAP_BURST_MAX    Domain-Shift Burst Swap cap/step when hit rate dips (default 12, 0 disables)
#   XFLARE_SWAP_BURST_MAX_TOKENS  Max packed tokens/step eligible for burst (default 12, protects c>=2 batches)
#   XFLARE_SWAP_DOORKEEPER   v2.6 W-TinyLFU 1-bit Doorkeeper + 3-bit aging sketch filter (default 1)
#   XFLARE_SWAP_GPU_GUARD_US v0.8 GPU-slow-leg guard threshold in us (default 0)
#   XFLARE_ADAPTIVE_ALPHA    Optional Helios DSpark adaptive verification alpha (empty = Helios default 1.0)
#   XFLARE_ENGRAM_CACHE_GIB  Host RAM Engram embedding cache in GiB (default 16)
#   XFLARE_ENGRAM_WORKERS    Parallel Optane/NVMe Engram reader workers (default 4 = 4 io_uring rings/table)
#   XFLARE_HOST_KV_GIB       Helios native DDR5 Host-RAM secondary KV offload pool in GiB (default 16, 0 Swap)
#   XFLARE_ENV_ROOT          Toolchain/runtime root on nvme1 (default /data/fast/nvme1/xflare-env)
#   XFLARE_GATEWAY_PORT      Optional xflare-gateway sidecar port (default empty = disabled; e.g. 8000 for community standalone use)
#   XFLARE_GATEWAY_HOST      Optional xflare-gateway listen host when XFLARE_GATEWAY_PORT is set (default 0.0.0.0)
#   XFLARE_SCHED_*           Optional Helios scheduler overrides (unified G0 default: age=0.02, ttft_ms=200.0, ilv=2:
#                            XFLARE_SCHED_DECODE_AGE_PRICE, XFLARE_SCHED_TTFT_TARGET_MS, XFLARE_SCHED_TTFT_DECODE_INTERLEAVE)

set -euo pipefail

ENV_ROOT="${XFLARE_ENV_ROOT:-/data/fast/nvme1/xflare-env}"
PORT="${PORT:-39504}"
SERVED="${XFLARE_SERVED_MODEL:-DeepSeek-V4.1-Flash-1214}"
if [[ -n "${XFLARE_CORE:-}" ]]; then
  CORE="${XFLARE_CORE}"
elif [[ -d "${ENV_ROOT}/cores/v0110-ds41-1214u-s61-1m-gb32-lm2k-bp8k-1536-d7-nvfp4-vl" ]]; then
  CORE="${ENV_ROOT}/cores/v0110-ds41-1214u-s61-1m-gb32-lm2k-bp8k-1536-d7-nvfp4-vl"
elif [[ -d "${ENV_ROOT}/cores/v0100-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3" ]]; then
  CORE="${ENV_ROOT}/cores/v0100-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3"
elif [[ -d "${ENV_ROOT}/cores/v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3" ]]; then
  CORE="${ENV_ROOT}/cores/v080-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3"
elif [[ -d "${ENV_ROOT}/cores/v210-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3" ]]; then
  CORE="${ENV_ROOT}/cores/v210-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl-up2bbdfb3"
elif [[ -d "${ENV_ROOT}/cores/v29b-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl" ]]; then
  CORE="${ENV_ROOT}/cores/v29b-ds41-1214u-s61-1m-gb32-lm2k-bp4k-1536-d7-nvfp4-vl"
else
  CORE="${ENV_ROOT}/cores/v29-ds41-1214u-s61-1m-gb32-lm2k-d7-nvfp4-vl"
fi
if [[ -n "${XFLARE_POOL:-}" ]]; then
  POOL="${XFLARE_POOL}"
elif [[ -f "/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1214-s2b/manifest.json" ]]; then
  POOL="/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1214-s2b/manifest.json"
else
  POOL="/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1214/manifest.json"
fi
SEED="${XFLARE_SEED_PROFILE:-${ENV_ROOT}/xflare-seed-1214-40l.json}"
if [[ ! -f "${SEED}" && -f "${ENV_ROOT}/xflare-seed-40l.json" ]]; then
  SEED="${ENV_ROOT}/xflare-seed-40l.json"
fi
HOT_SLOTS="${XFLARE_HOT_SLOTS:-61}"
LANES="${XFLARE_LANES_PER_NODE:-14}"
export XFLARE_ELASTIC_SMT_LANES="${XFLARE_ELASTIC_SMT_LANES:-0}"
export XFLARE_SMT_ROUTE_THRESH="${XFLARE_SMT_ROUTE_THRESH:-24}"
export XFLARE_SMT_PARK_MS="${XFLARE_SMT_PARK_MS:-15}"
PRESTASH_K="${XFLARE_PRESTASH_K:-6}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-4}"
export XFLARE_SWAP_BURST_MAX="${XFLARE_SWAP_BURST_MAX:-12}"
export XFLARE_SWAP_BURST_MAX_TOKENS="${XFLARE_SWAP_BURST_MAX_TOKENS:-12}"
export XFLARE_SWAP_DOORKEEPER="${XFLARE_SWAP_DOORKEEPER:-1}"
export XFLARE_SWAP_GPU_GUARD_US="${XFLARE_SWAP_GPU_GUARD_US:-0}"
ADAPTIVE_ALPHA="${XFLARE_ADAPTIVE_ALPHA:-}"
ENGRAM_GIB="${XFLARE_ENGRAM_CACHE_GIB:-16}"
ENGRAM_WORKERS="${XFLARE_ENGRAM_WORKERS:-4}"
# Auto-pin Helios Engram delivery threads to spare SMT cores avoiding active MoE lanes, main poll CPU,
# stage-ring-r0, and xflare-sam across any host topology (128T / 256T / 384T). Override with CSV if desired.
export XFLARE_ENGRAM_PIN_BASE="${XFLARE_ENGRAM_PIN_BASE:-auto}"
export XFLARE_EAGER_CPUSHARE="${XFLARE_EAGER_CPUSHARE:-1}"
ENGRAM_SHARD0="${XFLARE_ENGRAM_SHARD0:-/data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors}"
ENGRAM_SHARD1="${XFLARE_ENGRAM_SHARD1:-/data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-16}"
VRAM_EXCL="${XFLARE_VRAM_EXCLUSIVE:-1}"
export XFLARE_SCHED_TTFT_DECODE_INTERLEAVE="${XFLARE_SCHED_TTFT_DECODE_INTERLEAVE:-2}"

BIN="${ENV_ROOT}/target/release/xflare-serve"
if [[ ! -x "${BIN}" ]]; then
  echo "[xflare] FATAL: xflare-serve binary not found at ${BIN}" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare] FATAL: XFlare Core directory not found at ${CORE}" >&2
  exit 1
fi

# Prevent multi-hundred-GB core dumps on fatal signals (SIGKILL-safe THP cleanup)
ulimit -c 0 || true

# Verify required NVMe mounts exist before starting
for i in 1 2 3 4; do
  if ! mountpoint -q "/data/fast/cold${i}"; then
    echo "[xflare] FATAL: 9100 PRO /data/fast/cold${i} not mounted" >&2
    exit 1
  fi
done
for i in 1 2; do
  if ! mountpoint -q "/data/fast/p5800x${i}"; then
    echo "[xflare] FATAL: Optane /data/fast/p5800x${i} not mounted" >&2
    exit 1
  fi
done

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

# Drop clean page cache best-effort so MADV_HUGEPAGE + MADV_POPULATE_WRITE hits 100% 2 MiB THP
# (avoid global `sync` which can stall on unrelated bulk writes to slow archive drives like FX700)
if sudo -n true 2>/dev/null; then
  sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -x "${SCRIPT_DIR}/bind-engram-optane.sh" ]]; then
  if [[ -n "${ENGRAM_SHARD0}" && -n "${ENGRAM_SHARD1}" ]]; then
    "${SCRIPT_DIR}/bind-engram-optane.sh" --ensure-hf "${CORE}" "${ENGRAM_SHARD0}" "${ENGRAM_SHARD1}"
  else
    "${SCRIPT_DIR}/bind-engram-optane.sh" --ensure "${CORE}" || true
  fi
fi

EXTRA_ARGS=()
if [[ -f "${SEED}" ]]; then
  EXTRA_ARGS+=(--seed-profile "${SEED}")
fi
if [[ "${HOST_KV_GIB}" != "0" ]]; then
  EXTRA_ARGS+=(--host-kv-gib "${HOST_KV_GIB}")
fi
if [[ "${ENGRAM_WORKERS}" != "0" ]]; then
  EXTRA_ARGS+=(--engram-workers "${ENGRAM_WORKERS}")
fi
if [[ -n "${ADAPTIVE_ALPHA}" ]]; then
  EXTRA_ARGS+=(--adaptive-alpha "${ADAPTIVE_ALPHA}")
fi
if [[ "${VRAM_EXCL}" == "1" ]]; then
  EXTRA_ARGS+=(--vram-exclusive)
fi

echo "[xflare] Starting pure-Rust xflare-serve (v0.11.0) on 127.0.0.1:${PORT} (core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}->${XFLARE_ELASTIC_SMT_LANES}/node[th=${XFLARE_SMT_ROUTE_THRESH},park=${XFLARE_SMT_PARK_MS}ms], prestash_k=${PRESTASH_K}, dyn_swaps=${DYN_SWAPS}[burst=${XFLARE_SWAP_BURST_MAX}/tok<=${XFLARE_SWAP_BURST_MAX_TOKENS},dk=${XFLARE_SWAP_DOORKEEPER},guard=${XFLARE_SWAP_GPU_GUARD_US}us], alpha=${ADAPTIVE_ALPHA:-auto(1.0)}, engram=${ENGRAM_GIB} GiB/${ENGRAM_WORKERS}w, host_kv=${HOST_KV_GIB} GiB)"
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
  --engram-cache-gib "${ENGRAM_GIB}"
  --no-nta
  --console-telemetry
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
XFLARE_GATEWAY_BACKENDS="127.0.0.1:${PORT}" \
XFLARE_GATEWAY_PROFILE="deepseek" \
XFLARE_ENV_ROOT="${ENV_ROOT}" \
  "${SCRIPT_DIR}/run-xflare-gateway.sh" &
GW_PID=$!
wait "${SERVE_PID}"
