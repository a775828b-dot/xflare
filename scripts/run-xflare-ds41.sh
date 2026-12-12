#!/usr/bin/env bash
# Launch pure-Rust XFlare (`xflare-serve`) for DeepSeek-V4.1-Flash-1017-Uncensored under WebUI / xtier-dev.scope.
#
# Environment variables (set by deploy/xflare_console_models.py or caller):
#   PORT                     Listening port (default 39504, matching :8000 Usage Proxy backend)
#   XFLARE_SERVED_MODEL      Served OpenAI model name (default DeepSeek-V4.1-Flash-1017)
#   XFLARE_CORE              Path to exported SM120 TP1 Ignition Core directory
#   XFLARE_POOL              Path to 4x9100 PRO striped XFW1 pool manifest.json
#   XFLARE_SEED_PROFILE      Path to 40-layer hot/cold-tail profile JSON
#   XFLARE_HOT_SLOTS         GPU-resident hot slots/layer in the Core (default 61)
#   XFLARE_LANES_PER_NODE    CPU worker threads per NUMA node (default 8 = 64 physical cores)
#   XFLARE_ELASTIC_SMT_LANES v2.6 dynamic SMT lanes/node for heavy c=2/c=4 bursts (default 14 = 112 threads; 0 disables)
#   XFLARE_SMT_ROUTE_THRESH  v2.6 cold-route threshold to wake SMT lanes (default 16)
#   XFLARE_SMT_PARK_MS       v2.6 SMT spin-before-futex-park timeout in ms (default 15, bridges ~4ms DSpark gap)
#   XFLARE_PRESTASH_K        L3 attention-window pre-stash experts/layer (default 6)
#   XFLARE_DYN_SWAPS         DynamicHotSwapper v2 async DMA swaps/step (default 4, fits inside DSpark gap)
#   XFLARE_SWAP_DOORKEEPER   v2.6 W-TinyLFU 1-bit Doorkeeper + 3-bit aging sketch filter (default 1)
#   XFLARE_SWAP_GPU_GUARD_US v2.6 GPU-slow-leg guard threshold in us (default 170)
#   XFLARE_ADAPTIVE_ALPHA    Optional Helios DSpark adaptive verification alpha (empty = Helios default 1.0)
#   XFLARE_ENGRAM_CACHE_GIB  Host RAM Engram embedding cache in GiB (default 16)
#   XFLARE_ENGRAM_WORKERS    Parallel Optane/NVMe Engram reader workers (default 0 = Helios auto)
#   XFLARE_HOST_KV_GIB       Helios native DDR5 Host-RAM secondary KV offload pool in GiB (default 8, NUMA-0 safe)
#   XFLARE_ENV_ROOT          Toolchain/runtime root on nvme1 (default /data/fast/nvme1/xflare-env)

set -euo pipefail

ENV_ROOT="${XFLARE_ENV_ROOT:-${XFLARE_ENV:-/data/fast/nvme1/xflare-env}}"
PORT="${PORT:-39504}"
SERVED="${XFLARE_SERVED_MODEL:-DeepSeek-V4.1-Flash-1017}"
CORE="${XFLARE_CORE:-${ENV_ROOT}/cores/v26-ds41-s61-lm2k-t32-d7-nvfp4-vl}"
POOL="${XFLARE_POOL:-/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017/manifest.json}"
SEED="${XFLARE_SEED_PROFILE:-${ENV_ROOT}/xflare-seed-40l.json}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-61}"
LANES="${XFLARE_LANES_PER_NODE:-8}"
export XFLARE_ELASTIC_SMT_LANES="${XFLARE_ELASTIC_SMT_LANES:-14}"
export XFLARE_SMT_ROUTE_THRESH="${XFLARE_SMT_ROUTE_THRESH:-16}"
export XFLARE_SMT_PARK_MS="${XFLARE_SMT_PARK_MS:-15}"
PRESTASH_K="${XFLARE_PRESTASH_K:-6}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-4}"
export XFLARE_SWAP_DOORKEEPER="${XFLARE_SWAP_DOORKEEPER:-1}"
export XFLARE_SWAP_GPU_GUARD_US="${XFLARE_SWAP_GPU_GUARD_US:-170}"
ADAPTIVE_ALPHA="${XFLARE_ADAPTIVE_ALPHA:-}"
ENGRAM_GIB="${XFLARE_ENGRAM_CACHE_GIB:-16}"
ENGRAM_WORKERS="${XFLARE_ENGRAM_WORKERS:-0}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-8}"
ENGRAM_STORAGE="${XFLARE_ENGRAM_STORAGE:-auto}"
API_KEY_FILE="${XFLARE_API_KEY_FILE:-}"
NUMA_NODES="${XFLARE_NUMA_NODES:-}"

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

# Verify legacy /data/fast NVMe mounts when running against /data/fast storage paths
if [[ "${XFLARE_SKIP_STORAGE_CHECK:-0}" != "1" ]]; then
  if [[ "${POOL}" == /data/fast/* ]]; then
    for i in 1 2 3 4; do
      if ! mountpoint -q "/data/fast/cold${i}"; then
        echo "[xflare] FATAL: 9100 PRO /data/fast/cold${i} not mounted" >&2
        exit 1
      fi
    done
  fi
  if [[ "${ENGRAM_STORAGE}" != "ram" && "${CORE}" == /data/fast/* ]]; then
    for i in 1 2; do
      if ! mountpoint -q "/data/fast/p5800x${i}"; then
        echo "[xflare] FATAL: Optane /data/fast/p5800x${i} not mounted" >&2
        exit 1
      fi
    done
  fi
fi

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

# Drop stale page cache best-effort so MADV_HUGEPAGE + MADV_POPULATE_WRITE hits 100% 2 MiB THP
if sudo -n true 2>/dev/null; then
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${ENGRAM_STORAGE}" != "ram" && "${CORE}" == /data/fast/* && -x "${SCRIPT_DIR}/bind-engram-optane.sh" ]]; then
  "${SCRIPT_DIR}/bind-engram-optane.sh" --ensure "${CORE}" || true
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
if [[ "${ENGRAM_STORAGE}" != "auto" ]]; then
  EXTRA_ARGS+=(--engram-storage "${ENGRAM_STORAGE}")
fi
if [[ "${ENGRAM_STORAGE}" != "ram" && "${ENGRAM_GIB}" != "0" ]]; then
  EXTRA_ARGS+=(--engram-cache-gib "${ENGRAM_GIB}")
fi
if [[ -n "${API_KEY_FILE}" ]]; then
  EXTRA_ARGS+=(--api-key-file "${API_KEY_FILE}")
fi
if [[ -n "${NUMA_NODES}" ]]; then
  EXTRA_ARGS+=(--numa-nodes "${NUMA_NODES}")
fi

echo "[xflare] Starting pure-Rust xflare-serve on 127.0.0.1:${PORT} (core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}->${XFLARE_ELASTIC_SMT_LANES}/node[th=${XFLARE_SMT_ROUTE_THRESH},park=${XFLARE_SMT_PARK_MS}ms], prestash_k=${PRESTASH_K}, dyn_swaps=${DYN_SWAPS}[dk=${XFLARE_SWAP_DOORKEEPER},guard=${XFLARE_SWAP_GPU_GUARD_US}us], alpha=${ADAPTIVE_ALPHA:-auto(1.0)}, engram=${ENGRAM_GIB} GiB/${ENGRAM_WORKERS}w, host_kv=${HOST_KV_GIB} GiB)"
exec "${BIN}" \
  --core "${CORE}" \
  --pool "${POOL}" \
  --bind "127.0.0.1:${PORT}" \
  --served-model-name "${SERVED}" \
  --lanes-per-node "${LANES}" \
  --hot-slots "${HOT_SLOTS}" \
  --prestash-k "${PRESTASH_K}" \
  --dyn-swaps "${DYN_SWAPS}" \
  --no-nta \
  --console-telemetry \
  "${EXTRA_ARGS[@]}"
