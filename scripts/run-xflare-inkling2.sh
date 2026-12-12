#!/usr/bin/env bash
# Launch pure-Rust XFlare (`xflare-serve`) for Inkling-2-Small (594B/17B, mixed L0-39 NVFP4 + L40-47 MXFP8,
# 23-layer ViT Vision + 5-layer DSpark MTP + Recall v3 + Scheme A+B + 4x9100 PRO io_uring Cold Tail).
#
# Environment variables (set by deploy/xflare_console_models.py or caller):
#   PORT                     Listening port (default 18087, matching XTier inkling2 & :8000 Usage Proxy)
#   XFLARE_SERVED_MODEL      Served OpenAI model name (default Inkling-2-Small)
#   XFLARE_CORE              Path to exported SM120 TP1 Ignition Core directory
#   XFLARE_POOL              Path to 4x9100 PRO striped XFW v2 pool manifest.json
#   XFLARE_SEED_PROFILE      Path to 48-layer hot/cold-tail profile JSON
#   XFLARE_HOT_SLOTS         GPU-resident hot slots/layer in the Core (default 48)
#   XFLARE_COLD_TAIL_PCT     Percentage of coldest experts per layer left on 4x9100 PRO NVMe (default 2.08 = 8/384)
#   XFLARE_VRAM_EXCLUSIVE    1 = exclude GPU-hot experts from Host RAM with bidirectional D2H/H2D swap (default 1)
#   XFLARE_LANES_PER_NODE    CPU worker threads per NUMA node (default 8 = 64 physical cores)
#   XFLARE_PRESTASH_K        L3 attention-window pre-stash experts/layer (default 6)
#   XFLARE_DYN_SWAPS         DynamicHotSwapper v2 async DMA swaps/step (default 8)
#   XFLARE_ADAPTIVE_ALPHA    Optional Helios DSpark adaptive verification alpha (empty = Helios default 1.0)
#   XFLARE_HOST_KV_GIB       Helios native DDR5 Host-RAM secondary KV offload pool in GiB (default 8, <= 8 GiB Red Line 5)
#   XFLARE_ENV_ROOT          Toolchain/runtime root on nvme1 (default /data/fast/nvme1/xflare-env)

set -euo pipefail

ENV_ROOT="${XFLARE_ENV_ROOT:-${XFLARE_ENV:-/data/fast/nvme1/xflare-env}}"
PORT="${PORT:-18087}"
SERVED="${XFLARE_SERVED_MODEL:-Inkling-2-Small}"
CORE="${XFLARE_CORE:-${ENV_ROOT}/cores/inkling2-s32-lm67k-vl-dspark}"
POOL="${XFLARE_POOL:-/data/fast/cold1/xflare-pools/Inkling-2-Small/manifest.json}"
SEED="${XFLARE_SEED_PROFILE:-/data/fast/cold1/models/Inkling-2-Small/xtier-seed.json}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-32}"
COLD_TAIL_PCT="${XFLARE_COLD_TAIL_PCT:-1.04}"
VRAM_EXCL="${XFLARE_VRAM_EXCLUSIVE:-1}"
LANES="${XFLARE_LANES_PER_NODE:-12}"
PRESTASH_K="${XFLARE_PRESTASH_K:-4}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-16}"
SPEC_FIXED_WIDTH="${XFLARE_SPEC_FIXED_WIDTH:-0}"
ADAPTIVE_ALPHA="${XFLARE_ADAPTIVE_ALPHA:-0.55}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-6}"
ENGRAM_STORAGE="${XFLARE_ENGRAM_STORAGE:-auto}"
API_KEY_FILE="${XFLARE_API_KEY_FILE:-}"
NUMA_NODES="${XFLARE_NUMA_NODES:-}"
if [[ -n "${XFLARE_HOST_NUMA_MASK:-}" ]]; then
  export XFLARE_HOST_NUMA_MASK
elif [[ -z "${NUMA_NODES}" ]]; then
  HOST_NUMA_NODES="$(find /sys/devices/system/node -maxdepth 1 -type d -name 'node[0-9]*' 2>/dev/null | wc -l | tr -d ' ')"
  if [[ "${HOST_NUMA_NODES:-0}" -ge 8 ]]; then
    export XFLARE_HOST_NUMA_MASK="0xEE"
  fi
fi

BIN="${ENV_ROOT}/target/release/xflare-serve"
if [[ ! -x "${BIN}" ]]; then
  echo "[xflare] FATAL: xflare-serve binary not found at ${BIN}" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare] FATAL: XFlare Inkling Core directory not found at ${CORE}" >&2
  exit 1
fi

# Prevent multi-hundred-GB core dumps on fatal signals (SIGKILL-safe THP cleanup)
ulimit -c 0 || true

if [[ "${XFLARE_SKIP_STORAGE_CHECK:-0}" != "1" && "${POOL}" == /data/fast/* ]]; then
  for i in 1 2 3 4; do
    if ! mountpoint -q "/data/fast/cold${i}"; then
      echo "[xflare] FATAL: 9100 PRO /data/fast/cold${i} not mounted" >&2
      exit 1
    fi
  done
fi

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

# Drop stale page cache best-effort so MADV_HUGEPAGE + MADV_POPULATE_WRITE hits ~100% 2 MiB THP
if sudo -n true 2>/dev/null; then
  sudo -n sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

EXTRA_ARGS=()
if [[ -f "${SEED}" ]]; then
  EXTRA_ARGS+=(--seed-profile "${SEED}")
fi
if [[ "${VRAM_EXCL}" == "1" ]]; then
  EXTRA_ARGS+=(--vram-exclusive)
fi
if [[ "${COLD_TAIL_PCT}" != "0" && "${COLD_TAIL_PCT}" != "0.0" ]]; then
  EXTRA_ARGS+=(--cold-tail-pct "${COLD_TAIL_PCT}")
fi
if [[ "${HOST_KV_GIB}" != "0" ]]; then
  EXTRA_ARGS+=(--host-kv-gib "${HOST_KV_GIB}")
fi
if [[ -n "${SPEC_FIXED_WIDTH}" && "${SPEC_FIXED_WIDTH}" != "0" ]]; then
  EXTRA_ARGS+=(--spec-fixed-width "${SPEC_FIXED_WIDTH}")
fi
if [[ -n "${ADAPTIVE_ALPHA}" ]]; then
  EXTRA_ARGS+=(--adaptive-alpha "${ADAPTIVE_ALPHA}")
fi
if [[ "${ENGRAM_STORAGE}" != "auto" ]]; then
  EXTRA_ARGS+=(--engram-storage "${ENGRAM_STORAGE}")
fi
if [[ -n "${API_KEY_FILE}" ]]; then
  EXTRA_ARGS+=(--api-key-file "${API_KEY_FILE}")
fi
if [[ -n "${NUMA_NODES}" ]]; then
  EXTRA_ARGS+=(--numa-nodes "${NUMA_NODES}")
fi

echo "[xflare] Starting pure-Rust xflare-serve for Inkling-2-Small on 127.0.0.1:${PORT} (core=${CORE}, S=${HOT_SLOTS}, vram_excl=${VRAM_EXCL}, cold_tail=${COLD_TAIL_PCT}%, lanes=${LANES}/node, prestash_k=${PRESTASH_K}, dyn_swaps=${DYN_SWAPS}, spec_width=${SPEC_FIXED_WIDTH:-adaptive}, alpha=${ADAPTIVE_ALPHA:-auto(1.0)}, host_kv=${HOST_KV_GIB} GiB)"
exec "${BIN}" \
  --core "${CORE}" \
  --pool "${POOL}" \
  --bind "127.0.0.1:${PORT}" \
  --served-model-name "${SERVED}" \
  --lanes-per-node "${LANES}" \
  --hot-slots "${HOT_SLOTS}" \
  --prestash-k "${PRESTASH_K}" \
  --dyn-swaps "${DYN_SWAPS}" \
  --engram-cache-gib 0 \
  --no-nta \
  --console-telemetry \
  "${EXTRA_ARGS[@]}"
