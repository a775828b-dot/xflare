#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0
#
# Launch pure-Rust XFlare (`xflare-serve`) for GLM-5.3 (`glm_moe_dsa`, 79 layers / 256 experts,
# 78 target layers + Layer 78 NextN MTP). Supports both 72 GB SM120 Native-NVFP4 (`c=1`, 512K+
# NVFP4 KV, 8-NUMA XFW2 pool) and 96 GB SM120 MXFP4 (`c=2`, 549K FP8 KV, 4-shard XFW1 pool).
#
# Environment variables:
#   PORT                      Listening port (default 30000; WebUI console uses 18087)
#   XFLARE_SERVED_MODEL       Served OpenAI model name (default GLM-5.3)
#   XFLARE_CORE               Exported SM120 TP1 Ignition Core directory
#   XFLARE_POOL               XFW1/XFW2 pool manifest.json
#   XFLARE_SEED_PROFILE       Optional 79-layer hot/cold-tail seed profile JSON
#   XFLARE_HOT_SLOTS          GPU-resident hot slots/layer (default 20)
#   XFLARE_LANES_PER_NODE     CPU worker threads per NUMA node (default 16)
#   XFLARE_PRESTASH_K         L3 attention-window pre-stash experts/layer (default 6)
#   XFLARE_DYN_SWAPS          DynamicHotSwapper v2 async swaps/step (default 8)
#   XFLARE_VRAM_EXCLUSIVE     1 = enable Scheme A --vram-exclusive (default 1)
#   XFLARE_COLD_TAIL_PCT      Optional NVMe cold-tail percentage (default 5.0 when HOST_KV>0, else 0)
#   XFLARE_HOST_KV_GIB        Optional Helios Host-RAM L2 KV offload pool in GiB (default 12)
#   XFLARE_DECODE_MISS_GPU    Optional ABI v10.1 Decode Miss-GPU max steal (default 0; opt-in 1..2)
#   XFLARE_MTP_DRAFT_TOKENS   Optional --mtp-draft-tokens override (empty = Core adaptive MTP)
#   XFLARE_SWAP_DOORKEEPER    1 = enable W-TinyLFU Doorkeeper anti-thrash filter
#   XFLARE_SWAP_MIN_STRIKES   Minimum hot-miss strikes before promotion (recommended 2)
#   XFLARE_SWAP_RATIO         Promotion score ratio threshold (recommended 1.5)
#   XFLARE_SWAP_DECAY         Exponential decay factor (recommended 0.97)
#   XFLARE_SWAP_COOLDOWN      Per-slot swap cooldown in steps (recommended 12)
#   XFLARE_SWAP_SUBLINEAR     1 = sublinear promotion scoring
#   XFLARE_BIN                xflare-serve binary (default ${XFLARE_ENV_ROOT}/target/release/xflare-serve)
#   XFLARE_ENV_ROOT           Toolchain/runtime root (default /opt/llm/xflare-env)
#   XFLARE_CONSOLE_TELEMETRY  1 = add --console-telemetry for the WebUI launchpad
#   XFLARE_NO_WARMUP          1 = skip boot warmup (default 0; set 1 to skip)
#   XFLARE_DROP_CACHES        1 = best-effort sudo drop_caches=3 for 100% 2 MiB THP (default 0)
#
# All defaults follow the ${XFLARE_ENV_ROOT} layout (target/release/, cores/, pools/);
# set XFLARE_BIN / XFLARE_CORE / XFLARE_POOL when the binary, Core, or pool live
# elsewhere (docs/glm53-deployment.md has worked examples for both 72 GB and 96 GB GPUs).

set -euo pipefail

ENV_ROOT="${XFLARE_ENV_ROOT:-/opt/llm/xflare-env}"
BIN="${XFLARE_BIN:-${ENV_ROOT}/target/release/xflare-serve}"
PORT="${PORT:-30000}"
SERVED="${XFLARE_SERVED_MODEL:-GLM-5.3}"
CORE="${XFLARE_CORE:-${ENV_ROOT}/cores/glm53-uncensored-512k-native-nvfp4-s20-v5-64k-c1}"
POOL="${XFLARE_POOL:-${ENV_ROOT}/pools/GLM-5.3-NVFP4/manifest.json}"
SEED="${XFLARE_SEED_PROFILE:-}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-20}"
LANES="${XFLARE_LANES_PER_NODE:-16}"
PRESTASH_K="${XFLARE_PRESTASH_K:-6}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-8}"
VRAM_EXCL="${XFLARE_VRAM_EXCLUSIVE:-1}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-12}"
if [[ -z "${XFLARE_COLD_TAIL_PCT:+x}" ]]; then
  if [[ "${HOST_KV_GIB}" != "0" && -n "${HOST_KV_GIB}" ]]; then
    COLD_TAIL_PCT="5.0"
  else
    COLD_TAIL_PCT="0"
  fi
else
  COLD_TAIL_PCT="${XFLARE_COLD_TAIL_PCT}"
fi
if [[ "${XFLARE_ALLOW_LOW_COLD_TAIL:-0}" != "1" ]]; then
  if awk -v hkv="${HOST_KV_GIB:-0}" -v ct="${COLD_TAIL_PCT:-}" 'BEGIN { exit !((hkv + 0.0) > 8.0 && (ct == "" || (ct + 0.0) < 5.0)) }'; then
    echo "[xflare] FATAL (Redline #5): XFLARE_HOST_KV_GIB=${HOST_KV_GIB} (> 8 GiB) requires XFLARE_COLD_TAIL_PCT >= 5.0 (got '${COLD_TAIL_PCT}') to prevent Host-RAM OOM/swap; set XFLARE_ALLOW_LOW_COLD_TAIL=1 to override." >&2
    exit 1
  fi
fi
DRAFT_TOKENS="${XFLARE_MTP_DRAFT_TOKENS:-}"

if [[ ! -x "${BIN}" ]]; then
  echo "[xflare] FATAL: xflare-serve binary not found at ${BIN}" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare] FATAL: GLM-5.3 Core directory not found at ${CORE}" >&2
  exit 1
fi
if [[ ! -f "${POOL}" ]]; then
  echo "[xflare] FATAL: XFW pool manifest not found at ${POOL}" >&2
  exit 1
fi

# Prevent multi-hundred-GB core dumps on fatal signals (SIGKILL-safe THP cleanup).
ulimit -c 0 || true

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

if [[ "${XFLARE_DROP_CACHES:-0}" == "1" ]] && sudo -n true 2>/dev/null; then
  sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null || true
fi

EXTRA_ARGS=()
if [[ -n "${SEED}" && -f "${SEED}" ]]; then
  EXTRA_ARGS+=(--seed-profile "${SEED}")
fi
if [[ "${VRAM_EXCL}" == "1" ]]; then
  EXTRA_ARGS+=(--vram-exclusive)
fi
if [[ -n "${COLD_TAIL_PCT}" ]]; then
  EXTRA_ARGS+=(--cold-tail-pct "${COLD_TAIL_PCT}")
fi
if [[ -n "${HOST_KV_GIB}" && "${HOST_KV_GIB}" != "0" ]]; then
  EXTRA_ARGS+=(--host-kv-gib "${HOST_KV_GIB}")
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

echo "[xflare] Starting GLM-5.3 on 127.0.0.1:${PORT} (core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}/node, prestash_k=${PRESTASH_K}, dyn_swaps=${DYN_SWAPS}, vram_excl=${VRAM_EXCL}, host_kv=${HOST_KV_GIB}GiB, cold_tail=${COLD_TAIL_PCT}%, miss_gpu=${XFLARE_DECODE_MISS_GPU:-0}, mtp=${DRAFT_TOKENS:-adaptive})"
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
  "${EXTRA_ARGS[@]}"
