#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
# SPDX-License-Identifier: Apache-2.0
#
# One-click Track 2/3 production Core export for DeepSeek-V4.1-Flash-1214 (v0.11.0):
#   - Uses 4x 9100 PRO balanced layout keeping cold1..4 spread <= 5% and 0 writes to Optane p5800x{1,2}:
#       * cold1: shared compiled kernel-cache
#       * cold4: --export-dir + --core-cache-dir + --staging-dir (same-FS hardlink => single copy, no 2x bloat!)
#   - Upgrades --stage-min-tokens 8192 + T3-3 SM120-tuned MXFP4 plan:
#       * T <= 2048: pure 112-thread BatchPrefillDma (zero Stage-Ring repack contention; 1.12x @ T=64, 1.04x @ T=128)
#       * T == 4096: Selective Top-K k_gpu=2 (64 heavy experts, min_me>=28) || BatchPrefillDma (2.18x vs v0.10.0)
#       * T >= 8192: Layer-Major Stage-DMA (>= 11,494 tok/s on c=1 64K)
#   - Strictly preserves all v0.10.0 production features (S=61, 1M context, c=4, DSpark d=7 NVFP4, VL, Recall v3).
#   - NEVER touches existing /data/fast/nvme1/xflare-env/cores/v0100-* production Cores.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENV_ROOT="${XFLARE_ENV_ROOT:-/data/fast/nvme1/xflare-env}"

MODEL_DIR="${XFLARE_DS41_MODEL:-/data/fast/cold1/models/DeepSeek-V4.1-Flash-1214}"
OVERLAY="${XFLARE_DS41_OVERLAY:-${ENV_ROOT}/ds41-1214-uncensored-wo-b-overlay.safetensors}"
HOT_PROFILE="${XFLARE_DS41_HOT_PROFILE:-${ENV_ROOT}/xflare-seed-1214-40l.json}"

CORE_NAME="${XFLARE_CORE_NAME:-v0110-ds41-1214u-s61-1m-gb32-lm2k-bp8k-1536-d7-nvfp4-vl}"
# Default same-FS hardlink workspace on /data/fast/ds41 (keeps 4x 9100 PRO locked at 46%/46%/46%/46% <= 50% redline!)
EXPORT_TMP_ROOT="${XFLARE_EXPORT_TMP_ROOT:-/data/fast/ds41/xflare-v011-export-tmp}"
EXPORT_DIR="${XFLARE_EXPORT_DIR:-${EXPORT_TMP_ROOT}/${CORE_NAME}}"
CORE_CACHE_DIR="${XFLARE_CORE_CACHE_DIR:-${EXPORT_TMP_ROOT}/core-cache}"
STAGING_DIR="${XFLARE_STAGING_DIR:-${EXPORT_TMP_ROOT}/staging}"
KERNEL_CACHE_DIR="${XFLARE_KERNEL_CACHE_DIR:-/data/fast/cold1/xflare-build-cache/kernel-cache}"
REPORT_OUT="${XFLARE_REPORT_OUT:-${REPO_ROOT}/bench/results/v0110-ds41-export-report.json}"

# Pre-flight 1: Verify DeepSeek-V4.1-Flash-1214 source checkpoint is online
if [[ ! -r "${MODEL_DIR}/config.json" ]]; then
  cat >&2 <<EOF
[export-v0110-ds41] FATAL: Model checkpoint is not readable at:
  ${MODEL_DIR}/config.json
On .23, /data/fast/cold1/models/DeepSeek-V4.1-Flash-1214 symlinks to the /data/fast/ds41 M.2 drive.
Please re-attach / mount /data/fast/ds41 (or override XFLARE_DS41_MODEL) and re-run this script.
EOF
  exit 1
fi

if [[ ! -r "${OVERLAY}" ]]; then
  echo "[export-v0110-ds41] FATAL: weight overlay missing: ${OVERLAY}" >&2
  exit 1
fi
if [[ ! -r "${HOT_PROFILE}" ]]; then
  echo "[export-v0110-ds41] FATAL: hot profile missing: ${HOT_PROFILE}" >&2
  exit 1
fi

# Pre-flight 2: Redline #4 findmnt guard (refuse root '/', refuse Optane p5800x{1,2}, require cold1 & cold4 mounted)
for mp in /data/fast/cold1 /data/fast/cold4; do
  if ! mountpoint -q "${mp}"; then
    echo "[export-v0110-ds41] FATAL: required 9100 PRO mount not active: ${mp}" >&2
    exit 1
  fi
done

check_safe_path() {
  local label="$1"
  local path="$2"
  local probe="${path}"
  while [[ ! -e "${probe}" && "${probe}" != "/" ]]; do
    probe="$(dirname "${probe}")"
  done
  local target
  target="$(findmnt -n -o TARGET --target "${probe}" 2>/dev/null || echo "/")"
  case "${target}" in
    /|/data/fast/p5800x1|/data/fast/p5800x2)
      echo "[export-v0110-ds41] FATAL (Redline #4): ${label}='${path}' resolves to forbidden mount '${target}'!" >&2
      exit 1
      ;;
  esac
  if [[ "${path}" == *"v0100-"* ]]; then
    echo "[export-v0110-ds41] FATAL: refusing to overwrite v0100 production Core path '${path}'" >&2
    exit 1
  fi
}

check_safe_path "EXPORT_DIR" "${EXPORT_DIR}"
check_safe_path "CORE_CACHE_DIR" "${CORE_CACHE_DIR}"
check_safe_path "STAGING_DIR" "${STAGING_DIR}"
check_safe_path "KERNEL_CACHE_DIR" "${KERNEL_CACHE_DIR}"

# Pre-flight 3: Confirm GPU is idle before export
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d ' ')"
  if [[ -n "${GPU_USED}" && "${GPU_USED}" -gt 2048 ]]; then
    echo "[export-v0110-ds41] FATAL: GPU 0 has ${GPU_USED} MiB in use; stop xflare-serve before exporting." >&2
    exit 1
  fi
fi

if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

mkdir -p "$(dirname "${EXPORT_DIR}")" "${CORE_CACHE_DIR}" "${STAGING_DIR}" "${KERNEL_CACHE_DIR}" "$(dirname "${REPORT_OUT}")"
unset PYTORCH_CUDA_ALLOC_CONF
export PYTHONUNBUFFERED=1
export XFLARE_STAGE_SPLIT_PROFILE="${XFLARE_STAGE_SPLIT_PROFILE:-adaptive_topk}"

echo "[export-v0110-ds41] Starting v0.11.0 DS4.1-1214 Core export -> ${EXPORT_DIR}"
echo "[export-v0110-ds41]   core-cache=${CORE_CACHE_DIR} (same-FS hardlink) | staging=${STAGING_DIR} | kernel-cache=${KERNEL_CACHE_DIR}"

exec python3 "${REPO_ROOT}/tools/t06a_sm120_tp1_spike.py" \
  --mode full \
  --model "${MODEL_DIR}" \
  --weight-overlay "${OVERLAY}" \
  --hot-slots 61 \
  --hot-profile "${HOT_PROFILE}" \
  --host-mode mailbox \
  --context 1048576 \
  --prefill-chunk 65536 \
  --max-active 4 \
  --dspark \
  --draft-tokens 7 \
  --graph-budget 32 \
  --draft-head-quant nvfp4 \
  --markov-head-quant nvfp4 \
  --mla-compute-mode bf16 \
  --stage-prefill \
  --stage-tile-experts 32 \
  --stage-min-tokens 8192 \
  --stage-ring-bufs 2 \
  --lm-sub-chunk 2048 \
  --layer-major-prefill \
  --extra-mid-buckets 1536 \
  --mtp-only \
  --dynamic-hot-swap \
  --context-recall \
  --recall-tier auto \
  --vision \
  --image-concurrency 2 \
  --snapshot-budget-mib 384 \
  --reserve-mib 512 \
  --headroom-mib 512 \
  --autotune-effort default \
  --served-name DeepSeek-V4.1-Flash-1214 \
  --export-dir "${EXPORT_DIR}" \
  --core-cache-dir "${CORE_CACHE_DIR}" \
  --staging-dir "${STAGING_DIR}" \
  --kernel-cache-dir "${KERNEL_CACHE_DIR}" \
  --report-out "${REPORT_OUT}"
