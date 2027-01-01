#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
# SPDX-License-Identifier: Apache-2.0
#
# XFlare DS4.1-1214 Symmetric TP2 Launcher (2x 72GB RTX PRO 5000 / Blackwell SM120)
# Compatible with BOTH single-socket 384 GiB hosts (.23: 2x PRO 5000 + 2x P5800X + 4x 9100 PRO)
# and dual-socket large-RAM hosts (set DEVICES=0,4 and ENGRAM_STORAGE=ram on >=768 GiB dual-socket hosts).
#
# Key Track 3 safety & performance guarantees:
#   1. DEVICES defaults to 0,1 (single-socket 2x PRO 5000); override DEVICES=0,4 on dual-socket 8-GPU hosts
#      to place each GPU on a separate CPU socket for 2x PCIe 5.0 + dual-socket DDR5 bandwidth.
#   2. LANES defaults to 14/node (matching 8-NUMA EPYC 64C/128T -> 112 threads; safe on 4/8-NUMA hosts).
#   3. STAGE_SLABS defaults to `auto`, letting xflare-cpu's symmetric `(MemAvailable - 18 GiB) / tp_world`
#      budget cap pinned RAM per rank without OOM on 384 GiB hosts (override with numeric value on 1TB+ hosts).
#   4. ENGRAM_STORAGE defaults to `optane` (binds P5800X shards + 16 GiB RAM cache + 4 io_uring workers +
#      XFLARE_ENGRAM_PIN_BASE=auto) to prevent 203 GiB RAM Engram from OOMing 384 GiB hosts; set
#      ENGRAM_STORAGE=ram explicitly on >=768 GiB hosts.
#   5. XFLARE_PUB_KEY is optional (only passed when set); scheduler overrides pass through cleanly
#      (unified G0 default: XFLARE_SCHED_DECODE_AGE_PRICE=0.02, XFLARE_SCHED_TTFT_TARGET_MS=200.0,
#      XFLARE_SCHED_TTFT_DECODE_INTERLEAVE=2).
set -euo pipefail

ulimit -Sn 65536 2>/dev/null || true
ulimit -c 0 || true

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_ROOT="${XFLARE_ENV_ROOT:-/data/fast/nvme1/xflare-env}"
if [[ -f "${ENV_ROOT}/env.sh" ]]; then
  # shellcheck disable=SC1090
  source "${ENV_ROOT}/env.sh"
fi

if [[ -n "${XFLARE_BIN:-}" ]]; then
  BIN="${XFLARE_BIN}"
elif [[ -x "${ENV_ROOT}/target/release/xflare-serve" ]]; then
  BIN="${ENV_ROOT}/target/release/xflare-serve"
else
  BIN="xflare-serve"
fi

CORE="${XFLARE_TP2_CORE:-${XFLARE_CORE:-}}"
if [[ -z "${CORE}" ]]; then
  echo "[xflare-ds41-tp2] FATAL: Set XFLARE_TP2_CORE (or XFLARE_CORE) to an exported DS4.1 TP2 Ignition Core directory" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare-ds41-tp2] FATAL: Core directory not found: ${CORE}" >&2
  exit 1
fi

if [[ -n "${XFLARE_POOL:-}" ]]; then
  POOL="${XFLARE_POOL}"
elif [[ -f "/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1214-s2b/manifest.json" ]]; then
  POOL="/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1214-s2b/manifest.json"
else
  POOL="${ENV_ROOT}/pools/DeepSeek-V4.1-Flash-1214/manifest.json"
fi
if [[ ! -f "${POOL}" ]]; then
  echo "[xflare-ds41-tp2] FATAL: XFW pool manifest not found: ${POOL}" >&2
  exit 1
fi

PUB_KEY="${XFLARE_PUB_KEY:-}"
DEVICES="${DEVICES:-0,1}"
BIND="${BIND:-127.0.0.1:30001}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-${HOT_SLOTS:-129}}"
LANES="${XFLARE_LANES_PER_NODE:-${LANES:-14}}"
PRESTASH_K="${XFLARE_PRESTASH_K:-${PRESTASH_K:-6}}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-${DYN_SWAPS:-8}}"
STAGE_SLABS="${XFLARE_STAGE_SLABS:-${STAGE_SLABS:-auto}}"
HOST_KV_GIB="${XFLARE_HOST_KV_GIB:-${HOST_KV_GIB:-16}}"
ENGRAM_STORAGE="${ENGRAM_STORAGE:-optane}"
ENGRAM_CACHE_GIB="${XFLARE_ENGRAM_CACHE_GIB:-${ENGRAM_CACHE_GIB:-16}}"
ENGRAM_WORKERS="${XFLARE_ENGRAM_WORKERS:-${ENGRAM_WORKERS:-4}}"
ENGRAM_SHARD0="${XFLARE_ENGRAM_SHARD0:-/data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors}"
ENGRAM_SHARD1="${XFLARE_ENGRAM_SHARD1:-/data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors}"
GPU_RESERVE_GIB="${XFLARE_GPU_RESERVE_GIB:-${GPU_RESERVE_GIB:-1.0}}"
SCHEDULER_POLICY="${XFLARE_SCHEDULER_POLICY:-balanced}"
SEED="${XFLARE_SEED_PROFILE:-${ENV_ROOT}/xflare-seed-1214-40l.json}"
SERVED_MODEL_NAME="${XFLARE_SERVED_MODEL:-${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214}}"

export XFLARE_SWAP_DOORKEEPER="${XFLARE_SWAP_DOORKEEPER:-${SWAP_DOORKEEPER:-1}}"
export XFLARE_SWAP_BURST_RESET_LFU="${XFLARE_SWAP_BURST_RESET_LFU:-${SWAP_BURST_RESET_LFU:-1}}"
export XFLARE_ENGRAM_PIN_BASE="${XFLARE_ENGRAM_PIN_BASE:-auto}"

# Only export XFLARE_STAGE_SLABS when caller explicitly requests a numeric slab count;
# `auto` uses xflare-cpu's symmetric `(MemAvailable - 18 GiB) / tp_world` guard.
if [[ "${STAGE_SLABS}" =~ ^[0-9]+$ ]]; then
  export XFLARE_STAGE_SLABS="${STAGE_SLABS}"
else
  unset XFLARE_STAGE_SLABS 2>/dev/null || true
fi

# Optional scheduler override passthrough (unified G0 default: age=0.02, ttft_ms=200.0, ilv=2)
[[ -n "${XFLARE_SCHED_DECODE_AGE_PRICE:-}" ]] && export XFLARE_SCHED_DECODE_AGE_PRICE
[[ -n "${XFLARE_SCHED_TTFT_TARGET_MS:-}" ]] && export XFLARE_SCHED_TTFT_TARGET_MS
[[ -n "${XFLARE_SCHED_TTFT_DECODE_INTERLEAVE:-}" ]] && export XFLARE_SCHED_TTFT_DECODE_INTERLEAVE
[[ -n "${XFLARE_SCHED_TTFT_MAX_CHUNK:-}" ]] && export XFLARE_SCHED_TTFT_MAX_CHUNK
[[ -n "${XFLARE_SCHED_TTFT_ORDER:-}" ]] && export XFLARE_SCHED_TTFT_ORDER
[[ -n "${XFLARE_ESTIMATE_TTL_MS:-}" ]] && export XFLARE_ESTIMATE_TTL_MS

EXTRA_ARGS=()
if [[ -n "${PUB_KEY}" ]]; then
  EXTRA_ARGS+=(--publisher-keys "${PUB_KEY}")
fi
if [[ -n "${SEED}" && -f "${SEED}" ]]; then
  EXTRA_ARGS+=(--seed-profile "${SEED}")
fi

if [[ "${ENGRAM_STORAGE}" == "ram" ]]; then
  EXTRA_ARGS+=(--engram-storage ram)
else
  if [[ -x "${SCRIPT_DIR}/bind-engram-optane.sh" ]]; then
    if [[ -f "${ENGRAM_SHARD0}" && -f "${ENGRAM_SHARD1}" ]]; then
      "${SCRIPT_DIR}/bind-engram-optane.sh" --ensure-hf "${CORE}" "${ENGRAM_SHARD0}" "${ENGRAM_SHARD1}"
    else
      "${SCRIPT_DIR}/bind-engram-optane.sh" --ensure "${CORE}" || true
    fi
  fi
  EXTRA_ARGS+=(--engram-cache-gib "${ENGRAM_CACHE_GIB}" --engram-workers "${ENGRAM_WORKERS}")
fi

if [[ "${HOST_KV_GIB}" != "0" && -n "${HOST_KV_GIB}" ]]; then
  EXTRA_ARGS+=(--host-kv-gib "${HOST_KV_GIB}" --kv-compression "${XFLARE_KV_COMPRESSION:-cpu}" --prefix-cache-bg-batch-mib "${XFLARE_PREFIX_BG_MIB:-16}")
else
  EXTRA_ARGS+=(--host-kv-gib 0)
fi

if [[ "${XFLARE_CONSOLE_TELEMETRY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--console-telemetry)
fi
if [[ "${XFLARE_NO_WARMUP:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--no-warmup)
fi

echo "[xflare-ds41-tp2] Launching DS4.1-1214 TP2 (v0.11.0) on ${BIND} (devices=${DEVICES}, core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}/node, slabs=${STAGE_SLABS}, engram=${ENGRAM_STORAGE}/${ENGRAM_CACHE_GIB}G/${ENGRAM_WORKERS}w, host_kv=${HOST_KV_GIB}G, policy=${SCHEDULER_POLICY})"
exec "${BIN}" \
  --core "${CORE}" \
  --pool "${POOL}" \
  --devices "${DEVICES}" \
  --max-concurrency "${MAX_CONCURRENCY}" \
  --bind "${BIND}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --lanes-per-node "${LANES}" \
  --hot-slots "${HOT_SLOTS}" \
  --prestash-k "${PRESTASH_K}" \
  --dyn-swaps "${DYN_SWAPS}" \
  --scheduler-policy "${SCHEDULER_POLICY}" \
  --gpu-reserve-gib "${GPU_RESERVE_GIB}" \
  --no-nta \
  "${EXTRA_ARGS[@]}"
