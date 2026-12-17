#!/usr/bin/env bash
# XFlare DS4.1-1214 TP2 Ultra (2x 72GB GPUs + dual-CPU DDR5, ring8 0-DMA norm_b + full pinned slab cache)
# - S=129 GPU-hot experts/layer (255 cold + 1 swap spare = exact 8 x 32 full tiles/layer)
# - XFLARE_STAGE_RING_BUFS=8 (exported core): all 8 cold tiles stay resident across norm_a -> norm_b (0-DMA reuse, -50% PCIe prefill traffic)
# - XFLARE_STAGE_SLABS=192: 100% covers all 160 encoder cold tiles (20L x 8 tiles), 0.0 ms repack on steady-state chunks
# - Dual-CPU PCIe placement (e.g. --devices 0,4 on 2-socket hosts) for 2x PCIe 5.0 + full dual-socket DDR5 bandwidth
set -euo pipefail

ulimit -Sn 65536 2>/dev/null || true

XFLARE_BIN="${XFLARE_BIN:-xflare-serve}"
CORE="${XFLARE_TP2_CORE:?Set XFLARE_TP2_CORE to the exported ds41-1214-tp2-s129-c4-12k-ring8-vl core directory}"
PUB_KEY="${XFLARE_PUB_KEY:?Set XFLARE_PUB_KEY to development-publisher.json}"
POOL="${XFLARE_POOL:?Set XFLARE_POOL to ds41-1214-2n/manifest.json}"
DEVICES="${DEVICES:-0,4}"
BIND="${BIND:-127.0.0.1:30001}"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-4}"
HOT_SLOTS="${HOT_SLOTS:-129}"
LANES="${LANES:-96}"
PRESTASH_K="${PRESTASH_K:-6}"
DYN_SWAPS="${DYN_SWAPS:-8}"
STAGE_SLABS="${STAGE_SLABS:-192}"
HOST_KV_GIB="${HOST_KV_GIB:-0}"
ENGRAM_STORAGE="${ENGRAM_STORAGE:-ram}"
GPU_RESERVE_GIB="${GPU_RESERVE_GIB:-1.0}"
SWAP_DOORKEEPER="${SWAP_DOORKEEPER:-0}"
SWAP_BURST_RESET_LFU="${SWAP_BURST_RESET_LFU:-1}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-DeepSeek-V4.1-Flash-1214}"

export XFLARE_STAGE_SLABS="${STAGE_SLABS}"
export XFLARE_SWAP_DOORKEEPER="${SWAP_DOORKEEPER}"
export XFLARE_SWAP_BURST_RESET_LFU="${SWAP_BURST_RESET_LFU}"

EXTRA_ARGS=()
if [ "${ENGRAM_STORAGE}" = "ram" ]; then
  EXTRA_ARGS+=(--engram-storage ram)
else
  EXTRA_ARGS+=(--engram-cache-gib "${ENGRAM_CACHE_GIB:-16}")
fi
if [ "${HOST_KV_GIB}" != "0" ]; then
  EXTRA_ARGS+=(--host-kv-gib "${HOST_KV_GIB}" --kv-compression cpu --prefix-cache-bg-batch-mib 16)
else
  EXTRA_ARGS+=(--host-kv-gib 0)
fi

exec "${XFLARE_BIN}" \
  --core "${CORE}" \
  --publisher-keys "${PUB_KEY}" \
  --pool "${POOL}" \
  --devices "${DEVICES}" \
  --max-concurrency "${MAX_CONCURRENCY}" \
  --bind "${BIND}" \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --lanes-per-node "${LANES}" \
  --hot-slots "${HOT_SLOTS}" \
  --prestash-k "${PRESTASH_K}" \
  --dyn-swaps "${DYN_SWAPS}" \
  --scheduler-policy balanced \
  --gpu-reserve-gib "${GPU_RESERVE_GIB}" \
  --no-nta \
  "${EXTRA_ARGS[@]}"
