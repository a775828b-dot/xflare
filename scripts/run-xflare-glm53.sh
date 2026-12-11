#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 alin899992
# SPDX-License-Identifier: Apache-2.0
#
# Launch pure-Rust XFlare (`xflare-serve`) for GLM-5.3 (`glm_moe_dsa`, 79 layers / 256 experts,
# 78 target layers + Layer 78 NextN MTP, 4-shard XFW1 pool).  Requires a 96 GB SM120 GPU.
#
# Environment variables:
#   PORT                      Listening port (default 30000)
#   XFLARE_SERVED_MODEL       Served OpenAI model name (default GLM-5.3)
#   XFLARE_CORE               Exported SM120 TP1 Ignition Core directory
#   XFLARE_POOL               4-shard XFW1 pool manifest.json
#   XFLARE_HOT_SLOTS          GPU-resident hot slots/layer (default 24)
#   XFLARE_LANES_PER_NODE     CPU worker threads per NUMA node (physical cores / NUMA nodes)
#   XFLARE_MTP_DRAFT_TOKENS   MTP draft tokens (default 3)
#   XFLARE_DYN_SWAPS          DynamicHotSwapper v2 async swaps/step (default 2)
#   XFLARE_BIN                xflare-serve binary (default ${XFLARE_ENV_ROOT}/target/release/xflare-serve)
#   XFLARE_ENV_ROOT           Toolchain/runtime root (default /opt/llm/xflare-env)
#   XFLARE_CONSOLE_TELEMETRY  1 = add --console-telemetry for the WebUI launchpad
#   XFLARE_NO_WARMUP          1 = skip boot warmup (default 1, as in the deployment guide)
#
# All defaults follow the ${XFLARE_ENV_ROOT} layout (target/release/, cores/, pools/);
# set XFLARE_BIN / XFLARE_CORE / XFLARE_POOL when the binary, Core, or pool live
# elsewhere (docs/glm53-deployment.md has a worked example).

set -euo pipefail

ENV_ROOT="${XFLARE_ENV_ROOT:-/opt/llm/xflare-env}"
BIN="${XFLARE_BIN:-${ENV_ROOT}/target/release/xflare-serve}"
PORT="${PORT:-30000}"
SERVED="${XFLARE_SERVED_MODEL:-GLM-5.3}"
CORE="${XFLARE_CORE:-${ENV_ROOT}/cores/glm-dsa-mtp}"
POOL="${XFLARE_POOL:-${ENV_ROOT}/pools/GLM-5.3-NVFP4/manifest.json}"
HOT_SLOTS="${XFLARE_HOT_SLOTS:-24}"
LANES="${XFLARE_LANES_PER_NODE:-16}"
DRAFT_TOKENS="${XFLARE_MTP_DRAFT_TOKENS:-3}"
DYN_SWAPS="${XFLARE_DYN_SWAPS:-2}"

if [[ ! -x "${BIN}" ]]; then
  echo "[xflare] FATAL: xflare-serve binary not found at ${BIN}" >&2
  exit 1
fi
if [[ ! -d "${CORE}" ]]; then
  echo "[xflare] FATAL: GLM-5.3 Core directory not found at ${CORE}" >&2
  exit 1
fi
if [[ ! -f "${POOL}" ]]; then
  echo "[xflare] FATAL: XFW1 pool manifest not found at ${POOL}" >&2
  exit 1
fi

# Prevent multi-hundred-GB core dumps on fatal signals (SIGKILL-safe THP cleanup).
ulimit -c 0 || true

EXTRA_ARGS=()
if [[ "${XFLARE_CONSOLE_TELEMETRY:-0}" == "1" ]]; then
  EXTRA_ARGS+=(--console-telemetry)
fi
if [[ "${XFLARE_NO_WARMUP:-1}" == "1" ]]; then
  EXTRA_ARGS+=(--no-warmup)
fi

echo "[xflare] Starting GLM-5.3 on 127.0.0.1:${PORT} (core=${CORE}, S=${HOT_SLOTS}, lanes=${LANES}/node, mtp=${DRAFT_TOKENS}, dyn_swaps=${DYN_SWAPS})"
exec "${BIN}" \
  --core "${CORE}" \
  --pool "${POOL}" \
  --bind "127.0.0.1:${PORT}" \
  --served-model-name "${SERVED}" \
  --lanes-per-node "${LANES}" \
  --hot-slots "${HOT_SLOTS}" \
  --prestash-k 0 \
  --dyn-swaps "${DYN_SWAPS}" \
  --engram-cache-gib 0 \
  --mtp-draft-tokens "${DRAFT_TOKENS}" \
  "${EXTRA_ARGS[@]}"
