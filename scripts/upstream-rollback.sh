#!/usr/bin/env bash
# Fast (~10 s) rollback of XFlare upstream repositories (`hyperflare-inference`, `hyperflare-recipes`),
# `env.sh`, and `xflare-serve` binary to a tested anchor snapshot.
#
# Usage:
#   scripts/upstream-rollback.sh --dry-run [SNAPSHOT_DIR]
#   scripts/upstream-rollback.sh --apply   [SNAPSHOT_DIR]

set -euo pipefail

MODE="${1:---dry-run}"
ENV_ROOT="${XFLARE_ENV_ROOT:-${XFLARE_ENV:-/data/fast/nvme1/xflare-env}}"
SNAP_DIR="${2:-${ENV_ROOT}/rollback/20261207-pre-upgrade}"

if [[ ! -d "${SNAP_DIR}" ]]; then
  echo "[rollback] FATAL: snapshot directory not found: ${SNAP_DIR}" >&2
  exit 1
fi
if [[ ! -f "${SNAP_DIR}/upstream-shas.env" ]]; then
  echo "[rollback] FATAL: missing ${SNAP_DIR}/upstream-shas.env" >&2
  exit 1
fi

# shellcheck disable=SC1090
source "${SNAP_DIR}/upstream-shas.env"

echo "[rollback] Target snapshot : ${SNAP_DIR}"
echo "[rollback] HI_BRANCH       : ${HI_BRANCH} (${HI_SHA})"
echo "[rollback] HR_BRANCH       : ${HR_BRANCH} (${HR_SHA})"
echo "[rollback] Mode            : ${MODE}"

git -C "${ENV_ROOT}/src/hyperflare-inference" rev-parse --verify "${HI_BRANCH}^{commit}" >/dev/null
git -C "${ENV_ROOT}/src/hyperflare-recipes" rev-parse --verify "${HR_BRANCH}^{commit}" >/dev/null
test -x "${SNAP_DIR}/xflare-serve"
test -f "${SNAP_DIR}/env.sh"

if [[ "${MODE}" == "--dry-run" ]]; then
  echo "[rollback] DRY-RUN VERIFIED: branches, env.sh, and xflare-serve binary are intact and ready."
  exit 0
fi

if [[ "${MODE}" != "--apply" ]]; then
  echo "Usage: $0 [--dry-run|--apply] [SNAPSHOT_DIR]" >&2
  exit 2
fi

if pgrep -x xflare-serve >/dev/null 2>&1; then
  echo "[rollback] FATAL: xflare-serve is currently running; stop it before applying rollback." >&2
  exit 1
fi

git -C "${ENV_ROOT}/src/hyperflare-inference" checkout "${HI_BRANCH}"
git -C "${ENV_ROOT}/src/hyperflare-recipes" checkout "${HR_BRANCH}"
cp -af "${SNAP_DIR}/env.sh" "${ENV_ROOT}/env.sh"
cp -af "${SNAP_DIR}/xflare-serve" "${ENV_ROOT}/target/release/xflare-serve"
if [[ -x "${SNAP_DIR}/xflare_pack" ]]; then
  cp -af "${SNAP_DIR}/xflare_pack" "${ENV_ROOT}/target/release/xflare_pack"
fi
if [[ -f "${SNAP_DIR}/flashinfer-site-packages.tar" ]]; then
  rm -rf "${ENV_ROOT}/venv/lib/python3.12/site-packages/flashinfer" \
         "${ENV_ROOT}/venv/lib/python3.12/site-packages"/flashinfer_python-*.dist-info
  tar -xf "${SNAP_DIR}/flashinfer-site-packages.tar" -C "${ENV_ROOT}/venv/lib/python3.12/site-packages"
fi
uv pip install --python "${ENV_ROOT}/venv/bin/python" --no-deps --reinstall "${ENV_ROOT}/src/hyperflare-inference/heliopause" >/dev/null

echo "[rollback] ROLLBACK_APPLIED_OK (HI=$(git -C "${ENV_ROOT}/src/hyperflare-inference" rev-parse --short HEAD), HR=$(git -C "${ENV_ROOT}/src/hyperflare-recipes" rev-parse --short HEAD))"
