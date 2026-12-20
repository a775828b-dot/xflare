#!/usr/bin/env bash
# Fast (~10 s) rollback of XFlare upstream repositories (`hyperflare-inference`, `hyperflare-recipes`),
# `env.sh`, and `xflare-serve` binary to a tested anchor snapshot.
#
# Usage:
#   scripts/upstream-rollback.sh --dry-run [SNAPSHOT_DIR]
#   scripts/upstream-rollback.sh --apply   [SNAPSHOT_DIR]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODE="${1:---dry-run}"
ENV_ROOT="${XFLARE_ENV_ROOT:-${XFLARE_ENV:-/data/fast/nvme1/xflare-env}}"
if [[ -n "${2:-}" ]]; then
  SNAP_DIR="$2"
else
  ROLLBACK_ROOT="${ENV_ROOT}/rollback"
  SNAP_DIR=""
  if [[ -d "${ROLLBACK_ROOT}" ]]; then
    SNAP_DIR="$(find "${ROLLBACK_ROOT}" -mindepth 1 -maxdepth 1 -type d -printf '%T@ %p\n' 2>/dev/null | awk 'BEGIN{best=-1; dir=""} {t=$1+0; sub(/^[^ ]+ /, ""); if (t > best || (t == best && $0 > dir)) {best=t; dir=$0}} END{if (dir != "") print dir}')"
  fi
  if [[ -z "${SNAP_DIR}" ]]; then
    echo "[rollback] FATAL: no snapshot directory specified and none found under ${ROLLBACK_ROOT}" >&2
    exit 1
  fi
fi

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

git -C "${ENV_ROOT}/src/hyperflare-inference" checkout -- .
git -C "${ENV_ROOT}/src/hyperflare-inference" checkout "${HI_BRANCH}"
git -C "${ENV_ROOT}/src/hyperflare-recipes" checkout -- .
git -C "${ENV_ROOT}/src/hyperflare-recipes" checkout "${HR_BRANCH}"

PATCH_FILE=""
if [[ -f "${SNAP_DIR}/helios-xflare-runtime.patch" ]]; then
  PATCH_FILE="${SNAP_DIR}/helios-xflare-runtime.patch"
elif [[ -f "${REPO_ROOT}/patches/helios-xflare-runtime.patch" ]]; then
  PATCH_FILE="${REPO_ROOT}/patches/helios-xflare-runtime.patch"
fi
if [[ -n "${PATCH_FILE}" ]]; then
  if git -C "${ENV_ROOT}/src/hyperflare-inference" apply --check "${PATCH_FILE}" 2>/dev/null; then
    git -C "${ENV_ROOT}/src/hyperflare-inference" apply "${PATCH_FILE}"
    echo "[rollback] Re-applied runtime patch: ${PATCH_FILE}"
  elif git -C "${ENV_ROOT}/src/hyperflare-inference" apply --reverse --check "${PATCH_FILE}" 2>/dev/null; then
    echo "[rollback] Runtime patch already included in ${HI_BRANCH}: ${PATCH_FILE}"
  else
    echo "[rollback] NOTE: runtime patch not applicable to ${HI_BRANCH}, skipping: ${PATCH_FILE}"
  fi
fi

cp -af "${SNAP_DIR}/env.sh" "${ENV_ROOT}/env.sh"
cp -af "${SNAP_DIR}/xflare-serve" "${ENV_ROOT}/target/release/xflare-serve"
if [[ -x "${SNAP_DIR}/xflare_pack" ]]; then
  cp -af "${SNAP_DIR}/xflare_pack" "${ENV_ROOT}/target/release/xflare_pack"
fi
if [[ -f "${SNAP_DIR}/flashinfer-site-packages.tar" ]]; then
  SITE_PACKAGES="$("${ENV_ROOT}/venv/bin/python" -c "import site; print(site.getsitepackages()[0])")"
  if [[ -z "${SITE_PACKAGES}" || ! -d "${SITE_PACKAGES}" ]]; then
    echo "[rollback] FATAL: failed to resolve site-packages via ${ENV_ROOT}/venv/bin/python" >&2
    exit 1
  fi
  rm -rf "${SITE_PACKAGES}/flashinfer" \
         "${SITE_PACKAGES}"/flashinfer_python-*.dist-info
  tar -xf "${SNAP_DIR}/flashinfer-site-packages.tar" -C "${SITE_PACKAGES}"
fi
uv pip install --python "${ENV_ROOT}/venv/bin/python" --no-deps --reinstall "${ENV_ROOT}/src/hyperflare-inference/heliopause" >/dev/null

echo "[rollback] ROLLBACK_APPLIED_OK (HI=$(git -C "${ENV_ROOT}/src/hyperflare-inference" rev-parse --short HEAD), HR=$(git -C "${ENV_ROOT}/src/hyperflare-recipes" rev-parse --short HEAD))"
