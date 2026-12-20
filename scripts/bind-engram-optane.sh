#!/usr/bin/env bash
# Relocate & bind-mount XFlare's 183.2 GiB Engram weight tables (`engram-0/1-weights.safetensors`)
# onto dual Intel Optane P5800X drives (`/data/fast/p5800x1` and `/data/fast/p5800x2`).
#
# Why bind-mount instead of symlink:
#   Helios `core/cache.rs` & `core/container.rs` traverse Core files with `openat(O_NOFOLLOW)`
#   and reject symlinks (`is_symlink()`), whereas a read-only Linux file bind-mount presents a
#   genuine `S_IFREG` inode backed directly by Optane P5800X (`O_DIRECT` + low-latency 4K reads),
#   passes full SHA-256 `--verify-weights` verification, and permanently reclaims ~183.2 GiB on
#   `/data/fast/nvme1`!
#
# Usage:
#   scripts/bind-engram-optane.sh --init <SOURCE_CORE_DIR>   # One-time copy + SHA-256 verify to p5800x1/2
#   scripts/bind-engram-optane.sh --bind <CORE_DIR>          # Bind-mount engram-0/1 onto <CORE_DIR>/weights/
#   scripts/bind-engram-optane.sh --ensure <CORE_DIR>        # Fast idempotent check (for run-xflare-ds41.sh)
#   scripts/bind-engram-optane.sh --bind-hf <CORE> <S0> <S1> # Zero-copy bind-mount HF Optane shards (e.g. 1214 Engram)
#   scripts/bind-engram-optane.sh --ensure-hf <CORE> <S0> <S1>
#   scripts/bind-engram-optane.sh --preseed-cache            # Pre-seed 1x Engram blobs in core-cache before export_core (avoids 2x staging ENOSPC)
#   scripts/bind-engram-optane.sh --gc-cache                 # Safely GC unreferenced nvme1 core-cache inodes

set -euo pipefail

OPTANE0="/data/fast/p5800x1/xflare-engram/engram-0-weights.safetensors"
OPTANE1="/data/fast/p5800x2/xflare-engram/engram-1-weights.safetensors"
HF_OPTANE0="${XFLARE_ENGRAM_SHARD0:-/data/fast/p5800x1/dsv41-1214-engram/model-00047-of-00048.safetensors}"
HF_OPTANE1="${XFLARE_ENGRAM_SHARD1:-/data/fast/p5800x2/dsv41-1214-engram/model-00048-of-00048.safetensors}"
ENGRAM0_PID="3a9e87f6527dbe09bf3354ff83883aaa8010086cb850022335a4a44521a8d37e"
ENGRAM1_PID="14d4e3d9e72e365f52158339088e5a530cd652e8f29628fd972fb864a73e21d9"
ENV_ROOT="${XFLARE_ENV_ROOT:-/data/fast/nvme1/xflare-env}"

check_optane_mounts() {
  for i in 1 2; do
    if ! mountpoint -q "/data/fast/p5800x${i}"; then
      echo "[bind-engram-optane] FATAL: /data/fast/p5800x${i} is not mounted" >&2
      exit 1
    fi
  done
}

init_optane() {
  local src_core="$1"
  check_optane_mounts
  mkdir -p /data/fast/p5800x1/xflare-engram /data/fast/p5800x2/xflare-engram
  local pairs=(
    "${src_core}/weights/engram-0-weights.safetensors:${OPTANE0}"
    "${src_core}/weights/engram-1-weights.safetensors:${OPTANE1}"
  )
  for pair in "${pairs[@]}"; do
    local src="${pair%%:*}"
    local dst="${pair##*:}"
    if [[ ! -f "${src}" ]]; then
      echo "[bind-engram-optane] FATAL: missing source ${src}" >&2
      exit 1
    fi
    if [[ -f "${dst}" ]] && [[ "$(stat -c %s "${src}")" == "$(stat -c %s "${dst}")" ]]; then
      echo "[bind-engram-optane] Already staged: ${dst} ($(stat -c %s "${dst}") B)"
      continue
    fi
    echo "[bind-engram-optane] Copying ${src} -> ${dst} ..."
    rm -f "${dst}.tmp"
    cp --sparse=never "${src}" "${dst}.tmp"
    local h_src h_dst
    h_src="$(sha256sum "${src}" | awk '{print $1}')"
    h_dst="$(sha256sum "${dst}.tmp" | awk '{print $1}')"
    if [[ "${h_src}" != "${h_dst}" ]]; then
      rm -f "${dst}.tmp"
      echo "[bind-engram-optane] FATAL: SHA-256 mismatch on ${dst} (${h_src} != ${h_dst})" >&2
      exit 1
    fi
    chmod 0444 "${dst}.tmp"
    mv -f "${dst}.tmp" "${dst}"
    echo "${h_dst}" > "${dst}.sha256"
    chmod 0444 "${dst}.sha256"
    echo "[bind-engram-optane] Verified SHA-256 ${h_dst} -> ${dst}"
  done
}

bind_one_file() {
  local src="$1"
  local target="$2"
  if findmnt -rn --target "${target}" --output TARGET 2>/dev/null | grep -Fxq "${target}"; then
    return 0
  fi
  if [[ ! -f "${src}" ]]; then
    echo "[bind-engram-optane] FATAL: Optane backing file missing: ${src}" >&2
    exit 1
  fi
  if [[ -f "${target}" ]]; then
    local sz_t sz_s
    sz_t="$(stat -c %s "${target}")"
    sz_s="$(stat -c %s "${src}")"
    if [[ "${sz_t}" != "0" && "${sz_t}" != "${sz_s}" ]]; then
      echo "[bind-engram-optane] FATAL: size mismatch on ${target} (${sz_t} != ${sz_s}); refusing to bind" >&2
      exit 1
    fi
    # Replace non-empty nvme1 hardlink with a 0-byte stub regular file (preserves core dir layout)
    if [[ "${sz_t}" != "0" ]]; then
      rm -f "${target}"
    fi
  fi
  if [[ ! -e "${target}" ]]; then
    install -m 0444 /dev/null "${target}"
  fi
  sudo -n mount --bind "${src}" "${target}"
  sudo -n mount -o remount,bind,ro "${target}"
  echo "[bind-engram-optane] Bound (ro) ${target} -> ${src}"
}

bind_core() {
  local core_dir="$1"
  if [[ ! -f "${OPTANE0}" || ! -f "${OPTANE1}" ]] && [[ -f "${HF_OPTANE0}" && -f "${HF_OPTANE1}" ]]; then
    echo "[bind-engram-optane] Legacy Optane Engram files absent; delegating --bind to zero-copy HF shards (${HF_OPTANE0}, ${HF_OPTANE1})"
    bind_core_hf "${core_dir}" "${HF_OPTANE0}" "${HF_OPTANE1}"
    return 0
  fi
  check_optane_mounts
  if [[ ! -d "${core_dir}/weights" ]]; then
    echo "[bind-engram-optane] FATAL: invalid core dir ${core_dir}" >&2
    exit 1
  fi
  bind_one_file "${OPTANE0}" "${core_dir}/weights/engram-0-weights.safetensors"
  bind_one_file "${OPTANE1}" "${core_dir}/weights/engram-1-weights.safetensors"
}

bind_one_hf_file() {
  local src="$1"
  local target="$2"
  if findmnt -rn --target "${target}" --output TARGET 2>/dev/null | grep -Fxq "${target}"; then
    return 0
  fi
  if [[ ! -f "${src}" ]]; then
    echo "[bind-engram-optane] FATAL: Optane HF shard missing: ${src}" >&2
    exit 1
  fi
  local sz_s
  sz_s="$(stat -c %s "${src}")"
  if (( sz_s < 1073741824 )); then
    echo "[bind-engram-optane] FATAL: Optane HF shard unexpectedly small (${sz_s} B): ${src}" >&2
    exit 1
  fi
  if [[ -f "${target}" ]]; then
    local sz_t
    sz_t="$(stat -c %s "${target}")"
    if [[ "${sz_t}" != "0" ]]; then
      if (( sz_s < sz_t )); then
        echo "[bind-engram-optane] FATAL: HF shard (${sz_s} B) smaller than target (${sz_t} B); refusing to bind" >&2
        exit 1
      fi
      rm -f "${target}"
    fi
  fi
  if [[ ! -e "${target}" ]]; then
    install -m 0444 /dev/null "${target}"
  fi
  sudo -n mount --bind "${src}" "${target}"
  sudo -n mount -o remount,bind,ro "${target}"
  echo "[bind-engram-optane] Bound (ro, zero-copy HF) ${target} -> ${src}"
}

bind_core_hf() {
  local core_dir="$1"
  local shard0="$2"
  local shard1="$3"
  check_optane_mounts
  if [[ ! -d "${core_dir}/weights" ]]; then
    echo "[bind-engram-optane] FATAL: invalid core dir ${core_dir}" >&2
    exit 1
  fi
  bind_one_hf_file "${shard0}" "${core_dir}/weights/engram-0-weights.safetensors"
  bind_one_hf_file "${shard1}" "${core_dir}/weights/engram-1-weights.safetensors"
}

ensure_core_hf() {
  local core_dir="$1"
  local shard0="$2"
  local shard1="$3"
  if [[ ! -f "${shard0}" || ! -f "${shard1}" ]]; then
    echo "[bind-engram-optane] FATAL: HF Engram shards missing: ${shard0} / ${shard1}" >&2
    exit 1
  fi
  bind_core_hf "${core_dir}" "${shard0}" "${shard1}"
}

ensure_core() {
  local core_dir="$1"
  if [[ ! -f "${OPTANE0}" || ! -f "${OPTANE1}" ]]; then
    if [[ -f "${HF_OPTANE0}" && -f "${HF_OPTANE1}" ]]; then
      ensure_core_hf "${core_dir}" "${HF_OPTANE0}" "${HF_OPTANE1}"
    fi
    return 0
  fi
  bind_core "${core_dir}"
}

gc_core_cache() {
  python3 - "${ENV_ROOT}" <<'PY'
import os, sys
from pathlib import Path
from collections import defaultdict

env_dir = Path(sys.argv[1])
cores_dir = env_dir / "cores"
cache_dir = env_dir / "core-cache"

# Collect all inodes on the SAME device as core-cache referenced by any active Core
cache_dev = cache_dir.stat().st_dev
keep_inodes = set()
for root, dirs, files in os.walk(cores_dir):
    for fn in files:
        p = Path(root) / fn
        if p.is_symlink():
            continue
        st = p.stat()
        if st.st_dev == cache_dev:
            keep_inodes.add(st.st_ino)

ino_paths = defaultdict(list)
ino_size = {}
ino_nlink = {}
for root, dirs, files in os.walk(cache_dir):
    for fn in files:
        p = Path(root) / fn
        if p.is_symlink():
            continue
        st = p.stat()
        if st.st_dev != cache_dev:
            continue
        ino_paths[st.st_ino].append(p)
        ino_size[st.st_ino] = st.st_size
        ino_nlink[st.st_ino] = st.st_nlink

freed_inodes = 0
freed_bytes = 0
for ino, paths in ino_paths.items():
    if ino in keep_inodes:
        continue
    if len(paths) == ino_nlink[ino]:
        for p in paths:
            p.unlink()
        freed_inodes += 1
        freed_bytes += ino_size[ino]

for root, dirs, files in os.walk(cache_dir, topdown=False):
    rp = Path(root)
    if rp == cache_dir:
        continue
    try:
        if not any(rp.iterdir()):
            rp.rmdir()
    except OSError:
        pass

print(f"[bind-engram-optane] GC'd {freed_inodes} unreferenced core-cache inodes, freed {freed_bytes / (1024**3):.2f} GiB")
PY
}

preseed_cache() {
  check_optane_mounts
  if [[ ! -f "${OPTANE0}" || ! -f "${OPTANE1}" ]]; then
    if [[ -f "${HF_OPTANE0}" && -f "${HF_OPTANE1}" ]]; then
      echo "[bind-engram-optane] Zero-copy HF Optane Engram mode active (${HF_OPTANE0}, ${HF_OPTANE1}); core-cache pre-seeding skipped."
      return 0
    fi
    echo "[bind-engram-optane] FATAL: Optane Engram backing files not found (${OPTANE0} or ${HF_OPTANE0})" >&2
    exit 1
  fi
  local blobs="${ENV_ROOT}/core-cache/blobs"
  mkdir -p "${blobs}"
  local b0="${blobs}/${ENGRAM0_PID}.safetensors"
  local b1="${blobs}/${ENGRAM1_PID}.safetensors"
  local pids=()
  for spec in "${OPTANE0}:${b0}" "${OPTANE1}:${b1}"; do
    local src="${spec%%:*}"
    local dst="${spec##*:}"
    if [[ -f "${dst}" && "$(stat -c %s "${dst}")" == "$(stat -c %s "${src}")" ]]; then
      echo "[bind-engram-optane] Already pre-seeded: ${dst}"
      continue
    fi
    (
      rm -f "${dst}.tmp"
      cp --sparse=never "${src}" "${dst}.tmp"
      chmod 0444 "${dst}.tmp"
      mv -f "${dst}.tmp" "${dst}"
      echo "[bind-engram-optane] Pre-seeded ${dst} ($(stat -c %s "${dst}") B)"
    ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do
    wait "$p"
  done
}

case "${1:-}" in
  --init)          init_optane "${2:?core_dir required}" ;;
  --bind)          bind_core "${2:?core_dir required}" ;;
  --ensure)        ensure_core "${2:?core_dir required}" ;;
  --bind-hf)       bind_core_hf "${2:?core_dir required}" "${3:?shard0 required}" "${4:?shard1 required}" ;;
  --ensure-hf)     ensure_core_hf "${2:?core_dir required}" "${3:?shard0 required}" "${4:?shard1 required}" ;;
  --preseed-cache) preseed_cache ;;
  --gc-cache)      gc_core_cache ;;
  *)
    echo "Usage: $0 {--init CORE|--bind CORE|--ensure CORE|--bind-hf CORE S0 S1|--ensure-hf CORE S0 S1|--preseed-cache|--gc-cache}" >&2
    exit 2
    ;;
esac
