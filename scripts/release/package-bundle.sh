#!/usr/bin/env bash
# Package release binaries (datacode, dpm, datacode-server) for GitHub Releases.
set -euo pipefail

VERSION="${1:?version}"
OS_KEY="${2:?os_key}"     # linux | macos | windows
ARCH_KEY="${3:?arch_key}" # amd64 | arm64
BIN_DIR="${4:?bin_dir}"   # directory containing built binaries
OUT_DIR="${5:-dist}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RELEASE_NAME="data-code-${VERSION}"
STAGING="$(mktemp -d)"
cleanup() { rm -rf "${STAGING}"; }
trap cleanup EXIT

PKG="${STAGING}/${RELEASE_NAME}"
mkdir -p "${PKG}/bin"
mkdir -p "${OUT_DIR}"

copy_unix_bin() {
  local name="$1"
  local src="${BIN_DIR}/${name}"
  if [[ ! -f "${src}" ]]; then
    echo "error: missing ${src}" >&2
    exit 1
  fi
  cp -f "${src}" "${PKG}/bin/${name}"
  chmod +x "${PKG}/bin/${name}"
}

copy_windows_bin() {
  local name="$1"
  local src="${BIN_DIR}/${name}.exe"
  if [[ ! -f "${src}" ]]; then
    echo "error: missing ${src}" >&2
    exit 1
  fi
  cp -f "${src}" "${PKG}/bin/${name}.exe"
}

if [[ "${OS_KEY}" == "windows" ]]; then
  copy_windows_bin datacode
  copy_windows_bin dpm
  copy_windows_bin datacode-server
  cp -f "${ROOT}/scripts/release/install.bat" "${PKG}/install.bat"
  ARCHIVE_BASENAME="${RELEASE_NAME}-${OS_KEY}-${ARCH_KEY}.zip"
  (cd "${STAGING}" && zip -qr "${ARCHIVE_BASENAME}" "${RELEASE_NAME}")
  mv "${STAGING}/${ARCHIVE_BASENAME}" "${OUT_DIR}/"
  echo "${OUT_DIR}/${ARCHIVE_BASENAME}"
else
  copy_unix_bin datacode
  copy_unix_bin dpm
  copy_unix_bin datacode-server
  cp -f "${ROOT}/scripts/release/install.sh" "${PKG}/install.sh"
  chmod +x "${PKG}/install.sh"
  ARCHIVE_BASENAME="${RELEASE_NAME}-${OS_KEY}-${ARCH_KEY}.tar.gz"
  (cd "${STAGING}" && tar -czf "${ARCHIVE_BASENAME}" "${RELEASE_NAME}")
  mv "${STAGING}/${ARCHIVE_BASENAME}" "${OUT_DIR}/"
  echo "${OUT_DIR}/${ARCHIVE_BASENAME}"
fi