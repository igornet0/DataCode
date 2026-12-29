#!/usr/bin/env bash
# Build a .dmg installer from a macOS tar.gz release bundle.
set -euo pipefail

VERSION="${1:?version}"
ARCH_KEY="${2:?arch_key}" # amd64 | arm64
TARBALL="${3:?tarball path}"
OUT_DIR="${4:-dist}"

if [[ "$(uname -s)" != Darwin ]]; then
  echo "error: macos-dmg.sh must run on macOS" >&2
  exit 1
fi

STAGING="$(mktemp -d)"
cleanup() { rm -rf "${STAGING}"; }
trap cleanup EXIT

mkdir -p "${OUT_DIR}"
tar -xzf "${TARBALL}" -C "${STAGING}"

VOL_NAME="DataCode ${VERSION}"
DMG_PATH="${OUT_DIR}/data-code-${VERSION}-macos-${ARCH_KEY}.dmg"
rm -f "${DMG_PATH}"

# Drag-and-drop: bundle folder + Applications alias.
ln -sf /Applications "${STAGING}/Applications"

hdiutil create \
  -volname "${VOL_NAME}" \
  -srcfolder "${STAGING}" \
  -ov \
  -format UDZO \
  "${DMG_PATH}" >/dev/null

echo "${DMG_PATH}"