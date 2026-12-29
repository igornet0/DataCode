#!/usr/bin/env bash
# Quick install from an unpacked release bundle (bin/ next to this script).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEST="${INSTALL_DIR:-${HOME}/.local/bin}"

if [[ ! -d "${ROOT}/bin" ]]; then
  echo "error: ${ROOT}/bin not found — unpack the release archive first" >&2
  exit 1
fi

mkdir -p "${DEST}"
for f in "${ROOT}/bin/"*; do
  [[ -f "$f" ]] || continue
  name="$(basename "$f")"
  cp -f "$f" "${DEST}/${name}"
  chmod +x "${DEST}/${name}"
done

echo "Installed: datacode, dpm, datacode-server -> ${DEST}"
if [[ ":${PATH}:" != *":${DEST}:"* ]]; then
  echo "Add to your shell profile:"
  echo "  export PATH=\"${DEST}:\$PATH\""
fi