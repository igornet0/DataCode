#!/usr/bin/env bash
# Initialize Git submodules for DataCode.
#
# Supported layouts:
#   dev/debug — datacode_sdk (recursive, includes nested datacode_abi)
#               + datacode_registry_index
#   main      — datacode_abi
#               + datacode_registry_index
#
# Paths are resolved dynamically from .gitmodules.
#
# Usage:
#   ./scripts/init-submodules.sh

set -Eeuo pipefail

readonly ROOT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd
)"

cd "$ROOT_DIR"

log() {
    printf 'init-submodules: %s\n' "$*"
}

die() {
    printf 'init-submodules: error: %s\n' "$*" >&2
    exit 1
}

get_submodule_path() {
    local name="$1"
    local path

    path="$(git config -f .gitmodules \
        --get "submodule.${name}.path" 2>/dev/null)" || return 1

    [[ -n "$path" ]] || return 1

    printf '%s\n' "$path"
}

has_submodule() {
    git config -f .gitmodules \
        --get "submodule.${1}.path" >/dev/null 2>&1
}

validate_submodule() {
    local name="$1"
    local path="$2"

    [[ -n "$path" ]] || die "empty path for ${name}"

    git config -f .gitmodules \
        --get "submodule.${name}.url" >/dev/null 2>&1 \
        || die "URL not configured for ${name}"

    git ls-files --error-unmatch "$path" >/dev/null 2>&1 \
        || die "submodule '${name}' at '${path}' is not tracked by Git"

    [[ -d "$path" || ! -e "$path" ]] \
        || die "submodule path is not a directory: ${path}"
}

init_submodule() {
    local name="$1"
    local recursive="${2:-false}"
    local path

    path="$(get_submodule_path "$name")" \
        || die "submodule '${name}' not found in .gitmodules"

    validate_submodule "$name" "$path"

    log "syncing ${name} (${path})"

    git submodule sync -- "$path"

    if [[ "$recursive" == "true" ]]; then
        log "initializing ${name} recursively"

        git submodule update --init --recursive -- "$path"
    else
        log "initializing ${name}"

        git submodule update --init -- "$path"
    fi
}

# ---------------------------------------------------------------------
# Detect repository layout.
# ---------------------------------------------------------------------

if has_submodule "datacode_abi"; then

    # Main layout:
    # ABI is a direct submodule.

    log "main layout detected"

    init_submodule "datacode_abi"

elif has_submodule "datacode_sdk"; then

    # Dev/debug layout:
    # ABI is nested inside SDK.

    log "dev/debug layout detected"

    init_submodule "datacode_sdk" true

else
    die "neither datacode_sdk nor datacode_abi is configured"
fi

# ---------------------------------------------------------------------
# Registry index (shared by all layouts).
# ---------------------------------------------------------------------

if has_submodule "datacode_registry_index"; then
    init_submodule "datacode_registry_index"
else
    log "registry index is not configured; skipping"
fi

log "all configured submodules initialized successfully"