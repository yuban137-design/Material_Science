#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ -z "${MPLCONFIGDIR:-}" ]] && [[ ! -w "${HOME}/.matplotlib" ]]; then
  export MPLCONFIGDIR="/tmp/opencrystal_mpl_cache"
  mkdir -p "${MPLCONFIGDIR}"
fi

exec "${SCRIPT_DIR}/.venv/bin/python" "${SCRIPT_DIR}/main.py" "$@"
