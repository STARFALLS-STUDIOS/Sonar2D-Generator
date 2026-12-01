#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-$(command -v python3)}"
if [[ -z "${PYTHON}" ]]; then
  echo "Python 3 was not found. Activate your project virtual environment first." >&2
  exit 1
fi
"${PYTHON}" "${ROOT}/scripts/install_desktop_entry.py"
