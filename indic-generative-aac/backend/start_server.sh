#!/usr/bin/env bash
set -euo pipefail
BACKEND_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${AAC_PYTHON:-${AASHAY_PYTHON:-python3}}"
exec "$PYTHON_BIN" "$BACKEND_DIR/run_local.py" start
