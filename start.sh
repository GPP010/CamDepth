#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
PYTHON_BIN="$VENV_DIR/bin/python"

find_python() {
  for candidate in \
    /opt/homebrew/bin/python3.12 \
    /opt/homebrew/bin/python3.11 \
    /usr/local/bin/python3.12 \
    /usr/local/bin/python3.11 \
    python3.12 \
    python3.11 \
    python3.10 \
    python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      echo "$candidate"
      return 0
    fi
  done
  return 1
}

if [[ ! -x "$PYTHON_BIN" ]]; then
  BASE_PYTHON="$(find_python || true)"
  if [[ -z "$BASE_PYTHON" ]]; then
    echo "Error: Python 3.10+ was not found on this system." >&2
    exit 1
  fi
  echo "Creating virtual environment (.venv) with $BASE_PYTHON..."
  "$BASE_PYTHON" -m venv "$VENV_DIR"
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

# Enable clean CPU fallback on macOS Apple Silicon for any unsupported Metal op.
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Prevent OpenMP/BLAS thread oversubscription on multi-core machines.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

exec "$PYTHON_BIN" "$SCRIPT_DIR/main.py" "$@"
