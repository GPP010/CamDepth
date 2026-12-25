#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Remember where the user ran us, so relative --image/--video/--output paths still work.
export CAMDEPTH_CALLER_DIR="$PWD"
cd "$SCRIPT_DIR"

VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PYTHON="$VENV_DIR/bin/python"

find_python() {
  for candidate in \
    "${PYTHON_BIN:-}" \
    /opt/homebrew/bin/python3.13 \
    /opt/homebrew/bin/python3.12 \
    /opt/homebrew/bin/python3.11 \
    /usr/local/bin/python3.13 \
    /usr/local/bin/python3.12 \
    /usr/local/bin/python3.11 \
    python3.13 \
    python3.12 \
    python3.11 \
    python3.10 \
    python3; do
    [[ -n "$candidate" ]] || continue
    if command -v "$candidate" >/dev/null 2>&1; then
      if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; then
        echo "$candidate"
        return 0
      fi
    fi
  done
  return 1
}

if [[ ! -x "$VENV_PYTHON" ]]; then
  BASE_PYTHON="$(find_python || true)"
  if [[ -z "$BASE_PYTHON" ]]; then
    echo "Error: Python 3.10+ was not found on this system (set PYTHON_BIN=/path/to/python3.12)." >&2
    exit 1
  fi
  echo "Creating virtual environment (.venv) with $BASE_PYTHON..."
  "$BASE_PYTHON" -m venv "$VENV_DIR"
  "$VENV_PYTHON" -m pip install --upgrade pip
  "$VENV_PYTHON" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

# Enable clean CPU fallback on macOS Apple Silicon for any unsupported Metal op.
export PYTORCH_ENABLE_MPS_FALLBACK=1

exec "$VENV_PYTHON" "$SCRIPT_DIR/main.py" "$@"
