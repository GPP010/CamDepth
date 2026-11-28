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
    echo "Error: no se encontró Python 3.10+ instalado en el sistema." >&2
    exit 1
  fi
  echo "Creando entorno virtual (.venv) con $BASE_PYTHON..."
  "$BASE_PYTHON" -m venv "$VENV_DIR"
  "$PYTHON_BIN" -m pip install --upgrade pip
  "$PYTHON_BIN" -m pip install -r "$SCRIPT_DIR/requirements.txt"
fi

# Permite fallback limpio en macOS Apple Silicon si alguna op experimental no está en Metal.
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Evita sobre-suscripción de hilos OpenMP/BLAS en sistemas multi-núcleo.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

exec "$PYTHON_BIN" "$SCRIPT_DIR/main.py" "$@"
