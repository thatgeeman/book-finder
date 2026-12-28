#!/usr/bin/env bash
# Start the book-finder webapp. Creates the virtualenv on first run.
set -euo pipefail
cd "$(dirname "$0")"

# onnxruntime (via fastembed) has no Intel-Mac wheels for CPython 3.13, so
# prefer the newest available interpreter in 3.10-3.12 and fall back to
# whatever python3 the system offers.
pick_python() {
  local v latest
  for v in 3.12 3.11 3.10; do
    if command -v "python${v}" >/dev/null 2>&1; then
      command -v "python${v}"; return
    fi
    if command -v pyenv >/dev/null 2>&1; then
      latest="$(pyenv versions --bare 2>/dev/null | grep -E "^${v}\.[0-9]+$" | sort -V | tail -1)"
      if [ -n "$latest" ]; then
        echo "$(pyenv root)/versions/${latest}/bin/python3"; return
      fi
    fi
  done
  command -v python3
}

if [ ! -d .venv ]; then
  PY="$(pick_python)"
  echo "Creating virtualenv with ${PY} ($("${PY}" --version 2>&1))..."
  "${PY}" -m venv .venv
  ./.venv/bin/pip install --upgrade pip -q
  ./.venv/bin/pip install -q -r requirements.txt
fi

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "Created config.yaml — set books_dir to your library path, then re-run ./run.sh"
  exit 1
fi

PORT="$(./.venv/bin/python -c 'from app.config import PORT; print(PORT)')"
HOST="$(./.venv/bin/python -c 'from app.config import HOST; print(HOST)')"
echo "-> http://${HOST}:${PORT}"
exec ./.venv/bin/uvicorn app.main:app --host "${HOST}" --port "${PORT}"
