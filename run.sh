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

# A wrong interpreter used to surface much later as a wall of pip errors or
# missing onnxruntime wheels; check it up front instead. Integer compares on
# purpose — string compares get "3.9" > "3.10" wrong.
check_python() {
  local py="$1" ver major minor
  ver="$("$py" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null)" || {
    echo "Cannot run $py — cannot determine its Python version." >&2
    return 1
  }
  major="${ver%%.*}"; minor="${ver##*.}"
  if [ "$major" -lt 3 ] || { [ "$major" -eq 3 ] && [ "$minor" -lt 10 ]; }; then
    echo "Python 3.10-3.13 required (found $ver). Install one via python.org or Homebrew, then re-run." >&2
    return 1
  fi
  if [ "$minor" -ge 13 ] && [ "$(uname -m)" = "x86_64" ]; then
    echo "Python $ver on this Intel Mac: onnxruntime ships no wheel for 3.13+ here." >&2
    echo "Use 3.10-3.12 (e.g. brew install python@3.12), then delete .venv and re-run." >&2
    return 1
  fi
  return 0
}

# requirements.txt fingerprint: md5 on macOS, md5sum on Linux
req_hash() {
  md5 -q requirements.txt 2>/dev/null || md5sum requirements.txt | cut -d' ' -f1
}

if [ ! -d .venv ]; then
  PY="$(pick_python)"
  check_python "$PY" || exit 1
  echo "Creating virtualenv with ${PY} ($("${PY}" --version 2>&1))..."
  "${PY}" -m venv .venv
  ./.venv/bin/pip install --upgrade pip -q
  ./.venv/bin/pip install -q -r requirements.txt
  # stamp the fingerprint so the check below doesn't reinstall right away
  req_hash > .venv/requirements.hash
else
  # the venv interpreter is what actually runs the app — re-check it every
  # start (a .venv created by an older run.sh could hold a bad Python)
  check_python ./.venv/bin/python || exit 1
fi

REQ_HASH="$(req_hash)"
STORED_HASH="$(cat .venv/requirements.hash 2>/dev/null || echo "")"
# a git pull that changed requirements.txt was silently ignored on an existing
# .venv — the app then crashed on the missing import and the fix was to
# manually delete .venv, which users don't know about
if [ "$REQ_HASH" != "$STORED_HASH" ]; then
  echo "Requirements changed — updating dependencies..."
  ./.venv/bin/pip install -q -r requirements.txt
  echo "$REQ_HASH" > .venv/requirements.hash
fi

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "Created config.yaml — set books_dir to your library path, then re-run ./run.sh"
  exit 1
fi

PORT="$(./.venv/bin/python -c 'from app.config import PORT; print(PORT)')"
HOST="$(./.venv/bin/python -c 'from app.config import HOST; print(HOST)')"

# A stale instance (or a squatter) on the port used to surface as a raw
# "[Errno 48] Address already in use" with no recovery path; detect it first,
# and only call it book-finder when /api/status actually answers.
if lsof -ti tcp:"$PORT" >/dev/null 2>&1; then
  if curl -s --max-time 2 "http://127.0.0.1:${PORT}/api/status" 2>/dev/null | grep -q '"books_dir"'; then
    echo "book-finder is already running on port ${PORT} — open http://${HOST}:${PORT}"
  else
    echo "Port ${PORT} is in use by another program."
    echo "To use a different port, set 'port' in config.yaml (or the PORT env var)."
  fi
  exit 1
fi

echo "-> http://${HOST}:${PORT}"
exec ./.venv/bin/uvicorn app.main:app --host "${HOST}" --port "${PORT}"
