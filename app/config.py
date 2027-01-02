"""Application settings.

Resolution order (later wins): built-in defaults -> config.yaml ->
environment variables. See config.example.yaml for the schema.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("BOOK_FINDER_CONFIG", PROJECT_ROOT / "config.yaml"))

DEFAULTS = {
    "books_dir": "~/books",
    "rag_dir": None,  # resolved to <books_dir>/.rag when unset
    "index_backup_dir": None,  # resolved to ~/.book-finder when unset
    "embedding_model": "BAAI/bge-small-en-v1.5",
    "host": "127.0.0.1",
    "port": 8181,
    "allow_remote": False,
    "ingest": {"workers": 2, "embed_workers": 2, "chain": True, "watch_seconds": 300},
    "repo_url": "https://github.com/thatgeeman/book-finder",
    # Any OpenAI-compatible chat endpoint (OpenAI, OpenRouter, vLLM, LM Studio,
    # Ollama at http://localhost:11434/v1, ...). Empty key means unconfigured.
    "llm": {"base_url": "https://api.openai.com/v1", "api_key": "", "model": "gpt-4o-mini"},
}


def _ensure_private_config(path) -> None:
    """The config can hold the llm API key: keep it owner-only (multi-user
    systems). Best-effort — on Windows file permissions are per-user
    profile ACLs and os.chmod is limited; failures are ignored."""
    try:
        if Path(path).stat().st_mode & 0o077:
            Path(path).chmod(0o600)
    except OSError:
        pass


def _load_file_settings() -> dict:
    if not CONFIG_PATH.exists():
        example = PROJECT_ROOT / "config.example.yaml"
        if example.exists():
            try:
                CONFIG_PATH.write_text(example.read_text())
                _ensure_private_config(CONFIG_PATH)
                print(f"[book-finder] created {CONFIG_PATH} from example — edit books_dir")
            except OSError:
                pass
        return {}
    try:
        import yaml

        with CONFIG_PATH.open() as fh:
            data = yaml.safe_load(fh) or {}
        if not isinstance(data, dict):
            raise ValueError("config.yaml must contain a mapping")
        _ensure_private_config(CONFIG_PATH)  # self-heal any loose permissions at startup
        return data
    except Exception as exc:
        raise SystemExit(f"error reading {CONFIG_PATH}: {exc}")


def _resolve() -> dict:
    cfg = {**DEFAULTS, **_load_file_settings()}
    cfg["llm"] = {**DEFAULTS["llm"], **(cfg.get("llm") or {})}
    cfg["ingest"] = {**DEFAULTS["ingest"], **(cfg.get("ingest") or {})}
    for key, env in (
        ("books_dir", "BOOKS_DIR"),
        ("embedding_model", "EMBEDDING_MODEL"),
        ("host", "HOST"),
        ("llm.base_url", "LLM_BASE_URL"),
        ("llm.api_key", "LLM_API_KEY"),
        ("llm.model", "LLM_MODEL"),
    ):
        val = os.environ.get(env)
        if val:
            if "." in key:
                top, sub = key.split(".")
                cfg[top][sub] = val
            else:
                cfg[key] = val
    if os.environ.get("RAG_DIR"):
        cfg["rag_dir"] = os.environ["RAG_DIR"]
    if os.environ.get("INDEX_BACKUP_DIR"):
        cfg["index_backup_dir"] = os.environ["INDEX_BACKUP_DIR"]
    if not cfg.get("index_backup_dir"):
        # shadow re-index staging + old-index backups live here — local disk,
        # deliberately NOT inside the synced library folder
        cfg["index_backup_dir"] = "~/.book-finder"
    if os.environ.get("PORT"):
        cfg["port"] = int(os.environ["PORT"])
    if os.environ.get("ALLOW_REMOTE"):
        cfg["allow_remote"] = os.environ["ALLOW_REMOTE"].lower() in ("1", "true", "yes")
    if os.environ.get("INGEST_WORKERS"):
        cfg["ingest"]["workers"] = int(os.environ["INGEST_WORKERS"])
    if os.environ.get("REPO_URL"):
        cfg["repo_url"] = os.environ["REPO_URL"]
    return cfg


_CFG = _resolve()

BOOKS_DIR = Path(_CFG["books_dir"]).expanduser().resolve()
RAG_DIR = (
    Path(_CFG["rag_dir"]).expanduser().resolve()
    if _CFG.get("rag_dir")
    else BOOKS_DIR / ".rag"
)
DB_PATH = RAG_DIR / "books.db"
MATRIX_PATH = RAG_DIR / "vectors.npz"  # derived fast-load vector cache
INDEX_BACKUP_DIR = Path(_CFG["index_backup_dir"]).expanduser()

# The embedding model is pinned in the index database. Changing it triggers a
# full re-index, which is required because vector spaces are not comparable.
EMBEDDING_MODEL = _CFG["embedding_model"]

HOST = _CFG["host"]
PORT = int(_CFG["port"])
ALLOW_REMOTE = bool(_CFG["allow_remote"])
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
LLM_BASE_URL = _CFG["llm"]["base_url"]
LLM_API_KEY = _CFG["llm"]["api_key"] or os.environ.get("OPENAI_API_KEY", "")
LLM_MODEL = _CFG["llm"]["model"]

# Parallel extraction workers during ingestion (processes, not threads, to
# bypass the GIL on text cleaning). Database writes stay on the owner thread.
INGEST_WORKERS = max(1, int(_CFG["ingest"]["workers"]))
# parallel embedding threads during ingestion. Each holds its own ONNX session;
# raise on multi-core machines, set to 1 if CPU is already saturated (a single
# session uses several threads internally, so extra workers can oversubscribe).
INGEST_EMBED_WORKERS = max(1, int(_CFG["ingest"].get("embed_workers", 2)))
# auto-pickup: after a batch, if new/changed books appeared, the same run
# chains the next batch until the diff is empty
INGEST_CHAIN = bool(_CFG["ingest"].get("chain", True))
# idle watcher: seconds between background rescans (0 = off); when on,
# a sync starts automatically if the library has pending books and no run
# was manually stopped
INGEST_WATCH_SECONDS = max(0, int(_CFG["ingest"].get("watch_seconds", 300)))

REPO_URL = _CFG["repo_url"].rstrip("/")

BOOK_EXTENSIONS = {".pdf", ".epub"}

MAX_CHUNK_CHARS = 1200
MIN_CHAPTER_CHARS = 100
FALLBACK_PAGES_PER_CHUNK = 6  # for PDFs without a table of contents
