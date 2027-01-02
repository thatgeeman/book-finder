"""Runtime-editable settings: read the effective config for the UI, validate
updates, persist them to config.yaml (round-trip so comments survive), and
hot-apply what can be applied without a restart (llm.*). Everything else is
reported back as restart-required."""
from __future__ import annotations

import os
import time
from pathlib import Path

from . import config

EDITABLE_TOP = {"books_dir", "rag_dir", "index_backup_dir", "embedding_model",
                "host", "port", "allow_remote", "llm", "ingest"}
EDITABLE_LLM = {"base_url", "api_key", "model"}
EDITABLE_INGEST = {"workers", "embed_workers", "watch_seconds"}
PLACEHOLDER_KEY = "not-needed"


def current_for_api() -> dict:
    key = config.LLM_API_KEY
    return {
        "config_path": str(config.CONFIG_PATH),
        "values": {
            "books_dir": str(config.BOOKS_DIR),
            "rag_dir": config._CFG.get("rag_dir") or "",
            "rag_dir_effective": str(config.RAG_DIR),
            "index_backup_dir": str(config.INDEX_BACKUP_DIR),
            "embedding_model": config.EMBEDDING_MODEL,
            "host": config.HOST,
            "port": config.PORT,
            "allow_remote": config.ALLOW_REMOTE,
            "llm": {
                "base_url": config.LLM_BASE_URL,
                "model": config.LLM_MODEL,
                # the key itself is never returned to the browser
                "api_key_set": bool(key),
                "api_key_hint": ("…" + key[-4:]) if key else "",
            },
            "ingest": {"workers": config.INGEST_WORKERS,
                       "embed_workers": config.INGEST_EMBED_WORKERS,
                       "watch_seconds": config.INGEST_WATCH_SECONDS},
        },
    }


def _validate(updates: dict) -> dict:
    unknown = set(updates) - EDITABLE_TOP
    if unknown:
        raise ValueError(f"unknown fields: {sorted(unknown)}")
    out: dict = {}

    if "books_dir" in updates:
        v = Path(str(updates["books_dir"])).expanduser()
        if not v.is_dir():
            raise ValueError(f"books_dir is not an existing directory: {updates['books_dir']}")
        out["books_dir"] = str(updates["books_dir"])
    if "rag_dir" in updates:
        v = updates["rag_dir"]
        if v in ("", None):
            out["rag_dir"] = None
        else:
            out["rag_dir"] = str(v)
    if "index_backup_dir" in updates:
        v = updates["index_backup_dir"]
        # empty = fall back to the ~/.book-finder default at resolve time
        out["index_backup_dir"] = "" if v in ("", None) else str(v)
    if "embedding_model" in updates:
        v = str(updates["embedding_model"]).strip()
        if not v:
            raise ValueError("embedding_model must not be empty")
        out["embedding_model"] = v
    if "host" in updates:
        v = str(updates["host"]).strip()
        if not v:
            raise ValueError("host must not be empty")
        out["host"] = v
    if "port" in updates:
        try:
            v = int(updates["port"])
        except (TypeError, ValueError):
            raise ValueError("port must be a number")
        if not 1 <= v <= 65535:
            raise ValueError("port must be between 1 and 65535")
        out["port"] = v
    if "allow_remote" in updates:
        v = updates["allow_remote"]
        if not isinstance(v, bool):
            raise ValueError("allow_remote must be true or false")
        out["allow_remote"] = v
    if "llm" in updates:
        sub = updates["llm"]
        if not isinstance(sub, dict):
            raise ValueError("llm must be an object")
        unknown_sub = set(sub) - EDITABLE_LLM
        if unknown_sub:
            raise ValueError(f"unknown llm fields: {sorted(unknown_sub)}")
        llm: dict = {}
        if "base_url" in sub:
            v = str(sub["base_url"]).strip().rstrip("/")
            if not v.startswith(("http://", "https://")):
                raise ValueError("llm.base_url must start with http:// or https://")
            llm["base_url"] = v
        if "model" in sub:
            v = str(sub["model"]).strip()
            if not v:
                raise ValueError("llm.model must not be empty")
            llm["model"] = v
        if "api_key" in sub:  # explicit empty string clears the key
            llm["api_key"] = str(sub["api_key"])
        out["llm"] = llm
    if "ingest" in updates:
        sub = updates["ingest"]
        if not isinstance(sub, dict) or set(sub) - EDITABLE_INGEST:
            raise ValueError(f"ingest accepts only: {sorted(EDITABLE_INGEST)}")
        if "workers" in sub:
            try:
                v = int(sub["workers"])
            except (TypeError, ValueError):
                raise ValueError("ingest.workers must be a number")
            if not 1 <= v <= 8:
                raise ValueError("ingest.workers must be between 1 and 8")
            out["ingest"] = {"workers": v}
        if "embed_workers" in sub:
            try:
                v = int(sub["embed_workers"])
            except (TypeError, ValueError):
                raise ValueError("ingest.embed_workers must be a number")
            if not 1 <= v <= 8:
                raise ValueError("ingest.embed_workers must be between 1 and 8")
            out.setdefault("ingest", {})["embed_workers"] = v
        if "watch_seconds" in sub:
            try:
                v = int(sub["watch_seconds"])
            except (TypeError, ValueError):
                raise ValueError("ingest.watch_seconds must be a number")
            if not 0 <= v <= 86400:
                raise ValueError("ingest.watch_seconds must be between 0 and 86400")
            out.setdefault("ingest", {})["watch_seconds"] = v
    return out


def save_updates(updates: dict) -> dict:
    from ruamel.yaml import YAML

    values = _validate(updates)

    yaml = YAML()
    try:
        with config.CONFIG_PATH.open(encoding="utf-8") as fh:
            data = yaml.load(fh) or {}
    except OSError:
        data = {}
    if not isinstance(data, dict):
        data = {}

    for key, val in values.items():
        if key in ("llm", "ingest"):
            sub = data.get(key)
            if not isinstance(sub, dict):
                sub = {}
            sub.update(val)
            data[key] = sub
        else:
            data[key] = val
    with config.CONFIG_PATH.open("w", encoding="utf-8") as fh:
        yaml.dump(data, fh)
    # Tighten permissions immediately so a freshly created file is never
    # world-readable even briefly (the key may have just been written to it).
    config._ensure_private_config(config.CONFIG_PATH)

    # Recompute effective settings from the file we just wrote.
    watched = ["BOOKS_DIR", "RAG_DIR", "DB_PATH", "MATRIX_PATH", "INDEX_BACKUP_DIR",
               "EMBEDDING_MODEL", "HOST", "PORT", "ALLOW_REMOTE"]
    old = {name: getattr(config, name) for name in watched}
    old_llm = (config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL)
    old_ingest = config.INGEST_WORKERS

    config._CFG = config._resolve()
    config.BOOKS_DIR = Path(config._CFG["books_dir"]).expanduser().resolve()
    config.RAG_DIR = (
        Path(config._CFG["rag_dir"]).expanduser().resolve()
        if config._CFG.get("rag_dir")
        else config.BOOKS_DIR / ".rag"
    )
    config.DB_PATH = config.RAG_DIR / "books.db"
    config.MATRIX_PATH = config.RAG_DIR / "vectors.npz"
    config.INDEX_BACKUP_DIR = Path(config._CFG["index_backup_dir"]).expanduser()
    config.EMBEDDING_MODEL = config._CFG["embedding_model"]
    config.HOST = config._CFG["host"]
    config.PORT = int(config._CFG["port"])
    config.ALLOW_REMOTE = bool(config._CFG["allow_remote"])
    config.LLM_BASE_URL = config._CFG["llm"]["base_url"]
    # mirror config.py's startup fallback so a settings save does not silently
    # drop an OPENAI_API_KEY-provided key
    config.LLM_API_KEY = (config._CFG["llm"]["api_key"]
                          or os.environ.get("OPENAI_API_KEY", ""))
    config.LLM_MODEL = config._CFG["llm"]["model"]
    config.INGEST_WORKERS = max(1, int(config._CFG["ingest"]["workers"]))
    config.INGEST_EMBED_WORKERS = max(1, int(config._CFG["ingest"].get("embed_workers", 2)))
    config.INGEST_WATCH_SECONDS = max(0, int(config._CFG["ingest"].get("watch_seconds", 300)))

    restart = [n for n in watched if getattr(config, n) != old[n]]
    applied = []
    if (config.LLM_BASE_URL, config.LLM_API_KEY, config.LLM_MODEL) != old_llm:
        from . import llm

        llm.reset_client()
        applied.append("llm")
    if config.INGEST_WORKERS != old_ingest:
        applied.append("ingest")  # applies from the next sync on
    return {"applied": applied, "restart_required": restart}


def test_llm(payload: dict) -> dict:
    """Send a real chat completion through the given (or configured) llm
    settings and report the outcome. Key precedence: an `api_key` present in
    the payload is used as-is ("" explicitly tests keyless); otherwise the
    configured key is used."""
    base_url = str(payload.get("base_url") or config.LLM_BASE_URL).strip().rstrip("/")
    model = str(payload.get("model") or config.LLM_MODEL).strip()
    # The saved key may only be used when the target matches the configured
    # endpoint. A caller-chosen base_url must never receive the saved key —
    # it could point at an attacker's server, turning test-llm into a key
    # exfiltration vector.
    configured_base = config.LLM_BASE_URL.rstrip("/")
    target_matches_configured = (base_url == configured_base)
    if "api_key" in payload:
        key = str(payload["api_key"])
        key_used = "provided" if key else "none"
    elif target_matches_configured:
        key = config.LLM_API_KEY
        key_used = "saved" if key else "none"
    else:
        # Foreign endpoint: use the payload key if present, else the placeholder.
        key = PLACEHOLDER_KEY
        key_used = "none"
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("llm.base_url must start with http:// or https://")
    if not model:
        raise ValueError("llm.model must not be empty")

    from openai import APIStatusError, OpenAI

    client = OpenAI(base_url=base_url, api_key=key or PLACEHOLDER_KEY, timeout=45.0)
    result = {"base_url": base_url, "model": model, "key_used": key_used}
    t0 = time.time()
    try:
        raw = client.chat.completions.with_raw_response.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with exactly: ok"}],
            temperature=0,
            max_tokens=10,
        )
        latency = round((time.time() - t0) * 1000)
        reply = (raw.parse().choices[0].message.content or "").strip()[:120]
        result.update(ok=True, status=raw.http_response.status_code,
                      latency_ms=latency, reply=reply)
    except APIStatusError as exc:
        result.update(
            ok=False,
            status=exc.status_code,
            latency_ms=round((time.time() - t0) * 1000),
            error=str(exc)[:300],
            error_body=getattr(exc.response, "text", "")[:300],
        )
    except Exception as exc:
        result.update(
            ok=False,
            status=None,
            latency_ms=round((time.time() - t0) * 1000),
            error=f"{type(exc).__name__}: {exc}"[:300],
        )
    return result
