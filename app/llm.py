"""Reading-plan synthesis through any OpenAI-compatible chat endpoint.

Works with OpenAI, Azure-style gateways, OpenRouter, vLLM, LM Studio, and
Ollama (base_url=http://localhost:11434/v1). Fully optional: when the
endpoint is unreachable or the key is rejected, the app falls back to plain
retrieval. The system prompt lives in prompts/reading_plan.system.txt and
every call is logged to <rag_dir>/logs/reading_plans.jsonl (never the key).
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone

from . import config
from .config import PROJECT_ROOT, RAG_DIR

PROMPT_PATH = PROJECT_ROOT / "prompts" / "reading_plan.system.txt"
LOG_PATH = RAG_DIR / "logs" / "reading_plans.jsonl"

FALLBACK_SYSTEM_PROMPT = (
    "You are the librarian of a personal technical book collection. Given numbered "
    "chapter references, write a concise Markdown reading plan with sections "
    "**Start here**, **Go deeper**, **Prerequisites**. Recommend only from the "
    "references and cite them as [n] with book, chapter and pages when given."
)

_client = None
_cache = {"available": False, "error": "", "at": 0.0}


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI

        # Some local servers ignore the key entirely, but the SDK requires one.
        _client = OpenAI(
            base_url=config.LLM_BASE_URL,
            api_key=config.LLM_API_KEY or "not-needed",
            timeout=90.0,
        )
    return _client


def reset_client() -> None:
    """Drop the cached client and availability probe (called after a
    settings change so new llm.* values hot-apply without a restart)."""
    global _client
    _client = None
    _cache["at"] = 0.0


def load_system_prompt() -> str:
    try:
        text = PROMPT_PATH.read_text(encoding="utf-8").strip()
        return text or FALLBACK_SYSTEM_PROMPT
    except OSError:
        return FALLBACK_SYSTEM_PROMPT


def llm_available() -> dict:
    """Cached probe of the endpoint: model list with the configured key.
    Skips the call when no key is configured for a remote endpoint; local
    servers (Ollama, LM Studio, ...) are probed with the placeholder key."""
    if time.time() - _cache["at"] < 30:
        return _cache
    if not config.LLM_API_KEY and not any(h in config.LLM_BASE_URL for h in ("localhost", "127.0.0.1", "::1")):
        _cache.update(available=False, error="no api_key configured", at=time.time())
        return _cache
    try:
        _get_client().models.list()
        _cache.update(available=True, error="", at=time.time())
    except Exception as exc:
        _cache.update(available=False, error=f"{type(exc).__name__}: {exc}"[:200], at=time.time())
    return _cache


def _format_references(groups: list[dict]) -> tuple[str, int]:
    """Excerpts grouped under book banners; chapters keep one continuous
    numbering [n] across groups so citations stay unambiguous."""
    parts: list[str] = []
    n = 0
    for g in groups[:6]:
        banner = f"=== Book: \"{g['book_title']}\""
        if g.get("authors"):
            banner += f" by {g['authors']}"
        banner += " ==="
        chapters = []
        for c in g["chapters"][:4]:
            n += 1
            pages = ""
            if c.get("page_start"):
                pages = f", pp. {c['page_start']}"
                if c.get("page_end") and c["page_end"] != c["page_start"]:
                    pages += f"-{c['page_end']}"
            chapters.append(
                f"[{n}] Chapter: \"{c['chapter']}\"{pages}\n    Excerpt: {c['snippet'][:500]}"
            )
        parts.append(banner + "\n" + "\n".join(chapters))
    return "\n\n".join(parts), n


def _count_chapters(groups: list[dict]) -> int:
    return sum(len(g["chapters"][:4]) for g in groups[:6])


def _log(entry: dict) -> None:
    """Dual-write the call to the JSONL file and the plans table."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass  # logging must never break search
    try:
        from . import store

        store.save_plan(entry)
    except Exception:
        pass


def reading_plan(query: str, groups: list[dict], chunks_count: int | None = None,
                 topics: list[str] | None = None) -> str | None:
    system = load_system_prompt()
    refs_text, num_refs = _format_references(groups)
    user = f"Topic: {query}\n\nReferences, grouped by book:\n\n{refs_text}"
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "base_url": config.LLM_BASE_URL,
        "model": config.LLM_MODEL,
        "query": query,
        "num_refs": num_refs,
        "chunks_count": chunks_count,
        "topics": topics or [],
        "user_message": user,
    }
    t0 = time.time()
    try:
        resp = _get_client().chat.completions.create(
            model=config.LLM_MODEL,
            messages=messages,
            temperature=0.2,
            max_tokens=900,
        )
        plan = (resp.choices[0].message.content or "").strip()
        entry.update(
            ok=True,
            latency_ms=round((time.time() - t0) * 1000),
            plan=plan,
            usage=resp.usage.model_dump() if resp.usage else None,
        )
        _log(entry)
        return plan or None
    except Exception as exc:
        entry.update(ok=False, latency_ms=round((time.time() - t0) * 1000),
                     error=f"{type(exc).__name__}: {exc}"[:300])
        _log(entry)
        return None
