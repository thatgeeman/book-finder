"""Optional Ollama integration: turn retrieved chapters into a study plan.

Completely optional — when Ollama isn't running the app works fine with pure
retrieval. Checked lazily with a short timeout so it never blocks search.
"""
from __future__ import annotations

import time

import httpx

from .config import OLLAMA_MODEL, OLLAMA_URL

_CACHE = {"ok": False, "at": 0.0, "models": []}


def ollama_available() -> dict:
    if time.time() - _CACHE["at"] < 30:
        return _CACHE
    try:
        r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=2.0)
        models = [m.get("name", "") for m in r.json().get("models", [])]
        _CACHE.update(ok=True, at=time.time(), models=models)
    except Exception:
        _CACHE.update(ok=False, at=time.time(), models=[])
    return _CACHE


def reading_plan(query: str, results: list[dict]) -> str | None:
    if not ollama_available()["ok"]:
        return None
    excerpts = []
    for i, r in enumerate(results[:12], 1):
        pages = ""
        if r.get("page_start"):
            pages = f", pp. {r['page_start']}" + (
                f"-{r['page_end']}" if r.get("page_end") and r["page_end"] != r["page_start"] else ""
            )
        excerpts.append(
            f"[{i}] Book: \"{r['book_title']}\""
            + (f" by {r['authors']}" if r.get("authors") else "")
            + f" | Chapter: \"{r['chapter']}\"{pages}\nExcerpt: {r['snippet'][:500]}"
        )
    prompt = (
        "You are a librarian for a personal technical book collection. The user wants to learn "
        f"about: \"{query}\".\n\nBelow are the most relevant chapter excerpts found by semantic "
        "search across their library. Write a concise reading plan in Markdown:\n"
        "1. **Start here**: the single best chapter to read first, and one sentence why.\n"
        "2. **Go deeper**: 1-3 follow-up chapters.\n"
        "3. **Prerequisites**: preparatory chapters to read first IF the excerpts suggest "
        "background is needed (otherwise say none).\n\n"
        "Cite every recommendation as: book title, chapter title, page numbers when given, "
        "and the [n] reference. Be terse; no generic advice; only recommend from the list.\n\n"
        + "\n\n".join(excerpts)
    )
    try:
        r = httpx.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
            },
            timeout=180.0,
        )
        return r.json()["message"]["content"]
    except Exception:
        return None
