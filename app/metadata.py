"""Book metadata derivation: publication year, doc type, code density,
technicality — offline heuristics only, no LLM.

Used at ingest time and by the startup backfill for books indexed before
these columns existed. Everything here is a *signal*, never a hard filter on
its own: the UI scopes searches with these fields, the planner sees them.
"""
from __future__ import annotations

import re
from pathlib import Path

# "(2022)" / "(2022 ed.)" style years in filenames and titles
_YEAR_RE = re.compile(r"\((19|20)(\d{2})\b")

# lines/chunks that look like code
_CODE_RE = re.compile(
    r"(def \w+\s*\(|class \w+[\(:]|import \w+|from \S+ import|#include|"
    r"function \w+\s*\(|console\.log|print\(|=>|;\s*$|\w+\.\w+\([^)]*\))"
)

# math-ish notation, for the technicality signal
_MATH_RE = re.compile(r"[=∑∫≤≥±×√∞]|\\(frac|sum|alpha|beta)|\d+\.\d+")

# "Author - Title (year).pdf" library convention
_AUTHOR_RE = re.compile(r"^(?P<auth>[^-,]{2,80}?)\s+-\s+.+")


def extract_year(rel_path: str, title: str) -> int | None:
    for src in (rel_path, title or ""):
        m = _YEAR_RE.search(src or "")
        if m:
            year = int(m.group(1) + m.group(2))
            if 1950 <= year <= 2030:
                return year
    return None


def authors_from_filename(rel_path: str) -> str | None:
    stem = Path(rel_path).name.rsplit(".", 1)[0]
    m = _AUTHOR_RE.match(stem)
    return m.group("auth").strip() if m else None


def doc_type(rel_path: str, title: str, page_count: int) -> str:
    hay = f"{rel_path} {title or ''}".lower()
    if any(k in hay for k in ("arxiv", "doi.org", "cheat sheet", "blog",
                              "lecture notes", "crash course")):
        return "paper" if "arxiv" in hay or "doi.org" in hay else "notes"
    if page_count and page_count <= 30:
        return "paper"
    return "book"


def code_density(texts: list[str]) -> float:
    """Fraction of chunks containing code-like lines (0..1)."""
    if not texts:
        return 0.0
    hits = sum(1 for t in texts if _CODE_RE.search(t))
    return round(hits / len(texts), 2)


def technicality(code: float, texts: list[str]) -> float:
    """max(code density, math-notation density) — a 0..1 'how technical' signal."""
    if not texts:
        return code
    math = sum(1 for t in texts if _MATH_RE.search(t)) / len(texts)
    return round(max(code, math), 2)


def derive(rel_path: str, title: str, authors: str | None, page_count: int,
           texts: list[str]) -> dict:
    """All derived metadata for one book. `authors` keeps the extracted value
    when present, falling back to the filename convention."""
    code = code_density(texts)
    return {
        "pub_year": extract_year(rel_path, title),
        "doc_type": doc_type(rel_path, title, page_count or 0),
        "code_density": code,
        "technical": technicality(code, texts),
        "authors": (authors or "").strip() or authors_from_filename(rel_path),
    }