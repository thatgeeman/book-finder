"""Semantic search over ingested book chapters."""
from __future__ import annotations

import re
import time

import numpy as np

from .ingest import embed_query
from .store import load_vectors

CHUNK_POOL = 48  # raw vectors pulled per query before chapter aggregation


def _tokens(q: str) -> list[str]:
    from .text_utils import tokenize

    return tokenize(q, drop_stopwords=False, min_len=2)


def search(query: str, k: int = 12) -> dict:
    t0 = time.time()
    mat, meta = load_vectors()
    if mat.shape[0] == 0:
        return {"results": [], "ms": 0, "chunks_searched": 0}

    qvec = embed_query(query)
    sims = mat @ qvec
    pool_n = min(CHUNK_POOL, len(sims))
    top_idx = np.argpartition(-sims, pool_n - 1)[:pool_n]
    top_idx = top_idx[np.argsort(-sims[top_idx])]

    qtoks = _tokens(query)
    chapters: dict[tuple, dict] = {}
    for i in top_idx:
        m = meta[int(i)]
        score = float(sims[int(i)])
        haystacks = ((m["title"] or "") + " " + (m["chapter"] or "")).lower()
        hits = sum(1 for t in qtoks if t in haystacks)
        if qtoks and hits:
            score += 0.10 * (hits / len(qtoks))  # title/chapter keyword boost
        key = (m["bid"], m["chapter"])
        entry = chapters.get(key)
        if entry is None:
            snippet = re.sub(r"\s+", " ", m["text"]).strip()
            chapters[key] = {
                "book_id": m["bid"],
                "book_title": m["title"],
                "authors": m["authors"],
                "format": m["format"],
                "rel_path": m["rel_path"],
                "chapter": m["chapter"],
                "page_start": m["page_start"],
                "page_end": m["page_end"],
                "score": score,
                "snippet": snippet[:420],
            }
        elif score > entry["score"]:
            entry["score"] = score
        chapters[key]["mentions"] = chapters[key].get("mentions", 0) + 1

    results = sorted(chapters.values(), key=lambda r: -r["score"])
    # diversity: at most 4 chapters per book so other books stay visible
    per_book: dict[int, int] = {}
    diverse = []
    for r in results:
        if per_book.get(r["book_id"], 0) >= 4:
            continue
        per_book[r["book_id"]] = per_book.get(r["book_id"], 0) + 1
        r["mentions"] = r.get("mentions", 1)
        diverse.append(r)
    groups: dict[int, dict] = {}
    for r in diverse[:k]:  # already score-sorted and capped at 4/book
        g = groups.get(r["book_id"])
        if g is None:
            g = groups[r["book_id"]] = {
                "book_id": r["book_id"],
                "book_title": r["book_title"],
                "authors": r["authors"],
                "format": r["format"],
                "rel_path": r["rel_path"],
                "best_score": r["score"],
                "chapters": [],
            }
        g["chapters"].append(
            {
                "chapter": r["chapter"],
                "page_start": r["page_start"],
                "page_end": r["page_end"],
                "score": r["score"],
                "snippet": r["snippet"],
                "mentions": r["mentions"],
            }
        )

    return {
        "results": diverse[:k],
        "groups": list(groups.values()),
        "ms": round((time.time() - t0) * 1000),
        "chunks_searched": int(mat.shape[0]),
    }
