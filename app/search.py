"""Hybrid semantic + lexical search over ingested book chapters.

Two retrieval sides, fused per chapter with Reciprocal Rank Fusion:

- vector: query embedding scored against the whole matrix (one BLAS call),
  top chunks aggregated per chapter;
- lexical: BM25 over the FTS5 index of the same chunks (exact terms,
  acronyms, rare words that embeddings blur).

An optional list of LLM-rewritten query variants contributes additional
ranking lists to the fusion. Display scores stay the raw vector similarity
(lexically-only hits are scored exactly against the matrix), so fusion
changes ordering without changing what the score means.
"""
from __future__ import annotations

import re
import time

import numpy as np

from . import store
from .ingest import embed_query
from .store import load_vectors

CHUNK_POOL = 48  # raw vectors pulled per query before chapter aggregation
RRF_K = 60       # standard reciprocal-rank-fusion constant

# Front-matter / back-matter chapters repeat every topic word (term frequency
# makes BM25 love them) without teaching anything. Demoted, not removed: an
# explicit query for one still surfaces it when nothing better exists.
# Short terms match exactly only — as prefixes they swallow real content
# chapters ("Index Structures and B-trees"); only the deliberately partial
# terms match by prefix.
_BOILERPLATE_EXACT = frozenset({
    "index", "cover", "contents", "glossary", "bibliography",
    "references", "symbols", "abbreviations", "copyright", "contributors",
    "preface", "foreword", "summary", "exercises", "outline", "roadmap",
})
_BOILERPLATE_PREFIX = (
    "table of contents", "about the author", "about this book",
    "acknowledg",
)


def is_boilerplate(chapter: str) -> bool:
    s = (chapter or "").strip().lower()
    return s in _BOILERPLATE_EXACT or s.startswith(_BOILERPLATE_PREFIX)


def _chapter_positions(meta: list[dict]) -> dict[tuple, tuple[int, int]]:
    """(book_id, chapter) -> (1-based position in the book, chapters in book).

    Chapter order within a book is a difficulty proxy (textbooks front-load
    foundations); it is exposed so the planner can order steps, never to
    filter results."""
    idx: dict[tuple, int] = {}
    for m in meta:
        key = (m["bid"], m["chapter"])
        ci = m.get("chapter_idx") or 0
        if key not in idx or ci < idx[key]:
            idx[key] = ci
    orders: dict[int, list[tuple[int, str]]] = {}
    for (bid, ch), ci in idx.items():
        orders.setdefault(bid, []).append((ci, ch))
    pos: dict[tuple, tuple[int, int]] = {}
    for bid, lst in orders.items():
        lst.sort()
        for i, (_, ch) in enumerate(lst):
            pos[(bid, ch)] = (i + 1, len(lst))
    return pos


def _tokens(q: str) -> list[str]:
    from .text_utils import tokenize

    return tokenize(q, drop_stopwords=False, min_len=2)


def _search_tokens(q: str) -> list[str]:
    from .text_utils import tokenize

    return tokenize(q, drop_stopwords=True, min_len=2)


def _vector_rank(qvec: np.ndarray, mat: np.ndarray, meta: list[dict],
                 qtoks: list[str], info: dict, chunk_ids: dict,
                 best_sim: dict, mentions: dict, pos: dict,
                 mask: np.ndarray | None) -> list[tuple]:
    """One vector ranking: pool the top chunks, aggregate per chapter, apply
    the title-keyword boost, return chapter keys best-first.

    `mask` (a scope filter) restricts BOTH the candidate pool and the ranking,
    so out-of-scope books can never leak into results as padding."""
    sims = mat @ qvec
    if mask is not None:
        cand = np.nonzero(mask)[0]
        if cand.size == 0:
            return []
        sims_c = sims[cand]
    else:
        cand = np.arange(len(sims))
        sims_c = sims
    pool_n = min(CHUNK_POOL, cand.size)
    top_idx = cand[np.argpartition(-sims_c, pool_n - 1)[:pool_n]]
    top_idx = top_idx[np.argsort(-sims[top_idx])]

    ranked: dict[tuple, float] = {}
    for i in top_idx:
        m = meta[int(i)]
        score = float(sims[int(i)])
        haystacks = ((m["title"] or "") + " " + (m["chapter"] or "")).lower()
        hits = sum(1 for t in qtoks if t in haystacks)
        if qtoks and hits:
            score += 0.10 * (hits / len(qtoks))  # title/chapter keyword boost
        key = (m["bid"], m["chapter"])
        if score > ranked.get(key, -1.0):
            ranked[key] = score
        if key not in info:
            p, total = pos.get(key, (0, 0))
            info[key] = {
                "book_id": m["bid"],
                "book_title": m["title"],
                "authors": m["authors"],
                "format": m["format"],
                "rel_path": m["rel_path"],
                "chapter": m["chapter"],
                "page_start": m["page_start"],
                "page_end": m["page_end"],
                "chapter_pos": p,
                "book_chapters": total,
                "pub_year": m.get("pub_year"),
                "doc_type": m.get("doc_type"),
                "code_density": m.get("code_density"),
                "snippet": re.sub(r"\s+", " ", m["text"]).strip()[:420],
            }
            chunk_ids[key] = []
        chunk_ids[key].append(int(i))
        prev = best_sim.get(key)
        if prev is None or float(sims[int(i)]) > prev:
            best_sim[key] = float(sims[int(i)])
        mentions[key] = mentions.get(key, 0) + 1
    return sorted(ranked, key=lambda k: -ranked[k])


def _lexical_rank(query: str, info: dict, chunk_ids: dict, pos: dict,
                  filters: dict | None, cid_to_row: dict[int, int]) -> list[tuple]:
    """One BM25 ranking, chapter keys best-first (first chunk seen wins the
    rank; a chapter appearing in several chunks is listed once).

    FTS returns chunks.id rowids; the matrix is a compacted array whose row
    i holds meta[i]["cid"], so rowids are translated to row indices here (a
    rowid with no matrix row simply contributes no scorable id)."""
    rows = store.lexical_rank(_search_tokens(query), filters=filters)
    seen: set[tuple] = set()
    ranking: list[tuple] = []
    for r in rows:
        key = (r["book_id"], r["chapter"])
        if key in seen:
            continue
        seen.add(key)
        ranking.append(key)
        row = cid_to_row.get(int(r["chunk_id"]))
        if row is not None:
            chunk_ids.setdefault(key, []).append(row)
        if key not in info:
            p, total = pos.get(key, (0, 0))
            info[key] = {
                "book_id": r["book_id"],
                "book_title": r["title"],
                "authors": r["authors"],
                "format": r["format"],
                "rel_path": r["rel_path"],
                "chapter": r["chapter"],
                "page_start": r["page_start"],
                "page_end": r["page_end"],
                "chapter_pos": p,
                "book_chapters": total,
                "pub_year": r.get("pub_year"),
                "doc_type": r.get("doc_type"),
                "code_density": r.get("code_density"),
                "snippet": r["snippet"],
            }
    return ranking


def search(query: str, k: int = 12, rewrites: list[str] | None = None,
           filters: dict | None = None, track: bool = True) -> dict:
    """`track=False` silences the live progress stages (used for the
    per-concept retrieval inside the plan builder, which labels stages
    itself)."""
    from contextlib import nullcontext

    from . import progress
    t0 = time.time()
    mat, meta = load_vectors()
    if mat.shape[0] == 0:
        return {"results": [], "ms": 0, "chunks_searched": 0}

    queries = [query] + [r for r in (rewrites or [])
                         if r and r.strip() and r != query]
    sc = (lambda l, k: progress.stage(l, k)) if track else (lambda l, k: nullcontext())
    with sc("embedding query", "embed"):
        qvecs = [embed_query(q) for q in queries]
    qtoks = _tokens(query)

    allowed = store.allowed_book_ids(filters)
    mask = None
    if allowed is not None:
        bids = np.array([m["bid"] for m in meta])
        mask = np.isin(bids, np.array(sorted(allowed)) if allowed else [-1])

    rankings: list[list[tuple]] = []
    info: dict[tuple, dict] = {}
    chunk_ids: dict[tuple, list[int]] = {}
    best_sim: dict[tuple, float] = {}
    mentions: dict[tuple, int] = {}
    pos = _chapter_positions(meta)
    cid_to_row = {int(m["cid"]): i for i, m in enumerate(meta)
                  if m.get("cid") not in (None, -1)}
    with sc("searching ingested documents", "search"):
        for q, qvec in zip(queries, qvecs):
            rankings.append(_vector_rank(qvec, mat, meta, qtoks, info,
                                         chunk_ids, best_sim, mentions, pos, mask))
            rankings.append(_lexical_rank(q, info, chunk_ids, pos, filters, cid_to_row))

    # Reciprocal Rank Fusion across all ranking lists
    fused: dict[tuple, float] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            fused[key] = fused.get(key, 0.0) + 1.0 / (RRF_K + rank)
    for key, score in fused.items():
        if is_boilerplate(info[key]["chapter"]):
            fused[key] = score * 0.25
    ordered = sorted(fused, key=lambda key: -fused[key])

    # diversity: at most 4 chapters per book so other books stay visible
    per_book: dict[int, int] = {}
    diverse: list[tuple] = []
    for key in ordered:
        r = info[key]
        if per_book.get(r["book_id"], 0) >= 4:
            continue
        per_book[r["book_id"]] = per_book.get(r["book_id"], 0) + 1
        diverse.append(key)

    results = []
    for key in diverse[:k]:
        r = dict(info[key])
        r["mentions"] = mentions.get(key, 1)
        if key in best_sim:
            r["score"] = best_sim[key]
        else:
            # lexical-only hit: score it exactly against every query variant
            ids = chunk_ids.get(key) or []
            r["score"] = (max(float((mat[ids] @ qv).max()) for qv in qvecs)
                          if ids else 0.0)
        results.append(r)

    groups: dict[int, dict] = {}
    for r in results:
        g = groups.get(r["book_id"])
        if g is None:
            g = groups[r["book_id"]] = {
                "book_id": r["book_id"],
                "book_title": r["book_title"],
                "authors": r["authors"],
                "format": r["format"],
                "rel_path": r["rel_path"],
                "pub_year": r.get("pub_year"),
                "doc_type": r.get("doc_type"),
                "code_density": r.get("code_density"),
                "best_score": r["score"],
                "chapters": [],
            }
        g["chapters"].append({
            "chapter": r["chapter"],
            "page_start": r["page_start"],
            "page_end": r["page_end"],
            "chapter_pos": r["chapter_pos"],
            "book_chapters": r["book_chapters"],
            "score": r["score"],
            "snippet": r["snippet"],
            "mentions": r["mentions"],
        })

    return {
        "results": results,
        "groups": list(groups.values()),
        "ms": round((time.time() - t0) * 1000),
        "chunks_searched": int(mat.shape[0]),
    }