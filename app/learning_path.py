"""Agentic learning-path planner.

Turns a question — which may state the reader's background — into a
dependency-ordered reading path:

1. plan   (LLM)  decompose the goal into prerequisite concepts, noting what
                 the reader already knows so those are skipped;
2. search (embeddings) retrieve chapters for each concept and dedupe;
3. synth  (LLM)  write a cited, dependency-ordered path from those chapters.

Falls back gracefully: if planning fails, the query itself becomes the single
concept (plain retrieval + synthesis); if a concept matches nothing, the
synthesizer is told so rather than forcing a bad recommendation.
"""
from __future__ import annotations

import threading
import time

from . import config
from . import llm
from .search import CHUNK_POOL, is_boilerplate, search

MAX_CONCEPTS = 7

# Live progress for the UI while a path is being built. Keyed by a per-request
# token so concurrent builds never clobber each other's active flag; the UI
# shows the most recent build.
_ACTIVE: dict[float, list] = {}  # token (start time) -> [stage, query]
_ACTIVE_LOCK = threading.Lock()


def _set_stage(token: float, stage: str) -> None:
    with _ACTIVE_LOCK:
        if token in _ACTIVE:
            _ACTIVE[token][0] = stage


def get_status() -> dict:
    with _ACTIVE_LOCK:
        tokens = sorted(_ACTIVE)
        if not tokens:
            return {"active": False, "stage": "", "query": "", "started_at": 0.0}
        token = tokens[-1]
        stage, query = _ACTIVE[token]
        return {"active": True, "stage": stage, "query": query,
                "started_at": token, "elapsed_s": round(time.time() - token, 1)}


def _topo_order(concepts: list[dict]) -> list[dict]:
    """Validate the dependency graph independently of the planner's ordering.

    Kahn topological sort over the `depends_on` edges (matched
    case-insensitively against the concept list; dangling edges dropped).
    Ties break by planner order; a cycle never deadlocks — the first
    planner-ordered leftover node is emitted with its remaining deps
    treated as satisfied."""
    by_name = {c["concept"].strip().lower(): c for c in concepts}
    dep_ids: dict[int, set[int]] = {}
    for c in concepts:
        ds = set()
        for d in c.get("depends_on") or []:
            if isinstance(d, str):
                target = by_name.get(d.strip().lower())
                if target is not None and target is not c:
                    ds.add(id(target))
        dep_ids[id(c)] = ds

    ordered: list[dict] = []
    emitted: set[int] = set()
    remaining = list(concepts)
    while remaining:
        ready = [c for c in remaining if not (dep_ids[id(c)] - emitted)]
        if not ready:
            ready = [remaining[0]]  # cycle: break by emitting the first leftover
        c = ready[0]
        ordered.append(c)
        emitted.add(id(c))
        remaining.remove(c)
    return ordered


def build_learning_path(query: str, k_per_concept: int | None = None,
                        max_concepts: int = MAX_CONCEPTS,
                        chunks_count: int | None = None,
                        filters: dict | None = None) -> dict:
    """Returns {"plan": str|None, "meta": {...}, "per_concept": [...],
    "plan_ms": total elapsed}.

    No cap on chapters per concept: each concept gets the full result set the
    search returns (pool-bounded), deduplicated across concepts."""
    import datetime as _dt

    t0 = time.time()
    with _ACTIVE_LOCK:
        _ACTIVE[t0] = ["planning prerequisite concepts", query]
    try:
        result = _build(query, k_per_concept, max_concepts, chunks_count, t0, filters)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.pop(t0, None)
    result["plan_ms"] = round((time.time() - t0) * 1000)
    # record the total pipeline elapsed time alongside the per-call logs
    llm._log({
        "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "base_url": config.LLM_BASE_URL,
        "model": config.LLM_MODEL,
        "query": query,
        "pipeline": "learning_path_total",
        "ok": bool(result.get("plan")),
        "latency_ms": result["plan_ms"],
        "concepts": [pc["concept"] for pc in result["per_concept"]],
    })
    return result


def _build(query: str, k_per_concept: int | None, max_concepts: int,
           chunks_count: int | None, token: float,
           filters: dict | None = None) -> dict:
    meta = llm.plan_concepts(query)
    # validate the dependency graph before trusting the planner's ordering
    concepts = _topo_order(meta.get("concepts", [])[:max_concepts])

    per_concept = []
    seen: set = set()
    n = len(concepts)
    for ci, c in enumerate(concepts):
        _set_stage(token, f"retrieving chapters ({ci + 1}/{n}): {c['concept']}")
        res = search(c["concept"], k=k_per_concept or CHUNK_POOL,
                     filters=filters)
        chapters = []
        for g in res.get("groups", []):
            for ch in g.get("chapters", []):
                # front/back-matter is never a good reading recommendation;
                # plain search keeps it (demoted), the path drops it
                if is_boilerplate(ch["chapter"]):
                    continue
                key = (g["book_id"], ch["chapter"])
                if key in seen:
                    continue
                seen.add(key)
                chapters.append({
                    "book_id": g["book_id"],
                    "book_title": g["book_title"],
                    "authors": g.get("authors"),
                    "format": g.get("format"),
                    "rel_path": g.get("rel_path"),
                    "chapter": ch["chapter"],
                    "page_start": ch.get("page_start"),
                    "page_end": ch.get("page_end"),
                    "chapter_pos": ch.get("chapter_pos"),
                    "book_chapters": ch.get("book_chapters"),
                    "score": ch.get("score"),
                    "snippet": ch["snippet"],
                })
        per_concept.append({
            "concept": c["concept"],
            "why": c.get("why", ""),
            "depends_on": c.get("depends_on", []),
            "chapters": chapters,
        })

    # one continuous numbering across all retrieved references; the same
    # numbers are cited by the synthesizer and shown on the UI result blocks
    refs = _assign_refs(per_concept)

    _set_stage(token, "synthesizing reading path")
    # scope-filtered runs must not write into the unscoped plan cache
    plan = llm.synthesize_path(query, meta, per_concept, chunks_count=chunks_count,
                               persist=not filters)
    return {"plan": plan, "meta": meta, "per_concept": per_concept, "refs": refs}


def _assign_refs(per_concept: list[dict]) -> list[dict]:
    refs = []
    n = 0
    for pc in per_concept:
        for ch in pc["chapters"]:
            n += 1
            ch["ref_n"] = n
            refs.append({
                "n": n, "concept": pc["concept"],
                "book_id": ch.get("book_id"), "book_title": ch.get("book_title"),
                "authors": ch.get("authors"), "format": ch.get("format"),
                "rel_path": ch.get("rel_path"), "chapter": ch.get("chapter"),
                "page_start": ch.get("page_start"), "page_end": ch.get("page_end"),
                "score": ch.get("score"), "snippet": ch.get("snippet"),
            })
    return refs


def enhance_from_results(query: str, results: dict,
                         chunks_count: int | None = None,
                         k_per_concept: int = 6) -> dict:
    """AI-enhance a stored plain search WITHOUT re-querying the index.

    The concept planning is identical to the live pipeline, but instead of
    per-concept retrieval the stored result chapters are assigned to concepts
    by embedding similarity (concept phrase vs chapter snippet); the same
    synthesis then runs over those references and the plan lands in the AI
    plans history."""
    t0 = time.time()
    with _ACTIVE_LOCK:
        _ACTIVE[t0] = ["planning prerequisite concepts", query]
    try:
        result = _enhance(query, results, chunks_count, k_per_concept, t0)
    finally:
        with _ACTIVE_LOCK:
            _ACTIVE.pop(t0, None)
    result["plan_ms"] = round((time.time() - t0) * 1000)
    return result


def _enhance(query: str, results: dict, chunks_count: int | None,
             k: int, token: float) -> dict:
    meta = llm.plan_concepts(query)
    concepts = _topo_order(meta.get("concepts", [])[:MAX_CONCEPTS])

    pool: list[dict] = []
    seen: set = set()
    for g in results.get("groups") or []:
        for ch in g.get("chapters", []):
            if is_boilerplate(ch.get("chapter") or ""):
                continue
            key = (g.get("book_id"), ch.get("chapter"))
            if key in seen:
                continue
            seen.add(key)
            pool.append({
                "book_id": g.get("book_id"), "book_title": g.get("book_title"),
                "authors": g.get("authors"), "format": g.get("format"),
                "rel_path": g.get("rel_path"), "chapter": ch.get("chapter"),
                "page_start": ch.get("page_start"), "page_end": ch.get("page_end"),
                "score": ch.get("score"), "snippet": ch.get("snippet") or "",
            })
    if not pool:
        return {"plan": None, "meta": meta, "per_concept": [], "refs": []}

    import numpy as np

    from .ingest import embed_query

    _set_stage(token, "matching stored chapters to concepts")
    concept_vecs = np.stack([embed_query(c["concept"]) for c in concepts])
    # embed via the query-path model (its own session, LRU-cached) so we never
    # share the ingest embedders' non-thread-safe sessions
    snip_vecs = np.stack([embed_query(p["snippet"] or " ") for p in pool])

    per_concept = []
    used: set = set()
    for ci, c in enumerate(concepts):
        sims = snip_vecs @ concept_vecs[ci]
        chapters = []
        for i in np.argsort(-sims):
            if len(chapters) >= k or sims[i] < 0.25:
                break
            p = pool[int(i)]
            key = (p["book_id"], p["chapter"])
            if key in used:
                continue
            used.add(key)
            chapters.append(dict(p))
        per_concept.append({
            "concept": c["concept"], "why": c.get("why", ""),
            "depends_on": c.get("depends_on", []), "chapters": chapters,
        })

    refs = _assign_refs(per_concept)
    _set_stage(token, "synthesizing reading path")
    plan = llm.synthesize_path(query, meta, per_concept, chunks_count=chunks_count)
    return {"plan": plan, "meta": meta, "per_concept": per_concept, "refs": refs}