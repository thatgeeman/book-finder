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

from . import llm
from .search import CHUNK_POOL, search

MAX_CONCEPTS = 7


def build_learning_path(query: str, k_per_concept: int | None = None,
                        max_concepts: int = MAX_CONCEPTS,
                        chunks_count: int | None = None) -> dict:
    """Returns {"plan": str|None, "meta": {...}, "per_concept": [...]}.

    No cap on chapters per concept: each concept gets the full result set the
    search returns (pool-bounded), deduplicated across concepts."""
    meta = llm.plan_concepts(query)
    concepts = meta.get("concepts", [])[:max_concepts]

    per_concept = []
    seen: set = set()
    for c in concepts:
        res = search(c["concept"], k=k_per_concept or CHUNK_POOL)
        chapters = []
        for g in res.get("groups", []):
            for ch in g.get("chapters", []):
                key = (g["book_id"], ch["chapter"])
                if key in seen:
                    continue
                seen.add(key)
                chapters.append({
                    "book_title": g["book_title"],
                    "authors": g.get("authors"),
                    "chapter": ch["chapter"],
                    "page_start": ch.get("page_start"),
                    "page_end": ch.get("page_end"),
                    "snippet": ch["snippet"],
                })
        per_concept.append({
            "concept": c["concept"],
            "why": c.get("why", ""),
            "depends_on": c.get("depends_on", []),
            "chapters": chapters,
        })

    plan = llm.synthesize_path(query, meta, per_concept, chunks_count=chunks_count)
    return {"plan": plan, "meta": meta, "per_concept": per_concept}