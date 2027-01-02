"""Reading-plan synthesis through any OpenAI-compatible chat endpoint.

Works with OpenAI, Azure-style gateways, OpenRouter, vLLM, LM Studio, and
Ollama (base_url=http://localhost:11434/v1). Fully optional: when the
endpoint is unreachable or the key is rejected, the app falls back to plain
retrieval. The system prompt lives in prompts/reading_plan.system.txt and
every call is logged to <rag_dir>/logs/reading_plans.jsonl (never the key).
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone

from . import config
from . import progress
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
# guards the in-flight availability probe (see llm_available)
_probe_lock = threading.Lock()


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
    if not _probe_lock.acquire(blocking=False):
        # a probe is already in flight: hand back the current (possibly stale)
        # cache instead of piling every request onto a slow or dead endpoint
        return _cache
    try:
        _get_client().models.list()
        _cache.update(available=True, error="", at=time.time())
    except Exception as exc:
        _cache.update(available=False, error=f"{type(exc).__name__}: {exc}"[:200], at=time.time())
    finally:
        _probe_lock.release()
    return _cache


def _format_references(groups: list[dict]) -> tuple[str, int, list[dict]]:
    """Excerpts grouped under book banners; chapters keep one continuous
    numbering [n] across groups so citations stay unambiguous. Also returns
    the machine-readable refs under the same numbering, so stored plans can
    linkify their [n] citations in history."""
    parts: list[str] = []
    refs: list[dict] = []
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
            refs.append({
                "n": n, "book_id": g.get("book_id"),
                "book_title": g.get("book_title"), "authors": g.get("authors"),
                "format": g.get("format"), "rel_path": g.get("rel_path"),
                "chapter": c.get("chapter"), "page_start": c.get("page_start"),
                "page_end": c.get("page_end"),
                "snippet": (c.get("snippet") or "")[:300],
            })
        parts.append(banner + "\n" + "\n".join(chapters))
    return "\n\n".join(parts), n, refs


def _count_chapters(groups: list[dict]) -> int:
    return sum(len(g["chapters"][:4]) for g in groups[:6])


def _log(entry: dict, persist: bool = True) -> None:
    """Dual-write the call to the JSONL file and the plans table. `persist`
    is False for scope-filtered runs, whose plan must not poison the
    unscoped plan cache (the cache key carries no scope)."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError:
        pass  # logging must never break search
    if not persist:
        return
    try:
        from . import store

        store.save_plan(entry)
    except Exception:
        pass


def reading_plan(query: str, groups: list[dict], chunks_count: int | None = None,
                 topics: list[str] | None = None) -> str | None:
    system = load_system_prompt()
    refs_text, num_refs, refs = _format_references(groups)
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
        # single-pass plans cite [n] the same way the agentic ones do; store
        # the refs so history can linkify them (and the drawer can open them)
        "plan_meta": {"refs": refs},
    }
    t0 = time.time()
    try:
        with progress.stage("synthesizing plan (single pass)", "synth1"):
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


# ---------------------------------------------------------------------------
# agentic learning path: plan concepts -> retrieve per concept -> synthesize
# ---------------------------------------------------------------------------

PLAN_PROMPT_PATH = PROJECT_ROOT / "prompts" / "learning_path.plan.txt"
SYNTH_PROMPT_PATH = PROJECT_ROOT / "prompts" / "learning_path.synthesize.txt"

PLAN_FALLBACK = (
    "You are a learning-path planner. Given a learner's goal and background, "
    'reply with JSON only: {"goal": str, "already_known": [str], "concepts": '
    '[{"concept": str, "why": str, "depends_on": [str]}]}. 2-7 concepts, '
    "prerequisite-first, skipping what the learner already knows. Each concept "
    "must be a short searchable phrase."
)
SYNTH_FALLBACK = (
    "You are a librarian. Given a goal, the concepts a learner needs (in order), "
    "and numbered chapter excerpts, write a concise Markdown reading path ordered "
    "by dependency, citing references as [n]. Skip concepts the learner knows."
)


def _load_prompt(path, fallback: str) -> str:
    try:
        text = path.read_text(encoding="utf-8").strip()
        return text or fallback
    except OSError:
        return fallback


def _chat(messages, max_tokens: int = 900, temperature: float = 0.2):
    return _get_client().chat.completions.create(
        model=config.LLM_MODEL, messages=messages,
        temperature=temperature, max_tokens=max_tokens)


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM reply (tolerates code fences
    and surrounding prose)."""
    text = text.strip()
    lines = text.splitlines()
    if lines and lines[0].strip().startswith("```"):
        text = "\n".join(lines[1:])
        if text.rstrip().endswith("```"):
            text = text.rstrip()[:-3]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in reply")
    return json.loads(text[start:end + 1])


def plan_concepts(query: str) -> dict:
    """LLM call #1: decompose the question into prerequisite concepts, given
    what the learner already knows. Never raises — on any failure it falls back
    to a single concept equal to the query (degrading to plain retrieval)."""
    fallback = {"goal": query, "already_known": [],
                "concepts": [{"concept": query, "why": "", "depends_on": []}]}
    system = _load_prompt(PLAN_PROMPT_PATH, PLAN_FALLBACK)
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": query}]
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "base_url": config.LLM_BASE_URL,
        "model": config.LLM_MODEL,
        "query": query,
        "pipeline": "plan_concepts",
    }
    t0 = time.time()
    try:
        data = None
        last_err = None
        for max_tokens in (800, 4000):
            resp = _chat(messages, max_tokens=max_tokens, temperature=0.1)
            content = (resp.choices[0].message.content or "").strip()
            if not content:
                continue  # reasoning model burned the budget on hidden tokens
            try:
                data = _extract_json(content)
                break
            except (ValueError, json.JSONDecodeError) as exc:
                last_err = exc  # truncated/malformed JSON; retry with more room
        if data is None:
            raise last_err or ValueError("no usable JSON in reply")
        concepts = data.get("concepts")
        if not isinstance(concepts, list):
            entry.update(ok=False, latency_ms=round((time.time() - t0) * 1000),
                         error="no concepts array in reply")
            _log(entry)
            return fallback
        clean = []
        for c in concepts:
            if isinstance(c, dict) and str(c.get("concept", "")).strip():
                dep = c.get("depends_on", [])
                clean.append({
                    "concept": str(c["concept"]).strip()[:120],
                    "why": str(c.get("why", "")).strip()[:300],
                    "depends_on": [str(x).strip() for x in dep][:8]
                    if isinstance(dep, list) else [],
                })
        if not clean:
            entry.update(ok=False, latency_ms=round((time.time() - t0) * 1000),
                         error="no usable concepts in reply")
            _log(entry)
            return fallback
        known = data.get("already_known", [])
        entry.update(ok=True, latency_ms=round((time.time() - t0) * 1000),
                     concepts=[c["concept"] for c in clean],
                     already_known=known if isinstance(known, list) else [],
                     usage=resp.usage.model_dump() if resp.usage else None)
        _log(entry)
        return {
            "goal": str(data.get("goal", query)).strip()[:200],
            "already_known": [str(x).strip() for x in known][:10]
            if isinstance(known, list) else [],
            "concepts": clean,
        }
    except Exception as exc:
        entry.update(ok=False, latency_ms=round((time.time() - t0) * 1000),
                     error=f"{type(exc).__name__}: {exc}"[:300])
        _log(entry)
        return fallback


REWRITE_PROMPT_PATH = PROJECT_ROOT / "prompts" / "search.rewrite.txt"

REWRITE_FALLBACK = (
    'You expand a search query for a book library. Respond with JSON only: '
    '{"queries": ["variant one", "variant two"]} with 2-4 short alternative '
    'search phrases (synonyms, related terminology).'
)


def rewrite_query(query: str) -> list[str]:
    """LLM-assisted query rewriting for retrieval: returns the original query
    first, then alternative search phrases (synonyms, related terminology)
    that the hybrid retriever fuses via RRF. Never raises — on any failure it
    returns [query], degrading to single-query retrieval."""
    fallback = [query]
    system = _load_prompt(REWRITE_PROMPT_PATH, REWRITE_FALLBACK)
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "base_url": config.LLM_BASE_URL,
        "model": config.LLM_MODEL,
        "query": query,
        "pipeline": "rewrite",
    }
    t0 = time.time()
    try:
        resp = _chat([{"role": "system", "content": system},
                      {"role": "user", "content": query}],
                     max_tokens=300, temperature=0.3)
        data = _extract_json((resp.choices[0].message.content or "").strip())
        variants = data.get("queries")
        if not isinstance(variants, list):
            raise ValueError("no queries list in reply")
        out = [query]
        for v in variants:
            v = str(v).strip()
            if v and v != query and v not in out:
                out.append(v)
        out = out[:4]
        entry.update(ok=True, latency_ms=round((time.time() - t0) * 1000),
                     queries=out)
        _log(entry)
        return out
    except Exception as exc:
        entry.update(ok=False, latency_ms=round((time.time() - t0) * 1000),
                     error=f"{type(exc).__name__}: {exc}"[:300])
        _log(entry)
        return fallback


def _refs_from_concepts(per_concept: list[dict]) -> list[dict]:
    """Flat reference list (same numbering the chapters carry in ref_n), so a
    cached plan can re-link its citations on replay."""
    refs = []
    for pc in per_concept:
        for ch in pc.get("chapters", []):
            refs.append({
                "n": ch.get("ref_n"), "concept": pc["concept"],
                "book_id": ch.get("book_id"), "book_title": ch.get("book_title"),
                "authors": ch.get("authors"), "format": ch.get("format"),
                "rel_path": ch.get("rel_path"), "chapter": ch.get("chapter"),
                "page_start": ch.get("page_start"), "page_end": ch.get("page_end"),
                "score": ch.get("score"), "snippet": ch.get("snippet"),
            })
    return refs


def _format_concept_references(per_concept: list[dict]) -> tuple[str, int]:
    """Numbered chapter excerpts grouped under their concept heading.

    Wires the dependency graph into the prompt: headings list explicit
    prerequisites, chapters carry their book position (a difficulty proxy),
    and "builds on [n]" notes link a chapter to earlier chapters of its
    prerequisite concepts in the same book — the order-wise and semantic
    relationship between concepts at chapter level."""
    parts = []
    n = 0
    refnum: dict[tuple, int] = {}  # (concept, book_id, chapter) -> reference number
    dep_by_name = {p["concept"].strip().lower(): p for p in per_concept}
    for pc in per_concept:
        header = f"### Concept: {pc['concept']}"
        deps = [d for d in (pc.get("depends_on") or [])
                if isinstance(d, str) and d.strip()]
        if deps:
            header += f" (depends on: {', '.join(deps)})"
        if pc.get("why"):
            header += f" — {pc['why']}"
        lines = [header]
        chapters = pc.get("chapters", [])
        if not chapters:
            lines.append("(no matching chapters found in the library)")
        for ch in chapters:
            n = ch.get("ref_n") or n + 1
            pages = ""
            if ch.get("page_start"):
                pages = f", pp. {ch['page_start']}"
                if ch.get("page_end") and ch["page_end"] != ch["page_start"]:
                    pages += f"-{ch['page_end']}"
            pos = ""
            if ch.get("chapter_pos") and ch.get("book_chapters"):
                pos = f" (book ch. {ch['chapter_pos']} of {ch['book_chapters']})"
            author = f" by {ch['authors']}" if ch.get("authors") else ""
            builds = _builds_on(ch, pc, dep_by_name, refnum)
            if builds:
                pos += f"; builds on {builds}"
            lines.append(
                f"[{n}] {ch['book_title']}{author}, \"{ch['chapter']}\"{pages}{pos}\n"
                f"    Excerpt: {ch['snippet'][:400]}")
            refnum[(pc["concept"].strip().lower(), ch.get("book_id"),
                    ch["chapter"])] = n
        parts.append("\n".join(lines))
    return "\n\n".join(parts), n


def _builds_on(ch: dict, pc: dict, dep_by_name: dict, refnum: dict) -> str:
    """Reference numbers of earlier prerequisite-chapter hits in the same book.

    Prerequisite concepts render first (validated topological order), so
    their reference numbers are already assigned when this runs."""
    if not pc.get("depends_on"):
        return ""
    pos = ch.get("chapter_pos") or 0
    if not pos:
        return ""
    nums: list[int] = []
    for d in pc["depends_on"]:
        dep = dep_by_name.get(str(d).strip().lower())
        if not dep:
            continue
        for pch in dep.get("chapters", []):
            if pch.get("book_id") != ch.get("book_id"):
                continue
            ppos = pch.get("chapter_pos") or 0
            if ppos and ppos < pos:
                num = refnum.get((dep["concept"].strip().lower(),
                                  pch.get("book_id"), pch["chapter"]))
                if num and num not in nums:
                    nums.append(num)
    return ", ".join(f"[{x}]" for x in nums[:3])


def synthesize_path(query: str, meta: dict, per_concept: list[dict],
                    chunks_count: int | None = None,
                    persist: bool = True) -> str | None:
    """LLM call #2: synthesize a dependency-ordered reading path from the
    per-concept retrieved references, citing them and skipping known concepts."""
    system = _load_prompt(SYNTH_PROMPT_PATH, SYNTH_FALLBACK)
    refs_text, num_refs = _format_concept_references(per_concept)
    concepts_line = " -> ".join(pc["concept"] for pc in per_concept)
    edges = "; ".join(
        f"'{pc['concept']}' depends on {', '.join(pc['depends_on'])}"
        for pc in per_concept if pc.get("depends_on"))
    graph_line = edges or "none — planner returned no explicit edges"
    known = ", ".join(meta.get("already_known", [])) or "none stated"
    user = (
        f"Goal and background: {query}\n"
        f"Learner already knows: {known}\n"
        f"Concepts to cover, in validated order: {concepts_line}\n"
        f"Explicit dependency edges: {graph_line}\n\n"
        f"Retrieved chapters:\n\n{refs_text}"
    )
    entry = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "base_url": config.LLM_BASE_URL,
        "model": config.LLM_MODEL,
        "query": query,
        "num_refs": num_refs,
        "chunks_count": chunks_count,
        "concepts": [pc["concept"] for pc in per_concept],
        "already_known": meta.get("already_known", []),
        "plan_meta": {"concepts": [pc["concept"] for pc in per_concept],
                      "already_known": meta.get("already_known", []),
                      "refs": _refs_from_concepts(per_concept)},
        "user_message": user,
        "pipeline": "learning_path",
    }
    t0 = time.time()
    plan = ""
    usage = None
    messages = [{"role": "system", "content": system},
                {"role": "user", "content": user}]
    # reasoning models spend part of the budget on hidden thinking tokens:
    # retry with a larger cap when the reply is empty or cut off
    # (finish_reason == "length") mid-sentence
    for budget in (16000, 32000):
        try:
            resp = _chat(messages, max_tokens=budget, temperature=0.2)
            choice = resp.choices[0]
            content = (choice.message.content or "").strip()
            usage = resp.usage.model_dump() if resp.usage else usage
            if not content:
                continue
            if choice.finish_reason != "length":
                plan = content
                break
            if not plan or len(content) > len(plan):
                plan = content
        except Exception:
            # keep a usable (possibly truncated) plan from an earlier attempt
            if plan:
                break
            raise
    entry.update(ok=bool(plan), latency_ms=round((time.time() - t0) * 1000),
                 plan=plan, usage=usage)
    if not plan:
        entry["error"] = "no usable plan returned"
    _log(entry, persist=persist)
    return plan or None
