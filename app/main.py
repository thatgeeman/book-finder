"""FastAPI app: search API, ingestion control, static UI."""
from __future__ import annotations

import ipaddress
import json
import platform
import re
import secrets
import shutil
import subprocess
import threading
import time
from pathlib import Path

from fastapi import Body, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse,
                               Response)
from fastapi.staticfiles import StaticFiles

from . import store
from . import progress
from . import index_upgrade
from .config import (
    ALLOW_REMOTE,
    BOOKS_DIR,
    EMBEDDING_MODEL,
    HOST,
    LOOPBACK_HOSTS,
    PROJECT_ROOT,
    RAG_DIR,
)
from . import config as _config
from . import settings as app_settings
from .ingest import JOB, compute_diff, get_embedding_model, missing_suggestions
from .llm import llm_available
from .search import is_boilerplate, search

STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="book-finder", docs_url="/api/docs", redoc_url=None)

# Debug hook: `kill -USR1 <pid>` dumps all thread stacks to stderr.
# Capability-guarded, not platform-assumed: Windows has neither
# faulthandler.register nor SIGUSR1 (CI found the app failing to import there).
import faulthandler as _faulthandler
import signal as _signal


def _install_debug_hook() -> None:
    if hasattr(_signal, "SIGUSR1"):
        _faulthandler.register(_signal.SIGUSR1)


_install_debug_hook()

# Per-process token required on state-changing endpoints. It is only handed
# out inside the served index page, which cross-origin pages cannot read
# (CORS); the host guard below additionally blocks DNS-rebinding access.
TOKEN = secrets.token_urlsafe(24)

# Set by the startup model probe once the embedding model is loaded; exposed
# via /api/status so the UI can explain the one-time model download.
_MODEL_READY = False

if not ALLOW_REMOTE and HOST not in LOOPBACK_HOSTS:
    raise SystemExit(
        f"refusing to bind non-loopback host {HOST!r}: the API has no user "
        "authentication. Set allow_remote: true in config.yaml to override."
    )


@app.middleware("http")
async def readonly_guard(request: Request, call_next):
    # reindex window: the live index is frozen; refuse every write with a
    # clear reason (reads keep working — that's the point of the shadow index)
    if store.is_readonly() and request.method != "GET":
        return JSONResponse(
            {"detail": "Reindex in progress — read-only mode. Writes resume "
                       "after the new index is applied (restart the app)."},
            status_code=409)
    return await call_next(request)


@app.middleware("http")
async def host_guard(request: Request, call_next):
    """Only answer requests addressed to loopback or (in remote mode) IP-literal
    hosts. This defeats DNS-rebinding: a hostile domain that resolves to our
    IP arrives as a domain-name Host header, not an IP literal, and is rejected
    here — never skipping this guard entirely. (See alert CWE-346.)"""
    # parse host without mangling IPv6 literals like [::1]:8181
    h = request.headers.get("host", "").lower().strip()
    if h.startswith("["):
        host = h.split("]")[0].lstrip("[")
    else:
        host = h.rsplit(":", 1)[0] if ":" in h else h
    if host in LOOPBACK_HOSTS:
        return await call_next(request)
    if ALLOW_REMOTE:
        # Remote mode still rejects domain-name Host headers: DNS rebinding
        # arrives as a domain resolving to our IP; legitimate LAN clients use
        # IP literals. (Never skip this guard — see alert CWE-346.)
        try:
            ipaddress.ip_address(host)
        except ValueError:
            return JSONResponse({"detail": "forbidden host"}, status_code=403)
        return await call_next(request)
    return JSONResponse({"detail": "forbidden host"}, status_code=403)


def _as_int(val, default: int = 0) -> int:
    """int() on user-supplied bodies must not 500 on malformed input."""
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def require_token(x_book_finder_token: str | None = Header(None)) -> None:
    if not x_book_finder_token or not secrets.compare_digest(x_book_finder_token, TOKEN):
        raise HTTPException(403, "missing or invalid session token")


@app.on_event("startup")
def startup():
    # shadow re-index orchestration must run BEFORE init_db touches the db:
    # recover/apply a finished swap, or start/resume a staging build. The
    # whole window the live index is frozen read-only.
    upgrade_state = index_upgrade.prepare_at_startup()
    store.set_readonly(upgrade_state in (index_upgrade.STATE_BUILDING,
                                         index_upgrade.STATE_READY))
    if store.is_readonly():
        print("[book-finder] reindex in progress — read-only mode "
              "(serving the previous index)", flush=True)
    # an evicted books.db blocks every query until it downloads from iCloud —
    # say so in the log rather than looking like a hung server
    if store.DB_PATH.exists() and store.is_cloud_placeholder(store.DB_PATH):
        print("[book-finder] WARNING: the index database is a cloud placeholder "
              "(not yet downloaded locally); startup may block until it syncs. "
              "Consider excluding .rag from iCloud sync.", flush=True)

    # the embedding model is a ~64 MB download on first use; probe it in the
    # background so /api/status can tell the UI what's happening instead of
    # leaving the first search or sync looking frozen
    def warm_model():
        global _MODEL_READY
        try:
            get_embedding_model()
            _MODEL_READY = True
        except Exception as e:
            print(f"[book-finder] embedding model not ready yet: "
                  f"{type(e).__name__}: {e}", flush=True)

    threading.Thread(target=warm_model, daemon=True).start()
    store.init_db()
    if not store.is_readonly():
        try:
            from .llm import LOG_PATH

            store.backfill_plans_from_jsonl(LOG_PATH)
        except Exception:
            pass

    def backfill_book_tags():
        from .text_utils import book_tags

        for book_id in store.books_missing_tags():
            try:
                title, chapters, texts = store.book_text_for_tags(book_id)
                store.set_book_tags(book_id, book_tags(title, chapters, texts))
            except Exception:
                pass

    def backfill_book_meta():
        from . import metadata

        rows = store.books_missing_meta()
        for row in rows:
            try:
                _title, _chapters, texts = store.book_text_for_tags(row["id"])
                store.update_book_meta(row["id"], metadata.derive(
                    row["rel_path"], row["title"], None, row["page_count"] or 0,
                    texts))
            except Exception:
                pass
        if rows:
            # refresh the cached matrix so the new meta fields reach search
            try:
                store.rebuild_vector_cache()
            except Exception:
                pass

    def refresh_vocab_and_topic_backfill():
        try:
            if not store._top_vocabulary():
                store.refresh_topic_vocabulary()
            store.backfill_query_topics()
        except Exception:
            pass

    def backfill_plan_meta():
        try:
            store.backfill_plan_meta_from_searches()
        except Exception:
            pass

    if not store.is_readonly():
        # backfills write to the db — skipped during a reindex window
        threading.Thread(target=backfill_book_tags, daemon=True).start()
        threading.Thread(target=backfill_book_meta, daemon=True).start()
        threading.Thread(target=refresh_vocab_and_topic_backfill, daemon=True).start()
        threading.Thread(target=backfill_plan_meta, daemon=True).start()

    def idle_watcher():
        """When the library has pending books and no run is active, start one;
        never fires after a manual stop or a run error."""
        import time

        while True:
            time.sleep(max(30, _config.INGEST_WATCH_SECONDS))
            if not _config.INGEST_WATCH_SECONDS:
                return
            try:
                if store.is_readonly():
                    continue  # reindex window owns the re-ingest; syncs wait
                if JOB.is_running() or JOB.status["state"] not in JOB._WATCH_STATE_OK:
                    continue
                nxt = compute_diff()
                if nxt["new"] or nxt["changed"]:
                    JOB.start(full=False)
            except Exception:
                pass

    if _config.INGEST_WATCH_SECONDS > 0:
        threading.Thread(target=idle_watcher, daemon=True).start()


def _serve_with_token(filename: str) -> HTMLResponse:
    html = (STATIC_DIR / filename).read_text(encoding="utf-8")
    token_meta = f'<meta name="bf-token" content="{TOKEN}">'
    return HTMLResponse(html.replace("</head>", f"{token_meta}</head>"))


@app.get("/")
def index():
    return _serve_with_token("index.html")


@app.get("/settings")
def settings_page():
    return _serve_with_token("settings.html")


@app.get("/api/config")
def get_config():
    return app_settings.current_for_api()


@app.post("/api/config", dependencies=[Depends(require_token)])
def post_config(payload: dict = Body(...)):
    try:
        result = app_settings.save_updates(payload)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    return {"saved": True, "config": app_settings.current_for_api(), **result}


@app.post("/api/config/test-llm", dependencies=[Depends(require_token)])
def test_llm_route(payload: dict = Body(default={})):
    try:
        return app_settings.test_llm(payload or {})
    except ValueError as exc:
        raise HTTPException(400, str(exc))


DOCS_PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>book-finder — implementation</title>
<style>
 body {{ max-width: 880px; margin: 0 auto; padding: 32px 24px 96px; background: #0f1115;
   color: #e6e8ee; font: 15px/1.65 -apple-system, "SF Pro Text", "Segoe UI", sans-serif; }}
 a {{ color: #6ea8fe; }} h1, h2, h3 {{ line-height: 1.3; }}
 h1 {{ font-size: 24px; }} h2 {{ font-size: 19px; margin-top: 40px;
   border-bottom: 1px solid #2a2f3a; padding-bottom: 6px; }}
 h3 {{ font-size: 16px; }} code {{ font-family: ui-monospace, "SF Mono", Menlo, monospace;
   font-size: 12.5px; background: #1e222b; padding: 2px 5px; border-radius: 4px; }}
 pre {{ background: #171a21; border: 1px solid #2a2f3a; border-radius: 10px;
   padding: 14px 16px; overflow-x: auto; }}
 pre code {{ background: none; padding: 0; font-size: 12.5px; }}
 table {{ border-collapse: collapse; font-size: 13.5px; }}
 th, td {{ border: 1px solid #2a2f3a; padding: 6px 12px; text-align: left; }}
 th {{ background: #171a21; }} blockquote {{ border-left: 3px solid #4cc38a;
   margin-left: 0; padding-left: 16px; color: #9aa3b2; }}
 .back {{ font-size: 13px; }}
</style></head><body><p class="back"><a href="/">← back to search</a></p>
{body}
</body></html>"""

# Vendored mermaid (no CDN: the app works offline). Converts python-markdown's
# <pre><code class="language-mermaid"> blocks into rendered diagrams.
MERMAID_SNIPPET = """
<script src="/static/vendor/mermaid.min.js"></script>
<script>
(function () {
  var blocks = document.querySelectorAll("pre > code.language-mermaid");
  if (!blocks.length || !window.mermaid) return;
  var nodes = [];
  blocks.forEach(function (code) {
    var div = document.createElement("div");
    div.className = "mermaid";
    div.textContent = code.textContent;
    code.parentElement.replaceWith(div);
    nodes.push(div);
  });
  mermaid.initialize({ startOnLoad: false, theme: "dark", securityLevel: "loose" });
  mermaid.run({ nodes: nodes }).catch(function (e) {
    console.error("mermaid rendering failed:", e);
  });
})();
</script>
"""


_SAFE_HREF = re.compile(r"^(#|/|https?:|mailto:)", re.I)


def _sanitize_html(html: str) -> str:
    """Neutralise dangerous URL schemes (javascript:, data:, …) in rendered
    markdown. Model output can contain [x](javascript:…) which python-markdown
    turns into a live link; everything else is left untouched."""
    def fix(m):
        attr, val = m.group(1), m.group(2)
        v = re.sub(r"[\s\x00-\x1f]+", "", val)  # strip control/space tricks
        if not _SAFE_HREF.match(v):
            return f'{attr}="#"'
        return m.group(0)

    return re.sub(r'(href|src)\s*=\s*"([^"]*)"', fix, html)


def _md_html(text: str) -> str:
    """Render a model-generated Markdown plan for display (same renderer as
    the docs pages). Raw HTML in the model output is escaped first and link
    schemes are sanitised, so a plan cannot inject markup or script URLs."""
    import html as _html
    import markdown

    return _sanitize_html(markdown.markdown(
        _html.escape(text or "", quote=False),
        extensions=["tables", "fenced_code"]))


def _merge_refs_into_groups(out: dict, refs: list[dict]) -> None:
    """Make every cited reference visible in the result groups: attach the
    reference number to an existing chapter, or add the missing book/chapter
    entry, so the plan's [n] citations resolve to a block below the plan."""
    groups = out.get("groups") or []
    by_book = {g["book_id"]: g for g in groups}
    for ref in refs:
        g = by_book.get(ref.get("book_id"))
        existing = None
        if g:
            existing = next((c for c in g["chapters"]
                             if c["chapter"] == ref["chapter"]), None)
        if existing is not None:
            existing.setdefault("ref_n", ref["n"])
            existing.setdefault("via", ref.get("concept"))
            continue
        if g is None:
            g = by_book[ref["book_id"]] = {
                "book_id": ref["book_id"], "book_title": ref["book_title"],
                "authors": ref.get("authors"), "format": ref.get("format"),
                "rel_path": ref.get("rel_path"),
                "best_score": ref.get("score") or 0.0, "chapters": [],
            }
            groups.append(g)
        g["chapters"].append({
            "chapter": ref["chapter"], "page_start": ref.get("page_start"),
            "page_end": ref.get("page_end"), "score": ref.get("score") or 0.0,
            "snippet": ref.get("snippet") or "", "mentions": 1,
            "ref_n": ref["n"], "via": ref.get("concept"),
        })


def _linkify_refs(html: str, refs: list[dict]) -> str:
    """Turn [n] citations in rendered plan HTML into anchor links when n is a
    retrieved reference number (raw HTML survives python-markdown). The anchor
    carries the reference's book path + detail (data-path/data-ref) so the UI
    opens the library-entry drawer; href stays a no-JS fallback to the ref
    block. Refs without a rel_path stay plain scroll anchors."""
    import html as _html
    import json as _json
    import re

    by_n = {str(r["n"]): r for r in refs if r.get("n")}
    if not by_n:
        return html

    def rep(m):
        n = m.group(1)
        r = by_n.get(n)
        if not r:
            return m.group(0)
        if not r.get("rel_path"):
            return f'<a class="reflink" href="#bfref-{n}">[{n}]</a>'
        detail = _html.escape(_json.dumps({
            "chapter": r.get("chapter") or "",
            "page_start": r.get("page_start"),
            "page_end": r.get("page_end"),
            "snippet": (r.get("snippet") or "")[:300],
        }), quote=True)
        path = _html.escape(r["rel_path"], quote=True)
        return (f'<a class="reflink" href="#bfref-{n}" data-act="ref"'
                f' data-path="{path}" data-ref="{detail}">[{n}]</a>')

    return re.sub(r"\[(\d+)\]", rep, html)


def _render_doc(name: str) -> str:
    """Render docs/<name> thematically; /docs shows IMPLEMENTATION.md."""
    docs_dir = (PROJECT_ROOT / "docs").resolve()
    md_path = (docs_dir / name).resolve()
    if docs_dir not in md_path.parents or md_path.suffix != ".md" or not md_path.exists():
        raise HTTPException(404, "no such doc page")
    import markdown

    body = markdown.markdown(
        md_path.read_text(encoding="utf-8"),
        extensions=["tables", "fenced_code"],
    )
    links = []
    for p in sorted(docs_dir.glob("*.md")):
        label = "Implementation" if p.stem == "IMPLEMENTATION" else p.stem.title()
        href = "/docs" if p.stem == "IMPLEMENTATION" else f"/docs/{p.stem}"
        links.append(f'<a href="{href}">{label}</a>')
    nav = " · ".join(links)
    page = DOCS_PAGE.format(body=body).replace("← back to search</a>", f"← back to search</a> · {nav}")
    if "language-mermaid" in body:
        page = page.replace("</body></html>", MERMAID_SNIPPET + "</body></html>")
    return page


@app.get("/docs", response_class=HTMLResponse)
def docs():
    """Render docs/IMPLEMENTATION.md so it is readable inside the app too."""
    return _render_doc("IMPLEMENTATION.md")


@app.get("/docs/{name}", response_class=HTMLResponse)
def docs_named(name: str):
    return _render_doc(name if name.endswith(".md") else f"{name}.md")


_DIFF_CACHE: dict = {"ts": 0.0, "val": None}


def _diff_cached(ttl: float = 2.0) -> dict:
    """compute_diff() is a full library scan; the UI polls /api/status every
    ~800ms during ingestion, so cache it briefly to avoid competing with the
    extraction workers for I/O on every poll."""
    now = time.time()
    if _DIFF_CACHE["val"] is not None and now - _DIFF_CACHE["ts"] < ttl:
        return _DIFF_CACHE["val"]
    val = (compute_diff() if BOOKS_DIR.exists()
           else {"new": [], "changed": [], "missing": [], "moved": []})
    _DIFF_CACHE.update(ts=now, val=val)
    return val


@app.get("/api/status")
def status():
    diff = _diff_cached()
    llm = llm_available()
    return {
        "books_dir": str(BOOKS_DIR),
        "books_dir_exists": BOOKS_DIR.exists(),
        "rag_dir": str(RAG_DIR),
        "embedding_model": EMBEDDING_MODEL,
        # the startup probe sets this once the (one-time ~64 MB) model is
        # loaded; the UI shows "Downloading embedding model…" until then
        "model_ready": _MODEL_READY,
        "db": store.stats(),
        "pending": {"new": len(diff["new"]), "changed": len(diff["changed"]),
                    "missing": len(diff["missing"]), "moved": len(diff["moved"])},
        "ingestion": JOB.status,
        "llm": {"available": llm["available"], "error": llm["error"],
                "base_url": _config.LLM_BASE_URL, "model": _config.LLM_MODEL},
        "index_upgrade": index_upgrade.get_status_public(),
        "repo_url": _config.REPO_URL,
    }


@app.post("/api/ingest", dependencies=[Depends(require_token)])
def start_ingest(full: bool = Query(False)):
    if not BOOKS_DIR.exists():
        raise HTTPException(400, f"books dir not found: {BOOKS_DIR}")
    if not JOB.start(full=full):
        raise HTTPException(409, "ingestion already running")
    return {"started": True, "full": full}


@app.get("/api/ingest/status")
def ingest_status():
    status = dict(JOB.status)
    detail = []
    now = time.time()
    try:
        for pf in (RAG_DIR / "progress").glob("*.json"):
            try:
                # a live worker rewrites its file every ~25 pages; a file that
                # has gone stale belongs to a killed worker — drop it so the
                # UI doesn't show phantom "extracting" rows forever
                if now - pf.stat().st_mtime > 120:
                    try:
                        pf.unlink()
                    except OSError:
                        pass
                    continue
                d = json.loads(pf.read_text())
                d["pct"] = round(100 * d["pages_done"] / d["pages_total"]) if d.get("pages_total") else None
                detail.append(d)
            except (OSError, ValueError):
                pass
    except OSError:
        pass
    status["current_detail"] = detail
    status["embed_workers"] = _config.INGEST_EMBED_WORKERS
    return status


@app.post("/api/ingest/stop", dependencies=[Depends(require_token)])
def stop_ingest():
    if not JOB.is_running():
        raise HTTPException(409, "no ingestion running")
    JOB.stop()
    return {"stopping": True}


def _build_filters(year_from, year_to, types, themes, code) -> dict | None:
    """Scope filters (year range / doc types / themes / code band) from raw
    query params. The search cache is keyed without them, so filtered queries
    bypass it entirely."""
    filters: dict = {}
    if year_from is not None:
        filters["year_from"] = year_from
    if year_to is not None:
        filters["year_to"] = year_to
    if types.strip():
        filters["types"] = [t.strip() for t in types.split(",") if t.strip()]
    if themes.strip():
        filters["themes"] = [t.strip() for t in themes.split(",") if t.strip()]
    if code in ("heavy", "light"):
        filters["code"] = code
    return filters or None


def run_search(q: str, k: int, llm: bool, refresh: bool,
               filters: dict | None) -> dict:
    """Search (+ optional plan) wrapped in a live progress window so the UI
    can show what the app is doing right now and an ETA."""
    progress.begin(q, "agentic" if llm else "plain")
    try:
        return _run_search(q, k, llm, refresh, filters)
    finally:
        progress.end()


def _run_search(q: str, k: int, llm: bool, refresh: bool,
                filters: dict | None) -> dict:
    from .config import LLM_MODEL

    qn = store.normalize_query(q)
    chunks_now = store.chunk_count()

    # refresh=1 bypasses the stored result (and refreshes it); otherwise the
    # cache is used only when the index size is unchanged since the query ran
    cached = None if (refresh or filters) else store.find_search(qn, k, chunks_now)
    if cached is not None:
        out = cached
        out["chunks_searched"] = chunks_now
    else:
        rewrites = []
        if llm_available()["available"]:
            # LLM-backed query rewriting: extra retrieval variants fused into
            # the ranking (no-op when the model returns nothing usable).
            # Must check ["available"] — the dict itself is always truthy;
            # without this field check every search ships the query text to the
            # configured endpoint even when no LLM is configured, breaking the
            # documented offline/no-cloud behaviour.
            from .llm import rewrite_query
            rewrites = rewrite_query(q)
        out = search(q, k=k, rewrites=rewrites, filters=filters)
        fallback = store.book_tags_by_id(out["groups"][0]["book_id"]) if out.get("groups") else []
        out["topics"] = store.topics_for_query(q, fallback)
        if not filters:
            store.upsert_search(q, k, out["ms"], chunks_now, out, topics=out["topics"])
        out["cached"] = False

    refs: list[dict] = []
    if llm and out.get("groups"):
        # repeat query on an unchanged index: reuse the stored plan instead of
        # re-running the (multi-call) planning pipeline; refresh=1 and
        # scope filters bypass it (the plan cache key carries no scope)
        cached_plan = (None if (refresh or filters)
                       else store.find_plan(qn, LLM_MODEL, chunks_now))
        if cached_plan:
            out["reading_plan"] = cached_plan["plan"]
            out["plan_cached"] = True
            meta = cached_plan.get("meta") or {}
            if meta.get("concepts"):
                out["plan_concepts"] = meta["concepts"]
                out["plan_already_known"] = meta.get("already_known", [])
            refs = meta.get("refs") or []
            _merge_refs_into_groups(out, refs)
        else:
            from .learning_path import build_learning_path
            result = build_learning_path(q, chunks_count=chunks_now, filters=filters)
            out["plan_concepts"] = [pc["concept"] for pc in result["per_concept"]]
            out["plan_already_known"] = result["meta"].get("already_known", [])
            plan = result["plan"]
            refs = result.get("refs") or []
            if not plan:
                # agentic synthesis failed; degrade to single-pass synthesis
                # over the plain search results rather than showing nothing
                from .llm import reading_plan
                progress.set_shape("single")
                plan = reading_plan(q, out["groups"], chunks_now,
                                    topics=out.get("topics", []))
                refs = []  # single-pass numbering does not match the groups
            else:
                _merge_refs_into_groups(out, refs)
            out["reading_plan"] = plan
            out["plan_ms"] = result.get("plan_ms")
        if out.get("reading_plan"):
            out["reading_plan_html"] = _linkify_refs(
                _md_html(out["reading_plan"]), refs)
    out["plan_refs"] = refs
    return out


@app.get("/api/search", dependencies=[Depends(require_token)])
def api_search(q: str = Query(..., min_length=1), k: int = Query(12, ge=1, le=50),
               llm: bool = Query(False), refresh: bool = Query(False),
               year_from: int | None = Query(None, ge=1900, le=2100),
               year_to: int | None = Query(None, ge=1900, le=2100),
               types: str = Query(""), themes: str = Query(""),
               code: str = Query("")):
    return run_search(q, k, llm, refresh,
                      _build_filters(year_from, year_to, types, themes, code))


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True, timeout=2)
        if out.returncode == 0:
            return out.stdout.strip()
    except Exception:
        pass
    return None


def _refs_from_groups(groups: list[dict] | None) -> list[dict]:
    """Number every chapter of the grouped results — used for search-only
    reports (and history rows) that have no stored agentic refs. Boilerplate
    (index/cover/…) is excluded: it is never a meaningful report reference."""
    refs: list[dict] = []
    n = 0
    for g in groups or []:
        for c in g.get("chapters", []):
            if is_boilerplate(c.get("chapter") or ""):
                continue
            n += 1
            refs.append({
                "n": c.get("ref_n") or n, "concept": c.get("via"),
                "book_id": g.get("book_id"), "book_title": g.get("book_title"),
                "authors": g.get("authors"), "format": g.get("format"),
                "rel_path": g.get("rel_path"), "chapter": c.get("chapter"),
                "page_start": c.get("page_start"), "page_end": c.get("page_end"),
                "score": c.get("score"),
            })
    return refs


def _report_from_out(out: dict, llm: bool, q: str = "") -> dict:
    from .config import LLM_MODEL, REPO_URL

    return {
        "question": q,
        "plan_md": out.get("reading_plan"),
        "concepts": out.get("plan_concepts"),
        "already_known": out.get("plan_already_known"),
        "refs": out.get("plan_refs") or _refs_from_groups(out.get("groups")),
        "model_label": (f"{LLM_MODEL} (agentic learning path)"
                        if llm and llm_available()["available"] else "retrieval only (no LLM)"),
        "library_root": str(BOOKS_DIR),
        "commit": _git_commit(),
        "repo_url": REPO_URL,
    }


def _report_from_history(kind: str, rid: int) -> dict | None:
    from .config import REPO_URL

    common = {
        "library_root": str(BOOKS_DIR),
        "commit": _git_commit(),
        "repo_url": REPO_URL,
    }
    if kind == "plan":
        row = store.get_plan_row(rid)
        if not row:
            return None
        meta = row.get("plan_meta") or {}
        return {
            "question": row.get("query"),
            "plan_md": row.get("plan"),
            "concepts": meta.get("concepts"),
            "already_known": meta.get("already_known"),
            "refs": meta.get("refs") or [],
            "model_label": row.get("model") or "n/a",
            "entry_ts": row.get("ts"),
            **common,
        }
    row = store.get_search_row(rid)
    if not row:
        return None
    out = row.get("results") or {}
    return {
        "question": row.get("query"),
        "plan_md": out.get("reading_plan"),
        "concepts": out.get("plan_concepts"),
        "already_known": out.get("plan_already_known"),
        "refs": out.get("plan_refs") or _refs_from_groups(out.get("groups")),
        "model_label": "search history (no plan stored)",
        "entry_ts": row.get("ts"),
        **common,
    }


@app.get("/api/report/pdf")
def report_pdf(request: Request,
               q: str = Query(""), k: int = Query(12, ge=1, le=50),
               llm: bool = Query(False), refresh: bool = Query(False),
               year_from: int | None = Query(None, ge=1900, le=2100),
               year_to: int | None = Query(None, ge=1900, le=2100),
               types: str = Query(""), themes: str = Query(""),
               code: str = Query(""),
               kind: str = Query(""), rid: int = Query(-1, ge=0),
               id: int = Query(-1, ge=0)):
    """Export a complete PDF report: provenance (repo, commit, model, time),
    the learning path, and references grouped by book with file paths. From a
    live query, or from a stored history entry (kind=search|plan&rid=id).

    History reports (kind=search|plan with a real rid) are intentionally
    open — they are read-only with no LLM calls or side effects, so
    browser-direct navigation (window.open, link clicks) just works.
    Live query reports run a search and may call the LLM, so they require
    the session token (same guard as /api/search)."""
    from .report import build_report_pdf

    rid = rid if rid > 0 else id
    if kind in ("search", "plan") and rid > 0:
        # Read-only history export: no token required (no LLM, no side effects).
        data = _report_from_history(kind, rid)
    else:
        # Live query: runs search and potentially calls the LLM — require token
        # to prevent CSRF side effects (quota consumption, history writes).
        tok = request.headers.get("x-book-finder-token") or ""
        if not tok or not secrets.compare_digest(tok, TOKEN):
            raise HTTPException(403, "missing or invalid session token")
        if not q.strip():
            raise HTTPException(400, "q is required (or kind + rid)")
        data = _report_from_out(
            run_search(q, k, llm, refresh,
                       _build_filters(year_from, year_to, types, themes, code)), llm, q)
    if data is None:
        raise HTTPException(404, "no such history entry")
    return Response(content=bytes(build_report_pdf(data)), media_type="application/pdf",
                    headers={"Content-Disposition":
                             'attachment; filename="book-finder-report.pdf"'})


@app.post("/api/reveal", dependencies=[Depends(require_token)])
def reveal(path: str = Query(...)):
    full = (BOOKS_DIR / path).resolve()
    if BOOKS_DIR not in full.parents or not full.exists():
        raise HTTPException(404, "file not found on disk")
    # `open -R` is macOS-only — on Linux it raised FileNotFoundError (a 500
    # on every "open location" click). xdg-open has no "select this file"
    # mode, so open the containing directory; headless setups get a no-op.
    system = platform.system()
    if system == "Darwin":
        subprocess.Popen(["open", "-R", str(full)])
    elif system == "Linux" and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(full.parent)])
    elif system == "Windows":
        # explorer's "/select," (trailing comma is required) highlights the
        # file — the Windows analogue of open -R, now that run.ps1 exists
        subprocess.Popen(["explorer", "/select,", str(full)])
    return {"revealed": str(full)}


@app.get("/api/diagnostics")
def diagnostics():
    """Version/config/stats bundle for issue reports. No secrets: the llm
    key is reported only as a set flag."""
    import importlib.metadata as im
    import platform

    packages = {}
    for pkg in ("fastapi", "uvicorn", "pymupdf", "ebooklib", "beautifulsoup4",
                "fastembed", "numpy", "openai", "ruamel.yaml", "markdown"):
        try:
            packages[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            pass
    commit = _git_commit()
    llm = llm_available()
    ingestion = dict(JOB.status)
    ingestion["errors"] = ingestion["errors"][-3:]  # tail only
    return {
        "commit": commit,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "config": {
            "books_dir": str(BOOKS_DIR),
            "rag_dir": str(RAG_DIR),
            "embedding_model": EMBEDDING_MODEL,
            "host": HOST,
            "allow_remote": ALLOW_REMOTE,
            "ingest_workers": _config.INGEST_WORKERS,
            "llm": {"base_url": _config.LLM_BASE_URL, "model": _config.LLM_MODEL,
                    "available": llm["available"], "api_key_set": bool(_config.LLM_API_KEY)},
        },
        "db": store.stats(),
        "ingestion": ingestion,
    }


@app.get("/api/plans")
def plans(page: int = Query(0, ge=0), per_page: int = Query(5, ge=1, le=50),
          tag: str = Query(""), query: str = Query(""), q: str = Query("")):
    """Reading-plan history (stored calls, never re-invokes the model).

    Optional ?query= filters to plans whose stored query normalises to the
    same value (lower+trim), matching has_plan's EXISTS so the deep-link
    from a search card always resolves. ?q= is the history search box's
    case-insensitive substring filter — independent of the exact filter."""
    d = store.list_plans(page=page, per_page=per_page, tag=tag.strip(),
                         query=query.strip(), q=q.strip())
    for row in d.get("plans", []):
        meta = row.get("plan_meta") or {}
        row["plan_html"] = _linkify_refs(_md_html(row.get("plan") or ""),
                                         meta.get("refs") or [])
    return d


@app.get("/api/plans/tags")
def plans_tags():
    return {"tags": store.query_tags()}


@app.get("/api/searches")
def searches(page: int = Query(0, ge=0), per_page: int = Query(5, ge=1, le=50),
             tag: str = Query(""), q: str = Query("")):
    """Search history; repeat queries re-served from here without re-searching.
    q= is a case-insensitive substring filter on the stored query text."""
    return store.list_searches(page=page, per_page=per_page, tag=tag.strip(),
                               q=q.strip())


@app.get("/api/plan_status")
def plan_status():
    """Live progress of the current search/plan request: stage, elapsed,
    ETA from rolling stage averages, and the completed-stage trail."""
    return progress.get_status()


@app.post("/api/history/enhance", dependencies=[Depends(require_token)])
def history_enhance(payload: dict = Body(...)):
    """Enhance a stored plain search with an AI plan, reusing its stored
    retrieval (no rephrasing, no re-querying). The plan lands in the AI plans
    history; the search row is flagged enhanced."""
    if not llm_available()["available"]:
        raise HTTPException(400, "no LLM configured")
    try:
        sid = int(payload.get("id", 0))
    except (TypeError, ValueError):
        raise HTTPException(400, "id is required")
    row = store.get_search_row(sid)
    if not row:
        raise HTTPException(404, "no such history entry")
    from .learning_path import enhance_from_results

    result = enhance_from_results(row["query"], row.get("results") or {},
                                  chunks_count=row.get("chunks_searched"))
    if not result.get("plan"):
        raise HTTPException(502, "enhancement failed (model returned no plan)")
    store.mark_search_enhanced(sid)
    return {"ok": True, "enhanced": sid, "plan_ms": result.get("plan_ms")}


@app.post("/api/history/remove", dependencies=[Depends(require_token)])
def history_remove(payload: dict = Body(...)):
    """Delete one stored history item by id (kind: 'search' or 'plan')."""
    kind = payload.get("kind")
    if kind not in ("search", "plan") or payload.get("id") is None:
        raise HTTPException(400, "provide kind ('search' or 'plan') and id")
    rid = _as_int(payload.get("id"), -1)
    if rid < 0:
        raise HTTPException(400, "id must be an integer")
    if not store.delete_history_row(kind, rid):
        raise HTTPException(404, "row not found")
    return {"removed": True, "kind": kind}


@app.post("/api/history/topic/remove", dependencies=[Depends(require_token)])
def history_topic_remove(payload: dict = Body(...)):
    """Remove a thematic tag: from one stored row, from one search by its
    query key, or from every stored row when `everywhere` is set."""
    topic = str(payload.get("topic", "")).strip()
    if not topic:
        raise HTTPException(400, "topic is required")
    if payload.get("everywhere"):
        rows = store.remove_topic_everywhere(topic)
        return {"removed_everywhere": topic, "rows_touched": rows}
    kind = payload.get("kind")
    topic_out: list[str] | None
    if kind == "search" and payload.get("query"):
        topic_out = store.remove_search_topic_by_key(
            store.normalize_query(str(payload["query"])),
            _as_int(payload.get("k", 12), 12), topic)
    elif kind in ("search", "plan") and payload.get("id") is not None:
        topic_out = store.remove_row_topic(
            "searches" if kind == "search" else "plans",
            _as_int(payload.get("id"), -1), topic)
    else:
        raise HTTPException(400, "provide (everywhere), (kind+query), or (kind+id)")
    if topic_out is None:
        raise HTTPException(404, "row not found")
    return {"removed": topic, "topics": topic_out}


@app.get("/history")
def history_page():
    return _serve_with_token("history.html")


@app.get("/library")
def library_page():
    return _serve_with_token("library.html")


@app.get("/api/documents")
def documents(page: int = Query(0, ge=0), ppage: int = Query(0, ge=0),
              per_page: int = Query(10, ge=1, le=100), q: str = Query(""),
              rel: str = Query("")):
    """Ingested and pending documents, both paginated. Keywords: all must
    match the title (ingested) or the path (pending). `rel` bypasses the
    keyword search and returns exactly one indexed document (the drawer's
    "show in library" deep link)."""
    diff = compute_diff() if BOOKS_DIR.exists() else {"new": [], "changed": [], "missing": [], "moved": []}
    prios = store.queue_priorities()
    hot = sorted((p for p in prios if prios[p][0] > 0),
                 key=lambda p: (-prios[p][0], prios[p][1], p))
    warm = sorted((p for p in prios if prios[p][0] == 0),
                  key=lambda p: (prios[p][1], p))
    rank = {p: i for i, p in enumerate(hot)}
    warm_rank = {p: i for i, p in enumerate(warm)}

    def row(rel, state):
        return {"rel_path": rel, "state": state,
                "prio": prios.get(rel, (0, ""))[0],
                "prio_rank": rank.get(rel), "warm_rank": warm_rank.get(rel)}

    pending = [row(p, "new") for p in diff["new"]] + [row(p, "changed") for p in diff["changed"]]
    pending.sort(key=lambda r: (
        r["prio_rank"] is None,                       # prio>0 first
        r["prio_rank"] if r["prio_rank"] is not None else 0,
        r["warm_rank"] is None,                       # deprio'd next
        r["warm_rank"] if r["warm_rank"] is not None else 0,
        r["rel_path"],                                # then alphabetical
    ))

    keywords = q.lower().split()
    if keywords:
        pending = [r for r in pending
                   if all(kw in r["rel_path"].lower() for kw in keywords)]
    p_total = len(pending)
    pending = pending[ppage * per_page:(ppage + 1) * per_page]

    if rel:
        doc = store.get_document(rel)
        ingested = {"total": 1 if doc else 0, "page": 0, "per_page": per_page,
                    "docs": [doc] if doc else []}
    else:
        ingested = store.list_documents_paged(page=page, per_page=per_page, q=q)

    return {
        "ingested": ingested,
        "pending": {"total": p_total, "page": ppage, "per_page": per_page,
                    "items": pending},
    }


@app.post("/api/queue/prio", dependencies=[Depends(require_token)])
def queue_prio(payload: dict = Body(...)):
    """Prioritize (or re-order) a pending book for the next ingest slot."""
    rel = str(payload.get("rel_path", ""))
    if not rel:
        raise HTTPException(400, "rel_path is required")
    full = (BOOKS_DIR / rel).resolve()
    if BOOKS_DIR not in full.parents or not full.exists():
        raise HTTPException(400, "rel_path must be an existing file in the library")
    priority = _as_int(payload.get("priority", 1), 1)
    store.prio_book(rel, max(1, priority))
    return {"queued": rel, "priority": max(1, priority)}


@app.post("/api/queue/deprio", dependencies=[Depends(require_token)])
def queue_deprio(payload: dict = Body(...)):
    store.deprio_book(str(payload.get("rel_path", "")))
    return {"dequeued": payload.get("rel_path")}


@app.get("/api/books/missing")
def missing_books():
    """Indexed books whose files are gone from disk, with relink candidates."""
    return {"books": missing_suggestions()}


@app.post("/api/books/relink", dependencies=[Depends(require_token)])
def relink_book(payload: dict = Body(...)):
    """User re-provided a missing book's file elsewhere in the library:
    repoint the row so its identity (and chunk linkage) is preserved; the
    next sync re-embeds the content if it differs."""
    old = str(payload.get("old", ""))
    new = str(payload.get("new", ""))
    new_path = (BOOKS_DIR / new).resolve()
    if BOOKS_DIR not in new_path.parents or not new_path.is_file():
        raise HTTPException(400, "target must be an existing file inside the library")
    if new_path.suffix.lower() not in (".pdf", ".epub"):
        raise HTTPException(400, "target must be a pdf or epub")
    with store.connect() as conn:
        row = conn.execute("SELECT id FROM books WHERE rel_path=?", (old,)).fetchone()
        if not row:
            raise HTTPException(404, f"no indexed book at {old}")
        clash = conn.execute("SELECT id FROM books WHERE rel_path=?", (new,)).fetchone()
        if clash:
            raise HTTPException(409, f"{new} is already indexed separately")
        store.relocate_book(conn, old, new)  # times kept -> shows as changed next diff
    return {"relocated": True, "old": old, "new": new,
            "will_reindex_on_next_sync": True}


@app.post("/api/books/retry", dependencies=[Depends(require_token)])
def retry_book(payload: dict = Body(...)):
    """Retry ingestion of a failed/skipped book: marked as changed, prio'd
    to the front of the queue, and a sync is started if none is running."""
    rel = str(payload.get("rel_path", ""))
    if not rel:
        raise HTTPException(400, "rel_path is required")
    if not store.mark_for_retry(rel):
        raise HTTPException(404, "no failed/skipped book at that path")
    store.prio_book(rel, 2)
    started = JOB.start(full=False) if not JOB.is_running() else False
    return {"will_retry": rel, "sync_started": started}


@app.get("/api/books/entry")
def book_entry(path: str = Query(...)):
    """One library document row (same shape as /api/documents entries) backing
    the reference drawer. Read-only: rel_path is a DB key, never a path on
    disk, so the reveal/open filesystem guard does not apply."""
    doc = store.get_document(path)
    if doc is None:
        raise HTTPException(404, "book not found")
    return doc


@app.post("/api/books/tags/remove", dependencies=[Depends(require_token)])
def remove_tag(payload: dict = Body(...)):
    rel_path = str(payload.get("rel_path", ""))
    tag = str(payload.get("tag", "")).strip()
    if not rel_path or not tag:
        raise HTTPException(400, "rel_path and tag are required")
    remaining = store.remove_book_tag(rel_path, tag)
    if remaining is None:
        raise HTTPException(404, "book not found")
    return {"rel_path": rel_path, "tags": remaining}


@app.post("/api/books/manual-tags/add", dependencies=[Depends(require_token)])
def add_manual_tag(payload: dict = Body(...)):
    """Add a user-assigned tag to an indexed book (stored apart from the
    auto topic tags, so re-ingestion never overwrites it)."""
    rel_path = str(payload.get("rel_path", ""))
    tag = str(payload.get("tag", "")).strip()
    if not rel_path or not tag:
        raise HTTPException(400, "rel_path and tag are required")
    if len(tag) > 60:
        raise HTTPException(400, "tag too long (60 chars max)")
    try:
        tags = store.add_book_manual_tag(rel_path, tag)
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    if tags is None:
        raise HTTPException(404, "book not found")
    return {"rel_path": rel_path, "tags": tags}


@app.post("/api/books/manual-tags/remove", dependencies=[Depends(require_token)])
def remove_manual_tag(payload: dict = Body(...)):
    rel_path = str(payload.get("rel_path", ""))
    tag = str(payload.get("tag", "")).strip()
    if not rel_path or not tag:
        raise HTTPException(400, "rel_path and tag are required")
    remaining = store.remove_book_manual_tag(rel_path, tag)
    if remaining is None:
        raise HTTPException(404, "book not found")
    return {"rel_path": rel_path, "tags": remaining}


@app.get("/api/books/problematic")
def problematic():
    """Books that did not get indexed: 'skipped' (no text layer) or 'error'."""
    return {"books": store.list_problematic()}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
