# book-finder — handoff

**Written:** 2026-12-30 (evening), by the agent that finished the code-review pass.

> Every claim below was true at the time of writing and may have moved on.
> Before acting, re-check state: `git log`, `git status`, the running server
> (`/tmp/bf-real.pid`), and `docs/TODO.md`. This document is a working
> snapshot, not a spec — the living specs are `docs/IMPLEMENTATION.md`,
> `AGENTS.md` and `docs/TODO.md`.

## What this is

A local-first, offline-capable webapp for semantic **chapter-level** search
over a personal library of PDF/EPUB books, with an optional agentic
LLM reading-path planner. Public repo: `thatgeeman/book-finder`.

Do **not** re-derive architecture from this file — read, in order:
`README.md` (user-facing), `docs/IMPLEMENTATION.md` (technical reference,
served in-app at `/docs`), `AGENTS.md` (conventions + layout), `docs/TODO.md`
(live work list).

## State at time of writing

- Branch `main`, clean tree, pushed. HEAD `096b263`
  (before it: `b6f1570` = the code-review fix batch, `beffe5c` = hnswlib TODO).
- Server: `uvicorn app.main:app --host 127.0.0.1 --port 8181` running under
  `nohup`, **no `--reload`** — Python edits need a manual restart:
  `kill $(cat /tmp/bf-real.pid)` then relaunch (see `run.sh` for the
  canonical start). The long-running instance may lag the newest commits;
  restart before trusting behaviour.
- Library fully indexed: ~450 books / ~415k chunks; ingestion currently
  `idle`. `books_dir` is a cloud-synced folder (Drive) — **never hardcode
  that path**; it lives in `config.yaml` (`books_dir`) and is redacted here.
- LLM endpoint configured in `config.yaml` (OpenAI-compatible). The key is
  never printed; `/api/diagnostics` reports it as a boolean only.

## This session's work (details in the commits, not here)

Feature arc, newest first — each is a commit with a descriptive message:

- Full two-axis **code review** and fix batch (`b6f1570`, `096b263`):
  lexical rowid→matrix-row mapping, scope-filter leakage, XSS/escaping,
  `javascript:` sanitisation, model-stamp ordering, plan-cache scope bypass,
  ingest stop deadlock, FTS ghost chunks, plus doc sync. Added a smoke-test
  regression (re-ingest → search).
- **PDF report export** (`/api/report/pdf`, `app/report.py`, fpdf2 +
  vendored DejaVu in `assets/fonts/`): provenance footer, Topic line,
  references grouped by book; exportable from live queries and history.
- **Enhance stored searches with AI** (`/api/history/enhance`): reuses stored
  retrieval (no re-query), lands the plan in AI plans; history UI checkboxes.
- **Hybrid retrieval** (BM25 FTS5 + vector, RRF), **scope filters**, **book
  metadata**, **agentic learning-path planner** with a validated dependency
  graph, numbered linkable citations. See `docs/IMPLEMENTATION.md`.

## Gotchas / invariants (easy to break, deliberate)

- **Offline-first, no cloud APIs, no torch.** Deps stay laptop-sized;
  embeddings via fastembed/ONNX. NLTK stopword download is best-effort with a
  regex fallback.
- **Hidden dirs are never ingested** (`.rag`, `.git`, …) — guard in
  `ingest.scan_files()`; keep it.
- **Preservation over deletion:** missing files keep their index row
  (status `missing`), auto-restore on return, basename+size move detection.
- **SQLite is WAL, single logical writer per transaction;** embedder threads
  each open their own short connection. FTS5 `chunks_fts` is kept in sync by
  triggers; a one-time backfill runs in `init_db`.
- **Caches:** search by (query_norm, k, chunk count), plans by (query, model,
  chunk count), npz additionally by max chunk id. Keep the invalidation
  guards intact (see `store.py`). Scope-filtered queries bypass the search and
  plan caches on purpose.
- `vectors.npz` is a derived cache; `books.db` is the source of truth.
- The UI is vanilla JS, one file per page, no build step; `app/static/vendor/`
  holds vendored mermaid (offline).

## How to run / test

- Start: `./run.sh` (or the uvicorn line above). UI at `http://127.0.0.1:8181`.
- Smoke test (fixture corpus, not the real library):
  `./.venv/bin/python tests/make_fixtures.py /tmp/bf-fixtures` then
  `BOOKS_DIR=/tmp/bf-fixtures RAG_DIR=/tmp/.rag-test ./.venv/bin/python tests/smoke_test.py`.
- Headless UI checks: `/private/var/.../opencode/cdp_shot.py` (CDP screenshot
  helper) and `cdp_link_test.py` / `cdp_pdfbtn_test.py` exist for click/visibility
  assertions.

## Open work

`docs/TODO.md` is the source of truth. Highest-value open items:

- **Explicit graph evaluation** + **narrow→widen hierarchical retrieval**
  (the two unfinished "Planned" items; design notes in TODO).
- Multi-column PDF reading order; `exclude` globs; open-at-exact-page.
- Deferred from code review (judgement, high-risk rewrites, **not** bugs):
  splitting `app/main.py` and `app/store.py` into modules; small dedups
  (shared info-dict mapper, LLM-logging wrapper, metadata dataclass).
- Optional hnswlib ANN layer only matters past ~5–10M chunks.

## Suggested skills

- `tdd` — when adding tests (AGENTS.md points at it for `tests/`).
- `diagnosing-bugs` — anything slow/broken (ingestion, cache, concurrency).
- `code-review` — before large merges (it produced the current fix batch).
- `research` — for fact-gathering (formats, retrieval libs).
- `writing-for-agents` — when editing `AGENTS.md` or docs that agents read.

## Sensitive information

None recorded here on purpose. The library path (contains a personal email),
the LLM base URL and any keys live only in `config.yaml` (gitignored) / the
running environment. Do not paste them into commits, docs or issues.