# AGENTS.md

Local webapp: semantic chapter-level search over a Google-Drive-synced book library
(PDF/EPUB). Python 3.10–3.12 preferred (onnxruntime has no Intel-Mac wheels for
3.13; `run.sh` auto-picks an interpreter), FastAPI, vanilla-JS single page UI.

## Commands

- Run app: `./run.sh` (creates `.venv`, installs deps, serves :8181)
- Manual: `.venv/bin/uvicorn app.main:app --port 8181`
- Smoke tests: `.venv/bin/python tests/smoke_test.py` (uses a fixture corpus, not the real library)
- Unit tests: `.venv/bin/pytest tests/` (one-time: `.venv/bin/pip install -r requirements-dev.txt`; isolated from the real library by tests/conftest.py)

## Layout

- `app/config.py` — settings pipeline: built-in defaults < `config.yaml` (gitignored,
  template: `config.example.yaml`) < environment variables. `RAG_DIR` defaults to
  `$BOOKS_DIR/.rag` (inside the library on purpose — it syncs to other devices).
  `app/settings.py` adds validated read/write from the `/settings` UI
  (round-trip YAML, hot-apply `llm.*`, others become restart-required).
  The llm api_key is never returned by the API. 
  Never hardcode user-specific paths anywhere; keep the repo publishable.
- `app/extractor.py` — PDF (PyMuPDF TOC, page-window fallback) and EPUB (heading
  splits) into chapter-level chunks with page ranges.
- `app/store.py` — SQLite (`books`, `chunks`, `meta`, `plans`, `searches`,
  `queue`, FTS5 `chunks_fts`) + `vectors.npz` derived cache. Search results
  cache by (normalized query, k, chunk count); plans reuse by (query, model,
  chunk count) — keep both guards intact (index-size invalidation); the npz
  additionally guards on max chunk id.
- `app/ingest.py` — disk scan (skips hidden dirs; `.rag` is never ingested), diffing,
  background ingest thread, embedding via fastembed (`BAAI/bge-small-en-v1.5`, pinned).
  Parallel pipeline: `ingest.workers` extraction *processes* (GIL-proof) feed a
  bounded result queue drained by `ingest.embed_workers` embedder *threads*, each
  committing in its own short WAL transaction (WAL serializes the writers).
- `app/search.py` — numpy cosine search, chapter aggregation, title keyword boost,
  per-book grouping (flat `results` plus `groups`; both the UI and the LLM plan
  use the grouped view).
- `app/text_utils.py` — tokenizer + NLTK stopwords (offline fallback), topic-tag
  extraction with idf damping (`meta.tag_corpus` snapshot refreshed per sync).
- `app/llm.py` — optional reading plan through any OpenAI-compatible endpoint;
  system prompt in `prompts/reading_plan.system.txt`, call log at
  `<rag_dir>/logs/reading_plans.jsonl` (never log API keys). Must stay
  optional and non-blocking.
- `app/main.py` — API routes + static hosting. `app/static/index.html` — the whole UI.
  `app/static/vendor/` holds vendored JS (currently mermaid 13, ~2.7 MB) used by
  the docs pages; vendored, not CDN, to keep the app offline. Upgrade by replacing
  the file with the matching `dist/mermaid.min.js` from the same major version.
- `docs/IMPLEMENTATION.md` — technical reference, rendered in-app at `/docs`. Keep it
  in sync with any pipeline/storage/scoring changes.
- `docs/TODO.md` — maintained work-item list (any `docs/*.md` is served at
  `/docs/<name>`). Update it whenever scope or priorities change; move finished
  items to Done.
- `.github/ISSUE_TEMPLATE/` — GitHub issue forms (bug/feature). The app header
  links to the chooser (`repo_url` config) and offers *copy diagnostics* via
  `GET /api/diagnostics` (never include secrets in diagnostics).

## Agent skills

Matt Pocock's skills are installed globally at
`~/.config/opencode/skills/mattpocock` (update: `git -C ... pull`). Relevant for this
repo: **tdd** when writing tests (see `tests/`), **diagnosing-bugs** for anything
broken or slow, **code-review** before large merges, **research** for fact
gathering, **writing-for-agents** when editing this file or skills. Invoke by ID.

## Conventions

- Never ingest anything from hidden directories (`.rag`, `.git`, …) — guard exists in
  `ingest.scan_files()`; keep it intact if refactoring.
- Never hard-delete index rows for missing files: preservation is deliberate
  (status `missing`, auto-restore on return, basename+size move detection,
  manual relink keeps timestamps to force a changed-diff). Relink targets are
  confined to `BOOKS_DIR` (resolve, check parents, then extension) — keep that
  check non-bypassable.
- The embedding model is stamped in DB `meta`; a mismatch triggers full re-embed. Keep
  normalization unit-length at both ingest and query time.
- Chunks are embedded with a `"book > chapter\n\n<text>"` contextual header (raw text is
  stored for display). Whole chapters are ingested deliberately — do not switch to
  first-pages-only sampling; chapter openers already get their matching signal from
  the header.
- Keep the app fully offline-capable; no cloud APIs. Dependencies must be small enough
  for a laptop (no torch — fastembed/ONNX by design).
- Don't commit `.venv`, the `.rag` database, or any book files.
