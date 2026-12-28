# TODO

Work items for book-finder, roughly in priority order. Check off and move items
to **Done** as they land; keep this file current with the code.

## Now

- [ ] Complete first full index of the real library and sanity-check queries
      end-to-end in the UI
- [ ] Fix multi-column PDF reading order (PyMuPDF `get_text(sort=True)` or
      block-based column detection) — two-column papers currently interleave text
- [ ] Add an `exclude` glob list in `config.yaml` (skip folders/files by pattern,
      e.g. drafts, duplicates, `Fringe Collection/**`)

## Next

- [ ] Open PDFs at the result's exact page (Skim/Adobe via AppleScript, or a
      built-in page-deep-linkable viewer)
- [ ] Faster ingestion on Apple Silicon: onnxruntime CoreML execution provider
      for embeddings (huge first-run speedup vs. CPU)
- [ ] Optional cross-encoder rerank over the 48-chunk pool (single scoring hook
      in `search.py`), behind a config flag
- [ ] `exclude`=None + per-book `include=False` toggle persisted in the DB
      (hide a book from results without deleting its index)
- [ ] Additional formats: `.djvu`, `.mobi` (register in `BOOK_EXTENSIONS` +
      a parser in `extractor.py`)
- [ ] Debounced search-as-you-type + `/` keyboard shortcut to focus the input

## Done

- [x] Settings UI at `/settings`: edit config (incl. llm endpoint/model/key,
  key masked to last 4), saved to `config.yaml` with comments preserved,
  `llm.*` hot-applied, others flagged as restart-required
- [x] Reading plans generalized to any OpenAI-compatible endpoint (was
      Ollama-only); system prompt in `prompts/reading_plan.system.txt`, JSONL
      call log at `<rag_dir>/logs/reading_plans.jsonl`

## Later / ideas

- [ ] Watch mode: periodic rescan + auto-ingest (config: `watch_interval_minutes`)
- [ ] Streaming reading plans (SSE) instead of request/response
- [ ] Optional ingest-time chapter summaries for an extra "overview" index layer
- [ ] Describe sync-consistency health in the UI (vector-cache lag, stale DB
      from another device) — currently self-heals silently

## Done

- [x] Security hardening: session token on mutating routes, Host-header
      allowlist (anti DNS-rebinding), refusal to bind non-loopback without
      `allow_remote`, delegated event listeners in the UI
- [x] `/api/books/problematic`: query all non-indexed books (was incorrectly
      limited to the 50 most recent)

- [x] Chapter-level PDF/EPUB extraction with citations (TOC + heading aware)
- [x] Config file support (`config.yaml`, env overrides, example template)
- [x] In-app rendering of `docs/IMPLEMENTATION.md` at `/docs`
- [x] Copy path / open file location from result cards
- [x] Smoke test suite over a fixture corpus (`tests/smoke_test.py`) — verified
      green: relevance + citations, hidden-dir/RAG exclusion, diff/rename semantics
