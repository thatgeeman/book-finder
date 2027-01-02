# TODO

Work items for book-finder, roughly in priority order. Check off and move items
to **Done** as they land; keep this file current with the code.

## Now

- [ ] Complete first full index of the real library and sanity-check queries
      end-to-end in the UI
- [ ] Fix multi-column PDF reading order — two-column papers interleave text.
      NOTE: `get_text(sort=True)` was tested (Jan 2027) and does NOT fix it:
      columns share y-bands, so (y,x) sorting still interleaves line-by-line.
      Real fix: `get_text("blocks")`, split on the vertical x-gap through the
      page middle, assemble column-major; keep the default order when no clear
      column structure exists. Bump `store.SCHEMA_VERSION` so upgraded
      installs force a re-ingest of the stale text.
- [ ] Add an `exclude` glob list in `config.yaml` (skip folders/files by pattern,
      e.g. drafts, duplicates, `Fringe Collection/**`)

## Next

- [ ] Cancel button for long searches/plans: `/api/search/cancel` backed by a
      per-request `threading.Event` checked at stage boundaries (an in-flight
      90 s LLM call can't be interrupted without deeper plumbing), plus an
      `AbortController` on the client fetch so the connection drops too
- [ ] Open PDFs at the result's exact page (Skim/Adobe via AppleScript, or a
      built-in page-deep-linkable viewer)
- [ ] Faster ingestion on Apple Silicon: onnxruntime CoreML execution provider
      for embeddings (huge first-run speedup vs. CPU)
- [ ] Optional cross-encoder rerank over the fused pool (single scoring hook
      in `search.py`), behind a config flag
- [ ] `exclude`=None + per-book `include=False` toggle persisted in the DB
      (hide a book from results without deleting its index)
- [ ] Additional formats: `.djvu`, `.mobi` (register in `BOOK_EXTENSIONS` +
      a parser in `extractor.py`)
- [ ] Debounced search-as-you-type + `/` keyboard shortcut to focus the input
- [ ] Extraction cache so re-indexes stop re-parsing books: store each book's
      extracted content (chapters/chunks/page ranges) under
      `<index_backup_dir>/extract-cache/`, keyed by sha256(file contents) plus
      an `EXTRACT_VERSION` stamp that bumps whenever extraction output changes
      (without it, a stale cache would silently serve old text — the exact
      failure the mtime=-1 migration existed to prevent). The shadow worker
      checks the cache before extracting; miss → extract + populate. Plus a
      seed-from-current-index utility (the chunks table already stores the full
      extraction), so the next rebuild hits cache with no warm-up pass. Turns
      structural-only bumps from hours of re-parsing into embed-only rebuilds;
      the reading-order fix above forces one unavoidable re-extract that warms
      everything. Trade-off: a few hundred MB of local disk for a large library.
      Phase 2: embedding cache keyed on (chunk text hash, model) — then
      structural rebuilds are near-instant (no ONNX at all)

## Planned: graph evaluation & book metadata

- [x] **Metadata extraction at ingest** (offline heuristics, no LLM): year
      (filename `\((19|20)\d\d\)` first, then PDF/EPUB metadata dates),
      authors fallback from `Author - Title (year).pdf` filenames, doc type
      enum (book/paper/notes), code density (fraction of chunks with
      code-like lines), technicality score. Stored via the ALTER-TABLE
      migration pattern + JSON blob; backfill thread for indexed books;
      badges (year · type · code-heavy) on result cards and /library.
- [x] **UI facets (user selection)**: search-page filters for doc type,
      min year, code density and technicality; deep-linkable params applied
      server-side (masked vector rows + lexical WHERE) and to per-concept
      agentic retrieval; user selection overrides automatic preference.
- [ ] **Hierarchical retrieval (narrow → widen)**: metadata strata
      (type × recency × code band); query intent picks a preferred stratum
      (LLM classification when configured, keyword heuristics otherwise);
      graph-eval coverage decides widening — a concept with no/thin coverage
      in the narrow stratum retries widened. Eval UI shows stratum + widening.
- [ ] **Metadata into synthesis**: metadata line on every reference the
      synthesizer sees; prompt guidance (recent editions in fast-moving
      fields, code-heavy books for implementation steps, papers for primary
      sources). Hints — the facets/hierarchy control filtering.
- [ ] **Explicit graph evaluation** after retrieval, before synthesis:
      coverage per concept (0-coverage → one rewritten-query retry, then
      declared a gap); edge integrity (dangling/transitive-redundant edges
      reported); planner-order vs validated-topo-order corrections;
      same-book precedence density for edges; structure metrics (roots,
      longest chain, fan-out, depth); known-knowledge exclusion check.
      Result surfaced as `plan_eval` (collapsible UI section) and logged as
      `pipeline="graph_eval"`; gaps/corrections passed to the synthesizer.
- [ ] Unit tests for metadata heuristics + smoke-test column assertions;
      docs sync.

## Done

- [x] Plan citations linkify on both plan paths: single-pass fallback plans
      now store `plan_meta.refs` (same numbering as their prose, via the
      shared `_format_references`), a startup backfill reconstructs refs for
      previously stored single-pass plans from the stored search of the same
      query + index size (skipped when the re-derived numbering does not
      reproduce the recorded `num_refs`, so a wrong book is never linked),
      and the JSONL history importer now carries `plan_meta`/`chunks_count`/
      `topics` and repairs rows imported without them
- [x] UI polish pass: disclosure arrows (▸/▾ and browser-default triangles)
      removed app-wide; PDF export button loses its glyph, takes the small
      button style and sits at the AI-plan box corner; result-group actions
      (open location / copy path / show in library) moved next to the book
      title in the group header instead of the group footer
- [x] Live search progress + ETA: a unified stage registry (`app/progress.py`)
      spans the whole request — embedding query → searching ingested docs →
      planning concepts → retrieving per concept → validating graph →
      synthesizing path (plus single-pass fallback and history-enhance
      shapes) — and `/api/plan_status` now returns stage + elapsed + ETA from
      rolling per-stage averages (no estimate on a first run, never a
      fabricated one) + the completed-stage trail; the search page shows this
      for every search, not just AI plans
- [x] Reference drawer: `[n]` citations (live plan, history plans, stored
      chapter rows) open the book's library card on the side — entry row +
      this-reference detail + tags + open location / copy path; "show
      passage" jumps to the reference block on the search page; dismissed by
      clicking outside the pane or Esc (`GET /api/books/entry`, read-only)
- [x] Manual tags on `/library`: user-added tags per ingested document,
      stored in a separate `manual_tags` column so re-ingestion (which
      recomputes auto `tags`) never overwrites them; inline ＋ tag input
      and hover-× removal; manual tags match the `themes` scope filter and
      feed the topic vocabulary. Plus `open location` / `copy path` buttons on
      every row, ingested and pending alike (reveal reuses `/api/reveal`;
      copy uses the configured books_dir)
- [x] Enhance stored plain searches with AI later: checkbox next to each
      history card's pdf link (greyed out when no LLM is configured);
      enhancement reuses the stored retrieval — no rephrasing, no
      re-querying the index — assigning stored chapters to planned
      concepts by embedding similarity, then synthesizing. The plan lands
      in the AI plans history and the search row is flagged enhanced
      (checkbox becomes checked/disabled)
- [x] PDF report export (`/api/report/pdf`, fpdf2 + vendored DejaVu
      fonts): title, repo link, commit hash, model, timestamp, library
      root, concept path, learning path, references grouped by book with
      numbers/pages/paths; exports from live queries (scope-aware) and
      from history entries (`kind=search|plan&rid`); "⬇ PDF" button on the
      search page and "pdf" links on history cards
- [x] Numbered, linkable plan citations: continuous [n] across retrieved
      references; plan HTML renders [n] as anchors; the same numbers badge
      the result cards below (with "via <concept>" tags); cached plans
      replay links from `plan_meta.refs`; synthesizer retries on truncated
      replies (`finish_reason == "length"`)

- [x] Agentic learning-path planner (`llm=1`): question → LLM plans
      prerequisite concepts (accounting for what the reader already knows)
      → embedding retrieval per concept (no chapter cap) → LLM synthesizes
      a cited, dependency-ordered path that skips known material. The
      `depends_on` graph is re-validated topologically (independent of
      planner order; dangling edges dropped, cycles broken) and propagated
      into the synthesizer prompt as explicit edges, per-chapter book
      positions (difficulty proxy) and "builds on [n]" chapter links.
      Concept decomposition shown in the UI; plans cached with `plan_meta`;
      reasoning-model empty-reply retry; single-pass plan kept as fallback
- [x] Hybrid retrieval: BM25 (SQLite FTS5, trigger-synced) fused with vector
      search via reciprocal rank fusion; LLM query rewriting (when an
      endpoint is configured) contributes extra ranking variants;
      front-matter chapters (index/TOC/glossary/…) demoted so term-frequency
      boilerplate cannot win
- [x] History: `searches` + `plans` tables (dual-written with JSONL), repeat
      queries served cached (`cached:true`) — index-size-guarded so ingestion
      invalidates; `/history` with tag cloud, tabs and 5-per-page pagination
- [x] History: per-item delete (`/api/history/remove`, × on each card) plus
      the earlier tag removal; plans history lists only real plans (stage
      log entries without plan text are filtered out)
- [x] AI plans render as Markdown in the UI and history (server-side,
      same renderer as the docs pages; raw HTML escaped) with total elapsed
      shown and recorded; live progress line (stage + elapsed) polled from
      `/api/plan_status` while the agentic pipeline runs
- [x] `/library`: ingested documents with idf-damped topic tags (NLTK
      stopwords) + startup backfill; pending queue from the diff
- [x] NLTK for stopword lexicon/token processing (regex fallback offline)
- [x] `/library` v2: search-on-top layout, collapsible processing/pending/
      ingested sections, live per-book page-% bars via worker progress files,
      greyed completion summary
- [x] Cache escape hatch: `refresh=1` param + ⌦ rerun button on cached
      results (post-ingestion recompute; refreshes the stored row)
- [x] Retry for failed books (`/api/books/retry`); deprio keeps a warm
      front-of-standard slot; fixed nested-connection SQLITE_BUSY in the
      dequeue path and the picker string-index bug (regression-tested)
- [x] Ingest priority queue: `queue` table + live next-slot re-pick mid-run,
      prio/deprio toggles in `/library`; paginated library with title-keyword
      search (server-side)
- [x] Tag removal everywhere: hover-× on history card chips (row level),
      cloud chips (strip from all rows), live-search chips (remove by query
      key); `/api/history/topic/remove`; history refreshes on tab focus so
      clouds never go stale
- [x] Thematic query topics: tag cloud grounded in a library-built vocabulary
      (idf book tags + title/chapter phrases, corpus-generic words dropped),
      fallback to best-result book's tags; stored per query, clickable filters
- [x] Collapsible AI plans (history + live search page); per-book topic tags
      removable via hover-× chips (`/api/books/tags/remove`, `tags IS NULL / []`
      semantics keep user deletions from being re-backfilled)
- [x] Results grouped per book (`groups` in the API), collapsible book
      sections in the UI (top group open), LLM prompt receives the same
      book-bucketed layout with continuous chapter numbering
- [x] Preservation over deletion: missing files keep their index (searchable,
  auto-restore on return), move detection via filename+size, manual relink
  from the settings UI for re-downloaded books
- [x] Stop / resume for syncs: cooperative cancel (`POST /api/ingest/stop`),
      UI stop button + settings sync box; committed books persist
- [x] Issue templates + in-app *copy diagnostics* and issue-chooser link
- [x] Parallel ingestion: N extraction processes overlap the owner thread's
      embed+commit (config `ingest.workers`, default 2, editable in settings)
- [x] Mermaid diagrams render in-app on `/docs` (vendored mermaid 13, no CDN)
- [x] LLM connection test from the settings UI (typed/saved/keyless; details
      box with status, latency, reply or error body) via `/api/config/test-llm`
- [x] Settings UI at `/settings`: edit config (incl. llm endpoint/model/key,
  key masked to last 4), saved to `config.yaml` with comments preserved,
  `llm.*` hot-applied, others flagged as restart-required
- [x] Reading plans generalized to any OpenAI-compatible endpoint (was
      Ollama-only); system prompt in `prompts/reading_plan.system.txt`, JSONL
      call log at `<rag_dir>/logs/reading_plans.jsonl`

## Later / ideas

- [ ] Optional ANN layer for very large libraries: hnswlib behind a
      `search.ann` config flag (background index build after ingest,
      brute force below the threshold, delta fusion for un-indexed
      chunks). Only worth it around 5-10M+ chunks — brute-force BLAS is
      ~80ms at 1M; faiss only if PQ compression at 50M+ ever matters

- [x] Continuous dispatch pipeline: dispatcher thread keeps extraction pool
      saturated (bounded result queue with backpressure); a pool of embedder
      threads (`ingest.embed_workers`) embeds in parallel — no idle phase
- [x] Auto-pickup: chained batches until diff empty (`ingest.chain`) +
      idle watcher (`ingest.watch_seconds`, default 300, never after a
      manual stop; settings-editable)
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
- [x] Review-pass bug fixes with a pytest regression suite
      (`tests/test_bug_regressions.py`, deps in `requirements-dev.txt`):
      load_vectors race (cache-generation guard), stall detection on
      zero-target batches, exact-match boilerplate terms, `list_problematic`
      status filter, separate search/ingest model locks, immutable
      query-embed cache, `save_plan` column-name clarity
- [x] Deep system-review fixes with a pytest regression suite
      (`tests/test_deep_review_regressions.py`): settings `os` import,
      thread-unique npz tmp files, TTL-cached chunk count outside `_VEC_LOCK`,
      per-thread progress state, single-flight LLM availability probe, FTS
      integrity-check + auto-rebuild at startup, streamed matrix load
- [x] Productization + platform batch with a pytest regression suite
      (`tests/test_productization_regressions.py`): embedding model cached
      under RAG_DIR (survives Linux reboots, syncs with the index), Linux
      "open location" via xdg-open, iCloud placeholder skips (scan, npz tier,
      startup warning), background model probe + `model_ready` status, books_dir
      first-run banner, run.sh dep-hash / port-conflict / Python-version
      checks, schema versioning with forced re-ingest on upgrade, launchd +
      systemd service installer (`extras/`), README platform notes
- [x] Native Windows launcher (`run.ps1`: venv, dep-hash, Python/port checks
      mirroring run.sh) + Explorer "open location" (`explorer /select,`);
      README platform notes updated
- [x] Shadow re-index for upgrades: full re-indexes build in a local staging
      area (`index_backup_dir`, default `~/.book-finder`) while the old index
      keeps serving read-only; atomic swap + timestamped backups at next
      launch; crash-safe recovery; SCHEMA_VERSION v3 supersedes the in-place
      mtime=-1 migration; read-only badge + 409 on writes during the window
- [x] macOS in the CI matrix (`macos-15-intel` — the oldest Intel image GitHub
      still offers; hosted macOS 12/13 images are retired, macOS ≥ 12 is the
      support floor): run.sh e2e + pytest + smoke now verify on Linux, Windows,
      and macOS. run.sh was already POSIX-portable (md5 fallback, lsof, Intel
      Mac Python guard); the launcher e2e step now runs on any non-Windows OS
