# Implementation details

Technical reference for how book-finder works internally. This file is readable
here on GitHub and inside the running app at [`/docs`](/docs).

## Overview

```mermaid
flowchart LR
    A["Book library<br>(PDF / EPUB, nested folders)"] -->|"scan, diff,<br>extract, chunk, embed"| DB
    subgraph DB["rag_dir (inside the library, syncs with it)"]
        S[("books.db<br>SQLite, source of truth")]
        C[("vectors.npz<br>derived cache")]
    end
    DB -->|"embed query,<br>cosine, aggregate"| R["Ranked chapters<br>with citations"]
    R -->|"optional"| P["LLM learning path:<br>plan concepts → retrieve<br>per concept → synthesize"]
```

Key properties:

- **Everything is local.** Embeddings run on CPU through ONNX
  ([fastembed](https://qdrant.github.io/fastembed/), `BAAI/bge-small-en-v1.5`,
  384 dimensions). The only network traffic ever needed is the one-time model
  download, plus optional calls to a configured reading-plan endpoint.
- **The index lives with the books.** `rag_dir` defaults to a `.rag` folder
  inside the library. On a cloud-synced folder (Drive, Dropbox, iCloud), the
  index syncs alongside the books, so a second machine can search immediately
  with no re-indexing. `books.db` is the source of truth; `vectors.npz` is a
  derived cache for fast startup and is rebuilt when stale.
- **Hidden directories are never ingested.** The scanner skips any path
  component starting with a dot, plus an explicit `rag_dir` guard, so the
  index inside the library can never be ingested as a "book".

## Ingestion pipeline

### Scanning and diffing

`ingest.scan_files()` walks `books_dir` recursively for `*.pdf` and `*.epub`,
recording modification time and size per relative path. `compute_diff()`
compares that against the `books` table:

| Situation | Action |
|---|---|
| on disk, not in the database | new: ingest |
| modification time or size differs | changed: delete old chunks, re-ingest |
| in the database, not on disk | missing: keep the index (chunks stay searchable), mark `status='missing'` with "file not on disk" |
| same filename and size missing and new | moved: update `rel_path` only, no re-ingest |
| missing file returns at the same path, unchanged | restored: status flips back to `indexed`, no re-ingest |

Manual relinking: if a missing book is re-provided elsewhere in the library
(for example a fresh download dropped into a different folder), the settings
page lists missing books with candidate files (same filename, or same size)
and `POST /api/books/relink` repoints the row. Timestamps are deliberately
kept, so the next sync sees the file as changed and re-embeds new content
under the same book identity.

A rename therefore appears as one addition plus one removal. Ingestion runs in
a background thread with a progress state the UI polls; each book is
committed independently, so the app stays searchable during indexing and one
corrupt file cannot abort the run. Errors are collected (capped at 50) and the
book is marked with `status='error'`.

Work is a pipeline rather than strictly book-at-a-time: a **dispatcher
thread** keeps `ingest.workers` extraction **processes** saturated, refilling
on every completion immediately into a backpressure-capped bounded queue
(2x workers buffered results), while a pool of **embedder threads**
(`ingest.embed_workers`, default 2 — each with its own ONNX session, since
fastembed sessions are not thread-safe) drains that queue and embeds books in
parallel. Neither phase idles waiting on the other.

Caveat: a single ONNX session already uses several CPU threads internally, so
on a CPU-saturated machine raising `embed_workers` adds memory without much
throughput; set it to 1 there. On multi-core machines it embeds several books
at once. SQLite stays safe because each embedder commits in its own WAL
connection and writes are brief and serialized by the engine. Processes are
used, not threads, because text cleaning is CPU-bound Python and threads would
not parallelize it; the process pool is bounded to `workers` books in flight,
so memory stays flat regardless of library size. Database writes happen on the
embedder threads (each in its own short WAL transaction); SQLite's WAL mode
serializes them, so no file-lock coordination between workers is needed.
`workers: 1` keeps a serial fast path and is also used automatically for runs
of one book.

Auto-pickup so new books never wait for a manual resync: with
`ingest.chain` (default on), a run chains batches until the diff is empty —
books added to the library *while a sync runs* are ingested by the very
next batch of the same run, with accumulating totals (`batch` counter in
the status). With `ingest.watch_seconds` (default 300, meaning 5 minutes;
0 disables; editable in `/settings`), an idle watcher additionally starts a
sync on its own whenever the library has pending books — and only a sync
that ended on its own (`idle`/`done`), never one the user **stopped**
manually or that errored.

Queue priorities: `POST /api/queue/prio` inserts any library file into the
`queue` table (same SQLite file, so priorities sync with the index and
survive restarts); the owner thread re-picks its next book from that table
after each completion, so a prio takes effect for the very next slot even
mid-run (pending files need no `books` row). Dequeue semantics:

Pick order inside a running sync: `priority > 0` rows first (higher
priority, then earlier added), then deprio'd rows (`priority = 0`, by added
time — a removed prio leads the standard section instead of sinking back
into alphabetical), then everything else alphabetically. Toggling prio off
is that deprio move, not a plain deletion.

| Outcome | Queue row | Next sync |
|---|---|---|
| success, or "skipped, no text" | removed | normal order |
| extract/embed error | kept | retried at the front (until fixed or deprio'd) |
| stop / restart | untouched | prios resume at the front |

`/api/queue/deprio` downgrades a prio to the warm front-of-standard slot;
`/api/books/retry` marks a failed or skipped book as changed, sets prio 2,
and starts a sync if idle (errored books otherwise never re-enter the diff,
since the recorded mtime still matches). A queue row whose file disappears
is inert (the picker only considers targets from the current diff). The
`/library` page shows the pending queue with positional ranks and retry
buttons on failed rows, with the stored error note inline.

Books can be browsed at `/library`: paginated ingested documents with
title-keyword search (all keywords must match) plus the pending queue on top,
all in collapsible sections. When a sync runs, extraction workers drop tiny
per-pid progress files (`<rag>/progress/`) every 25 pages; the status endpoint
merges them into `current_detail` (page-level percent per in-flight book) and
the page shows live progress bars plus greyed completion rows.

A sync can be stopped cooperatively (`POST /api/ingest/stop`, or the stop
button in the UI): the run halts between books, pending extractions are
cancelled, and everything committed so far stays indexed, so the next sync
resumes where it left off. That is the intended way to apply
ingestion-relevant config changes (new `workers`, library contents) — stop,
then start again.

The database stores an `embedding_model` stamp. If the configured model
differs from the stamp, the next sync is automatically promoted to a full
rebuild, because vector spaces are not comparable across models.

### PDF extraction

1. Title and author come from the PDF's document metadata, falling back to
   the filename.
2. Chapter boundaries come from the outline (bookmarks). Entries in the top
   two outline levels are used; if that yields fewer than 3 entries, all
   levels are used. Out-of-order pages are skipped, and bookmarks that share
   a start page with their predecessor (for example "Chapter 5" followed by
   "5.1" on the same page) are collapsed, so pages are never duplicated.
3. Books **without** an outline fall back to fixed windows of 6 pages,
   labeled `Pages A-B`. They index fine, just without chapter titles.
4. Every page's raw text is cleaned: hard-wrapped lines are re-joined into
   paragraphs (split on blank lines), and end-of-line hyphenation
   ("algo-" / "rithm") is repaired.
5. Scanned books with no text layer produce no chunks and are recorded as
   `status='skipped'`; they appear in `/api/books/problematic`.

### EPUB extraction

EPUBs have no pages, so chunks carry no page numbers. Title and creator come
from Dublin Core metadata; the table of contents is flattened into a
"file name to title" map. Each spine document is split at `h1` and `h2`
headings (untitled documents fall back to their TOC label, first text line,
or `Section N`), and sections under 100 characters are dropped as
front-matter noise. Parsing uses lxml, which is 10 to 50 times faster than
the pure-Python HTML parser on large documents.

### Chunking

Chapters are packed greedily, paragraph by paragraph, into chunks of at most
1200 characters. Oversized paragraphs are hard-split at sentence boundaries.
Chunks under 100 characters are discarded. Each stored chunk keeps the
chapter title and index, page range (PDFs only), raw text, and its embedding,
which is everything a search result needs to cite a location.

Before embedding, every chunk is prefixed with a contextual header:

```
<book title, first 80 characters> > <chapter title>

<chunk text>
```

This makes topical queries match chapter openers strongly, while the stored
text (shown as the excerpt) stays raw. All vectors are L2-normalized, so
cosine similarity is a plain dot product.

## Storage

`books.db` (SQLite, WAL mode):

```sql
meta(key, value)                                          -- model stamp
books(id, rel_path UNIQUE, title, authors, format,
      page_count, mtime, size, status, note, ingested_at)
chunks(id, book_id REFERENCES books(id) ON DELETE CASCADE,
       chapter, chapter_idx, page_start, page_end,
       text, embedding BLOB)                              -- float32 bytes
```

`status` is one of `indexed`, `skipped` (no text), `error` (see `note`), or
`missing` (file gone from disk; index kept and searchable).
Uniqueness is keyed on the library-relative path.

`vectors.npz` caches the full normalized matrix plus parallel metadata for
fast startup (one npz load and one count query, instead of parsing every
SQLite blob on startup). It is rebuilt after every ingestion run, and lazily
rebuilt whenever its row count disagrees with the database, for example
after receiving a partial sync from another device.

> **Cloud-sync caveat:** SQLite plus WAL is safe for concurrent reads, but
> two machines must not *ingest* into a synced `.rag` folder at the same
> time, because cloud drives do not merge files. Designate one machine as
> the indexer.

## Retrieval

Retrieval is hybrid: semantic and lexical signals are fused per chapter, so
queries that hinge on exact terminology (acronyms, rare names) rank as well
as queries that hinge on meaning.

1. **Vector side.** The query is embedded via fastembed's `query_embed` (BGE
   retrieval instruction prefix, normalized); `matrix @ query` scores every
   chunk in one BLAS call. The top 48 chunks are aggregated per
   (book, chapter): the best chunk defines the excerpt and extra pooled
   chunks increment a `mentions` counter shown in the UI as supporting
   evidence. A small keyword boost (`0.10 * matched/total` tokens found in
   the book/chapter title) keeps exact-title hits above incidental matches.
2. **Lexical side.** BM25 through a SQLite FTS5 index over the same chunks
   (`chunks_fts`: external-content table kept in sync by triggers, with a
   one-time backfill for older databases). Stopwords are dropped and the
   remaining tokens OR-joined, catching exact terms that embeddings blur.
3. **Query rewriting** (when an LLM endpoint is configured). The model
   produces up to three alternative phrasings
   (`prompts/search.rewrite.txt`); each variant contributes its own vector
   and lexical ranking list. Any failure degrades silently to the single
   query.
4. **Fusion.** All ranking lists (one per side per variant) are merged with
   Reciprocal Rank Fusion (`1/(60+rank)` per list). Front-matter chapters
   (index, table of contents, glossary, …) are demoted 4x — their term
   frequency would otherwise let them win lexical retrieval.
5. **Diversity and grouping.** At most 4 chapters per book, and chapters are
   grouped per book (`groups`) for the collapsible UI sections and the LLM
   prompt. The displayed `score` stays the raw vector similarity (lexically
   only hits are rescored exactly against the matrix), so fusion changes
   ordering without changing what the score means.

The API returns book title, authors, format, chapter, page range, score,
excerpt, and the library-relative path of every result.

### Book metadata & search scope

At ingest each book derives offline metadata (no LLM): `pub_year`
(filename `(19xx|20xx)` first, then PDF/EPUB dates), `doc_type`
(book / paper / notes), `code_density` (fraction of chunks with code-like
lines) and a `technical` score; authors fall back to the
`Author - Title (year).pdf` filename convention. A startup backfill thread
fills the columns for books indexed before they existed and rebuilds the
vector cache afterwards.

Search accepts scope filters — `year_from` / `year_to`, `types`, `themes`
(matched against the per-book topic and manual tags), `code` (heavy /
light) — applied
to both retrieval sides: the vector matrix is masked per book before
scoring, and the BM25 query gets the equivalent SQL predicate. Filtered
queries bypass the search cache (the cache key does not include the
scope). The UI exposes them as a collapsible "scope" panel, deep-linkable
through the query string; result cards and book groups show badges like
`2024 · book · code-heavy`.

### PDF reports

`GET /api/report/pdf` renders a complete, self-contained report
(`app/report.py`, fpdf2 with vendored DejaVu fonts): title, provenance
(repo link, commit hash, model used, generation timestamp, library root),
the concept path, skipped known topics, the learning path, and the
references **grouped by book** with numbers, page ranges and file paths.
It accepts the same parameters as `/api/search` (live export, honoring
scope filters), or `kind=search|plan&rid=<id>` to export a stored history
entry — plan entries export with their stored plan and reference numbers.
The user's question is included as "Topic", truncated to 50 characters. The search UI
has an "⬇ PDF" button and every history card a "pdf" link.

### Reading plans (optional)

Search results and plans are persisted (tables `searches` and `plans`,
plus the JSONL plan log). A repeated query hits `find_search`: the stored
result is returned when it was computed against the same chunk count —
any ingestion activity invalidates it automatically and the response says
`cached: true|false`. Cached responses carry a **⌦ rerun** button that
re-issues the query with `refresh=1`, bypassing the store (and refreshing
it) — the manual escape hatch after new ingestion. A repeated `llm=1`
request likewise reuses the stored
plan when model and index size match (`find_plan`), including its concept
decomposition and known-topics (`plan_meta`), so re-rendering history
never calls the model again. `/history` browses both (5 per page with a
clickable, NLTK-stopword-filtered tag cloud aggregated from all queries).

Topic tags per book are extracted at ingest from title, chapter titles and
body text (5x/3x/1x weighting, NLTK stopwords plus a book-structure filler
list), damped by an idf snapshot (`meta.tag_corpus`, refreshed after each
sync) so corpus-generic words lose to book-specific topics. Books ingested
before tags existed are backfilled in a startup thread. Users can also add
their own tags per book on `/library`; these live in a separate
`manual_tags` column, so re-ingestion (which recomputes auto `tags`) never
overwrites them — the same preservation idea as missing-file rows. Manual
tags match the `themes` scope filter like auto tags and feed the topic
vocabulary. The `/library` page lists ingested documents with their tags
and the pending queue from the diff.

When enabled, `llm=1` runs an **agentic learning-path planner**
(`app/learning_path.py`) instead of a single synthesis pass:

1. **Plan** (LLM call) — the question, including any stated background
   ("I understand linear regression but never studied neural networks"),
   goes to any OpenAI-compatible chat endpoint
   (`llm.base_url`, `llm.model`) with the editable prompt
   [prompts/learning_path.plan.txt](../prompts/learning_path.plan.txt).
   The model returns JSON: the goal, the topics the reader already knows,
   and the prerequisite concepts (capped at 7), each with a short
   searchable phrase and explicit `depends_on` edges. The order is then
   **re-validated independently**: the edges are topologically sorted
   (Kahn; dangling edges dropped, cycles broken), so a mis-ordered or
   cyclic planner reply cannot corrupt the path.
2. **Retrieve** (embeddings) — the normal hybrid chapter-level search runs
   once per concept (full result set, no chapter cap) and chapters are
   deduplicated across concepts. Front/back-matter (index, preface, …) is
   excluded here: plain search keeps it demoted, a reading path should
   never recommend it.
3. **Synthesize** (LLM call) — [prompts/learning_path.synthesize.txt](../prompts/learning_path.synthesize.txt)
   receives the goal, the known/needed split, the explicit dependency
   edges, and the numbered per-concept excerpts. Each reference carries its
   position in the book ("book ch. 34 of 70") — a difficulty proxy, since
   textbooks front-load foundations — and chapters that build on an earlier
   prerequisite chapter in the same book are cross-linked ("builds on [n]").
   The synthesizer writes a dependency-ordered path that skips what the
   reader already knows, cites references as `[n]`, reads earlier chapters
   of a book before later ones, and says "not well covered in the library"
   instead of forcing weak matches.

The UI shows the decomposition above the plan ("path: A → B → C",
"skipping — already known: …") so the reasoning is transparent rather
than a black box. Both stages degrade gracefully: if planning fails, the
raw question becomes the single concept (plain retrieval plus synthesis);
if synthesis fails, the original single-pass
[prompts/reading_plan.system.txt](../prompts/reading_plan.system.txt)
path over the plain search results takes over. Reasoning-style models can
spend their whole token budget on hidden thinking tokens; both calls
retry once with a larger cap when the reply is empty or unparseable, and
the synthesizer additionally retries when the reply is cut off
(`finish_reason == "length"`).

Every retrieved chapter gets one continuous reference number. The same
numbers are cited by the synthesizer, rendered as anchor links in the
plan HTML, attached to the result cards below (a `via <concept>` tag marks
chapters that came from the planner rather than the plain search), and
stored in `plan_meta` so cached replays keep working links. Both plan paths
store the refs: the agentic synthesizer writes them directly, and the
single-pass fallback writes them through the same numbering formatter its
prose used; plans stored before that change are backfilled at startup from
the stored search of the same query and index size (guarded on the recorded
`num_refs`), and the JSONL history importer carries `plan_meta`,
`chunks_count` and `topics`, repairing rows imported before it did. Clicking a
citation opens a side drawer with the book's library entry (same row shape
as `/api/documents`, via the read-only `GET /api/books/entry`), this
reference's detail (chapter, pages, snippet), tag management and
open-location / copy-path actions; on the search page the drawer also
offers "show passage", which scrolls to the reference block. History
replays get the same drawer — stored chapter rows are citations too. The
pane dismisses on a click outside it (the backdrop) or Esc.

Endpoint availability is probed for 30-second-cached
results via the models list (skipped entirely when no key is configured for
a remote endpoint). The settings page can also fire an on-demand test: a real
chat completion through the form's values (typed key preferred over the saved
one, explicit empty key tests keyless local servers), returning the HTTP
status, latency, model reply, or the error body for display. Every call appends one JSON line to
`<rag_dir>/logs/reading_plans.jsonl`: timestamp, endpoint, model, query,
references, response, token usage and latency — never the API key. Any
failure degrades silently to plain retrieval; the app is fully functional
without the LLM. To use Ollama, set `base_url` to
`http://localhost:11434/v1` and leave the key empty.

## HTTP API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Single-page UI (vanilla JS, no build step) |
| `/docs` | GET | This document, rendered |
| `/api/search?q=…&k=12&llm=1` | GET | Chapter-level search |
| `/api/report/pdf` | GET | PDF report export (live query or `kind=search|plan&rid=id` from history) |
| `/api/plan_status` | GET | Live search/plan progress: stage, elapsed, ETA, completed-stage trail |
| `/api/history/remove` | POST | Delete one stored history item by id |
| `/api/history/enhance` | POST | AI-enhance a stored plain search (reuses stored retrieval; plan lands in AI plans) |
| `/api/status` | GET | Index stats, pending diff, ingestion state, LLM availability, model readiness |
| `/api/config` | GET, POST | Read effective settings; validate and persist updates to config.yaml |
| `/api/config/test-llm` | POST | Send a real chat completion with given/saved llm settings; returns status, latency, reply, or error body |
| `/api/ingest?full=1` | POST | Start incremental (default) or full re-index; 409 if running |
| `/api/ingest/status` | GET | Live progress (`state`, `done/total`, `current`, `errors`) |
| `/api/ingest/stop` | POST | Cooperative cancel; committed books stay indexed |
| `/api/reveal?path=…` | POST | Reveal in the file manager |
| `/api/books/problematic` | GET | Books skipped or failed during ingestion |
| `/api/books/missing` | GET | Missing-from-disk books (index kept) with relink candidates |
| `/api/books/relink` | POST | Repoint a missing book to a re-provided file; re-indexes on next sync if changed |
| `/api/searches` | GET | Stored search history (results replay, no re-search) |
| `/api/plans` | GET | Stored reading plans |
| `/api/plans/tags` | GET | Tag cloud aggregate over all queries |
| `/api/documents` | GET | Paginated ingested books (title keywords) with tags plus pending |
| `/api/books/entry?path=…` | GET | One library document row for the reference drawer |
| `/api/books/tags/remove` | POST | Remove one auto topic tag from a book |
| `/api/books/manual-tags/add` | POST | Add a user tag (separate column; survives re-ingestion) |
| `/api/books/manual-tags/remove` | POST | Remove one user tag |
| `/api/queue/prio` | POST | Priority for a pending book (live next-slot re-pick) |
| `/api/queue/deprio` | POST | Downgrade prio to front-of-standard (priority 0 row) |
| `/api/books/retry` | POST | Re-queue a failed/skipped book as changed with prio 2 |

`reveal` resolves the path and requires it to stay inside `books_dir`,
preventing path traversal, including symlinks pointing out of
the library. POST endpoints additionally require the session token described
below.

## Security model

The app is local-first and has no user accounts; it relies on three layers:

1. **Loopback-only by default.** The server refuses to bind a non-loopback
   host unless `allow_remote: true` is set explicitly in `config.yaml`.
2. **Host-header allowlist.** Requests whose `Host` is not `127.0.0.1`,
   `localhost`, or `::1` get a 403. This blocks DNS-rebinding attacks, where
   a hostile domain points at `127.0.0.1` and would bypass CORS read
   restrictions.
3. **Per-session token on mutations.** A random token is generated at server
   start, injected only into the served index page, and required as the
   `X-Book-Finder-Token` header on every state-changing route (ingest,
   reveal, queue, tags, history, settings). Cross-origin pages can fire
   POSTs but cannot read the token, so drive-by re-indexing or
   file-revealing is prevented.

Additionally: all SQL is parameterized; subprocess calls use argv arrays
(no shell); the UI renders all book-controlled strings through HTML escaping
and uses no inline event handlers; NumPy caches are loaded with
`allow_pickle=False`. The remaining risk is malicious-document parsing in
the PDF and EPUB native libraries, so keep dependencies updated.

## Configuration

`config.yaml` can also be edited from the app's `/settings` page, backed by
`GET/POST /api/config`. The POST route validates each field, writes the file
with a round-trip YAML parser so comments and layout survive, then recomputes
effective settings. `llm.*` changes hot-apply (the API client and the
availability probe are reset); changes to paths, embedding model, host or port
are reported back as `restart_required` and the UI tells the user to relaunch.
The API key is never returned by the API (only a set flag and a 4-character
hint), and clearing it requires an explicit empty value.

Resolution order, later wins: built-in defaults, then `config.yaml`
(gitignored, created from `config.example.yaml` on first run), then
environment variables (`BOOKS_DIR`, `RAG_DIR`, `EMBEDDING_MODEL`, `HOST`,
`PORT`, `ALLOW_REMOTE`, `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`;
`OPENAI_API_KEY` is honored as a fallback key.
`BOOK_FINDER_CONFIG` points at a different config file. See
[config.example.yaml](../config.example.yaml) for the full schema with
comments.

## Performance

Rough numbers for orientation:

| Quantity | Scaling |
|---|---|
| Index size | about 2 KB per chunk (text plus 1.5 KB vector) |
| Memory while searching | full matrix resident, about 150 MB per 100,000 chunks |
| Query latency | one matrix-vector product, plus 150 to 400 ms for the query embedding on CPU |
| Ingestion | extraction about 5 to 15 pages per second; embedding 15 to 60 chunks per second on modern CPUs, fewer on older ones |

Brute force is intentional: a personal library is far smaller than the point
where approximate indexes pay off, and exact search keeps the index trivially
portable between machines.

## Project layout

```
app/
  config.py     settings pipeline (defaults, config.yaml, env)
  extractor.py  pdf/epub to chapter-level chunks
  store.py      sqlite store plus npz vector cache
  ingest.py     scanning, diffing, background ingestion, embedding
  search.py     scoring, aggregation, boosting, diversity
  llm.py        optional LLM calls via OpenAI-compatible endpoints
  learning_path.py  agentic planner: plan -> retrieve -> synthesize
  main.py       FastAPI routes, security middleware
  settings.py   settings read/write, validation, hot-apply
  static/       single-page UI
prompts/learning_path.plan.txt       editable planner prompt
prompts/learning_path.synthesize.txt  editable synthesizer prompt
prompts/reading_plan.system.txt     editable single-pass fallback prompt
tests/smoke_test.py   end-to-end fixture test
docs/IMPLEMENTATION.md  this file
docs/TODO.md            work items
```

## Testing

`tests/smoke_test.py` runs the whole pipeline against a small fixture corpus
(never the real library) and asserts: hidden-directory exclusion, zero-failure
PDF and EPUB ingestion, expected books surfacing for topical queries, citation
metadata, rename handling in the diff, and a clean no-op resync.

```bash
BOOKS_DIR=/path/to/fixtures RAG_DIR=/tmp/.rag-test .venv/bin/python tests/smoke_test.py
```

## Extending

- **New formats** (for example `.djvu`, `.mobi`): add a parser in
  `extractor.py` returning `BookContent`, register the extension in
  `BOOK_EXTENSIONS`.
- **Better recall**: swap `EMBEDDING_MODEL`; the re-index is automatic, and
  larger models only change embedding throughput and memory.
- **Reranking**: `search.py` has a single scoring function, so a
  cross-encoder pass over the 48-chunk pool is a natural drop-in.
