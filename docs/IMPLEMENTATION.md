# Implementation details

Technical reference for how book-finder works internally. This file is readable
here on GitHub and inside the running app at [`/docs`](/docs).

## Overview

```
library (pdf/epub, nested folders)
        │
        ▼  ingest : scan → diff → extract → chunk → embed
┌───────────────────────────────────────────────┐
│ <books_dir>/.rag/books.db    (SQLite, truth)  │
│ <books_dir>/.rag/vectors.npz (derived cache)  │
└───────────────────────────────────────────────┘
        │                                     ▲
        ▼  embed query → cosine → aggregate   │ rebuild after ingest
   ranked chapters ──► optional Ollama reading plan
```

Key properties:

- **Everything is local.** Embeddings run on CPU through ONNX
  ([fastembed](https://qdrant.github.io/fastembed/), `BAAI/bge-small-en-v1.5`,
  384 dimensions). The only network traffic ever needed is the one-time model
  download, plus optional calls to a localhost Ollama server.
- **The index lives with the books.** `rag_dir` defaults to
  `<books_dir>/.rag`. On a cloud-synced library folder (Drive/Dropbox/iCloud),
  the index syncs alongside the books, so a second machine can search
  immediately with no re-indexing. `books.db` is the source of truth;
  `vectors.npz` is a derived, rebuilt-on-demand cache for fast startup.
- **Hidden directories are never ingested.** The scanner skips any path
  component starting with `.`, plus an explicit `RAG_DIR` guard — so the index
  inside the library can never be ingested as a "book".

## Ingestion pipeline

### Scanning and diffing

`ingest.scan_files()` walks `books_dir` recursively for `*.pdf` / `*.epub`,
recording `(mtime, size)` per relative path. `compute_diff()` compares against
the `books` table:

| Situation | Action |
|---|---|
| on disk, not in DB | new → ingest |
| mtime or size differs | changed → delete chunks, re-ingest |
| in DB, not on disk | removed → delete book (chunks cascade) |

A rename therefore appears as one addition + one removal. Ingestion runs in a
single background thread (`IngestionJob`) with a progress dict polled by the
UI; each book is committed independently, so the app stays searchable during
indexing and one corrupt file cannot abort the run (errors are collected,
capped at 50, and the book is marked `status='error'`).

The DB stores a `meta.embedding_model` stamp. If the configured model differs
from the stamp — vector spaces are not comparable across models — the next
sync is automatically promoted to a full rebuild.

### PDF extraction

1. Metadata title/author come from the PDF's document info, falling back to
   the filename stem.
2. Chapter boundaries come from the outline (`doc.get_toc(simple=True)`):
   entries at hierarchy level ≤ 2 are used (all levels if that yields < 3
   entries); out-of-order pages and bookmarks sharing a start page with their
   predecessor (e.g. "Chapter 5" then "5.1") are collapsed to avoid
   duplicated pages.
3. Books **without** an outline fall back to fixed windows of 6 pages,
   labeled `Pages A-B` — they still index fine, just without chapter titles.
4. Every page's raw text is cleaned: hard-wrapped lines are re-joined into
   paragraphs (blank-line separated), and end-of-line hyphenation
   (`algo-` / `rithm`) is repaired.
5. Scanned books (no text layer) produce no chunks and are recorded as
   `status='skipped'`; they appear in `/api/books/problematic`.

### EPUB extraction

EPUBs have no pages, so chunks carry no page numbers. Title/creator come from
Dublin Core metadata; the NCX/NAV table of contents is flattened into a
`basename → title` map. Each spine document is split at `h1`/`h2` headings
(untitled documents fall back to their TOC label, first text line, or
`Section N`), and sections under 100 characters are dropped as front-matter
noise.

### Chunking

Chapters are packed greedily paragraph-by-paragraph into chunks of at most
`MAX_CHUNK_CHARS` (1200); oversized paragraphs are hard-split at sentence
boundaries. Chunks under `MIN_CHAPTER_CHARS` (100) are discarded. Each stored
chunk keeps: `chapter` title, `chapter_idx`, `page_start`/`page_end` (PDFs),
raw text, and its embedding — everything a search result needs to cite a
location.

Before embedding, every chunk is prefixed with a contextual header:

```
<book title (≤80 chars)> › <chapter title>

<chunk text>
```

so topical queries match chapter openers strongly even though the stored text
(shown as the excerpt) stays raw. All vectors are L2-normalized, making
cosine similarity a plain dot product.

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

`status` is one of `indexed` | `skipped` (no text) | `error` (see `note`).
Uniqueness is keyed on the library-relative path.

`vectors.npz` caches the full normalized matrix plus parallel metadata for
fast startup (npz load + one count query vs. parsing every SQLite blob). It is
rebuilt after every ingestion run and lazily rebuilt whenever its row count
disagrees with the database — e.g. after receiving a partial sync from another
device.

> **Cloud-sync caveat:** SQLite + WAL is safe for concurrent reads, but two
> machines must not *ingest* into a synced `.rag` at the same time — cloud
> drives do not merge files. Designate one machine as the indexer.

## Retrieval

1. The query is embedded via fastembed's `query_embed`, which prepends the
   BGE retrieval instruction prefix (`Represent this sentence…`), and
   normalized.
2. `matrix @ query` scores every chunk in one BLAS call — brute force is
   ~ms at library scale (see *Performance*).
3. The top 48 chunks are aggregated per `(book, chapter)`: the best chunk
   defines the chapter's score and excerpt, and extra pooled chunks increment
   a `mentions` counter shown in the UI as supporting evidence.
4. **Keyword boost:** results whose book or chapter title contains query
   tokens get `+0.10 × (matched/query tokens)` — exact-title hits like
   "Embeddings" rank above incidental matches.
5. **Diversity:** at most 4 chapters per book so one long book cannot fill
   every slot — preparatory material usually lives in *another* book.

The API returns book title, authors, format, chapter, page range, score,
excerpt and the library-relative path of every result.

### Reading plans (optional)

When enabled and an Ollama server answers on `ollama.url` (availability is
probed with a 2 s timeout, cached 30 s), the top 12 results are formatted as
numbered references and passed to the local model with instructions to order
them — *start here → go deeper → prerequisites* — citing exact books, chapters
and pages. Any failure degrades silently to plain retrieval; the app is fully
functional without Ollama.

## HTTP API

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Single-page UI (vanilla JS, no build step) |
| `/docs` | GET | This document, rendered |
| `/api/search?q=…&k=12&llm=1` | GET | Chapter-level search |
| `/api/status` | GET | Index stats, pending diff, ingestion state, LLM availability |
| `/api/ingest?full=1` | POST | Start incremental (default) or full re-index; 409 if running |
| `/api/ingest/status` | GET | Live progress (`state`, `done/total`, `current`, `errors`) |
| `/api/books/{id}/open` | POST | Open with the OS default viewer |
| `/api/reveal?path=…` | POST | Reveal in the file manager |
| `/api/books/problematic` | GET | Books skipped/failed during ingestion |

`open`/`reveal` resolve the path and require it to stay inside `books_dir`,
preventing path traversal (including symlinks pointing out of the library).

### Security model

The app is local-first and has no user accounts; it relies on three layers:

1. **Loopback-only by default.** The server refuses to bind a non-loopback
   host unless `allow_remote: true` is set explicitly in `config.yaml`.
2. **Host-header allowlist.** Requests whose `Host` is not
   `127.0.0.1` / `localhost` / `::1` get 403 — this blocks DNS-rebinding
   attacks, where a hostile domain resolves to `127.0.0.1` and would bypass
   CORS read restrictions.
3. **Per-session token on mutations.** A random token is generated at server
   start, injected only into the served index page, and required as the
   `X-Book-Finder-Token` header on `POST /api/ingest`, `/api/books/{id}/open`
   and `/api/reveal`. Cross-origin pages can fire POSTs but cannot read the
   token (CORS), so drive-by file-opening/re-indexing is prevented.

Additionally: all SQL is parameterized; subprocess calls use argv arrays (no
shell); the UI renders all book-controlled strings (titles, snippets, paths)
through HTML-escaping and uses no inline event handlers; NumPy caches are
loaded with `allow_pickle=False`. Malicious-document risk in the PDF/EPUB
C parsers remains — keep dependencies updated.

## Configuration

Resolution order (later wins): built-in defaults → `config.yaml`
(gitignored, created from `config.example.yaml` on first run) → environment
variables (`BOOKS_DIR`, `RAG_DIR`, `EMBEDDING_MODEL`, `HOST`, `PORT`,
`OLLAMA_URL`, `OLLAMA_MODEL`). `BOOK_FINDER_CONFIG` points at a different
config file. See [config.example.yaml](../config.example.yaml) for the full
schema with comments.

## Performance

Measured constants (`app/`): chunk cap 1200 chars, embedding dim 384.

| Quantity | Scaling |
|---|---|
| Index size | ≈ 2 KB per chunk (text + 1.5 KB vector) |
| Memory while searching | full matrix resident: ~150 KB per 1 000 chunks |
| Query latency | one 384-d matrix×vector product, plus ~150–400 ms query embedding on CPU |
| Ingestion throughput | extraction ≈ 5–15 pages/s; embedding ≈ 15–60 chunks/s depending on CPU |

Brute force is intentional: at < 10⁶ vectors it beats approximate indexes on
simplicity, exactness and startup time, and keeps the index trivially
portable between machines.

## Project layout

```
app/
  config.py     settings pipeline (defaults < config.yaml < env)
  extractor.py  pdf/epub → chapter-level chunks
  store.py      sqlite store + npz vector cache
  ingest.py     scanning, diffing, background ingestion, embedding
  search.py     scoring, aggregation, boosting, diversity
  llm.py        optional Ollama reading plan
  main.py       FastAPI routes
  static/       single-page UI
tests/smoke_test.py   end-to-end fixture test
docs/IMPLEMENTATION.md  this file
```

## Testing

`tests/smoke_test.py` runs the whole pipeline against a small fixture corpus
(never the real library) and asserts: hidden-directory exclusion, zero-failure
PDF+EPUB ingestion, expected books surfacing for topical queries, page/citation
metadata, rename handling in the diff, and a clean no-op resync.

```bash
BOOKS_DIR=/path/to/fixtures RAG_DIR=/tmp/.rag-test .venv/bin/python tests/smoke_test.py
```

## Extending

- **New formats** (e.g. `.djvu`, `.mobi`): add a parser in `extractor.py`
  returning `BookContent`, register the extension in `BOOK_EXTENSIONS`.
- **Better recall**: swap `EMBEDDING_MODEL` (the re-index is automatic);
  larger models only change embedding throughput and memory.
- **Reranking**: `search.py` has a single scoring function — a cross-encoder
  pass over the 48-chunk pool is a natural drop-in.
