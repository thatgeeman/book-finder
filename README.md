# book-finder

Semantic, chapter-level search over a local library of PDF and EPUB books.

Instead of full-text keyword matching, book-finder indexes every chapter of
every book with vector embeddings and answers questions like *“which chapter of
which book covers breadth-first search?”* — returning ranked results with the
book title, chapter name, page range and a matching excerpt. An optional local
OpenAI-compatible LLM endpoint can synthesize a reading plan, including
preparatory chapters when the topic requires background.

## Features

- Chapter-aware indexing: uses the PDF table of contents and EPUB headings,
  with page-range tracking, so results point to exact locations
- Fully local and offline: no API keys or cloud services (a one-time model
  download is the only network access)
- Incremental indexing: rescans only added/changed/removed books; parallel
  extraction across worker processes with single-writer SQLite commits
- Portable index: stored as SQLite + NumPy inside the library itself, so a
  synced folder (Drive/Dropbox/iCloud) gives you a ready index on every machine
- Zero-config web UI: search, copy paths or open the file location directly
  from results
- Search & plan history: repeat queries are served from stored results and
  stored plans (invalidated automatically when the index changes), browsable
  at `/history` with a clickable tag cloud
- Library overview at `/library`: ingested books with idf-damped topic tags,
  plus the pending queue
- Optional reading plans through any OpenAI-compatible endpoint (OpenAI,
  OpenRouter, local servers like Ollama or LM Studio), with an editable
  system prompt and a JSONL call log

## Requirements

- macOS or Linux
- Python 3.10–3.13 (on Intel Macs prefer 3.12 or older — onnxruntime ships
  no Intel-Mac wheels for 3.13; `run.sh` selects a suitable interpreter)

## Quick start

```bash
./run.sh
```

On first run this creates a virtualenv, installs dependencies, and creates
`config.yaml` from the example. Set `books_dir` in `config.yaml` to your
library, re-run `./run.sh`, then open the app at <http://127.0.0.1:8181> and
press **resync** to build the index. Indexing is a one-time cost proportional
to library size; subsequent syncs are incremental. A running sync can be
halted with **stop** (committed books stay indexed), which is also the way to
apply ingestion-related setting changes promptly.

## Configuration

All settings live in `config.yaml` (gitignored; see
[`config.example.yaml`](config.example.yaml) for the documented template).
You can edit that file directly, or use **/settings** in the app: it shows the
effective values, saves back to `config.yaml` preserving comments, applies
`llm.*` changes instantly, and tells you when a restart is needed. The API key
is write/replace/clear only; the UI never shows more than its last 4
characters. A **Test connection** button fires a real chat completion with the
form values (typed key, saved key, or keyless for local servers) and shows a
details box with the HTTP status, latency, model reply, or the full error body.

| Key | Default | Description |
|---|---|---|
| `books_dir` | `~/books` | Library location, scanned recursively for PDF/EPUB |
| `rag_dir` | `<books_dir>/.rag` | Index storage; keep inside the library to sync it |
| `embedding_model` | `BAAI/bge-small-en-v1.5` | Changing forces a full re-index |
| `host` / `port` | `127.0.0.1` / `8181` | Web server binding (no authentication) |
| `ingest.workers` | 2 | Parallel extraction processes (1 = serial) |
| `llm.base_url` / `llm.api_key` / `llm.model` | OpenAI / empty / `gpt-4o-mini` | Optional reading-plan generation |

Every key can also be overridden with an environment variable (`BOOKS_DIR`,
`RAG_DIR`, `EMBEDDING_MODEL`, `HOST`, `PORT`, `ALLOW_REMOTE`, `LLM_BASE_URL`,
`LLM_API_KEY`, `LLM_MODEL`). `OPENAI_API_KEY` is honored as a fallback key.

To keep using a local Ollama model for plans, set
`base_url: http://localhost:11434/v1` and leave `api_key` empty.

## How it works

> The full technical reference — ingestion, storage, scoring, configuration
> and extension points — lives in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)
> and is served in the app at `/docs`.

1. **Extraction** — PyMuPDF reads each PDF’s outline and splits pages into
   chapters (fixed page windows when no outline exists); EPUBs are split at
   their headings. Chapters are packed into chunks of at most ~1.2 kB,
   with book and chapter titles prepended as embedding context.
2. **Indexing** — chunks are embedded with a small local ONNX model
   (fastembed) and stored in `<rag_dir>/books.db` with their metadata.
3. **Search** — the query is embedded, cosine-similar chunks are aggregated
   per chapter with title-based boosting and per-book diversification, and
   the top chapters are returned with excerpts.
4. **Reading plan (optional)** — the top chapters are passed to any
   OpenAI-compatible chat endpoint with an editable system prompt
   (`prompts/reading_plan.system.txt`); every call is logged as JSONL under
   `<rag_dir>/logs/`.

The index is just two files (`books.db`, `vectors.npz`). Hidden directories
are never scanned, so the index file itself is never ingested. Avoid running
ingestion from two machines simultaneously when syncing the library through a
cloud drive; searching concurrently is safe.

## HTTP API

| Endpoint | Method | Description |
|---|---|---|
| `/api/search?q=…&k=12&llm=1` | GET | Chapter-level search |
| `/api/status` | GET | Index stats, pending changes, ingestion state |
| `/api/ingest?full=1` | POST | Start incremental (`full=0`) or full re-index |
| `/api/ingest/status` | GET | Live ingestion progress |
| `/api/reveal?path=…` | POST | Reveal a book in the file manager |
| `/api/books/problematic` | GET | Books skipped/failed during ingestion |

## Contributing

- **Report a bug**: use the [bug report form](../../issues/new?template=bug_report.yml).
  In the app, click *copy diagnostics* in the header first — it puts versions,
  config (secrets excluded), index stats and recent ingestion errors on your
  clipboard, ready to paste.
- **Request a feature**: use the
  [feature request form](../../issues/new?template=feature_request.yml); skim
  [docs/TODO.md](docs/TODO.md) first.
- Code: see *Development* below and [AGENTS.md](AGENTS.md) for conventions.

## Development

Roadmap and work items: [docs/TODO.md](docs/TODO.md) (also served in-app at
`/docs/todo`).

For a hot-reloading dev server (backend restarts on Python changes; the UI is
served from disk, so browser refresh picks up HTML/JS edits):

```bash
./run.sh            # first run only, to create .venv + config.yaml
.venv/bin/uvicorn app.main:app --reload --port 8181
```

```bash
BOOKS_DIR=/path/to/fixture-library RAG_DIR=/tmp/.rag-test \
  .venv/bin/python tests/smoke_test.py
```

The smoke test exercises scanning, PDF/EPUB extraction, index exclusion,
search relevance and incremental resync against a small fixture corpus.

## Limitations

- Scanned PDFs without a text layer cannot be indexed (listed by
  `/api/books/problematic`)
- EPUB chapter boundaries are heuristic for books with flat markup
- The library is opened read-only; ingestion never modifies book files

## License

[MIT](LICENSE)
