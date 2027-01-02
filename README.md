# book-finder

[![CI](https://github.com/thatgeeman/book-finder/actions/workflows/ci.yml/badge.svg)](https://github.com/thatgeeman/book-finder/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![Platforms](https://img.shields.io/badge/platforms-macOS%20%7C%20Linux%20%7C%20Windows-555555)
![License](https://img.shields.io/badge/license-MIT-green)

<p align="center">
  <img src="hero.png" alt="book-finder — semantic search returning ranked chapters with relevance scores, page numbers, and excerpts" width="880">
</p>

Semantic, **chapter-level** search over a local library of PDF and EPUB books — running entirely on your own machine. No cloud, no API keys required for search, no telemetry.

Ask *"which chapter of which book covers breadth-first search?"* and get back the exact book, chapter, and page range with a matching excerpt — ranked by meaning and by exact terms together (hybrid semantic + BM25 retrieval, fused with reciprocal rank fusion). Optionally wire in an LLM and it goes further: it rewrites your query into related phrasings, works out the prerequisite concepts you're missing, retrieves chapters for each, and assembles a dependency-ordered reading path that skips what you already know.

## Why book-finder

- **Chapter-level, not file-level.** Indexing uses each PDF's table of contents and EPUB headings, so a result points to the exact chapter and page range — not "some 900-page PDF that might mention it."
- **Private and local-first.** Embeddings run on-device via ONNX. Your books never leave your machine, and search works fully offline. The index lives *inside* your library folder, so a synced Drive/Dropbox/iCloud folder hands you a ready index on every device.
- **Fast where it counts.** A warm search over tens of thousands of chunks returns in milliseconds: one BLAS call for the semantic side, a BM25 index for the lexical side, fused with reciprocal rank fusion. Repeat queries are served from a result cache that invalidates when the index size changes (the vector cache also rebuilds on any chunk insert/delete). Re-syncing only re-processes books you added or changed.
- **Scope your search.** Every book is tagged at ingest with metadata — publication year, type (book / paper / notes), code density — so you can restrict a search to, say, code-heavy books published since 2018, or a specific theme. Scopes are deep-linkable and shown as badges on results.
- **Export reports.** One click turns a reading plan (or a plain search, or anything in your history) into a complete PDF: repository link, commit hash, model, timestamp, the learning path, and references grouped by book with page ranges and file paths.
- **Scales its own workload.** Extraction runs across worker processes with backpressure; the database stays single-writer, so indexing in the background never corrupts or blocks your searches.
- **Optional AI reading plans.** Point it at any OpenAI-compatible endpoint — OpenAI, OpenRouter, or a local Ollama / LM Studio — and it plans a prerequisite-aware reading path: what you need to learn, in which order, skipping what you already know. Search is fully functional without it.
- **Boring on purpose.** Plain SQLite + NumPy, a single-page UI with no build step, and a config file you can read in one sitting.

## Requirements

- macOS or Linux
- Python 3.10–3.13 (on Intel Macs prefer 3.12 or older — onnxruntime ships
  no Intel-Mac wheels for 3.13; `run.sh` selects a suitable interpreter)
- x86_64 is the well-trodden path; ARM Linux (Raspberry Pi, Graviton) is
  untested — dependency wheels exist for aarch64, but a missing wheel means a
  30–60 minute source build that needs a C++ toolchain
- **Windows:** native support — run `.\run.ps1` (PowerShell 5.1+ or 7; from a
  ZIP download use `powershell -ExecutionPolicy Bypass -File .\run.ps1`).
  WSL2 also works: run `./run.sh` from a WSL shell and set `books_dir` to a
  WSL path (e.g. `/mnt/c/Users/you/books`) — the index stores forward-slash
  relative paths, so mixing Windows and WSL path forms makes books look
  missing. "Open location" highlights the file in Explorer on Windows and in
  the file manager on Linux; in headless WSL it does nothing.

## Quick start

```bash
./run.sh
```

On Windows, run `.\run.ps1` instead (same first-run behaviour).

On first run this creates a virtualenv, installs dependencies, and creates
`config.yaml` from the example. Set `books_dir` in `config.yaml` to your
library, re-run `./run.sh`, then open the app at <http://127.0.0.1:8181> and
press **resync** to build the index. Indexing is a one-time cost proportional
to library size; subsequent syncs are incremental. A running sync can be
halted with **stop** (committed books stay indexed), which is also the way to
apply ingestion-related setting changes promptly.

> **Downloaded a ZIP instead of `git clone`?** macOS quarantines files from
> downloaded archives and refuses to run the script until you clear it once:
> `xattr -d com.apple.quarantine run.sh`

## Run at login (optional)

`./run.sh` in a terminal works, but the server stops when the terminal closes.
To run book-finder in the background — starting at login and restarting after
crashes:

```bash
./extras/install-service.sh /path/to/book-finder
```

- **macOS:** installs a per-user launchd agent; logs at
  `<install dir>/logs/server.log`.
- **Linux:** installs a systemd user unit; logs via
  `journalctl --user -u book-finder`.
- **Windows:** no installer script — schedule `run.ps1` at logon (crash
  restart needs extra tooling):
  `schtasks /create /tn book-finder /sc onlogon /tr "powershell -ExecutionPolicy Bypass -File C:\path\to\book-finder\run.ps1"`

Run `./run.sh` manually once first so the venv and `config.yaml` exist. The
installer prints the exact stop/uninstall commands it used.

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
| `rag_dir` | `<books_dir>/.rag` | Index storage; keep inside the library to sync it (any local path works too — e.g. outside a synced folder) |
| `index_backup_dir` | `~/.book-finder` | Local staging + backups for shadow re-indexes (deliberately kept out of the synced library) |
| `embedding_model` | `BAAI/bge-small-en-v1.5` | Changing forces a full re-index |
| `host` / `port` | `127.0.0.1` / `8181` | Web server binding (no authentication) |
| `allow_remote` | `false` | Serve to the LAN by binding a non-loopback host. Remote mode accepts IP-literal Host headers only — domain-name headers are rejected (DNS-rebinding protection). Hostname-based LAN access (e.g. `http://myserver.local:8181`) is **not** supported. |
| `ingest.workers` | 2 | Parallel extraction processes (1 = serial) |
| `llm.base_url` / `llm.api_key` / `llm.model` | OpenAI / empty / `gpt-4o-mini` | Optional agentic reading-path planner |

Every key can also be overridden with an environment variable (`BOOKS_DIR`,
`RAG_DIR`, `EMBEDDING_MODEL`, `HOST`, `PORT`, `ALLOW_REMOTE`, `LLM_BASE_URL`,
`LLM_API_KEY`, `LLM_MODEL`). `OPENAI_API_KEY` is honored as a fallback key.

> The llm API key is stored in plaintext in `config.yaml` — gitignored, but
> Spotlight-indexed and cloud-backed-up like any other file in the folder. If
> that's a concern, set the `LLM_API_KEY` environment variable instead (e.g.
> in your shell profile); it is never written to disk.

To keep using a local Ollama model for plans, set
`base_url: http://localhost:11434/v1` and leave `api_key` empty.

## How it works

> The full technical reference — ingestion, storage, scoring, configuration
> and extension points — lives in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md)
> and is served in the app at `/docs`.

1. **Extraction** — PyMuPDF reads each PDF's outline and splits pages into
   chapters (fixed page windows when no outline exists); EPUBs are split at
   their headings. Chapters are packed into chunks of at most ~1.2 kB,
   with book and chapter titles prepended as embedding context.
2. **Indexing** — chunks are embedded with a small local ONNX model
   (fastembed) and stored in `<rag_dir>/books.db` with their metadata.
3. **Search** — the query is embedded, cosine-similar chunks are aggregated
   per chapter with title-based boosting and per-book diversification, and
   the top chapters are returned with excerpts.
4. **Reading plan (optional)** — with the LLM enabled, a two-call
   agentic pipeline turns your question into a learning path: the model
   first plans the prerequisite concepts you still need (given your stated
   background), each concept is retrieved with the same embedding search,
   and a second model call synthesizes a dependency-ordered, cited path.
   Prompts are editable text files under `prompts/`; every call is logged
   as JSONL under `<rag_dir>/logs/`.

The index is just two files (`books.db`, `vectors.npz`). Hidden directories
are never scanned, so the index file itself is never ingested. Avoid running
ingestion from two machines simultaneously when syncing the library through a
cloud drive; searching concurrently is safe.

## Upgrades & re-indexing (shadow re-index)

When an update changes the schema or the extraction output, a full re-index is
needed. book-finder does **not** rewrite your live index in place — that is
risky for a multi-GB database inside a cloud-synced folder. Instead:

1. On launch it detects the upgrade and starts building a replacement index in
   the background, in a staging area under `index_backup_dir` (local disk —
   never inside your synced library). Your existing index keeps serving
   searches the whole time.
2. During the build the app is **read-only**: searches work, but writes
   (history, plans, tags, queue, syncs) are paused — the UI shows a small
   badge with progress, and write requests get a clear 409.
3. When the build finishes, the badge says **"new index ready — restart to
   apply"**. On the next launch the new index is swapped in atomically; the
   old database and vector cache move to
   `<index_backup_dir>/backup-<timestamp>/` (kept for rollback; safe to
   delete), and the staging area is cleaned up.

The swap is crash-safe: the new copy is verified before the old index is moved
aside, and an interrupted swap is recovered automatically at startup. An
interrupted build resumes where it stopped — the staging index is diffed like
any other.

## HTTP API

| Endpoint | Method | Description |
|---|---|---|
| `/api/search?q=…&k=12&llm=1` | GET | Chapter-level search (requires `X-Book-Finder-Token` header) |
| `/api/status` | GET | Index stats, pending changes, ingestion state |
| `/api/ingest?full=1` | POST | Start incremental (`full=0`) or full re-index |
| `/api/ingest/status` | GET | Live ingestion progress |
| `/api/reveal?path=…` | POST | Reveal a book in the file manager |
| `/api/books/problematic` | GET | Books skipped/failed during ingestion |

`/api/search` and live (non-history) `/api/report/pdf` require the
`X-Book-Finder-Token` request header. The token is embedded in every served
page as `<meta name="bf-token" content="…">` and read from there by the UI.
History-based report downloads (`/api/report/pdf?kind=search&rid=…`) stay
open — they are read-only with no LLM calls or side effects.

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
.venv/bin/python tests/make_fixtures.py /tmp/bf-fixtures   # one-time
BOOKS_DIR=/tmp/bf-fixtures RAG_DIR=/tmp/.rag-test \
  .venv/bin/python tests/smoke_test.py
```

The smoke test exercises scanning, PDF/EPUB extraction, index exclusion,
search relevance and incremental resync against a small fixture corpus.

## Limitations

- Scanned PDFs without a text layer cannot be indexed (listed by
  `/api/books/problematic`)
- EPUB chapter boundaries are heuristic for books with flat markup
- The library is opened read-only; ingestion never modifies book files
- iCloud "Optimise Mac Storage" evicts files to the cloud and blocks reads
  until they re-download; book-finder skips placeholders when scanning and
  warns at startup, but the robust setup is excluding `.rag` from sync or
  pointing `rag_dir` outside the iCloud folder

## License

[MIT](LICENSE)