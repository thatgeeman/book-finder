"""Library scanning and background ingestion with progress reporting.

Ingestion is a pipeline: N worker *processes* extract books in parallel
(text cleaning is CPU-bound Python, so threads would not parallelize it),
while the single owner thread embeds and commits results one book at a
time. All database writes happen on the owner thread, so SQLite stays
single-writer and no file-lock coordination is needed beyond its own WAL."""
from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import threading
import traceback
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import config, store
from .config import (
    BOOK_EXTENSIONS,
    BOOKS_DIR,
    EMBEDDING_MODEL,
    RAG_DIR,
)
from .extractor import extract_book

_model = None
_embed_models: list = []
# Separate locks for the two independent model caches: a slow first-load of
# an ingest model must never block query-path model loading (and vice versa).
_model_lock = threading.Lock()
_embed_model_lock = threading.Lock()


def get_embedding_model():
    """Single shared instance for the query path (search)."""
    global _model
    with _model_lock:
        if _model is None:
            from fastembed import TextEmbedding

            # cache under RAG_DIR, not fastembed's $TMPDIR default: Linux
            # tmpfs wipes it on every reboot (64 MB re-download, and silent
            # per-book ingest failures when offline). RAG_DIR is persistent
            # and already syncs with the index to other machines.
            _model = TextEmbedding(model_name=EMBEDDING_MODEL,
                                   cache_dir=str(RAG_DIR / "model_cache"))
        return _model


def _get_embed_model(idx: int):
    """Dedicated model per ingestion embedder thread. fastembed sessions are
    not thread-safe, so each parallel embedder gets its own instance."""
    global _embed_models
    with _embed_model_lock:
        while len(_embed_models) <= idx:
            from fastembed import TextEmbedding

            _embed_models.append(TextEmbedding(
                model_name=EMBEDDING_MODEL,
                cache_dir=str(RAG_DIR / "model_cache")))
        return _embed_models[idx]


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def embed_texts(texts: list[str], model_idx: int = 0) -> np.ndarray:
    # Dedicated per-embedder instance; kept separate from the query-path model
    # so concurrent search and ingestion never share a fastembed session.
    model = _get_embed_model(model_idx)
    return _normalize(np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32))


@lru_cache(maxsize=256)
def _embed_query_cached(text: str) -> np.ndarray:
    model = get_embedding_model()
    vec = np.asarray(list(model.query_embed([text]))[0], dtype=np.float32)
    arr = _normalize(vec.reshape(1, -1))[0]
    # a cache hit hands the same array to every caller: make in-place
    # mutation impossible rather than merely unsafe
    arr.flags.writeable = False
    return arr


def embed_query(text: str) -> np.ndarray:
    # LRU: rewrites, planner concepts and repeated searches reuse embeddings
    return _embed_query_cached(text)


# ---------------------------------------------------------------------------
# scanning / diffing
# ---------------------------------------------------------------------------

def scan_files() -> dict[str, tuple[float, int]]:
    """All books on disk: rel_path -> (mtime, size). Hidden dirs (incl. the
    .rag database folder) are excluded from ingestion."""
    found: dict[str, tuple[float, int]] = {}
    if not BOOKS_DIR.exists():
        return found
    for path in BOOKS_DIR.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in BOOK_EXTENSIONS:
            continue
        try:
            rel = path.relative_to(BOOKS_DIR)
        except ValueError:
            continue
        if any(part.startswith(".") for part in rel.parts):
            continue  # hidden dirs/files: .rag, .git, .DS_Store, ...
        try:
            if RAG_DIR in path.parents:
                continue
        except Exception:
            pass
        try:
            st = path.stat()
        except OSError:
            # file vanished between rglob and stat (cloud-synced library) —
            # skip it rather than failing the whole scan
            continue
        # cloud-evicted placeholders (iCloud "Optimise Mac Storage") exist()
        # but block every read until they download — ingesting one would
        # stall a worker invisibly; a later scan picks the file up
        if store.is_cloud_placeholder(path):
            continue
        # Resolved-path confinement consistent with reveal/relink: a symlinked
        # book would index files outside the library (or inside the hidden index
        # dir), which is never intended.
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if BOOKS_DIR not in resolved.parents:
            continue  # symlink pointing outside the library: never index it
        if RAG_DIR in resolved.parents:
            continue  # symlink pointing into the index dir
        found[str(rel)] = (st.st_mtime, st.st_size)
    return found


def compute_diff() -> dict:
    """Compare disk vs index. Files gone from disk are *missing* (index kept),
    not removed; and a missing book whose (basename, size) matches exactly one
    new file is a *move* — its row just gets the new path, no re-ingest."""
    disk = scan_files()
    known = store.known_files()
    missing = [p for p in known if p not in disk]
    new = [p for p in disk if p not in known]

    moved: list[tuple[str, str]] = []
    used_new: set[str] = set()
    for old in missing:
        base_old = Path(old).name
        candidates = [
            n for n in new
            if n not in used_new
            and Path(n).name == base_old
            and disk[n][1] == known[old][2]  # same basename + size
        ]
        if len(candidates) == 1:
            moved.append((old, candidates[0]))
            used_new.add(candidates[0])

    moved_from = {old for old, _ in moved}
    changed = [
        p for p in disk
        if p in known
        and (abs(disk[p][0] - known[p][1]) > 1e-6 or disk[p][1] != known[p][2])
    ]
    return {
        "new": sorted(p for p in new if p not in used_new),
        "changed": sorted(changed),
        "missing": sorted(p for p in missing if p not in moved_from),
        "moved": moved,
    }


def missing_suggestions() -> list[dict]:
    """Missing books with candidate replacements for manual relinking:
    new/changed files with the same filename (any size), or the same size
    (any filename), most likely first."""
    diff = compute_diff()
    disk = scan_files()
    known = store.known_files()
    out = []
    pool = diff["new"] + diff["changed"]
    for rel in diff["missing"]:
        base = Path(rel).name
        cands = [
            p for p in pool if Path(p).name == base
        ] + [
            p for p in pool if Path(p).name != base and disk[p][1] == known[rel][2]
        ]
        out.append({
            "rel_path": rel,
            "size": known[rel][2],
            "status": known[rel][3],
            "candidates": sorted(set(cands))[:3],
        })
    return out


# ---------------------------------------------------------------------------
# ingestion job
# ---------------------------------------------------------------------------

class _PriorityPicker:
    """Picks the next target live from the queue table, so a prio set during
    a running sync takes effect for the very next book. Order: priority>0
    (higher first, earlier added first), then deprio'd rows (priority=0, by
    added time — they lead the standard queue instead of sinking back into
    alphabetical), then everything else alphabetically."""

    def __init__(self, targets: list[str]):
        self.remaining = sorted(targets)

    def pop(self) -> str | None:
        if not self.remaining:
            return None
        prios = store.queue_priorities()
        hot = [p for p in self.remaining if prios.get(p, (0, ""))[0] > 0]
        warm = [p for p in self.remaining
                if p not in hot and p in prios]  # priority == 0 (deprio'd)
        if hot:
            nxt = min(hot, key=lambda p: (-prios[p][0], prios[p][1], p))
        elif warm:
            nxt = min(warm, key=lambda p: (prios[p][1], p))
        else:
            nxt = self.remaining[0]
        self.remaining.remove(nxt)
        return nxt


def _embed_and_store(rel: str, mtime: float, size: int, book, model_idx: int = 0) -> None:
    """Embed a book's chunks and commit in one transaction. Safe to call from
    multiple embedder threads: each opens its own SQLite connection (WAL
    serializes the brief writes) and uses its own fastembed session."""
    with store.connect() as conn:
        if book.chunks:
            from .text_utils import book_tags

            chapters = list(dict.fromkeys(c.chapter for c in book.chunks))
            df, docs = store.tag_corpus()
            book.tags = book_tags(book.title, chapters, [c.text for c in book.chunks],
                                  df=df, docs=docs)
            # Embed with a contextual header (book > chapter) so chapter
            # openers and topical queries match strongly; raw text is stored
            # untouched for snippets.
            header = book.title[:80]
            vectors = embed_texts(
                [f"{header} > {c.chapter}\n\n{c.text}" for c in book.chunks],
                model_idx=model_idx,
            )
            from . import metadata

            book_meta = metadata.derive(
                rel, book.title, book.authors, book.page_count,
                [c.text for c in book.chunks])
            book_id, cids = store.save_book(conn, rel, mtime, size, book, vectors,
                                            meta=book_meta)
            # keep the in-memory matrix in sync so searches never reload
            # the whole thing mid-ingestion
            store.extend_vec_cache(book_id, rel, book, book_meta, vectors, cids)
            store.dequeue(rel, conn)
        else:
            store.mark_book(conn, rel, mtime, size, book.fmt, "skipped",
                            book.note or "no extractable text")
            store.dequeue(rel, conn)


def _progress_path() -> Path:
    return RAG_DIR / "progress" / f"{os.getpid()}.json"


def _extract_worker(rel: str):
    """Worker process: extract one book fully, no shared state. Runs inside
    the process pool (module must be importable there, so no closures).
    Writes a tiny per-pid progress file every ~25 pages; deleted on exit."""
    path = BOOKS_DIR / rel
    pf = _progress_path()

    def report(pages_done: int, pages_total: int):
        try:
            pf.parent.mkdir(parents=True, exist_ok=True)
            pf.write_text(json.dumps(
                {"rel": rel, "pages_done": pages_done, "pages_total": pages_total}))
        except OSError:
            pass

    st = path.stat()
    try:
        report(0, 0)
        return rel, st.st_mtime, st.st_size, path.suffix[1:].lower(), extract_book(
            path, progress_cb=report)
    finally:
        try:
            pf.unlink(missing_ok=True)
        except OSError:
            pass


# macOS defaults to spawn, whose children re-import __main__ — under uvicorn
# that hangs the pool at startup. fork children inherit the already-imported
# extractor and touch nothing shared (SQLite writes happen only in the owner
# process's embedder threads, never in these children), so fork is the safe
# context everywhere on POSIX.
_MP_CONTEXT = mp.get_context("fork") if os.name == "posix" else None


class IngestionJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.reset()

    def reset(self):
        self.status = {
            "state": "idle",  # idle | running | done | error
            "full": False,
            "workers": 1,
            "total": 0,
            "done": 0,
            "ok": 0,
            "failed": 0,
            "removed": 0,
            "missing": 0,
            "moved": 0,
            "current": [],
            "embedding": [],
            "started_at": None,
            "finished_at": None,
            "errors": [],
            "message": "",
        }
        self._stop = threading.Event()
        self._pending_model_stamp = False

    def start(self, full: bool = False) -> bool:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False
            self.reset()
            self.thread = threading.Thread(target=self._run, args=(full,), daemon=True)
            self.thread.start()
            return True

    def is_running(self) -> bool:
        return bool(self.thread and self.thread.is_alive())

    def stop(self) -> None:
        """Cooperative cancel: the run stops between books; work committed so
        far stays in the index, so a later sync resumes incrementally."""
        self._stop.set()

    _WATCH_STATE_OK = {"idle", "done"}

    def _run(self, full: bool):
        import datetime

        st = self.status
        st["state"] = "running"
        st["full"] = full
        st["workers"] = config.INGEST_WORKERS
        st["started_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            self._run_batches(full)
            # always rebuild derived caches (even after a stop) so search sees
            # the committed books; _finish_run only flips to "done" if still running
            self._finish_run()
        except Exception as e:
            st["state"] = "error"
            st["message"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            st["current"] = []
            st["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    def _run_batches(self, full: bool):
        """Keep processing batches until the diff is empty (auto-pickup):
        books added to the library while a sync runs are ingested by the very
        next batch of the same run, without any manual resync.

        Terminates on: empty diff, a manual stop, chaining disabled, a batch
        with no targets, or a stall (a batch that queued work but completed
        zero books — the safety net against an uncommitted-book infinite
        loop)."""
        st = self.status
        st["batch"] = 0
        stalls = 0
        while True:
            if self._stop.is_set():
                st["state"] = "stopped"
                return
            done_before = st["done"]
            total_before = st["total"]
            self._run_one_batch(full if st["batch"] == 0 else False)
            st["batch"] += 1
            if self._stop.is_set():
                st["state"] = "stopped"
                return
            if st["state"] != "running":
                return
            if st["total"] == total_before:
                # the batch had no targets at all (nothing new/changed to
                # process). done is a running total and cannot tell "nothing
                # to do" from "did nothing" — a clean exit, not a stall
                return
            if not config.INGEST_CHAIN:
                return
            nxt = compute_diff()
            if not nxt["new"] and not nxt["changed"]:
                return
            # work is queued but the batch finished nothing -> stalling
            if st["done"] == done_before:
                stalls += 1
                if stalls >= 3:
                    st["state"] = "stopped"
                    st["message"] = "chain stalled (batch made no progress); stopping"
                    return
            else:
                stalls = 0

    def _run_one_batch(self, full: bool):
        st = self.status
        status_lock = threading.Lock()  # guards st from embedder threads

        store.init_db()
        # model changed -> everything must be re-embedded. The new model is
        # only stamped AFTER a completed rebuild (see _finish_run); stamping
        # now would let an interrupted rebuild look complete and leave a
        # mixed old/new vector space that no future sync re-detects.
        if store.stored_model() not in (None, EMBEDDING_MODEL):
            full = True
            st["message"] = "embedding model changed, full rebuild"
            self._pending_model_stamp = True

        disk = scan_files()
        if full:
            targets = sorted(disk)
            missing = [p for p in store.known_files() if p not in disk]
            moved = []
        else:
            diff = compute_diff()
            targets = sorted(set(diff["new"] + diff["changed"]))
            missing = diff["missing"]
            moved = diff["moved"]
        st["total"] += len(targets)

        with store.connect() as conn:
            for old, new in moved:
                store.relocate_book(conn, old, new, disk[new][0], disk[new][1])
            store.mark_books_missing(conn, missing)
            # previously missing files that are back unchanged flip back
            back = [
                p for p, (mid, mt, sz, status) in store.known_files().items()
                if status == "missing" and p in disk
                and abs(disk[p][0] - mt) <= 1e-6 and disk[p][1] == sz
            ]
            for p in back:
                store.restore_book(conn, p)
        st["removed"] = 0
        st["missing"] = len(missing)
        st["moved"] = len(moved)

        def handle_error(rel: str, path, exc: Exception):
            with status_lock:
                st["failed"] += 1
                st["errors"].append({"book": rel, "error": f"{type(exc).__name__}: {exc}"[:300]})
                st["errors"] = st["errors"][-50:]
            try:
                fs = path.stat()
                with store.connect() as conn:
                    store.mark_book(conn, rel, fs.st_mtime, fs.st_size,
                                    path.suffix[1:].lower(), "error",
                                    f"{type(exc).__name__}: {exc}"[:300])
            except Exception:
                pass

        workers = max(1, st["workers"])
        picker = _PriorityPicker(targets)
        if workers == 1 or len(targets) < 2:
            # serial path: simple and avoids pool startup for tiny runs
            while True:
                if self._stop.is_set():
                    st["state"] = "stopped"
                    break
                rel = picker.pop()
                if rel is None:
                    break
                st["current"] = [rel]
                path = BOOKS_DIR / rel
                try:
                    rel_, mtime, size, _fmt, book = _extract_worker(rel)
                    _embed_and_store(rel_, mtime, size, book)
                    st["ok"] += 1
                except Exception as e:
                    handle_error(rel, path, e)
                st["done"] += 1
        else:
            # parallel path: a dispatcher thread keeps the extraction process
            # pool saturated (refills on every completion, bounded by a
            # backpressure-capped result queue), while a pool of embedder
            # threads (ingest.embed_workers) drains that queue and embeds in
            # parallel. Neither phase idles waiting on the other.
            import queue as qu

            result_q: qu.Queue = qu.Queue(maxsize=workers * 2)
            dispatch_done = threading.Event()

            def put_res(item) -> bool:
                """Queue a result, but never block past a stop request (the
                embedders drain-and-exit on stop, so a full queue would
                otherwise wedge the dispatcher forever and leak the pool)."""
                while not self._stop.is_set():
                    try:
                        result_q.put(item, timeout=0.5)
                        return True
                    except qu.Full:
                        continue
                return False

            def dispatcher() -> None:
                with cf.ProcessPoolExecutor(max_workers=workers, mp_context=_MP_CONTEXT) as pool:
                    inflight: dict[cf.Future, str] = {}

                    def maybe_submit() -> bool:
                        rel = picker.pop()
                        if rel is None:
                            return False
                        inflight[pool.submit(_extract_worker, rel)] = rel
                        return True

                    try:
                        for _ in range(workers):
                            if not maybe_submit():
                                break
                        while inflight:
                            if self._stop.is_set():
                                pool.shutdown(wait=False, cancel_futures=True)
                                inflight.clear()
                                break
                            st["current"] = sorted(inflight.values())
                            done, _ = cf.wait(
                                inflight, return_when=cf.FIRST_COMPLETED, timeout=0.5)
                            for fut in done:
                                rel = inflight.pop(fut)
                                if not put_res((rel, fut)):
                                    pool.shutdown(wait=False, cancel_futures=True)
                                    inflight.clear()
                                    break
                                while len(inflight) < workers and maybe_submit():
                                    pass
                    finally:
                        dispatch_done.set()

            dispatch_thread = threading.Thread(target=dispatcher, daemon=True)
            dispatch_thread.start()

            # embedder pool: N threads drain the result queue in parallel,
            # each with its own fastembed session and SQLite connection.
            # Embedding (CPU/IO bound) no longer serializes behind one thread.
            embed_workers = max(1, config.INGEST_EMBED_WORKERS)

            def embedder(idx: int) -> None:
                while True:
                    if self._stop.is_set():
                        return
                    if dispatch_done.is_set() and result_q.empty():
                        return
                    try:
                        rel, fut = result_q.get(timeout=0.5)
                    except qu.Empty:
                        continue
                    path = BOOKS_DIR / rel
                    try:
                        rel_, mtime, size, _fmt, book = fut.result()
                        with status_lock:
                            st["embedding"].append(rel)  # slow phase; UI-visible
                        _embed_and_store(rel_, mtime, size, book, model_idx=idx)
                        with status_lock:
                            st["ok"] += 1
                    except Exception as e:
                        handle_error(rel, path, e)
                    finally:
                        with status_lock:
                            if rel in st["embedding"]:
                                st["embedding"].remove(rel)
                            st["done"] += 1

            embed_threads = [
                threading.Thread(target=embedder, args=(i,), daemon=True)
                for i in range(embed_workers)
            ]
            for t in embed_threads:
                t.start()
            for t in embed_threads:
                t.join()
            dispatch_thread.join(timeout=5)

            # per-batch cleanup only; heavy caches rebuild once at run end
            if st["state"] == "running":
                st["current"] = []

    def _finish_run(self):
        """Heavy refresh once per run (after the last batch): vector cache,
        tag corpus, topic vocabulary."""
        store.rebuild_vector_cache()
        try:
            store.refresh_tag_corpus()
            store.refresh_topic_vocabulary()
        except Exception:
            pass
        st = self.status
        if st["state"] == "running":
            # a model-change rebuild only becomes the stored model once it has
            # actually completed; an interrupted run leaves the old stamp so the
            # mismatch is re-detected and the rebuild re-promoted
            if self._pending_model_stamp:
                store.set_model()
                self._pending_model_stamp = False
            st["state"] = "done"


JOB = IngestionJob()
