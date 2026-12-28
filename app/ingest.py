"""Library scanning and background ingestion with progress reporting."""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

import numpy as np

from .config import (
    BOOK_EXTENSIONS,
    BOOKS_DIR,
    EMBEDDING_MODEL,
    RAG_DIR,
)
from .extractor import extract_book
from . import store

_model = None
_model_lock = threading.Lock()


def get_embedding_model():
    global _model
    with _model_lock:
        if _model is None:
            from fastembed import TextEmbedding

            _model = TextEmbedding(model_name=EMBEDDING_MODEL)
        return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedding_model()
    vecs = list(model.embed(texts, batch_size=64))
    mat = np.asarray(vecs, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def embed_query(text: str) -> np.ndarray:
    model = get_embedding_model()
    vec = np.asarray(list(model.query_embed([text]))[0], dtype=np.float32)
    n = np.linalg.norm(vec)
    return vec / (n or 1.0)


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
        st = path.stat()
        found[str(rel)] = (st.st_mtime, st.st_size)
    return found


def compute_diff() -> dict:
    disk = scan_files()
    known = store.known_files()
    new = [p for p in disk if p not in known]
    changed = [
        p for p in disk
        if p in known
        and (abs(disk[p][0] - known[p][1]) > 1e-6 or disk[p][1] != known[p][2])
    ]
    removed = [p for p in known if p not in disk]
    return {"new": sorted(new), "changed": sorted(changed), "removed": sorted(removed)}


# ---------------------------------------------------------------------------
# ingestion job
# ---------------------------------------------------------------------------

class IngestionJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.reset()

    def reset(self):
        self.status = {
            "state": "idle",  # idle | running | done | error
            "full": False,
            "total": 0,
            "done": 0,
            "ok": 0,
            "failed": 0,
            "removed": 0,
            "current": "",
            "started_at": None,
            "finished_at": None,
            "errors": [],
            "message": "",
        }
        self._stop = threading.Event()

    def start(self, full: bool = False) -> bool:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return False
            self.reset()
            self.thread = threading.Thread(target=self._run, args=(full,), daemon=True)
            self.thread.start()
            return True

    def _run(self, full: bool):
        import datetime

        st = self.status
        st["state"] = "running"
        st["full"] = full
        st["started_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        try:
            store.init_db()
            # model changed -> everything must be re-embedded
            if store.stored_model() not in (None, EMBEDDING_MODEL):
                full = True
                st["message"] = "embedding model changed, full rebuild"
            store.set_model()

            disk = scan_files()
            if full:
                targets = sorted(disk)
                removed = [p for p in store.known_files() if p not in disk]
            else:
                diff = compute_diff()
                targets = sorted(set(diff["new"] + diff["changed"]))
                removed = diff["removed"]
            st["total"] = len(targets)

            with store.connect() as conn:
                store.delete_books(conn, removed)
            st["removed"] = len(removed)

            for rel in targets:
                st["current"] = rel
                path = BOOKS_DIR / rel
                try:
                    mtime, size = path.stat().st_mtime, path.stat().st_size
                    book = extract_book(path)
                    with store.connect() as conn:
                        if book.chunks:
                            # Embed with a contextual header (book › chapter) so chapter
                            # openers and topical queries match strongly; raw text is
                            # stored untouched for snippets.
                            header = book.title[:80]
                            vectors = embed_texts(
                                [f"{header} › {c.chapter}\n\n{c.text}" for c in book.chunks]
                            )
                            store.save_book(conn, rel, mtime, size, book, vectors)
                        else:
                            store.mark_book(conn, rel, mtime, size, path.suffix[1:].lower(),
                                            "skipped", book.note or "no extractable text")
                    st["ok"] += 1
                except Exception as e:  # keep going, one bad book must not stop the run
                    st["failed"] += 1
                    st["errors"].append({"book": rel, "error": f"{type(e).__name__}: {e}"[:300]})
                    st["errors"] = st["errors"][-50:]
                    try:
                        with store.connect() as conn:
                            store.mark_book(conn, rel, path.stat().st_mtime, path.stat().st_size,
                                            path.suffix[1:].lower(), "error",
                                            f"{type(e).__name__}: {e}"[:300])
                    except Exception:
                        pass
                st["done"] += 1

            store.rebuild_vector_cache()
            st["state"] = "done"
        except Exception as e:
            st["state"] = "error"
            st["message"] = f"{type(e).__name__}: {e}"
            traceback.print_exc()
        finally:
            st["current"] = ""
            st["finished_at"] = datetime.datetime.now(datetime.timezone.utc).isoformat()


JOB = IngestionJob()
