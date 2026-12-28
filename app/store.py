"""SQLite-backed book/chunk store + numpy vector cache.

Everything lives under RAG_DIR (inside the synced books folder). The SQLite
file is the source of truth; matrix.npy is a derived cache for fast startup,
rebuilt automatically when stale or missing.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from .config import DB_PATH, EMBEDDING_MODEL, MATRIX_PATH, RAG_DIR

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS books(
  id INTEGER PRIMARY KEY,
  rel_path TEXT UNIQUE NOT NULL,
  title TEXT, authors TEXT, format TEXT,
  page_count INTEGER, mtime REAL, size INTEGER,
  status TEXT DEFAULT 'indexed', note TEXT,
  ingested_at TEXT
);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY,
  book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  chapter TEXT, chapter_idx INTEGER,
  page_start INTEGER, page_end INTEGER,
  text TEXT, embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_book ON chunks(book_id);
"""


def connect() -> sqlite3.Connection:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)


def stored_model() -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='embedding_model'").fetchone()
        return row["value"] if row else None


def set_model():
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
            (EMBEDDING_MODEL,),
        )


def known_files() -> dict[str, tuple[int, float, int]]:
    """rel_path -> (id, mtime, size)"""
    with connect() as conn:
        rows = conn.execute("SELECT id, rel_path, mtime, size FROM books").fetchall()
    return {r["rel_path"]: (r["id"], r["mtime"], r["size"]) for r in rows}


def save_book(conn: sqlite3.Connection, rel_path: str, mtime: float, size: int, book, vectors: np.ndarray):
    cur = conn.execute(
        """INSERT INTO books(rel_path, title, authors, format, page_count, mtime, size, status, note, ingested_at)
           VALUES (?,?,?,?,?,?,?,?,?, datetime('now'))
           ON CONFLICT(rel_path) DO UPDATE SET
             title=excluded.title, authors=excluded.authors, format=excluded.format,
             page_count=excluded.page_count, mtime=excluded.mtime, size=excluded.size,
             status=excluded.status, note=excluded.note, ingested_at=excluded.ingested_at""",
        (rel_path, book.title, book.authors, book.fmt, book.page_count, mtime, size,
         "indexed" if book.chunks else "skipped", book.note),
    )
    book_id = conn.execute("SELECT id FROM books WHERE rel_path=?", (rel_path,)).fetchone()["id"]
    conn.execute("DELETE FROM chunks WHERE book_id=?", (book_id,))
    conn.executemany(
        """INSERT INTO chunks(book_id, chapter, chapter_idx, page_start, page_end, text, embedding)
           VALUES (?,?,?,?,?,?,?)""",
        [
            (book_id, c.chapter, c.chapter_idx, c.page_start, c.page_end, c.text,
             vectors[i].astype(np.float32).tobytes())
            for i, c in enumerate(book.chunks)
        ],
    )
    return book_id


def mark_book(conn: sqlite3.Connection, rel_path: str, mtime: float, size: int,
              fmt: str, status: str, note: str):
    conn.execute(
        """INSERT INTO books(rel_path, title, authors, format, page_count, mtime, size, status, note, ingested_at)
           VALUES (?,?,?,?,?,?,?,?,?, datetime('now'))
           ON CONFLICT(rel_path) DO UPDATE SET
             mtime=excluded.mtime, size=excluded.size, status=excluded.status,
             note=excluded.note, ingested_at=excluded.ingested_at""",
        (rel_path, Path(rel_path).stem, "", fmt, 0, mtime, size, status, note),
    )


def delete_books(conn: sqlite3.Connection, rel_paths: list[str]):
    conn.executemany("DELETE FROM books WHERE rel_path=?", [(p,) for p in rel_paths])


def stats() -> dict:
    with connect() as conn:
        books = conn.execute("SELECT COUNT(*) c FROM books WHERE status='indexed'").fetchone()["c"]
        skipped = conn.execute("SELECT COUNT(*) c FROM books WHERE status!='indexed'").fetchone()["c"]
        chunks = conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
        last = conn.execute("SELECT MAX(ingested_at) m FROM books").fetchone()["m"]
    return {"books": books, "skipped": skipped, "chunks": chunks, "last_ingested": last}


def list_problematic(limit=500) -> list[dict]:
    """All books that did not get indexed ('skipped'/'error'), newest first."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT rel_path, title, format, status, note
               FROM books WHERE status != 'indexed'
               ORDER BY ingested_at DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# vector access
# ---------------------------------------------------------------------------

def _load_matrix_from_db() -> tuple[np.ndarray, list[dict]]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT c.id cid, c.embedding, c.chapter, c.chapter_idx, c.page_start, c.page_end,
                      c.text, b.id bid, b.rel_path, b.title, b.authors, b.format
               FROM chunks c JOIN books b ON b.id=c.book_id WHERE b.status='indexed'
               ORDER BY c.id"""
        ).fetchall()
    meta_rows = [dict(r) for r in rows]
    for r in meta_rows:
        r.pop("embedding", None)
    if not rows:
        return np.zeros((0, 384), dtype=np.float32), meta_rows
    mat = np.frombuffer(b"".join(rows_to_bytes(rows)), dtype=np.float32).reshape(len(rows), -1)
    return mat.copy(), meta_rows


def rows_to_bytes(rows):
    return [r["embedding"] for r in rows]


def load_vectors() -> tuple[np.ndarray, list[dict]]:
    """(normalized embedding matrix, parallel chunk metadata). Cached via matrix.npy."""
    if MATRIX_PATH.exists():
        try:
            data = np.load(MATRIX_PATH, allow_pickle=False)
            mat = data["mat"]
            meta_rows = json.loads(data["meta"].tobytes().decode())
            with connect() as conn:
                count = conn.execute(
                    "SELECT COUNT(*) c FROM chunks c JOIN books b ON b.id=c.book_id WHERE b.status='indexed'"
                ).fetchone()["c"]
            if count == len(meta_rows):
                return mat, meta_rows
        except Exception:
            pass
    mat, meta_rows = _load_matrix_from_db()
    save_vector_cache(mat, meta_rows)
    return mat, meta_rows


def save_vector_cache(mat: np.ndarray, meta_rows: list[dict]):
    try:
        RAG_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(MATRIX_PATH) + ".tmp",
            mat=mat,
            meta=np.frombuffer(json.dumps(meta_rows).encode(), dtype=np.uint8),
        )
        Path(str(MATRIX_PATH) + ".tmp.npz").replace(MATRIX_PATH)
    except Exception:
        pass  # cache is best-effort


def rebuild_vector_cache():
    mat, meta = _load_matrix_from_db()
    save_vector_cache(mat, meta)


def vector_cache_age() -> float | None:
    try:
        return time.time() - MATRIX_PATH.stat().st_mtime
    except OSError:
        return None
