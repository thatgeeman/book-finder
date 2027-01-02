"""SQLite-backed book/chunk store + numpy vector cache.

Everything lives under RAG_DIR (inside the synced books folder). The SQLite
file is the source of truth; vectors.npz is a derived cache for fast startup,
rebuilt automatically when stale or missing.
"""
from __future__ import annotations

import json
import os
import platform
import sqlite3
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .config import DB_PATH, EMBEDDING_MODEL, MATRIX_PATH, RAG_DIR
from .text_utils import tokenize

SCHEMA = """
PRAGMA journal_mode=WAL;
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS books(
  id INTEGER PRIMARY KEY,
  rel_path TEXT UNIQUE NOT NULL,
  title TEXT, authors TEXT, format TEXT,
  page_count INTEGER, mtime REAL, size INTEGER,
  status TEXT DEFAULT 'indexed', note TEXT,
  ingested_at TEXT,
  pub_year INTEGER, doc_type TEXT,
  code_density REAL, technical REAL
);
CREATE TABLE IF NOT EXISTS chunks(
  id INTEGER PRIMARY KEY,
  book_id INTEGER NOT NULL REFERENCES books(id) ON DELETE CASCADE,
  chapter TEXT, chapter_idx INTEGER,
  page_start INTEGER, page_end INTEGER,
  text TEXT, embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_book ON chunks(book_id);
-- Lexical (BM25) side of hybrid search. External-content FTS5 table over
-- chunks.text, kept in sync by triggers; one-time backfill in init_db.
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, content='chunks', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS chunks_fts_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_fts_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text)
    VALUES ('delete', old.id, old.text);
  INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TABLE IF NOT EXISTS plans(
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,
  base_url TEXT, model TEXT,
  query TEXT NOT NULL,
  num_refs INTEGER,
  user_message TEXT,
  plan TEXT,
  ok INTEGER DEFAULT 0,
  latency_ms INTEGER,
  error TEXT,
  usage TEXT,
  plan_meta TEXT
);
CREATE INDEX IF NOT EXISTS idx_plans_ts ON plans(ts);
CREATE TABLE IF NOT EXISTS searches(
  id INTEGER PRIMARY KEY,
  ts TEXT NOT NULL,
  query TEXT NOT NULL,
  query_norm TEXT NOT NULL,
  k INTEGER,
  ms INTEGER,
  chunks_searched INTEGER,
  results TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_searches_norm ON searches(query_norm, k);
CREATE TABLE IF NOT EXISTS queue(
  rel_path TEXT PRIMARY KEY,
  priority INTEGER DEFAULT 1,
  added_at TEXT
);
"""


def connect() -> sqlite3.Connection:
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


# one-time-per-process gate for the FTS integrity check in init_db
_FTS_CHECKED = False

# Bump when the schema changes shape OR when extraction output changes for
# already-indexed books. Version upgrades are NOT handled here anymore:
# app.index_upgrade owns them (shadow re-index — build a replacement index
# out-of-place, swap it in at startup, freeze the live DB read-only meanwhile).
# v3: shadow re-index introduced; the old in-place mtime=-1 re-ingest marks
# are superseded by the swap flow.
SCHEMA_VERSION = 3


def init_db():
    global _FTS_CHECKED
    with connect() as conn:
        conn.executescript(SCHEMA)
        # lightweight migrations for databases created before a column existed
        plan_cols = {r["name"] for r in conn.execute("PRAGMA table_info(plans)").fetchall()}
        if "chunks_count" not in plan_cols:
            conn.execute("ALTER TABLE plans ADD COLUMN chunks_count INTEGER")
        if "plan_meta" not in plan_cols:
            conn.execute("ALTER TABLE plans ADD COLUMN plan_meta TEXT")
        book_cols = {r["name"] for r in conn.execute("PRAGMA table_info(books)").fetchall()}
        if "tags" not in book_cols:
            conn.execute("ALTER TABLE books ADD COLUMN tags TEXT")
        if "manual_tags" not in book_cols:
            # user-assigned tags, stored apart from auto topic tags so
            # re-ingestion (which recomputes `tags`) never overwrites them
            conn.execute("ALTER TABLE books ADD COLUMN manual_tags TEXT")
        for col, decl in (("pub_year", "INTEGER"), ("doc_type", "TEXT"),
                          ("code_density", "REAL"), ("technical", "REAL")):
            if col not in book_cols:
                conn.execute(f"ALTER TABLE books ADD COLUMN {col} {decl}")
        for table in ("plans", "searches"):
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if "topics" not in cols:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN topics TEXT")
        s_cols = {r["name"] for r in conn.execute("PRAGMA table_info(searches)").fetchall()}
        if "enhanced" not in s_cols:
            conn.execute("ALTER TABLE searches ADD COLUMN enhanced INTEGER DEFAULT 0")
        # one-time FTS backfill: triggers only cover writes made after they
        # existed, so databases created before the index need a rebuild
        row = conn.execute("SELECT value FROM meta WHERE key='fts_built'").fetchone()
        if not row:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
            conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('fts_built', '1')")
        elif not _FTS_CHECKED:
            # repair path, once per process: a crash during a WAL checkpoint can
            # corrupt the FTS B-trees. A count comparison cannot detect desync
            # (COUNT on an external-content table reads the content side), but
            # 'integrity-check' catches corruption and rebuild repairs it.
            _FTS_CHECKED = True
            try:
                conn.execute(
                    "INSERT INTO chunks_fts(chunks_fts) VALUES('integrity-check')").fetchall()
            except sqlite3.Error:
                conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES('rebuild')")
        # schema-version handling: this function owns STRUCTURAL migrations
        # (the ALTER TABLEs above) but NOT version upgrades — those are owned
        # by app.index_upgrade (shadow re-index), which builds a replacement
        # index out-of-place and swaps it in at startup. Stamping or
        # force-reingesting here would mutate the live DB mid-upgrade.
        ver_row = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        stored_ver = int(ver_row["value"]) if ver_row else None
        if stored_ver is None:
            n_books = conn.execute("SELECT COUNT(*) FROM books").fetchone()[0]
            if n_books == 0:
                # fresh database (install or staging): stamp the current version
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),))
            # else: legacy DB with content — leave it unstamped; the upgrade
            # orchestrator owns it


def normalize_query(q: str) -> str:
    return " ".join(q.lower().split())


# Read-only mode: set while a shadow re-index is in flight (building, or
# finished and awaiting the restart that applies it). The live index is
# frozen — the HTTP layer refuses writes; the persistence paths below skip.
_READONLY = False
_READONLY_LOGGED = False


def set_readonly(value: bool) -> None:
    global _READONLY, _READONLY_LOGGED
    _READONLY = bool(value)
    if _READONLY:
        _READONLY_LOGGED = False


def is_readonly() -> bool:
    return _READONLY


def _note_readonly_skip(what: str) -> None:
    global _READONLY_LOGGED
    if not _READONLY_LOGGED:
        _READONLY_LOGGED = True
        print(f"[book-finder] read-only mode: {what} skipped "
              "(reindex in progress)", flush=True)


def is_cloud_placeholder(path) -> bool:
    """True if `path` is a cloud-evicted placeholder (iCloud "Optimise Mac
    Storage" swaps files for zero-byte stubs; any read then blocks until the
    file downloads, which looks like a hung server or a stuck ingest worker).
    Best-effort and macOS-only: anything unexpected returns False, so the
    callers simply keep their previous behaviour."""
    if platform.system() != "Darwin":
        return False
    try:
        # os.getxattr, not the xattr binary: this runs for every scanned file
        # AND on every /api/status poll (the diff is a full scan) — a
        # subprocess per file made large cloud-synced libraries crawl (the UI
        # hung on an empty library while status requests never completed).
        # The syscall is microseconds and independent of PATH resolution.
        os.getxattr(str(path), "com.apple.icloud.itemIsPlaceholder")
        return True
    except Exception:
        return False  # ENODATA (xattr absent = normal), ENOTSUP, unreadable…


def chunk_count() -> int:
    with connect() as conn:
        return conn.execute(
            """SELECT COUNT(*) c FROM chunks c JOIN books b ON b.id=c.book_id
               WHERE b.status IN ('indexed','missing')"""
        ).fetchone()["c"]


def stored_model() -> str | None:
    with connect() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='embedding_model'").fetchone()
        return row["value"] if row else None


def lexical_rank(tokens: list[str], limit: int = 60,
                 filters: dict | None = None) -> list[dict]:
    """BM25-ranked chunks for a tokenized query, via the FTS5 index.

    Returns dicts with chunk_id, book/chapter metadata and a snippet, best
    match first; empty when there are no tokens or the index is not built.
    SQLite's bm25() is more-negative-is-better, hence ORDER BY ... ASC."""
    if not tokens:
        return []
    match = " OR ".join('"' + t.replace('"', " ") + '"' for t in tokens)
    # only live books: the vector side restricts to indexed/missing, so the
    # lexical side must too, or stale chunks of error/skipped books surface
    where, params = book_filter_sql(filters)
    status = "b.status IN ('indexed','missing')"
    where = f"{status} AND {where}" if where else status
    try:
        with connect() as conn:
            rows = conn.execute(
                f"""SELECT f.rowid AS chunk_id, f.s,
                          c.book_id, c.chapter, c.page_start, c.page_end,
                          b.title, b.authors, b.format, b.rel_path,
                          b.pub_year, b.doc_type, b.code_density,
                          substr(c.text, 1, 420) AS snippet
                   FROM (SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts
                         WHERE chunks_fts MATCH ?) f
                   JOIN chunks c ON c.id = f.rowid
                   JOIN books b ON b.id = c.book_id
                   WHERE {where}
                   ORDER BY f.s ASC LIMIT ?""",
                [match, *params, limit],
            ).fetchall()
    except sqlite3.OperationalError:
        return []  # index not built yet on this database
    return [dict(r) for r in rows]


def _like_escape(s: str) -> str:
    """Escape LIKE wildcards so user input matches literally (not as %/_)."""
    return s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def book_filter_sql(f: dict | None) -> tuple[str, list]:
    """SQL predicate over the books table for scope filters (year range, doc
    types, theme tags, code band). Empty filters yield no clause."""
    if not f:
        return "", []
    clauses: list[str] = []
    params: list = []
    if f.get("year_from") is not None:
        clauses.append("b.pub_year >= ?")
        params.append(f["year_from"])
    if f.get("year_to") is not None:
        clauses.append("b.pub_year <= ?")
        params.append(f["year_to"])
    types = [t for t in (f.get("types") or []) if t]
    if types:
        clauses.append(f"b.doc_type IN ({','.join('?' * len(types))})")
        params.extend(types)
    for t in f.get("themes") or []:
        like = f'%"{_like_escape(t.strip().lower())}"%'
        clauses.append("(b.tags LIKE ? ESCAPE '\\' OR b.manual_tags LIKE ? ESCAPE '\\')")
        params.extend([like, like])
    band = f.get("code")
    if band == "heavy":
        clauses.append("b.code_density >= 0.4")
    elif band == "light":
        clauses.append("b.code_density < 0.4")
    return " AND ".join(clauses), params


def allowed_book_ids(f: dict | None) -> set[int] | None:
    """Book ids matching the scope filters (None when unfiltered) — used to
    mask the flat vector matrix before scoring."""
    if not f:
        return None
    where, params = book_filter_sql(f)
    sql = "SELECT b.id FROM books b" + (f" WHERE {where}" if where else "")
    with connect() as conn:
        return {r["id"] for r in conn.execute(sql, params).fetchall()}


def books_missing_meta() -> list[dict]:
    with connect() as conn:
        return [dict(r) for r in conn.execute(
            "SELECT id, rel_path, title, page_count FROM books "
            "WHERE doc_type IS NULL").fetchall()]


def update_book_meta(book_id: int, meta: dict) -> None:
    with connect() as conn:
        conn.execute(
            """UPDATE books SET pub_year=?, doc_type=?, code_density=?, technical=?
               WHERE id=?""",
            (meta.get("pub_year"), meta.get("doc_type"), meta.get("code_density"),
             meta.get("technical"), book_id),
        )


def set_model():
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_model', ?)",
            (EMBEDDING_MODEL,),
        )


def known_files() -> dict[str, tuple[int, float, int, str]]:
    """rel_path -> (id, mtime, size, status)"""
    with connect() as conn:
        rows = conn.execute("SELECT id, rel_path, mtime, size, status FROM books").fetchall()
    return {r["rel_path"]: (r["id"], r["mtime"], r["size"], r["status"]) for r in rows}


def save_book(conn: sqlite3.Connection, rel_path: str, mtime: float, size: int, book, vectors: np.ndarray,
              meta: dict | None = None):
    tags = json.dumps(getattr(book, "tags", None) or [])
    meta = meta or {}
    authors = meta.get("authors") or book.authors
    cur = conn.execute(
        """INSERT INTO books(rel_path, title, authors, format, page_count, mtime, size, status, note, tags,
                               pub_year, doc_type, code_density, technical, ingested_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?, datetime('now'))
           ON CONFLICT(rel_path) DO UPDATE SET
             title=excluded.title, authors=excluded.authors, format=excluded.format,
             page_count=excluded.page_count, mtime=excluded.mtime, size=excluded.size,
             status=excluded.status, note=excluded.note, tags=excluded.tags,
             pub_year=excluded.pub_year, doc_type=excluded.doc_type,
             code_density=excluded.code_density, technical=excluded.technical,
             ingested_at=excluded.ingested_at""",
        (rel_path, book.title, authors, book.fmt, book.page_count, mtime, size,
         "indexed" if book.chunks else "skipped", book.note, tags,
         meta.get("pub_year"), meta.get("doc_type"), meta.get("code_density"),
         meta.get("technical")),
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
    # the deleted-then-reinserted ids, in insert order == vectors order; the
    # in-memory matrix needs real cids so lexical hits can map rowid -> row
    cids = [r["id"] for r in conn.execute(
        "SELECT id FROM chunks WHERE book_id=? ORDER BY id", (book_id,))]
    return book_id, cids


def extend_vec_cache(book_id: int, rel_path: str, book, meta: dict | None,
                     vectors: np.ndarray, cids: list[int] | None = None):
    """Append a freshly committed book's vectors to the in-memory matrix.

    Without this, every ingest commit invalidates the whole matrix and the
    next search pays a full reload — seconds to minutes at large libraries.
    Here the committed book replaces its own rows; count stays in sync with
    the database, so searches hit memory mid-run."""
    global _VEC_GEN
    _CHUNK_COUNT_CACHE["at"] = 0.0  # commits are visible immediately, not via the TTL
    meta = meta or {}
    cids = cids or []
    new_rows = [{
        "cid": cids[i] if i < len(cids) else -1,
        "chapter": c.chapter, "chapter_idx": c.chapter_idx,
        "page_start": c.page_start, "page_end": c.page_end, "text": c.text,
        "bid": book_id, "rel_path": rel_path, "title": book.title,
        "authors": meta.get("authors") or book.authors, "format": book.fmt,
        "pub_year": meta.get("pub_year"), "doc_type": meta.get("doc_type"),
        "code_density": meta.get("code_density"),
    } for i, c in enumerate(book.chunks)]
    with _VEC_LOCK:
        old_mat, old_meta = _VEC_MEM["mat"], _VEC_MEM["meta"]
        if old_mat is None:
            return  # memory not loaded yet; the npz/DB path will handle it
        keep = [m["bid"] != book_id for m in old_meta]
        parts = []
        if any(keep):
            parts.append(old_mat[np.array(keep)])
        if vectors is not None and len(vectors):
            parts.append(vectors)
        mat = np.vstack(parts) if parts else old_mat[:0]
        meta_rows = [m for m, k in zip(old_meta, keep) if k] + new_rows
        _VEC_MEM.update(mat=mat, meta=meta_rows, count=len(meta_rows))
        _VEC_GEN += 1  # cache just got newer data: stale slow loads skip their write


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


def mark_books_missing(conn: sqlite3.Connection, rel_paths: list[str]):
    """Files vanished from disk: keep the index, only mark them missing.
    Their chunks stay searchable, and the mark flips back automatically if
    the file reappears at the same path unchanged."""
    conn.executemany(
        "UPDATE books SET status='missing', note='file not on disk' WHERE rel_path=?",
        [(p,) for p in rel_paths],
    )


def relocate_book(conn: sqlite3.Connection, old_rel: str, new_rel: str,
                  mtime: float | None = None, size: int | None = None):
    """Point a book's row (and all its chunks) at a new library path.
    Pass mtime/size when the file is known unchanged (auto-detected move);
    omit them for a manual relink so the next diff treats the file as
    changed and re-embeds the fresh content under the same identity."""
    if mtime is None:
        conn.execute(
            "UPDATE books SET rel_path=?, note=? WHERE rel_path=?",
            (new_rel, f"relinked from {old_rel}", old_rel),
        )
    else:
        conn.execute(
            "UPDATE books SET rel_path=?, mtime=?, size=?, note=?, "
            "status = CASE WHEN status='missing' THEN 'indexed' ELSE status END "
            "WHERE rel_path=?",
            (new_rel, mtime, size, f"moved from {old_rel}", old_rel),
        )


def restore_book(conn: sqlite3.Connection, rel_path: str):
    """Previously missing file is back at the same path, unchanged."""
    conn.execute(
        "UPDATE books SET status='indexed', note='' WHERE rel_path=? AND status='missing'",
        (rel_path,),
    )


# ---------------------------------------------------------------------------
# reading-plan / search history
# ---------------------------------------------------------------------------

# Characters that can break out of an HTML attribute or JS string context.
# LLM-sourced topics are rendered into the frontend (history.html, index.html)
# where they land inside inline onclick attributes; stripping these characters
# at storage time prevents XSS regardless of how the frontend handles them.
_TOPIC_DANGEROUS = str.maketrans("", "", '"\'<>\\`')


def sanitize_topic(t: str) -> str:
    """Strip HTML/JS-dangerous characters from a topic string.

    Double-quote, single-quote, angle brackets, backslash, and backtick can
    all be used to break out of HTML attribute or JS string contexts.  Safe
    topic phrases (letters, digits, spaces, hyphens, plus signs, punctuation
    like periods and commas) are unaffected."""
    return t.translate(_TOPIC_DANGEROUS)


def _sanitize_topics(topics: list[str] | None) -> list[str]:
    """Sanitize a list of topics, dropping any that become empty."""
    if not topics:
        return []
    return [s for t in topics if (s := sanitize_topic(t))]


def save_plan(entry: dict) -> None:
    if _READONLY:
        _note_readonly_skip("plan write")
        return
    with connect() as conn:
        known_cols = {r["name"] for r in conn.execute("PRAGMA table_info(plans)").fetchall()}
        values = {
            "ts": entry.get("ts", ""),
            "base_url": entry.get("base_url", ""),
            "model": entry.get("model", ""),
            "query": entry.get("query", ""),
            "num_refs": entry.get("num_refs", 0),
            "user_message": entry.get("user_message", ""),
            "plan": entry.get("plan"),
            "ok": 1 if entry.get("ok") else 0,
            "latency_ms": entry.get("latency_ms"),
            "error": entry.get("error"),
            "usage": json.dumps(entry.get("usage")) if entry.get("usage") else None,
            "chunks_count": entry.get("chunks_count"),
            "topics": json.dumps(_sanitize_topics(entry.get("topics"))),
            "plan_meta": (json.dumps(entry["plan_meta"], ensure_ascii=False)
                          if entry.get("plan_meta") else None),
        }
        insert_cols = [c for c in values if c in known_cols]
        conn.execute(
            f"INSERT INTO plans({', '.join(insert_cols)}) "
            f"VALUES ({', '.join('?' * len(insert_cols))})",
            tuple(values[c] for c in insert_cols),
        )


def backfill_plan_meta_from_searches() -> int:
    """Plans stored without plan_meta.refs — single-pass fallback plans
    written before refs were recorded — get their reference list reconstructed
    from the stored search of the same query and index size. The numbering is
    re-derived with the same formatter the plan prose used and the row is
    skipped when it does not reproduce the recorded num_refs (index or k
    changed since), so a wrong book can never be linked."""
    from .llm import _format_references

    done = 0
    with connect() as conn:
        rows = conn.execute(
            """SELECT id, query, num_refs, chunks_count FROM plans
               WHERE ok=1 AND plan IS NOT NULL AND plan_meta IS NULL
                 AND num_refs > 0""").fetchall()
        for r in rows:
            s = conn.execute(
                """SELECT results FROM searches
                   WHERE query_norm=? AND (chunks_searched=? OR chunks_searched IS NULL)
                   ORDER BY ts DESC LIMIT 1""",
                (normalize_query(r["query"]), r["chunks_count"])).fetchone()
            if not s:
                continue
            try:
                groups = (json.loads(s["results"]) or {}).get("groups") or []
            except ValueError:
                continue
            _text, n, refs = _format_references(groups)
            if n != r["num_refs"] or not refs:
                continue
            conn.execute("UPDATE plans SET plan_meta=? WHERE id=?",
                         (json.dumps({"refs": refs}, ensure_ascii=False), r["id"]))
            done += 1
    return done


def find_plan(query_norm: str, model: str, chunks_count: int) -> dict | None:
    """Newest successful plan for the same normalized query, model, and index
    size. The index-size guard means a plan is never reused after books were
    added or removed. Returns {"plan": str, "meta": dict|None} or None."""
    with connect() as conn:
        row = conn.execute(
            """SELECT plan, plan_meta FROM plans
               WHERE ok=1 AND plan IS NOT NULL AND plan != ''
                 AND lower(trim(query))=lower(trim(?)) AND model=?
                 AND chunks_count=?
               ORDER BY ts DESC LIMIT 1""",
            (query_norm, model, chunks_count),
        ).fetchone()
    if not row:
        return None
    meta = None
    if row["plan_meta"]:
        try:
            meta = json.loads(row["plan_meta"])
        except (ValueError, TypeError):
            meta = None
    return {"plan": row["plan"], "meta": meta}


def upsert_search(query: str, k: int, ms: int, chunks_searched: int, out: dict,
                  topics: list[str] | None = None) -> None:
    if _READONLY:
        _note_readonly_skip("search history write")
        return
    import datetime as _dt

    topics = _sanitize_topics(topics)
    with connect() as conn:
        conn.execute(
            """INSERT INTO searches(ts, query, query_norm, k, ms, chunks_searched, results, topics)
               VALUES (?,?,?,?,?,?,?,?)
               ON CONFLICT(query_norm, k) DO UPDATE SET
                 ts=excluded.ts, query=excluded.query, ms=excluded.ms,
                 chunks_searched=excluded.chunks_searched, results=excluded.results,
                 topics=excluded.topics""",
            (
                _dt.datetime.now(_dt.timezone.utc).isoformat(), query,
                normalize_query(query), k, ms, chunks_searched,
                json.dumps({"results": out.get("results", []), "groups": out.get("groups", []),
                            "topics": topics or []},
                           ensure_ascii=False),
                json.dumps(topics or []),
            ),
        )


def find_search(query_norm: str, k: int, chunks_count: int) -> dict | None:
    """Stored result iff it was computed against the same index size."""
    with connect() as conn:
        row = conn.execute(
            """SELECT ms, results, topics FROM searches
               WHERE query_norm=? AND k=? AND chunks_searched=?""",
            (query_norm, k, chunks_count),
        ).fetchone()
    if not row:
        return None
    try:
        data = json.loads(row["results"])
    except ValueError:
        return None  # corrupt stored row: treat as a cache miss, not a 500
    data.setdefault("topics", _row_topics(row))
    data["cached"] = True
    data["ms"] = row["ms"]
    return data


def _row_topics(row) -> list[str]:
    try:
        return json.loads(row["topics"]) if row["topics"] else []
    except ValueError:
        return []


def remove_row_topic(table: str, row_id: int, topic: str) -> list[str] | None:
    assert table in ("searches", "plans")
    with connect() as conn:
        row = conn.execute(f"SELECT topics FROM {table} WHERE id=?", (row_id,)).fetchone()
        if not row:
            return None
        topics = [t for t in _row_topics(row) if t != topic]
        conn.execute(f"UPDATE {table} SET topics=? WHERE id=?",
                     (json.dumps(topics), row_id))
        return topics


def remove_search_topic_by_key(query_norm: str, k: int, topic: str) -> list[str] | None:
    with connect() as conn:
        row = conn.execute(
            "SELECT id FROM searches WHERE query_norm=? AND k=?",
            (query_norm, k)).fetchone()
    return remove_row_topic("searches", row["id"], topic) if row else None


def remove_topic_everywhere(topic: str) -> int:
    """Strip one topic from every stored search and plan. Returns rows touched."""
    changed = 0
    for table in ("searches", "plans"):
        with connect() as conn:
            rows = conn.execute(
                f"SELECT id, topics FROM {table} WHERE topics LIKE ? ESCAPE '\\'",
                (f'%"{_like_escape(topic)}"%',)).fetchall()
            for r in rows:
                topics = [t for t in _row_topics(r) if t != topic]
                conn.execute(f"UPDATE {table} SET topics=? WHERE id=?",
                             (json.dumps(topics), r["id"]))
                changed += 1
    return changed


def get_search_row(row_id: int) -> dict | None:
    """One stored search-history row (results/topics parsed), for exports."""
    with connect() as conn:
        r = conn.execute("SELECT * FROM searches WHERE id=?", (row_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    for key in ("results", "topics"):
        try:
            d[key] = json.loads(d[key]) if d.get(key) else ({} if key == "results" else [])
        except ValueError:
            d[key] = {} if key == "results" else []
    return d


def get_plan_row(row_id: int) -> dict | None:
    """One stored plan-history row (plan_meta/topics parsed), for exports."""
    with connect() as conn:
        r = conn.execute("SELECT * FROM plans WHERE id=?", (row_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    try:
        d["plan_meta"] = json.loads(d["plan_meta"]) if d.get("plan_meta") else None
    except ValueError:
        d["plan_meta"] = None
    try:
        d["topics"] = json.loads(d["topics"]) if d.get("topics") else []
    except ValueError:
        d["topics"] = []
    return d


def delete_history_row(kind: str, row_id: int) -> bool:
    """Delete one stored history row (kind: 'search' or 'plan'). Returns True
    when a row was deleted."""
    table = {"search": "searches", "plan": "plans"}.get(kind)
    if table is None:
        return False
    with connect() as conn:
        cur = conn.execute(f"DELETE FROM {table} WHERE id=?", (row_id,))
    return cur.rowcount > 0


def mark_search_enhanced(row_id: int) -> None:
    """Flag a stored search as AI-enhanced (its plan now lives in `plans`)."""
    with connect() as conn:
        conn.execute("UPDATE searches SET enhanced=1 WHERE id=?", (row_id,))


def list_searches(page: int = 0, per_page: int = 5, tag: str = "", q: str = "") -> dict:
    where, args = "WHERE 1=1", []
    if tag:
        where += " AND topics LIKE ? ESCAPE '\\'"
        args.append(f'%"{_like_escape(tag.lower())}"%')
    if q:
        # substring filter for the history search box; LIKE is case-insensitive
        # for ASCII, and _like_escape keeps user %/_ literal
        where += " AND query LIKE ? ESCAPE '\\'"
        args.append(f"%{_like_escape(q)}%")
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) c FROM searches {where}", args).fetchone()["c"]
        rows = conn.execute(
            f"""SELECT id, ts, query, k, ms, chunks_searched, results, topics,
                       COALESCE(enhanced, 0) AS enhanced,
                       EXISTS(SELECT 1 FROM plans p
                              WHERE p.ok=1 AND p.plan IS NOT NULL AND p.plan != ''
                                AND lower(trim(p.query)) = lower(trim(searches.query))
                       ) AS has_plan
                FROM searches {where} ORDER BY ts DESC LIMIT ? OFFSET ?""",
            args + [per_page, page * per_page],
        ).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        try:
            d["topics"] = json.loads(d["topics"]) if d.get("topics") else []
        except ValueError:
            d["topics"] = []
        try:
            data = json.loads(d.pop("results"))
        except ValueError:
            continue  # skip a corrupt row rather than 500ing the whole page
        groups = data.get("groups", [])
        d["books"] = [g.get("book_title", "") for g in groups[:4]]
        d["chapters"] = sum(len(g.get("chapters", [])) for g in groups)
        d["results"] = data
        out.append(d)
    return {"total": total, "page": page, "per_page": per_page, "searches": out}


def backfill_plans_from_jsonl(jsonl_path) -> int:
    """Import plan calls logged before the plans table existed (dedupe by
    ts+query+model). Rows already imported by an older column set (no
    plan_meta/chunks_count/topics) are repaired from the log instead of
    skipped, so history linkification does not depend on when a plan ran.
    Returns the number imported."""
    path = Path(jsonl_path)
    if not path.exists():
        return 0
    imported = 0
    with connect() as conn:
        known = {
            (r["ts"], r["query"], r["model"]): r["id"]
            for r in conn.execute("SELECT id, ts, query, model FROM plans").fetchall()
        }
        rows = []
        repairs = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                e = json.loads(line)
            except ValueError:
                continue
            key = (e.get("ts", ""), e.get("query", ""), e.get("model", ""))
            if not key[0]:
                continue
            meta = (json.dumps(e["plan_meta"], ensure_ascii=False)
                    if e.get("plan_meta") else None)
            chunks = e.get("chunks_count")
            # the log file is written before/independently of the store-level
            # sanitization, so imported topics get the same treatment
            topics = (json.dumps(_sanitize_topics(e.get("topics")))
                      if e.get("topics") else None)
            if key in known:
                if meta:
                    repairs.append((meta, chunks, topics, known[key]))
                continue
            rows.append((
                e.get("ts", ""), e.get("base_url", ""), e.get("model", ""),
                e.get("query", ""), e.get("num_refs", 0), e.get("user_message", ""),
                e.get("plan"), 1 if e.get("ok") else 0, e.get("latency_ms"),
                e.get("error"), json.dumps(e.get("usage")) if e.get("usage") else None,
                chunks, topics, meta,
            ))
        conn.executemany(
            """INSERT INTO plans(ts, base_url, model, query, num_refs, user_message,
                                 plan, ok, latency_ms, error, usage,
                                 chunks_count, topics, plan_meta)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        for meta, chunks, topics, pid in repairs:
            conn.execute(
                """UPDATE plans SET plan_meta=?,
                       chunks_count=COALESCE(chunks_count, ?),
                       topics=COALESCE(topics, ?)
                   WHERE id=?""",
                (meta, chunks, topics, pid))
        imported = len(rows)
    return imported


def list_plans(page: int = 0, per_page: int = 5, tag: str = "", query: str = "",
               q: str = "") -> dict:
    """Successful plans only, newest first. Plan-log rows without a plan
    text (planner/retrieval stage entries) are not history items.

    When `query` is non-empty, only plans whose stored query normalises to the
    same lower(trim(?)) value are returned. This mirrors the EXISTS subquery in
    list_searches that sets has_plan, so the "AI plans →" deep-link never
    lands on an empty list."""
    where = "WHERE ok=1 AND plan IS NOT NULL AND plan != ''"
    args: list = []
    if tag:
        where += " AND topics LIKE ? ESCAPE '\\'"
        args.append(f'%"{_like_escape(tag.lower())}"%')
    if query:
        # Parameterized — never interpolate user input.
        # lower(trim(?)) is the same normalization the EXISTS subquery in
        # list_searches uses for has_plan, keeping the two in sync.
        where += " AND lower(trim(query)) = lower(trim(?))"
        args.append(query.strip())
    if q:
        # substring filter (history search box); query= above stays exact-match
        # for the "AI plans →" deep link
        where += " AND query LIKE ? ESCAPE '\\'"
        args.append(f"%{_like_escape(q)}%")
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) c FROM plans {where}", args).fetchone()["c"]
        rows = conn.execute(
            f"""SELECT id, ts, base_url, model, query, plan, latency_ms, topics, plan_meta
                FROM plans {where} ORDER BY ts DESC LIMIT ? OFFSET ?""",
            args + [per_page, page * per_page],
        ).fetchall()
    plans = []
    for r in rows:
        d = dict(r)
        try:
            d["topics"] = json.loads(d["topics"]) if d.get("topics") else []
        except ValueError:
            d["topics"] = []
        try:
            d["plan_meta"] = json.loads(d["plan_meta"]) if d.get("plan_meta") else {}
        except ValueError:
            d["plan_meta"] = {}
        plans.append(d)
    return {"total": total, "page": page, "per_page": per_page, "plans": plans}


def query_tags(limit: int = 40) -> list[dict]:
    """Aggregate the stored thematic topics (never raw query words)."""
    from collections import Counter

    with connect() as conn:
        rows = conn.execute(
            "SELECT topics, 0 boost FROM searches "
            "UNION ALL SELECT topics, 1 boost FROM plans WHERE ok=1"
        ).fetchall()
    counts: Counter = Counter()
    for r in rows:
        try:
            topics = json.loads(r["topics"]) if r["topics"] else []
        except ValueError:
            topics = []
        for t in set(topics):
            counts[t] += 1 + r["boost"]
    return [{"tag": t, "count": c} for t, c in counts.most_common(limit)]


def stats() -> dict:
    with connect() as conn:
        books = conn.execute("SELECT COUNT(*) c FROM books WHERE status='indexed'").fetchone()["c"]
        missing = conn.execute("SELECT COUNT(*) c FROM books WHERE status='missing'").fetchone()["c"]
        skipped = conn.execute("SELECT COUNT(*) c FROM books WHERE status NOT IN ('indexed','missing')").fetchone()["c"]
        chunks = conn.execute("SELECT COUNT(*) c FROM chunks").fetchone()["c"]
        last = conn.execute("SELECT MAX(ingested_at) m FROM books").fetchone()["m"]
    return {"books": books, "missing": missing, "skipped": skipped, "chunks": chunks, "last_ingested": last}


# ---------------------------------------------------------------------------
# ingestion priority queue
# ---------------------------------------------------------------------------

def queue_priorities() -> dict[str, tuple[int, str]]:
    with connect() as conn:
        rows = conn.execute("SELECT rel_path, priority, added_at FROM queue").fetchall()
    return {r["rel_path"]: (r["priority"], r["added_at"] or "") for r in rows}


def prio_book(rel_path: str, priority: int = 1) -> None:
    with connect() as conn:
        conn.execute(
            """INSERT INTO queue(rel_path, priority, added_at)
               VALUES (?,?, datetime('now'))
               ON CONFLICT(rel_path) DO UPDATE SET priority=excluded.priority""",
            (rel_path, priority),
        )


def deprio_book(rel_path: str) -> None:
    """Remove a priority but keep the row as priority=0, so the book leads
    the standard (non-prio) section instead of falling back alphabetically."""
    with connect() as conn:
        conn.execute(
            "UPDATE queue SET priority=0 WHERE rel_path=?", (rel_path,))


def dequeue(rel_path: str, conn=None) -> None:
    """Clear the queue row after a successful ingest. MUST run on the caller's
    connection when invoked inside a write block — a second connection inside
    a SQLite write transaction deadlocks (SQLITE_BUSY after the timeout)."""
    if conn is None:
        with connect() as c:
            c.execute("DELETE FROM queue WHERE rel_path=?", (rel_path,))
    else:
        conn.execute("DELETE FROM queue WHERE rel_path=?", (rel_path,))


def _parse_doc_tags(d: dict) -> dict:
    """JSON tag columns -> python lists (NULL or garbage -> empty)."""
    for col in ("tags", "manual_tags"):
        try:
            d[col] = json.loads(d[col]) if d.get(col) else []
        except ValueError:
            d[col] = []
    return d


def list_documents() -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            """SELECT b.rel_path, b.title, b.authors, b.format, b.status, b.note,
                      b.tags, b.manual_tags, b.ingested_at, COUNT(c.id) chunks
               FROM books b LEFT JOIN chunks c ON c.book_id=b.id
               GROUP BY b.id ORDER BY b.ingested_at DESC"""
        ).fetchall()
    out = [_parse_doc_tags(dict(r)) for r in rows]
    return out


def list_documents_paged(page: int = 0, per_page: int = 10, q: str = "") -> dict:
    """Title-keyword search over ingested documents with pagination.
    All keywords must match the title (case-insensitive)."""
    clauses, args = ["1=1"], []
    for kw in q.lower().split():
        clauses.append("lower(b.title) LIKE ? ESCAPE '\\'")
        args.append(f"%{_like_escape(kw)}%")
    where = " AND ".join(clauses)
    with connect() as conn:
        total = conn.execute(f"SELECT COUNT(*) c FROM books b WHERE {where}", args).fetchone()["c"]
        rows = conn.execute(
            f"""SELECT b.rel_path, b.title, b.authors, b.format, b.status, b.note,
                       b.tags, b.manual_tags, b.ingested_at, COUNT(c.id) chunks
                FROM books b LEFT JOIN chunks c ON c.book_id=b.id
                WHERE {where}
                GROUP BY b.id ORDER BY b.ingested_at DESC
                LIMIT ? OFFSET ?""",
            args + [per_page, page * per_page],
        ).fetchall()
    out = []
    for r in rows:
        d = _parse_doc_tags(dict(r))
        out.append(d)
    return {"total": total, "page": page, "per_page": per_page, "docs": out}


def get_document(rel_path: str) -> dict | None:
    """One document row (same shape as list_documents_paged entries) for the
    reference drawer; None when the book is unknown. rel_path is a DB key,
    never a filesystem path, so no on-disk guard applies here."""
    with connect() as conn:
        row = conn.execute(
            """SELECT b.rel_path, b.title, b.authors, b.format, b.status, b.note,
                      b.tags, b.manual_tags, b.ingested_at,
                      b.pub_year, b.doc_type, COUNT(c.id) chunks
               FROM books b LEFT JOIN chunks c ON c.book_id=b.id
               WHERE b.rel_path=? GROUP BY b.id""",
            (rel_path,),
        ).fetchone()
    return _parse_doc_tags(dict(row)) if row else None


def books_missing_tags() -> list[int]:
    # '[]' is NOT recomputed: an empty list means the user deleted every tag
    # deliberately; NULL means never computed (pre-tags databases).
    with connect() as conn:
        rows = conn.execute(
            "SELECT id FROM books WHERE status='indexed' AND tags IS NULL"
        ).fetchall()
    return [r["id"] for r in rows]


def mark_for_retry(rel_path: str) -> bool:
    """Force a failed/skipped book back into the next diff as 'changed', so
    the next sync re-ingests it. Returns False when the book is unknown."""
    with connect() as conn:
        cur = conn.execute(
            "UPDATE books SET mtime=-1 WHERE rel_path=? AND status IN ('error','skipped')",
            (rel_path,),
        )
        return cur.rowcount > 0


def remove_book_tag(rel_path: str, tag: str) -> list[str] | None:
    """Remove one topic tag from a book. Returns the remaining tags, or None
    if the book is unknown. Empty results persist as '[]' (never backfilled)."""
    with connect() as conn:
        row = conn.execute("SELECT id, tags FROM books WHERE rel_path=?",
                           (rel_path,)).fetchone()
        if not row:
            return None
        try:
            tags = json.loads(row["tags"]) if row["tags"] else []
        except ValueError:
            tags = []
        tags = [t for t in tags if t != tag]
        conn.execute("UPDATE books SET tags=? WHERE id=?",
                     (json.dumps(tags), row["id"]))
        return tags


_MAX_MANUAL_TAGS = 30


def _norm_manual_tag(tag: str) -> str:
    """Manual tags: lowercase, whitespace collapsed (phrases allowed, matching
    the theme-filter LIKE matching and the topic vocabulary)."""
    return " ".join(str(tag).lower().split())


def add_book_manual_tag(rel_path: str, tag: str) -> list[str] | None:
    """Add a user-assigned tag to a book. Returns the updated tag list, or
    None if the book is unknown; ValueError on an empty tag or when the
    per-book cap is reached. Idempotent for duplicates."""
    t = _norm_manual_tag(tag)[:60]
    if not t:
        raise ValueError("tag is empty")
    with connect() as conn:
        row = conn.execute("SELECT id, manual_tags FROM books WHERE rel_path=?",
                           (rel_path,)).fetchone()
        if not row:
            return None
        try:
            tags = json.loads(row["manual_tags"]) if row["manual_tags"] else []
        except ValueError:
            tags = []
        if t not in tags:
            if len(tags) >= _MAX_MANUAL_TAGS:
                raise ValueError(f"manual tag limit reached ({_MAX_MANUAL_TAGS})")
            tags.append(t)
            conn.execute("UPDATE books SET manual_tags=? WHERE id=?",
                          (json.dumps(tags), row["id"]))
        return list(tags)


def remove_book_manual_tag(rel_path: str, tag: str) -> list[str] | None:
    """Remove one manual tag (case/whitespace-insensitive). Returns the
    remaining tags, or None if the book is unknown."""
    t = _norm_manual_tag(tag)
    with connect() as conn:
        row = conn.execute("SELECT id, manual_tags FROM books WHERE rel_path=?",
                           (rel_path,)).fetchone()
        if not row:
            return None
        try:
            tags = json.loads(row["manual_tags"]) if row["manual_tags"] else []
        except ValueError:
            tags = []
        tags = [x for x in tags if x != t]
        conn.execute("UPDATE books SET manual_tags=? WHERE id=?",
                      (json.dumps(tags), row["id"]))
        return tags


def tag_corpus() -> tuple[dict, int]:
    """(df table, doc count) snapshot for idf-damped tag extraction."""
    with connect() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='tag_corpus'").fetchone()
    if not row:
        return {}, 0
    try:
        data = json.loads(row["value"])
        return data.get("df", {}), int(data.get("docs", 0))
    except ValueError:
        return {}, 0


def refresh_tag_corpus() -> None:
    """Recompute the term document-frequency snapshot over all books.
    Distinct terms per book; kept under meta so ingest uses fresh damping."""
    from collections import Counter

    from .text_utils import _DOMAIN_FILLER, tokenize

    df: Counter = Counter()
    docs = 0
    with connect() as conn:
        book_rows = conn.execute(
            "SELECT id, title FROM books WHERE status IN ('indexed','missing')"
        ).fetchall()
    for brow in book_rows:
        _title, chapters, texts = book_text_for_tags(brow["id"])
        terms = set(t for t in tokenize(" ".join([brow["title"] or ""] + chapters + texts))
                    if t not in _DOMAIN_FILLER)
        for t in terms:
            df[t] += 1
        docs += 1
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('tag_corpus', ?)",
            (json.dumps({"df": dict(df.most_common(20000)), "docs": docs}),),
        )


# ---------------------------------------------------------------------------
# query topics (thematic tags grounded in the library, not raw query words)
# ---------------------------------------------------------------------------

def _top_vocabulary() -> dict:
    with connect() as conn:
        row = conn.execute("SELECT value FROM meta WHERE key='topic_vocab'").fetchone()
    if not row:
        return {}
    try:
        return json.loads(row["value"])
    except ValueError:
        return {}


def refresh_topic_vocabulary(limit: int = 400) -> None:
    """Topic vocabulary = per-book idf tags + title/chapter phrases, filtered
    by corpus idf so generic words never become 'topics'. Stored in meta;
    rebuilt after each sync."""
    from collections import Counter

    vocab: Counter = Counter()
    df, docs = tag_corpus()

    def generic(term: str) -> bool:
        return docs > 0 and df.get(term, 0) > max(2, 0.25 * docs)

    def add(term: str, weight: int = 1):
        if term and not term.isdigit():
            vocab[term] += weight

    with connect() as conn:
        brows = conn.execute(
            "SELECT title, tags, manual_tags FROM books WHERE status IN ('indexed','missing')"
        ).fetchall()
    for brow in brows:
        try:
            for t in json.loads(brow["tags"]) if brow["tags"] else []:
                add(t, 3)  # idf tags are pre-filtered, always topical
        except ValueError:
            pass
        try:
            for t in json.loads(brow["manual_tags"]) if brow["manual_tags"] else []:
                add(t, 3)  # user-assigned tags are always topical
        except ValueError:
            pass
        words = tokenize(brow["title"] or "", min_len=3)
        for w in words:  # book titles are short and meant to name the topic
            add(w, 2)
        for i in range(len(words) - 1):
            add(words[i] + " " + words[i + 1], 2)

    with connect() as conn:
        chaps = {r["chapter"] for r in conn.execute(
            "SELECT DISTINCT chapter FROM chunks WHERE chapter != ''").fetchall()}
    for ch in chaps:
        if not ch or ch.startswith("Pages "):
            continue
        words = tokenize(ch, min_len=3)
        for w in words:
            if not generic(w):
                add(w)
        for i in range(len(words) - 1):
            add(words[i] + " " + words[i + 1], 2)  # phrases stay thematic

    common = vocab.most_common(limit)
    with connect() as conn:
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('topic_vocab', ?)",
            (json.dumps(dict(common)),),
        )


def topics_for_query(query: str, fallback_tags: list[str] | None = None,
                     limit: int = 6) -> list[str]:
    """Thematic tags for a query: vocabulary terms found in it (phrases beat
    their parts); if nothing matches, the topic tags of the best-matching
    book stand in."""
    vocab = _top_vocabulary()
    words = tokenize(query, min_len=3)
    phrases = {words[i] + " " + words[i + 1] for i in range(len(words) - 1)}
    singles = set(words)
    hits = [t for t in vocab if (t in phrases) or (" " not in t and t in singles)]
    hits.sort(key=lambda t: -vocab[t])
    if not hits and fallback_tags:
        hits = [t for t in fallback_tags if t][:limit]
    return hits[:limit]


def book_tags_by_id(book_id: int) -> list[str]:
    with connect() as conn:
        row = conn.execute("SELECT tags FROM books WHERE id=?", (book_id,)).fetchone()
    if not row or not row["tags"]:
        return []
    try:
        return json.loads(row["tags"])
    except ValueError:
        return []


def backfill_query_topics(force: bool = False) -> int:
    """Assign topics to searches/plans (all rows when force=True, only rows
    missing topics otherwise)."""
    done = 0
    for table in ("searches", "plans"):
        with connect() as conn:
            cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()}
            if "topics" not in cols:
                continue
            cond = "1=1" if force else "topics IS NULL"
            rows = conn.execute(f"SELECT id, query FROM {table} WHERE {cond}").fetchall()
            for r in rows:
                conn.execute(f"UPDATE {table} SET topics=? WHERE id=?",
                             (json.dumps(topics_for_query(r["query"] or "")), r["id"]))
                done += 1
    return done


def set_book_tags(book_id: int, tags: list[str]) -> None:
    with connect() as conn:
        conn.execute("UPDATE books SET tags=? WHERE id=?",
                     (json.dumps(tags), book_id))


def book_text_for_tags(book_id: int) -> tuple[str, list[str], list[str]]:
    """(title, chapter titles, chunk texts) for keyword extraction."""
    with connect() as conn:
        b = conn.execute("SELECT title FROM books WHERE id=?", (book_id,)).fetchone()
        rows = conn.execute(
            "SELECT chapter, text FROM chunks WHERE book_id=?", (book_id,)
        ).fetchall()
    title = b["title"] if b else ""
    chapters = []
    seen = set()
    texts = []
    for r in rows:
        c = r["chapter"] or ""
        if c not in seen:
            seen.add(c)
            chapters.append(c)
        texts.append(r["text"] or "")
    return title, chapters, texts


def list_problematic(limit=500) -> list[dict]:
    """All books that did not get indexed ('skipped'/'error'), newest first."""
    with connect() as conn:
        rows = conn.execute(
            """SELECT rel_path, title, format, status, note
               FROM books WHERE status IN ('skipped', 'error')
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
                      c.text, b.id bid, b.rel_path, b.title, b.authors, b.format,
                      b.pub_year, b.doc_type, b.code_density
               FROM chunks c JOIN books b ON b.id=c.book_id
               WHERE b.status IN ('indexed','missing')
               ORDER BY c.id"""
        ).fetchall()
    meta_rows = [dict(r) for r in rows]
    for r in meta_rows:
        r.pop("embedding", None)
    if not rows:
        return np.zeros((0, 384), dtype=np.float32), meta_rows
    # pre-allocated, filled row-by-row: b"".join over every embedding BLOB peaks
    # at ~2-3x the working set (rows + joined bytes + matrix) — gigabytes of
    # transient allocation on a large library.
    mat = np.empty((len(rows), len(rows[0]["embedding"]) // 4), dtype=np.float32)
    for i, r in enumerate(rows):
        mat[i] = np.frombuffer(r["embedding"], dtype=np.float32)
    return mat, meta_rows


_VEC_MEM: dict = {"mat": None, "meta": None, "count": -1}
_VEC_LOCK = threading.Lock()
# bumped on every cache mutation (extend/rebuild). A slow load_vectors captures
# it before reading and compares after: a bump means the cache was modified
# while we were loading, so what we loaded is stale relative to the cache and
# must not be written over it. Count alone can't tell "cache grew since my
# read" from "index shrank since my read" — generation can't be fooled either.
_VEC_GEN = 0
# The cache-hit fast path must not hold _VEC_LOCK across a SQLite round-trip
# (chunk_count() opens a connection and runs a COUNT — under concurrent load
# that serializes ingest commits behind every search). Chunk counts move
# slowly and commits invalidate this cache explicitly, so a sub-second TTL
# keeps them visible immediately.
_CHUNK_COUNT_CACHE: dict = {"val": -1, "at": 0.0}
_CHUNK_COUNT_TTL = 0.3


def _cached_chunk_count() -> int:
    now = time.time()
    if now - _CHUNK_COUNT_CACHE["at"] < _CHUNK_COUNT_TTL:
        return _CHUNK_COUNT_CACHE["val"]
    v = chunk_count()
    _CHUNK_COUNT_CACHE.update(val=v, at=now)
    return v


def load_vectors() -> tuple[np.ndarray, list[dict]]:
    """(normalized embedding matrix, parallel chunk metadata).

    Three tiers, fastest first:
    1. In-memory matrix — valid whenever the index size is unchanged, which
       is the common case. Avoids re-reading the ~70 MB matrix on every
       search (the old code reloaded it whenever the on-disk npz went stale,
       which happens on every ingest commit).
    2. On-disk ``vectors.npz`` — used after a restart or when it is still in
       sync with the database.
    3. Full rebuild from SQLite — only when the npz is missing or stale.
    """
    with _VEC_LOCK:
        if _VEC_MEM["mat"] is not None and _VEC_MEM["count"] == _cached_chunk_count():
            return _VEC_MEM["mat"], _VEC_MEM["meta"]
        gen_at_entry = _VEC_GEN
    mat, meta_rows = _load_vectors_from_disk_or_db()
    with _VEC_LOCK:
        # a concurrent extend/rebuild during our load means the cache holds
        # newer data than what we just read; writing would clobber it
        if _VEC_MEM["mat"] is None or _VEC_GEN == gen_at_entry:
            _VEC_MEM.update(mat=mat, meta=meta_rows, count=len(meta_rows))
        return _VEC_MEM["mat"], _VEC_MEM["meta"]


def max_chunk_id() -> int:
    with connect() as conn:
        r = conn.execute("SELECT COALESCE(MAX(id), 0) m FROM chunks").fetchone()
    return int(r["m"])


def _load_vectors_from_disk_or_db() -> tuple[np.ndarray, list[dict]]:
    # an evicted iCloud placeholder exists() but np.load would block until
    # it downloads — the first search after idle would look frozen; skip the
    # disk tier and rebuild from the DB instead
    if MATRIX_PATH.exists() and not is_cloud_placeholder(MATRIX_PATH):
        try:
            data = np.load(MATRIX_PATH, allow_pickle=False)
            mat = data["mat"]
            meta_rows = json.loads(data["meta"].tobytes().decode())
            # count alone misses same-size changes (a re-chunked book); the
            # max chunk id moves whenever any chunk was deleted/inserted
            if (chunk_count() == len(meta_rows) and meta_rows
                    and "pub_year" in meta_rows[0]
                    and int(data["maxid"][0]) == max_chunk_id()):
                return mat, meta_rows
        except Exception:
            pass
    mat, meta_rows = _load_matrix_from_db()
    save_vector_cache(mat, meta_rows)
    return mat, meta_rows


def save_vector_cache(mat: np.ndarray, meta_rows: list[dict]):
    try:
        RAG_DIR.mkdir(parents=True, exist_ok=True)
        # thread id too: FastAPI runs sync handlers in a thread pool, so
        # concurrent searches share a PID and would interleave writes
        tmp = f"{MATRIX_PATH}.tmp{os.getpid()}-{threading.get_ident()}.npz"
        np.savez_compressed(
            tmp,
            mat=mat,
            meta=np.frombuffer(json.dumps(meta_rows).encode(), dtype=np.uint8),
            maxid=np.array([max_chunk_id()]),
        )
        Path(tmp).replace(MATRIX_PATH)
    except Exception:
        pass  # cache is best-effort


def rebuild_vector_cache():
    global _VEC_GEN
    _CHUNK_COUNT_CACHE["at"] = 0.0
    mat, meta = _load_matrix_from_db()
    save_vector_cache(mat, meta)
    # update the in-memory tier in place so the next search is a cache hit
    with _VEC_LOCK:
        _VEC_MEM["mat"] = mat
        _VEC_MEM["meta"] = meta
        _VEC_MEM["count"] = len(meta)
        _VEC_GEN += 1


def vector_cache_age() -> float | None:
    try:
        return time.time() - MATRIX_PATH.stat().st_mtime
    except OSError:
        return None
