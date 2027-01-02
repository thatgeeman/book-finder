"""Shadow re-index: state machine, atomic swap, crash recovery, read-only mode.

The upgrade flow builds a replacement index in a local staging area (never in
the synced library folder) while the app keeps serving the old index; on the
next launch the finished index is swapped in atomically and the old one is
moved to a backup directory. During the whole window the live DB is frozen:
writes are refused (read-only mode) and internal persistence is skipped.

Red-first: written against the unpatched codebase (no index_upgrade module).
"""
import gc
import json
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from app import store


@pytest.fixture
def upgrade_env(tmp_path, monkeypatch):
    """Isolated live RAG dir + staging/backup dirs + fresh store paths."""
    from app import config
    live_rag = tmp_path / "live_rag"
    live_rag.mkdir()
    base = tmp_path / "index_base"          # stands in for ~/.book-finder
    staging = base / "staging"
    staging.mkdir(parents=True)
    monkeypatch.setattr(store, "RAG_DIR", live_rag)
    monkeypatch.setattr(store, "DB_PATH", live_rag / "books.db")
    monkeypatch.setattr(store, "MATRIX_PATH", live_rag / "vectors.npz")
    monkeypatch.setattr(config, "RAG_DIR", live_rag)
    monkeypatch.setattr(config, "INDEX_BACKUP_DIR", base)
    monkeypatch.setattr(store, "_VEC_MEM", {"mat": None, "meta": None, "count": -1})
    monkeypatch.setattr(store, "_READONLY", False, raising=False)
    return {"live_rag": live_rag, "base": base, "staging": staging}


def _make_db(path: Path, marker: str) -> int:
    """Create a small stamped DB at `path` containing one book; returns the
    book id. Used for both live (old) and staging (new) sides."""
    old_path, old_matrix = store.DB_PATH, store.MATRIX_PATH
    store.DB_PATH, store.MATRIX_PATH = path, path.with_suffix(".npz")
    try:
        store.init_db()
        from app.extractor import BookContent, Chunk
        rng = np.random.default_rng(7)
        v = rng.normal(size=(1, 8)).astype(np.float32)
        v /= np.linalg.norm(v)
        book = BookContent(title="T", authors="A", fmt="pdf", page_count=1,
                           chunks=[Chunk(chapter="C", chapter_idx=0, page_start=1,
                                         page_end=1, text=f"{marker} body text")])
        # Explicit commit + close: `with conn:` only scoped the transaction —
        # it committed on exit; a bare close() would ROLL IT BACK (the book
        # would vanish). Windows also refuses renames of files with open
        # handles, so the connection must not linger.
        conn = store.connect()
        try:
            book_id, _ = store.save_book(conn, "book.pdf", 1.0, 10, book, v)
            conn.commit()
        finally:
            conn.close()
        return book_id
    finally:
        store.DB_PATH, store.MATRIX_PATH = old_path, old_matrix
        gc.collect()  # close any cycle-held connections before renames


def _manifest(staging: Path, **kw):
    payload = {"state": "building", "pid": os.getpid(), "schema_version": 999,
               "started_at": "t0"}
    payload.update(kw)
    (staging / "state.json").write_text(json.dumps(payload))
    return payload


# ---------------------------------------------------------------------------
# state machine
# ---------------------------------------------------------------------------

class TestUpgradeState:
    def test_ok_when_versions_match(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        # stamp the live db AT v2 first (init_db stamps the current version)
        monkeypatch.setattr(store, "SCHEMA_VERSION", 2)
        _make_db(upgrade_env["live_rag"] / "books.db", "live")
        assert index_upgrade.live_schema_version() == 2
        assert index_upgrade.get_state() == "ok"

    def test_upgrade_needed_when_behind_and_no_shadow(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        monkeypatch.setattr(store, "SCHEMA_VERSION", 2)   # build the live db at v2
        _make_db(upgrade_env["live_rag"] / "books.db", "live")
        monkeypatch.setattr(store, "SCHEMA_VERSION", 3)   # ...then upgrade to v3
        assert index_upgrade.live_schema_version() == 2
        assert index_upgrade.get_state() == "upgrade_needed"

    def test_building_when_manifest_has_live_pid(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        monkeypatch.setattr(store, "SCHEMA_VERSION", 2)
        _make_db(upgrade_env["live_rag"] / "books.db", "live")
        monkeypatch.setattr(store, "SCHEMA_VERSION", 3)
        _manifest(upgrade_env["staging"], state="building", pid=os.getpid())
        (upgrade_env["staging"] / "books.db").write_bytes(b"x")
        assert index_upgrade.get_state() == "building"

    def test_dead_builder_is_restartable(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        monkeypatch.setattr(store, "SCHEMA_VERSION", 2)
        _make_db(upgrade_env["live_rag"] / "books.db", "live")
        monkeypatch.setattr(store, "SCHEMA_VERSION", 3)
        # a real child process that exits immediately -> its pid is dead
        proc = subprocess.Popen([sys.executable, "-c", "pass"])
        proc.wait()
        _manifest(upgrade_env["staging"], state="building", pid=proc.pid)
        (upgrade_env["staging"] / "books.db").write_bytes(b"x")
        # age the manifest past the heartbeat window: the pid probe is
        # POSIX-only, so on Windows the (stale) mtime is what says "dead"
        stale = time.time() - 300
        os.utime(upgrade_env["staging"] / "state.json", (stale, stale))
        assert index_upgrade.get_state() == "upgrade_needed"

    def test_ready_when_manifest_ready_and_db_present(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        monkeypatch.setattr(store, "SCHEMA_VERSION", 2)
        _make_db(upgrade_env["live_rag"] / "books.db", "live")   # live at v2
        monkeypatch.setattr(store, "SCHEMA_VERSION", 3)
        _make_db(upgrade_env["staging"] / "books.db", "new")     # staging at v3
        _manifest(upgrade_env["staging"], state="ready")
        assert index_upgrade.get_state() == "ready"

    def test_no_live_db_is_not_an_upgrade(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        monkeypatch.setattr(store, "SCHEMA_VERSION", 3)
        assert index_upgrade.live_schema_version() is None
        assert index_upgrade.get_state() == "ok"  # fresh install: init_db stamps


# ---------------------------------------------------------------------------
# atomic swap
# ---------------------------------------------------------------------------

class TestSwap:
    def test_swap_replaces_live_db_and_backs_up_old(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        live_db = upgrade_env["live_rag"] / "books.db"
        _make_db(live_db, "live")           # old index (stamped 2... see below)
        monkeypatch.setattr(store, "SCHEMA_VERSION", 3)
        _make_db(upgrade_env["staging"] / "books.db", "new")
        # stamp the staging db with the CURRENT version (as the worker would);
        # explicit commit+close so no handle lingers into the swap (Windows)
        meta_conn = sqlite3.connect(upgrade_env["staging"] / "books.db")
        try:
            meta_conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', '3')")
            meta_conn.commit()
        finally:
            meta_conn.close()
        _manifest(upgrade_env["staging"], state="ready")

        index_upgrade.apply_ready_shadow()

        # live db is now the staged one
        with sqlite3.connect(live_db) as c:
            ver = c.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0]
            titles = [r[0] for r in c.execute("SELECT text FROM chunks")]
        assert ver == "3"
        assert any("new body text" in t for t in titles)
        assert not any("live body text" in t for t in titles)
        # old db moved to the backup dir, staging cleaned
        backups = list((upgrade_env["base"]).glob("backup-*"))
        assert len(backups) == 1
        backed = list(backups[0].glob("*"))
        assert any("books.db" in p.name for p in backed)
        assert not live_db.with_name("books.db.prev").exists()
        assert not (upgrade_env["staging"] / "books.db").exists()

    def test_swap_moves_old_npz_and_model_cache(self, upgrade_env, monkeypatch):
        from app import index_upgrade
        live_rag = upgrade_env["live_rag"]
        staging = upgrade_env["staging"]
        _make_db(live_db := live_rag / "books.db", "live")
        _make_db(staging / "books.db", "new")
        # explicit commit+close: `with sqlite3.connect(...)` commits on exit
        # but never closes — the lingering handle blocks the swap's rename of
        # this very file on Windows (WinError 32)
        meta_conn = sqlite3.connect(live_db)
        try:
            meta_conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', '3')")
            meta_conn.commit()
        finally:
            meta_conn.close()
        (live_rag / "vectors.npz").write_bytes(b"OLDNPZ")
        (staging / "vectors.npz").write_bytes(b"NEWNPZ")
        (live_rag / "model_cache").mkdir()
        (live_rag / "model_cache" / "old.bin").write_bytes(b"old")
        (staging / "model_cache").mkdir()
        (staging / "model_cache" / "new.bin").write_bytes(b"new")
        _manifest(staging, state="ready")

        index_upgrade.apply_ready_shadow()

        assert (live_rag / "vectors.npz").read_bytes() == b"NEWNPZ"
        assert (live_rag / "model_cache" / "new.bin").read_bytes() == b"new"
        assert not (live_rag / "model_cache" / "old.bin").exists()
        backups = list(upgrade_env["base"].glob("backup-*/*"))
        assert any("vectors.npz" in p.name for p in backups)

    def test_interrupted_swap_is_recovered(self, upgrade_env, monkeypatch):
        """books.db.prev left by an interrupted swap: if books.db is missing it
        is restored; if books.db exists the .prev is retried into backup."""
        from app import index_upgrade
        live_rag = upgrade_env["live_rag"]
        # case 1: crash between "old moved aside" and "new in place"
        _make_db(live_rag / "books.db.prev", "live")
        index_upgrade.recover_interrupted_swap()
        assert (live_rag / "books.db").exists()
        assert not (live_rag / "books.db.prev").exists()
        # case 2: swap completed but the backup step failed last time.
        # books.db is already in place from case 1's recovery — don't reopen
        # it (a renamed WAL-mode file with mismatched sidecars is exactly the
        # state this recovery exists to clean up); just stage a .prev next to
        # it and verify recovery moves the .prev into the backup dir.
        _make_db(live_rag / "books.db.prev", "live")
        index_upgrade.recover_interrupted_swap()
        assert (live_rag / "books.db").exists()
        assert not (live_rag / "books.db.prev").exists()
        assert list(upgrade_env["base"].glob("backup-*"))  # prev went to backup


# ---------------------------------------------------------------------------
# read-only mode
# ---------------------------------------------------------------------------

class TestReadOnlyMode:
    def test_store_persistence_skipped_when_readonly(self, upgrade_env, monkeypatch):
        store.init_db()  # the readonly tests need real tables
        store.set_readonly(True)
        try:
            store.upsert_search("q", 5, 1.0, 10, {"results": [], "groups": []})
            store.save_plan({"ts": "t", "query": "q", "plan": "p", "ok": True})
            with store.connect() as conn:
                assert conn.execute("SELECT COUNT(*) FROM searches").fetchone()[0] == 0
                assert conn.execute("SELECT COUNT(*) FROM plans").fetchone()[0] == 0
        finally:
            store.set_readonly(False)
        # and writes resume when the flag clears
        store.upsert_search("q", 5, 1.0, 10, {"results": [], "groups": []})
        with store.connect() as conn:
            assert conn.execute("SELECT COUNT(*) FROM searches").fetchone()[0] == 1

    def test_writes_rejected_via_http_while_readonly(self, upgrade_env, monkeypatch):
        from fastapi.testclient import TestClient
        from app.main import app, TOKEN
        store.init_db()  # /api/status reads db stats
        store.set_readonly(True)
        try:
            client = TestClient(app, base_url="http://127.0.0.1:8181")
            r = client.post("/api/queue/prio", json={"rel_path": "x.pdf"},
                            headers={"X-Book-Finder-Token": TOKEN})
            assert r.status_code == 409
            assert "read-only" in r.json()["detail"].lower()
            g = client.get("/api/status")   # reads stay allowed
            assert g.status_code == 200
            assert "index_upgrade" in g.json()
        finally:
            store.set_readonly(False)

    def test_ui_labels_pending_and_guards_ingest_buttons(self, upgrade_env):
        """Round-trip guard on the SERVED page (not a behavior catcher): the
        resync pill must say 'pending' — labelling new+changed books 'new'
        read as phantom duplicates (e.g. a forced-reingest migration marks
        every book changed) — and the ingest buttons must carry the
        read-only-window disable logic instead of letting clicks 409."""
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app, base_url="http://127.0.0.1:8181")
        html = client.get("/").text
        assert "(${p} pending)" in html, "resync pill mislabels new+changed as 'new'"
        assert "(${p} new)" not in html
        assert "_iuReadonly" in html, "ingest buttons lack the read-only disable guard"