"""Regression tests for the productization + platform-gaps handoffs.

Origin: docs/HANDOFF-productization.md and docs/HANDOFF-platform-gaps.md
(both written against HEAD 4085506; deleted once their items are addressed —
see git history). Items with no testable behavior (UI text, README notes,
run.sh glue validated by hand) are covered in the commit, not here.

Run: .venv/bin/pytest tests/test_productization_regressions.py -v

Two handoff prescriptions were verified empirically and NOT followed:
- get_text("text", sort=True) does not fix two-column PDFs (columns share
  y-bands, so (y,x) sort still interleaves line-by-line); the block-based
  column detector is deferred to TODO.md instead of shipping a no-op.
- The run.sh Python-version snippet's string compare ("< 3.10") is wrong
  lexicographically ("3.9" < "3.10" is False); the fix uses integer compares.
"""
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from app import ingest, store
from app.extractor import BookContent, Chunk

DIM = 8  # tiny embedding dim — these tests never touch a real model

REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# fixtures / helpers (same pattern as the other suites)
# ---------------------------------------------------------------------------

@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    books = tmp_path / "books"
    rag = tmp_path / "rag"
    books.mkdir()
    rag.mkdir()
    monkeypatch.setattr(store, "DB_PATH", rag / "books.db")
    monkeypatch.setattr(store, "MATRIX_PATH", rag / "vectors.npz")
    monkeypatch.setattr(store, "RAG_DIR", rag)
    monkeypatch.setattr(ingest, "BOOKS_DIR", books)
    monkeypatch.setattr(ingest, "RAG_DIR", rag)
    monkeypatch.setattr(store, "_VEC_MEM", {"mat": None, "meta": None, "count": -1})
    store.init_db()
    return books


def unit_vectors(n, seed=0):
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, DIM)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_book(title, chapters):
    return BookContent(
        title=title, authors="Test Author", fmt="pdf", page_count=len(chapters),
        chunks=[Chunk(chapter=c, chapter_idx=i, page_start=i + 1, page_end=i + 1,
                      text=f"{title} — {c}: body text about the topic.")
                for i, c in enumerate(chapters)],
    )


def commit_book(rel_path, book, vectors):
    with store.connect() as conn:
        return store.save_book(conn, rel_path, 1.0, 1024, book, vectors)


def install_fake_fastembed(monkeypatch):
    """Fake fastembed module; records constructor kwargs per instance."""
    constructed = []

    class FakeTextEmbedding:
        def __init__(self, model_name=None, cache_dir=None, **kwargs):
            constructed.append({"model_name": model_name, "cache_dir": cache_dir})

        def embed(self, texts, batch_size=64, **kwargs):
            return [np.full(DIM, 0.5, dtype=np.float32) for _ in texts]

        def query_embed(self, texts, batch_size=64, **kwargs):
            return [np.full(DIM, 0.5, dtype=np.float32) for _ in texts]

    fake = types.ModuleType("fastembed")
    fake.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    return constructed


# ---------------------------------------------------------------------------
# prod-1 / plat-2 — embedding model cached in ephemeral $TMPDIR
# ---------------------------------------------------------------------------

def test_prod1_model_cache_lives_in_rag_dir(fresh_store, monkeypatch):
    """TextEmbedding() was built without cache_dir, so fastembed used
    $TMPDIR/fastembed_cache — wiped on every Linux reboot (tmpfs) and
    evictable on macOS, forcing a 64 MB re-download (and silent per-book
    ingest failures when offline). The model must cache under RAG_DIR,
    which is persistent and already synced with the index."""
    constructed = install_fake_fastembed(monkeypatch)
    monkeypatch.setattr(ingest, "_model", None)
    monkeypatch.setattr(ingest, "_embed_models", [])

    ingest.get_embedding_model()
    ingest._get_embed_model(0)

    expected = str(ingest.RAG_DIR / "model_cache")
    assert len(constructed) == 2
    for spec in constructed:
        assert spec["cache_dir"] == expected, (
            f"model constructed with cache_dir={spec['cache_dir']!r}; "
            f"expected the persistent {expected!r}")


# ---------------------------------------------------------------------------
# plat-1 — "open location" crashes on Linux (macOS-only `open -R`)
# ---------------------------------------------------------------------------

def test_plat1_reveal_uses_xdg_open_on_linux(tmp_path, monkeypatch):
    """reveal() shells out to `open -R` (Finder). On Linux that binary does
    not exist: Popen raises FileNotFoundError → 500 on every "open location"
    click. Linux must dispatch to xdg-open on the containing directory."""
    from app import main

    books = tmp_path / "books"
    books.mkdir()
    book = books / "book.pdf"
    book.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(main, "BOOKS_DIR", books)
    monkeypatch.setattr("platform.system", lambda: "Linux")
    monkeypatch.setattr(shutil, "which",
                        lambda name: "/usr/bin/xdg-open" if name == "xdg-open" else None)

    calls = []

    def fake_popen(argv, **kwargs):
        calls.append(argv)
        if argv[0] == "open":
            # what a real Linux box without the macOS `open` binary does
            raise FileNotFoundError(2, "No such file or directory: 'open'")

    monkeypatch.setattr(main.subprocess, "Popen", fake_popen)

    result = main.reveal(path="book.pdf")

    assert result["revealed"].endswith("book.pdf")
    assert ["xdg-open", str(books)] in calls, f"xdg-open not used on Linux: {calls}"


def test_plat1_reveal_still_uses_finder_on_macos(tmp_path, monkeypatch):
    """Regression guard: the macOS path (open -R, which selects the file)
    must keep working after the platform dispatch."""
    from app import main

    books = tmp_path / "books"
    books.mkdir()
    book = books / "book.pdf"
    book.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(main, "BOOKS_DIR", books)
    monkeypatch.setattr("platform.system", lambda: "Darwin")

    calls = []
    monkeypatch.setattr(main.subprocess, "Popen", lambda argv, **kw: calls.append(argv))

    main.reveal(path="book.pdf")
    assert calls == [["open", "-R", str(book.resolve())]]


def test_plat1_reveal_uses_explorer_select_on_windows(tmp_path, monkeypatch):
    """Native Windows is a claimed platform (run.ps1), so "open location"
    has to work there too: explorer's "/select," idiom highlights the file —
    the Windows analogue of `open -R`."""
    from app import main

    books = tmp_path / "books"
    books.mkdir()
    book = books / "book.pdf"
    book.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(main, "BOOKS_DIR", books)
    monkeypatch.setattr("platform.system", lambda: "Windows")

    calls = []
    monkeypatch.setattr(main.subprocess, "Popen", lambda argv, **kw: calls.append(argv))

    main.reveal(path="book.pdf")
    assert calls == [["explorer", "/select,", str(book.resolve())]], \
        f"Windows reveal not implemented: {calls}"


def test_main_debug_hook_survives_windows(monkeypatch):
    """CI on windows-latest found this the hard way: app.main registers
    faulthandler for SIGUSR1 at import time, but Windows has neither
    faulthandler.register nor SIGUSR1 — the app could not even be imported
    there. The hook must be capability-guarded, not platform-assumed."""
    from app import main

    assert hasattr(main, "_install_debug_hook"), \
        "faulthandler registration must be a guardable function"
    # simulate Windows: no SIGUSR1 in the signal module. Capture the real
    # value first — hardcoding it is wrong (10 is SIGUSR1 on Linux but
    # SIGBUS on macOS, which faulthandler refuses to register).
    real_usr1 = getattr(main._signal, "SIGUSR1", None)
    monkeypatch.delattr(main._signal, "SIGUSR1", raising=False)
    main._install_debug_hook()  # must not raise
    if real_usr1 is not None:
        # POSIX path still works when SIGUSR1 exists
        monkeypatch.setattr(main._signal, "SIGUSR1", real_usr1, raising=False)
        main._install_debug_hook()  # must not raise


def test_run_ps1_parses():
    """run.ps1 is Windows glue that cannot be executed on macOS/Linux; where
    PowerShell is installed, at least parse it so syntax errors can't slip in.
    (Functional Windows testing needs a Windows machine.)"""
    pwsh = shutil.which("pwsh")
    if not pwsh:
        pytest.skip("pwsh not installed — run.ps1 lint skipped")
    script = REPO_ROOT / "run.ps1"
    # [ref] requires *declared* variables — undeclared/[ref]$null is an
    # InvalidOperation in pwsh (caught by the ubuntu runner, where pwsh exists)
    check = (
        "$tokens = $null; $errs = $null; "
        "$t = [System.Management.Automation.Language.Parser]::ParseFile("
        f"'{script}', [ref]$tokens, [ref]$errs); "
        "if ($errs) { $errs | ForEach-Object { $_.Message }; exit 1 }"
    )
    r = subprocess.run([pwsh, "-NoProfile", "-Command", check],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, f"run.ps1 parse errors:\n{r.stdout}\n{r.stderr}"


# ---------------------------------------------------------------------------
# plat-4 — iCloud "Optimise Mac Storage" placeholders block reads silently
# ---------------------------------------------------------------------------

def test_plat4_scan_files_skips_cloud_placeholders(fresh_store, monkeypatch):
    """An evicted iCloud file exists() but any read blocks until it downloads.
    Ingesting one stalls a worker invisibly (progress stuck at 0%). Placeholder
    files must be skipped by the scan — they reappear on a later scan once the
    file has downloaded."""
    books = fresh_store
    (books / "placeholder.pdf").write_bytes(b"")
    (books / "real.pdf").write_bytes(b"")
    # the detector doesn't exist yet pre-fix (raising=False); the current
    # scan_files never calls it, so both files come back — that's the bug
    monkeypatch.setattr(store, "is_cloud_placeholder",
                        lambda p: Path(p).name == "placeholder.pdf", raising=False)

    found = ingest.scan_files()

    assert "real.pdf" in found
    assert "placeholder.pdf" not in found, \
        "cloud-evicted placeholder was queued for ingest — it would stall a worker"


def test_plat4_load_vectors_skips_placeholder_npz(fresh_store, monkeypatch):
    """vectors.npz is the most evictable file (hundreds of MB). If it is a
    cloud placeholder, np.load blocks until it fully downloads — the first
    search after idle appears to hang. The disk tier must be skipped for
    placeholders and the DB rebuild used instead."""
    book = make_book("Book A", ["Chapter One", "Chapter Two"])
    commit_book("a.pdf", book, unit_vectors(2, seed=1))
    store.MATRIX_PATH.write_bytes(b"not-a-real-npz")  # placeholder stand-in

    monkeypatch.setattr(store, "is_cloud_placeholder", lambda p: True, raising=False)
    load_calls = []
    monkeypatch.setattr(store.np, "load",
                        lambda *a, **k: load_calls.append(a))

    _mat, meta = store.load_vectors()

    assert load_calls == [], \
        "np.load attempted on a cloud placeholder — the read would block until download"
    assert {m["rel_path"] for m in meta} == {"a.pdf"}, \
        "DB rebuild path must still return the indexed books"


def test_plat4_placeholder_check_never_spawns_subprocess(fresh_store, monkeypatch):
    """The placeholder check runs for EVERY scanned file — and compute_diff()
    (a full scan) runs on every /api/status poll. A subprocess per file made
    scans of a large cloud-synced library crawl (minutes; the UI hung on
    'empty library' while the requests never completed). The detector must be
    a direct syscall (os.getxattr), never a subprocess."""
    import types
    for i in range(5):
        (fresh_store / f"book{i}.pdf").write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(store.platform, "system", lambda: "Darwin")
    calls = []
    monkeypatch.setattr(store.subprocess, "run",
                        lambda *a, **k: (calls.append(a),
                                         types.SimpleNamespace(returncode=1))[1])
    found = ingest.scan_files()
    assert len(found) == 5
    assert calls == [], \
        f"is_cloud_placeholder spawned {len(calls)} subprocesses for 5 files"


def test_plat4_is_cloud_placeholder_semantics_via_getxattr(fresh_store, monkeypatch):
    """The real detector (no monkeypatching of the function itself): True when
    the placeholder xattr is present, False when absent — queried through
    os.getxattr with the exact xattr name, so a real evicted stub is caught."""
    import types
    p = fresh_store / "f.pdf"
    p.write_bytes(b"x")
    monkeypatch.setattr(store.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(store.subprocess, "run",
                        lambda *a, **k: types.SimpleNamespace(returncode=1))
    queried = []

    def present(path, name, *a):
        queried.append(name)
        return b"\x01"

    monkeypatch.setattr(store.os, "getxattr", present, raising=False)
    assert store.is_cloud_placeholder(p) is True
    assert queried == ["com.apple.icloud.itemIsPlaceholder"]

    def absent(path, name, *a):
        raise OSError(60, "ENODATA")  # xattr not set: the normal case

    monkeypatch.setattr(store.os, "getxattr", absent, raising=False)
    assert store.is_cloud_placeholder(p) is False


# ---------------------------------------------------------------------------
# prod-5 — model download is invisible; /api/status has no model_ready
# ---------------------------------------------------------------------------

def test_prod5_status_reports_model_ready(fresh_store, monkeypatch):
    """The 64 MB model download happens lazily on first search/ingest, with
    no UI explanation. Startup should probe the model in the background and
    expose model_ready via /api/status so the UI can say what's happening."""
    install_fake_fastembed(monkeypatch)
    monkeypatch.setattr(ingest, "_model", None)
    monkeypatch.setattr(ingest, "_embed_models", [])
    # keep the status route's llm probe off the network
    monkeypatch.setattr(ingest.config, "LLM_API_KEY", "")
    monkeypatch.setattr(ingest.config, "LLM_BASE_URL", "http://localhost:9/v1")

    from fastapi.testclient import TestClient
    from app.main import app

    # loopback base_url: the DNS-rebinding host guard rejects TestClient's
    # default "testserver" host
    with TestClient(app, base_url="http://127.0.0.1:8181") as client:
        payload = client.get("/api/status").json()
        assert "model_ready" in payload, "/api/status has no model_ready field"
        deadline = time.time() + 5
        ready = payload["model_ready"]
        while not ready and time.time() < deadline:
            time.sleep(0.1)
            ready = client.get("/api/status").json().get("model_ready")
        assert ready is True, "startup model probe never completed"


# ---------------------------------------------------------------------------
# prod-10 — no schema version tracking
# ---------------------------------------------------------------------------

def test_prod10_init_db_stamps_schema_version(fresh_store):
    """init_db's migrations are ad-hoc PRAGMA checks with no stored version —
    future structural changes have no baseline. init_db must stamp a schema
    version in meta."""
    with store.connect() as conn:
        row = conn.execute(
            "SELECT value FROM meta WHERE key='schema_version'").fetchone()
    assert row is not None, "no schema_version stamped in meta"
    assert int(row["value"]) == store.SCHEMA_VERSION


def test_prod10_legacy_db_left_to_shadow_reindex(fresh_store):
    """init_db owns STRUCTURAL migrations but NOT version upgrades anymore:
    a legacy DB (no schema_version, content present) is left untouched —
    app.index_upgrade owns the upgrade (shadow re-index builds a replacement
    out-of-place and swaps it in at startup). Stamping or force-reingesting
    here would mutate the live DB mid-upgrade (the old in-place mtime=-1
    migration is superseded)."""
    book = make_book("Book A", ["Chapter One"])
    commit_book("a.pdf", book, unit_vectors(1, seed=1))
    with store.connect() as conn:
        conn.execute("DELETE FROM meta WHERE key='schema_version'")  # legacy DB

    store.init_db()
    with store.connect() as conn:
        mtime = conn.execute("SELECT mtime FROM books WHERE rel_path='a.pdf'").fetchone()["mtime"]
        ver = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
    assert mtime == 1.0, "init_db must not force-reingest legacy books (shadow re-index owns upgrades)"
    assert ver is None, "init_db must not stamp a legacy DB that has content"

    # repeated init stays inert for a legacy DB (idempotent, no side effects)
    with store.connect() as conn:
        conn.execute("UPDATE books SET mtime=5.0 WHERE rel_path='a.pdf'")
    store.init_db()
    with store.connect() as conn:
        mtime = conn.execute("SELECT mtime FROM books WHERE rel_path='a.pdf'").fetchone()["mtime"]
    assert mtime == 5.0


# ---------------------------------------------------------------------------
# prod-7 — port conflict exits with a cryptic OS error
# ---------------------------------------------------------------------------

def test_prod7_run_sh_reports_port_conflict():
    """With the port occupied, run.sh used to exec uvicorn and die with
    '[Errno 48] Address already in use' and no recovery guidance. It must
    detect the conflict first and say what to do."""
    # POSIX launcher; the Windows equivalent (run.ps1) is exercised
    # end-to-end by the CI workflow's windows-latest job
    if sys.platform == "win32":
        pytest.skip("run.sh is a POSIX launcher")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        # listen(), not just bind(): Linux lsof does not report bound-but-
        # listening sockets, so run.sh's conflict check would miss it there
        s.listen(1)
        port = s.getsockname()[1]
        env = {**os.environ, "PORT": str(port), "HOST": "127.0.0.1"}
        proc = subprocess.run(
            ["./run.sh"], cwd=REPO_ROOT, env=env,
            capture_output=True, text=True, timeout=180)

    assert proc.returncode != 0
    combined = proc.stdout + proc.stderr
    # uvicorn's raw errno text is not acceptable; the guidance is the fix
    assert "config.yaml" in combined and "in use" in combined.lower(), (
        f"no actionable port-conflict message (rc={proc.returncode}):\n"
        f"{combined[:600]}")