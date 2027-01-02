"""Regression tests for the deep system-level review (docs/HANDOFF-deep-review.md,
written against HEAD f8dbb98; the handoff doc is deleted once its items are
addressed — see git history). Each test pins one review item and fails against
the code as reviewed.

Run: .venv/bin/pytest tests/test_deep_review_regressions.py -v

Isolation mirrors tests/test_bug_regressions.py: conftest.py points the app at
a temp library before any import; fresh_store rebinds every module-global path.
Helpers are duplicated from that file on purpose — the suites stay independent.
"""
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from app import store
from app.extractor import BookContent, Chunk

DIM = 8  # tiny embedding dim — these tests never touch a real model


# ---------------------------------------------------------------------------
# fixtures / helpers (duplicated from test_bug_regressions.py)
# ---------------------------------------------------------------------------

@pytest.fixture
def fresh_store(tmp_path, monkeypatch):
    """Fresh empty library + DB + cold vector cache for one test."""
    books = tmp_path / "books"
    rag = tmp_path / "rag"
    books.mkdir()
    rag.mkdir()
    monkeypatch.setattr(store, "DB_PATH", rag / "books.db")
    monkeypatch.setattr(store, "MATRIX_PATH", rag / "vectors.npz")
    monkeypatch.setattr(store, "RAG_DIR", rag)
    from app import ingest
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
        title=title,
        authors="Test Author",
        fmt="pdf",
        page_count=len(chapters),
        chunks=[Chunk(chapter=c, chapter_idx=i, page_start=i + 1, page_end=i + 1,
                      text=f"{title} — {c}: body text about the topic.")
                for i, c in enumerate(chapters)],
    )


def commit_book(rel_path, book, vectors):
    """Persist a book the way ingest does (save_book), returns (book_id, cids)."""
    with store.connect() as conn:
        return store.save_book(conn, rel_path, 1.0, 1024, book, vectors)


# ---------------------------------------------------------------------------
# Issue 1 — settings.py uses os.* without importing os
# ---------------------------------------------------------------------------

def test_issue1_saving_settings_survives_empty_llm_key(tmp_path, monkeypatch):
    """save_updates() reads os.environ without `import os` in settings.py.
    The `or` short-circuit hides it whenever a key is configured, so the
    NameError fires exactly when the key is EMPTY — the common case (Ollama,
    or clearing a key). Saving settings must not 500, and the OPENAI_API_KEY
    fallback the line exists for must still work."""
    from app import config, settings

    cfg = tmp_path / "config.yaml"
    cfg.write_text('llm:\n  base_url: http://localhost:11434/v1\n'
                   '  model: local\n  api_key: ""\n')
    monkeypatch.setattr(config, "CONFIG_PATH", cfg)
    monkeypatch.setattr(config, "_CFG", dict(config._CFG))
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "LLM_BASE_URL", config.LLM_BASE_URL)
    monkeypatch.setattr(config, "LLM_MODEL", config.LLM_MODEL)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-fallback")

    result = settings.save_updates({"llm": {"model": "local-2"}})

    assert isinstance(result, dict)
    assert "local-2" in cfg.read_text()
    # the env fallback the line documents must be preserved on save
    assert config.LLM_API_KEY == "sk-env-fallback"


def test_issue1_keyless_settings_save_stays_keyless(tmp_path, monkeypatch):
    """The keyless setup (Ollama / LM Studio, no key anywhere) is the case
    that crashed hardest: the `or` right side — the missing `os` reference —
    evaluates exactly when the configured key is empty. Saving must succeed
    and must not invent a key."""
    from app import config, settings

    cfg = tmp_path / "config.yaml"
    cfg.write_text('llm:\n  base_url: http://localhost:11434/v1\n'
                   '  model: local\n  api_key: ""\n')
    monkeypatch.setattr(config, "CONFIG_PATH", cfg)
    monkeypatch.setattr(config, "_CFG", dict(config._CFG))
    monkeypatch.setattr(config, "LLM_API_KEY", "")
    monkeypatch.setattr(config, "LLM_BASE_URL", config.LLM_BASE_URL)
    monkeypatch.setattr(config, "LLM_MODEL", config.LLM_MODEL)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = settings.save_updates({"llm": {"base_url": "http://localhost:11434/v1"}})

    assert isinstance(result, dict)
    assert config.LLM_API_KEY == ""  # keyless stays keyless, no fabricated key


# ---------------------------------------------------------------------------
# Issue 2 — save_vector_cache tmp name collides between threads (same PID)
# ---------------------------------------------------------------------------

def test_issue2_concurrent_cache_writes_do_not_share_a_tmp_file(fresh_store, monkeypatch):
    """FastAPI runs sync handlers in a thread pool: two concurrent cache-miss
    searches share a PID and therefore a tmp filename — interleaved zip writes
    corrupt the npz. Concurrent writers must use distinct temp files."""
    barrier = threading.Barrier(2)
    paths: list[str] = []

    def fake_savez(path, **kwargs):
        paths.append(str(path))
        barrier.wait(timeout=10)  # force both writers to overlap
        Path(str(path)).write_bytes(b"")  # so replace() has a file to move

    monkeypatch.setattr(store.np, "savez_compressed", fake_savez)
    threads = [threading.Thread(target=store.save_vector_cache,
                                args=(unit_vectors(2), [{"cid": 1, "rel_path": "a.pdf"}]))
               for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=15)
        assert not t.is_alive(), "save_vector_cache hung"

    assert len(paths) == 2
    assert paths[0] != paths[1], (
        "concurrent writers share a tmp file — interleaved writes corrupt the npz")
    assert store.MATRIX_PATH.exists()


# ---------------------------------------------------------------------------
# Issue 3 — _VEC_LOCK held across a chunk_count() DB round-trip per search
# ---------------------------------------------------------------------------

def test_issue3_fast_path_does_not_pay_a_db_roundtrip_per_call(fresh_store, monkeypatch):
    """The cache-hit fast path calls chunk_count() (a SQLite connection +
    COUNT) while holding _VEC_LOCK, serializing embedder commits behind every
    search. With the DB call slowed to 150ms, four cache hits must cost ~one
    round-trip (TTL-cached), not four."""
    book = make_book("Book A", ["Chapter One", "Chapter Two"])
    commit_book("a.pdf", book, unit_vectors(2, seed=1))
    store.load_vectors()  # warm the memory tier (fast path valid)

    real_count = store.chunk_count

    def slow_count():
        time.sleep(0.15)  # stand-in for the DB round-trip under the lock
        return real_count()

    monkeypatch.setattr(store, "chunk_count", slow_count)

    t0 = time.time()
    for _ in range(4):
        store.load_vectors()  # every call is a cache hit
    elapsed = time.time() - t0

    # buggy: 4 × 0.15s = 0.6s+. fixed: one 0.15s refill, the rest in-memory.
    # 0.5s threshold (not closer to the fixed side) so loaded CI runners with
    # scheduling jitter still pass; the buggy side's 0.6s floor stays above it.
    assert elapsed < 0.5, f"fast path paid {elapsed:.2f}s in DB round-trips"


def test_issue3_commits_stay_immediately_visible(fresh_store):
    """Guard for the TTL chunk-count cache: a commit + extend_vec_cache must
    be seen by the very next search, not hidden behind the cache TTL."""
    book_a = make_book("Book A", ["Chapter One", "Chapter Two"])
    commit_book("a.pdf", book_a, unit_vectors(2, seed=1))
    store.load_vectors()

    book_b = make_book("Book B", ["Chapter One"])
    vectors_b = unit_vectors(1, seed=2)
    book_b_id, cids_b = commit_book("b.pdf", book_b, vectors_b)
    store.extend_vec_cache(book_b_id, "b.pdf", book_b, {}, vectors_b, cids_b)

    _mat, meta = store.load_vectors()
    assert {m["rel_path"] for m in meta} == {"a.pdf", "b.pdf"}


# ---------------------------------------------------------------------------
# Issue 4 — progress._STATE is one global shared by all request threads
# ---------------------------------------------------------------------------

def test_issue4_concurrent_searches_keep_separate_progress():
    """Two overlapping searches must not clobber each other's progress state:
    B's begin() must not erase A's trail, and B's end() must not deactivate A
    (which silently no-ops A's remaining stages and kills the ETA)."""
    from app import progress

    a_in_stage = threading.Event()
    b_done = threading.Event()
    seen: dict = {}

    def thread_a():
        progress.begin("query A", "plain")
        with progress.stage("embed A", "a1"):
            a_in_stage.set()
            b_done.wait(timeout=10)  # B begins AND ends while A is mid-stage
        st = progress.get_status()  # still inside A's window, before end()
        seen["a_active"] = st["active"]
        seen["a_keys"] = [d["key"] for d in st["done"]]
        seen["a_query"] = st["query"]
        progress.end()

    def thread_b():
        a_in_stage.wait(timeout=10)
        progress.begin("query B", "plain")
        with progress.stage("embed B", "b1"):
            pass
        seen["b_keys"] = [d["key"] for d in progress.get_status()["done"]]
        b_done.set()
        progress.end()

    ta = threading.Thread(target=thread_a)
    tb = threading.Thread(target=thread_b)
    ta.start()
    tb.start()
    ta.join(timeout=15)
    tb.join(timeout=15)
    assert not ta.is_alive() and not tb.is_alive()

    assert seen["a_active"] is True, "A's window was deactivated by B's end()"
    assert seen["a_keys"] == ["a1"], f"A lost its own stage trail: {seen['a_keys']}"
    assert seen["a_query"] == "query A", f"A's query was clobbered: {seen['a_query']!r}"
    assert seen["b_keys"] == ["b1"], f"B's trail corrupted: {seen['b_keys']}"


# ---------------------------------------------------------------------------
# Issue 5 — llm_available() thundering herd
# ---------------------------------------------------------------------------

def test_issue5_llm_available_probes_once_under_concurrency(monkeypatch):
    """When the 30s availability cache expires, every concurrent caller used
    to fire its own HTTP probe (90s timeout) — dozens of blocked threads when
    the endpoint is slow. One probe must be in flight; the rest get the
    current (possibly stale) cached value instead of queueing."""
    from app import llm

    probe_entered = threading.Event()
    release = threading.Event()
    calls = {"n": 0}
    calls_lock = threading.Lock()

    class FakeModels:
        def list(self):
            with calls_lock:
                calls["n"] += 1
                n = calls["n"]
            probe_entered.set()
            if n == 1:
                assert release.wait(timeout=10), "probe release timed out"
            return []

    class FakeClient:
        models = FakeModels()

    monkeypatch.setattr(llm, "_get_client", lambda: FakeClient())
    monkeypatch.setattr(llm, "_cache", {"available": False, "error": "", "at": 0.0})
    monkeypatch.setattr(llm.config, "LLM_API_KEY", "test-key")

    results: dict = {}

    def worker(i):
        results[i] = llm.llm_available()

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    assert probe_entered.wait(timeout=10)
    try:
        # the other three must not queue behind the in-flight probe
        for i, t in enumerate(threads[1:], start=1):
            t.join(timeout=2)
            assert not t.is_alive(), f"worker {i} queued behind the probe"
            assert i in results
    finally:
        release.set()
        for t in threads:
            t.join(timeout=10)

    assert calls["n"] == 1, f"probe issued {calls['n']} times (thundering herd)"


# ---------------------------------------------------------------------------
# Issue 6 — no FTS repair path (integrity-check + rebuild; count comparison
# cannot work: COUNT on an external-content FTS5 table reads the content side)
# ---------------------------------------------------------------------------

def test_issue6_startup_checks_fts_integrity_and_repairs(fresh_store, monkeypatch):
    """A crash during a WAL checkpoint can corrupt the FTS index; the one-time
    fts_built flag means init_db never repairs it. Startup must run the FTS5
    'integrity-check' and rebuild on failure. Simulated by making the
    integrity-check probe raise (documented SQLite behavior on corruption)
    while everything else — including 'rebuild' — passes through."""
    book = make_book("Book A", ["Chapter One", "Chapter Two"])
    commit_book("a.pdf", book, unit_vectors(2, seed=1))

    issued: list[str] = []
    real_connect = store.connect

    class ProbeConn:
        def __init__(self, inner):
            self._inner = inner

        def execute(self, sql, *args, **kwargs):
            issued.append(" ".join(sql.split())[:80])
            if "integrity-check" in sql:
                raise sqlite3.OperationalError("database disk image is malformed")
            return self._inner.execute(sql, *args, **kwargs)

        def __enter__(self):
            self._inner.__enter__()
            return self

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    monkeypatch.setattr(store, "_FTS_CHECKED", False, raising=False)
    monkeypatch.setattr(store, "connect", lambda: ProbeConn(real_connect()))
    store.init_db()

    assert any("integrity-check" in s for s in issued), \
        "startup never ran the FTS integrity check"
    assert any("rebuild" in s for s in issued), \
        "corruption detected but the index was not rebuilt"


# ---------------------------------------------------------------------------
# Issue 7 — _load_matrix_from_db peak memory (guard for the streaming refactor;
# a memory peak is not observable in a test, so this pins correctness)
# ---------------------------------------------------------------------------

def test_issue7_load_matrix_returns_exact_vectors(fresh_store):
    """The pre-allocated fill must preserve the old join+frombuffer contract:
    row order == chunk id order, float32, exact stored vectors, meta aligned."""
    empty_mat, empty_meta = store._load_matrix_from_db()
    assert empty_mat.shape[0] == 0 and empty_meta == []

    v1 = unit_vectors(2, seed=1)
    v2 = unit_vectors(3, seed=2)
    commit_book("a.pdf", make_book("Book A", ["C1", "C2"]), v1)
    commit_book("b.pdf", make_book("Book B", ["C1", "C2", "C3"]), v2)

    mat, meta = store._load_matrix_from_db()
    assert mat.shape == (5, DIM)
    assert mat.dtype == np.float32
    assert np.allclose(mat[:2], v1)
    assert np.allclose(mat[2:], v2)
    assert [m["rel_path"] for m in meta] == \
        ["a.pdf", "a.pdf", "b.pdf", "b.pdf", "b.pdf"]