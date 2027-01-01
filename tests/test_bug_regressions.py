"""Regression tests for the bugs found in the implementation review.

Origin: docs/HANDOFF-bugs.md (review session sess_4eaaccfe, HEAD e3143fb;
the handoff doc is deleted once its items are fixed — see git history).
Each test pins one handoff bug and fails against the code as reviewed.

Run:
    .venv/bin/pip install -r requirements-dev.txt
    .venv/bin/pytest tests/test_bug_regressions.py -v

Isolation: tests/conftest.py points BOOKS_DIR/RAG_DIR at a temp dir before
any app import, and the fresh_store fixture rebinds every module-global path
to a fresh temp DB per test. The embedding model is never loaded: bugs 5/6
inject a fake fastembed module (ingest imports it lazily inside the getters).
"""
import json
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import ingest, store  # noqa: E402
from app.extractor import BookContent, Chunk  # noqa: E402

DIM = 8  # tiny embedding dim — these tests never touch a real model


# ---------------------------------------------------------------------------
# fixtures / helpers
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
    monkeypatch.setattr(ingest, "BOOKS_DIR", books)
    monkeypatch.setattr(ingest, "RAG_DIR", rag)
    # cold vector-cache tier per test (bug 1 needs a known starting state)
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


def install_fake_fastembed(monkeypatch, slow_first_load=False):
    """Replace the fastembed module with a fake (ingest imports it lazily
    inside the model getters). With slow_first_load, the first construction
    blocks until state.release is set, so a test can hold a model load open.
    """
    state = types.SimpleNamespace(
        constructions=0, started=threading.Event(), release=threading.Event())
    lock = threading.Lock()

    class FakeTextEmbedding:
        def __init__(self, model_name=None, **kwargs):
            with lock:
                state.constructions += 1
                n = state.constructions
            if slow_first_load and n == 1:
                state.started.set()
                assert state.release.wait(timeout=30), "fake load release timed out"

        def embed(self, texts, batch_size=64, **kwargs):
            return [np.full(DIM, 0.5, dtype=np.float32) for _ in texts]

        def query_embed(self, texts, batch_size=64, **kwargs):
            return [np.full(DIM, 0.5, dtype=np.float32) for _ in texts]

    fake = types.ModuleType("fastembed")
    fake.TextEmbedding = FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    return state


# ---------------------------------------------------------------------------
# Bug 1 — race in load_vectors: a stale second writer clobbers extend_vec_cache
# ---------------------------------------------------------------------------

def test_bug1_load_vectors_keeps_commit_landed_during_slow_load(fresh_store, monkeypatch):
    """Two concurrent searches miss the cold cache. While the second is in
    its slow load, an ingest commit for book B lands and extend_vec_cache
    appends it to the memory tier. The second writer must not clobber the
    extended cache — the result it returns has to include book B.

    Shape note: the choreography (a barrier inside the loader) requires the
    slow load to run *outside* `_VEC_LOCK`, i.e. a recheck-style fix (the
    cache-mutation generation counter in store.py). The handoff's alternative
    — one lock spanning check-load-write — makes the window structurally
    untestable (extend cannot interleave); if that shape is ever adopted,
    this test's barrier deadlocks and must be reworked.
    """
    book_a = make_book("Book A", ["Chapter One", "Chapter Two"])
    commit_book("a.pdf", book_a, unit_vectors(2, seed=1))

    real_loader = store._load_vectors_from_disk_or_db
    arrived = threading.Barrier(2)  # both searches have read the DB (book A only)
    t1_release = threading.Event()
    t2_release = threading.Event()

    def controlled_loader():
        out = real_loader()
        arrived.wait(timeout=30)
        event = t2_release if threading.current_thread() is t2 else t1_release
        assert event.wait(timeout=30), "loader release timed out"
        return out

    monkeypatch.setattr(store, "_load_vectors_from_disk_or_db", controlled_loader)

    results: dict = {}
    errors: dict = {}

    def run(name):
        try:
            results[name] = store.load_vectors()
        except BaseException as exc:  # surface thread failures in asserts
            errors[name] = exc

    t1 = threading.Thread(target=run, args=("t1",))
    t2 = threading.Thread(target=run, args=("t2",))
    t1.start()
    t2.start()
    try:
        # let search 1 finish first: the memory tier now holds book A, which
        # is what makes extend_vec_cache effective (it no-ops on a cold tier)
        t1_release.set()
        t1.join(timeout=30)
        assert not t1.is_alive(), "search 1 stuck in load_vectors"

        # ingest commit for book B lands while search 2 is still loading
        book_b = make_book("Book B", ["Chapter One"])
        vectors_b = unit_vectors(1, seed=2)
        book_b_id, cids_b = commit_book("b.pdf", book_b, vectors_b)
        store.extend_vec_cache(book_b_id, "b.pdf", book_b, {}, vectors_b, cids_b)

        t2_release.set()
        t2.join(timeout=30)
        assert not t2.is_alive(), "search 2 stuck in load_vectors"
    finally:
        t1_release.set()
        t2_release.set()
        for t in (t1, t2):
            t.join(timeout=5)

    assert not errors, f"load_vectors raised in a search thread: {errors}"
    _mat, meta_t2 = results["t2"]
    rels = sorted({m["rel_path"] for m in meta_t2})
    assert "b.pdf" in rels, (
        "load_vectors returned a matrix that lost a commit + extend_vec_cache "
        f"landing during its slow load; it contained only {rels}")


# ---------------------------------------------------------------------------
# Bug 2 — stall detection counts cumulative done, not per-batch work
# ---------------------------------------------------------------------------

def test_bug2_zero_target_batches_are_not_stalls(fresh_store, monkeypatch):
    """st["done"] is a running total, so a batch with zero targets (nothing
    new/changed to process) looks like "no progress". Three consecutive such
    batches must not flip the run to stopped with a "chain stalled" error —
    a zero-target batch is a clean exit, not a stall.
    """
    from app import config as app_config

    monkeypatch.setattr(app_config, "INGEST_CHAIN", True)
    ingest.JOB.reset()
    ingest.JOB.status["state"] = "running"  # _run() normally sets this

    calls = {"n": 0}
    empty = {"new": [], "changed": [], "missing": [], "moved": []}
    pending = {"new": ["ghost.pdf"], "changed": [], "missing": [], "moved": []}

    def stub_diff():
        calls["n"] += 1
        if calls["n"] > 12:  # fail loudly instead of hanging if order changed
            raise RuntimeError(
                "compute_diff stub overrun: the test's call-order assumption "
                "(batch diff, then chain-check diff) no longer holds")
        # odd calls happen inside _run_one_batch (batch sees no work);
        # even calls are the chain check in _run_batches (work stays pending)
        return pending if calls["n"] % 2 == 0 else empty

    monkeypatch.setattr(ingest, "compute_diff", stub_diff)

    ingest.JOB._run_batches(full=False)

    st = ingest.JOB.status
    assert st["state"] != "stopped", f"run stopped prematurely: {st['message']!r}"
    assert "stall" not in st["message"].lower(), st["message"]


# ---------------------------------------------------------------------------
# Bug 3 — is_boilerplate prefix-matches content chapter titles
# ---------------------------------------------------------------------------

def test_bug3_content_chapters_starting_with_boilerplate_words_survive():
    """startswith() on the boilerplate tuple matched any title *beginning*
    with a short word: "Index Structures and B-trees" — a real content
    chapter — was demoted in search and dropped by the plan planner."""
    from app.search import is_boilerplate

    assert not is_boilerplate("Index Structures and B-trees")
    assert not is_boilerplate("Indexing for Performance")
    assert not is_boilerplate("Coverage of the Experiment")


def test_boilerplate_terms_are_still_detected():
    """The demotion itself is intentional; exact front/back-matter terms and
    the deliberate partial prefix (acknowledg*) must keep matching. Pins the
    behaviour bug 3's fix must not regress."""
    from app.search import is_boilerplate

    for title in ("Index", "  glossary  ", "Table of Contents", "Bibliography",
                  "References", "Preface", "About the Author",
                  "Acknowledgements", "Acknowledgments"):
        assert is_boilerplate(title), f"{title!r} should be boilerplate"


# ---------------------------------------------------------------------------
# Bug 4 — list_problematic includes missing books
# ---------------------------------------------------------------------------

def test_bug4_list_problematic_excludes_missing_books(fresh_store):
    """WHERE status != 'indexed' pulled 'missing' rows into
    /api/books/problematic. The endpoint's contract (docstring +
    IMPLEMENTATION.md) is skipped/error only; missing books belong to
    /api/books/missing with relink context."""
    with store.connect() as conn:
        store.mark_book(conn, "good.pdf", 1.0, 10, "pdf", "indexed", "")
        store.mark_book(conn, "skip.pdf", 1.0, 10, "pdf", "skipped", "no extractable text")
        store.mark_book(conn, "bad.pdf", 1.0, 10, "pdf", "error", "boom")
        store.mark_book(conn, "gone.pdf", 1.0, 10, "pdf", "missing", "file not on disk")

    rels = {r["rel_path"] for r in store.list_problematic()}
    assert rels == {"skip.pdf", "bad.pdf"}, (
        f"list_problematic returned {sorted(rels)}; 'missing' books must be "
        "excluded (they belong to /api/books/missing)")


# ---------------------------------------------------------------------------
# Bug 5 — shared _model_lock blocks search during ingest model load
# ---------------------------------------------------------------------------

def test_bug5_search_model_load_is_not_blocked_by_ingest_model_load(fresh_store, monkeypatch):
    """get_embedding_model() (search) and _get_embed_model() (ingest) shared
    one lock, so a slow first ONNX load during ingest (seconds) blocked every
    concurrent search query. Search must use its own lock."""
    state = install_fake_fastembed(monkeypatch, slow_first_load=True)
    monkeypatch.setattr(ingest, "_model", None)
    monkeypatch.setattr(ingest, "_embed_models", [])

    t_ingest = threading.Thread(target=ingest._get_embed_model, args=(0,))
    t_ingest.start()
    assert state.started.wait(timeout=30), "ingest model load never started"

    result: dict = {}

    def search_load():
        result["model"] = ingest.get_embedding_model()

    t_search = threading.Thread(target=search_load)
    t_search.start()
    try:
        t_search.join(timeout=3)
        assert not t_search.is_alive(), (
            "get_embedding_model() blocked behind a slow ingest model load "
            "(shared _model_lock); the search path needs its own lock")
        assert "model" in result
    finally:
        state.release.set()
        t_ingest.join(timeout=30)
        t_search.join(timeout=30)

    assert ingest._model is not None
    assert len(ingest._embed_models) == 1


# ---------------------------------------------------------------------------
# Bug 6 — LRU cache hands out mutable arrays
# ---------------------------------------------------------------------------

def test_bug6_embed_query_cache_entries_cannot_be_corrupted(fresh_store, monkeypatch):
    """The LRU cache returned the same mutable ndarray on every hit; any
    in-place mutation by a caller would silently corrupt all future hits for
    that query. Mutating one result must never affect another."""
    install_fake_fastembed(monkeypatch)
    monkeypatch.setattr(ingest, "_model", None)
    ingest._embed_query_cached.cache_clear()
    try:
        v1 = ingest.embed_query("mutability-probe")
        v2 = ingest.embed_query("mutability-probe")  # cache hit
        before = v2.copy()

        try:
            v1 *= 2  # the corruption a caller could cause
        except ValueError:
            pass  # read-only view: mutation impossible (also acceptable)

        assert np.allclose(v2, before), (
            "mutating one embed_query() result corrupted the cached vector "
            "(the same object is handed out on every cache hit)")
        assert np.isclose(np.linalg.norm(before), 1.0), "cached vector must stay unit-norm"
    finally:
        ingest._embed_query_cached.cache_clear()


# ---------------------------------------------------------------------------
# Bug 7 — save_plan shadows cols (clarity only; refactor guard)
# ---------------------------------------------------------------------------

def test_save_plan_roundtrip_refactor_guard(fresh_store):
    """Bug 7 was a clarity issue (cols reused set -> list), with no observable
    behaviour change — there is nothing for a test to catch. This round-trip
    pins the insert/filter logic so the rename refactor cannot silently
    break plan storage."""
    entry = {
        "ts": "2026-01-01T00:00:00+00:00", "base_url": "", "model": "m",
        "query": "roundtrip probe", "num_refs": 2, "ok": True,
        "plan": "[1] a\n\n[2] b", "chunks_count": 42, "topics": ["x"],
        "plan_meta": {"refs": [{"n": 1, "rel_path": "a.pdf"}]},
    }
    store.save_plan(entry)
    with store.connect() as conn:
        row = conn.execute(
            "SELECT * FROM plans WHERE query=?", ("roundtrip probe",)).fetchone()
    assert row is not None
    assert row["num_refs"] == 2 and row["ok"] == 1
    assert row["chunks_count"] == 42
    assert json.loads(row["plan_meta"]) == {"refs": [{"n": 1, "rel_path": "a.pdf"}]}
    assert json.loads(row["topics"]) == ["x"]