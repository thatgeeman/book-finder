"""Substring search for the history page (both tabs).

The history page gets a filter box that matches stored query text as a
case-insensitive substring (LIKE %…%, wildcards escaped). Red-first: written
against the unpatched codebase, where /api/searches and /api/plans ignore a
q parameter entirely.

TestClient note: plain client, NOT `with TestClient(...)` — the context
manager fires app startup (real model-probe thread, 64 MB download, races
with other tests' fastembed fakes; see tests/test_history_plans_filter.py).
"""
import pytest
from fastapi.testclient import TestClient

from app import store, ingest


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


def _seed_searches():
    store.upsert_search("Transformer Attention Mechanism", 12, 50, 100,
                        {"results": [], "groups": []})
    store.upsert_search("Introduction to Deep Learning", 12, 50, 100,
                        {"results": [], "groups": []})
    store.upsert_search("Transformer Pretraining", 12, 50, 100,
                        {"results": [], "groups": []})
    store.upsert_search("100% coverage guide", 12, 50, 100,
                        {"results": [], "groups": []}, topics=["ml"])


def _plan_entry(query, topics=None):
    return {"ts": "2024-01-01T00:00:00+00:00", "base_url": "http://localhost",
            "model": "test-model", "query": query, "num_refs": 0, "user_message": "",
            "plan": "A plan about " + query, "ok": True, "latency_ms": 100,
            "topics": topics or []}


def _client():
    from app.main import app
    return TestClient(app, base_url="http://127.0.0.1:8181")


class TestSearchSubstring:
    def test_substring_is_case_insensitive(self, fresh_store):
        _seed_searches()
        d = _client().get("/api/searches?q=transformer").json()
        assert d["total"] == 2, f"expected 2 substring matches, got {d['total']}"
        assert all("transformer" in s["query"].lower() for s in d["searches"])

    def test_multiword_substring(self, fresh_store):
        _seed_searches()
        d = _client().get("/api/searches?q=attention%20mechanism").json()
        assert d["total"] == 1

    def test_no_match_and_no_filter_regression(self, fresh_store):
        _seed_searches()
        c = _client()
        assert c.get("/api/searches?q=xyzzy").json()["total"] == 0
        # filter optional: no q -> everything
        assert c.get("/api/searches").json()["total"] == 4

    def test_like_wildcards_are_literal(self, fresh_store):
        """q=% must match a literal '%' in a query, not everything.
        Without _like_escape, LIKE '%%%' would match all 4 rows."""
        _seed_searches()  # includes "100% coverage guide"
        d = _client().get("/api/searches?q=%25").json()
        assert d["total"] == 1, f"wildcard not escaped; got {d['total']} matches"

    def test_tag_and_substring_and_together(self, fresh_store):
        _seed_searches()  # "100% coverage guide" carries topic "ml"
        c = _client()
        assert c.get("/api/searches?q=coverage&tag=ml").json()["total"] == 1
        assert c.get("/api/searches?q=coverage&tag=nope").json()["total"] == 0


class TestPlansSubstring:
    def test_plans_substring_filter(self, fresh_store):
        store.save_plan(_plan_entry("Transformer Attention"))
        store.save_plan(_plan_entry("Deep Learning Foundations"))
        c = _client()
        assert c.get("/api/plans?q=transformer").json()["total"] == 1
        assert c.get("/api/plans?q=learn").json()["total"] == 1
        assert c.get("/api/plans").json()["total"] == 2  # regression: optional

    def test_exact_query_filter_still_works_alongside(self, fresh_store):
        """The deep-link exact filter (query=) must keep working next to the
        new substring filter (q=)."""
        store.save_plan(_plan_entry("Transformer Attention"))
        d = _client().get("/api/plans?query=TRANSFORMER%20ATTENTION").json()
        assert d["total"] == 1