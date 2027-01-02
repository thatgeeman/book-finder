"""Tests for /api/plans?query= filter and the "AI plans →" deep-link behaviour.

Red-first: these tests are written against the un-patched codebase and must
fail before store.list_plans / GET /api/plans are updated.

The normalization used here (lower(trim(?))) intentionally mirrors the EXISTS
subquery in list_searches that computes has_plan, so the "AI plans →" link
can never land on an empty list.

Run:
    .venv/bin/pytest tests/test_history_plans_filter.py -v
"""

import pytest
from fastapi.testclient import TestClient

from app import store, ingest


# ---------------------------------------------------------------------------
# Fixtures — same pattern as test_productization_regressions.py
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


def _plan_entry(query, topics=None):
    """Minimal save_plan-compatible entry that marks a successful plan."""
    return {
        "ts": "2024-01-01T00:00:00+00:00",
        "base_url": "http://localhost",
        "model": "test-model",
        "query": query,
        "num_refs": 0,
        "user_message": "",
        "plan": "A plan about " + query,
        "ok": True,
        "latency_ms": 100,
        "topics": topics or [],
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_query_filter_case_and_whitespace_normalization(fresh_store, monkeypatch):
    """?query= filters with lower(trim(?)) so it matches has_plan's EXISTS.

    The normalization is lower(trim(?)): case-insensitive and leading/trailing
    whitespace stripped, matching the EXISTS subquery in list_searches exactly.
    Seed: plan stored with canonical query; the filter query has different case
    and leading/trailing spaces (same normalization as the upsert_search query).
    """
    store.save_plan(_plan_entry("Transformer Attention"))
    store.upsert_search("  transformer attention  ", 12, 50, 100, {"results": [], "groups": []})

    # Case variant + outer whitespace → same lower(trim(...)) as stored query
    result = store.list_plans(page=0, per_page=5, query="  TRANSFORMER ATTENTION  ")
    assert result["total"] == 1, (
        f"expected 1 plan for case+outer-whitespace variant, got {result['total']}"
    )
    assert result["plans"][0]["query"] == "Transformer Attention"


def test_query_filter_no_match(fresh_store, monkeypatch):
    """Unrelated query returns an empty result set."""
    store.save_plan(_plan_entry("Transformer Attention"))

    result = store.list_plans(page=0, per_page=5, query="unrelated query")
    assert result["total"] == 0
    assert result["plans"] == []


def test_query_filter_absent_returns_all(fresh_store, monkeypatch):
    """When no query param is given, list_plans returns all plans (regression:
    the filter must be optional and default to no filtering)."""
    store.save_plan(_plan_entry("Transformer Attention"))

    result = store.list_plans(page=0, per_page=5)  # no query arg
    assert result["total"] == 1


def test_tag_and_query_filter_and_together(fresh_store, monkeypatch):
    """query and tag filters AND together.

    Save two plans: one with query "Transformer Attention" (no tags), one
    with query "Deep Learning" and topic "ml".  Filtering by the first query
    AND tag "ml" must return 0, because the first plan has no ml tag.
    """
    store.save_plan(_plan_entry("Transformer Attention", topics=[]))
    store.save_plan(_plan_entry("Deep Learning", topics=["ml"]))

    # First query + wrong tag: no match
    result = store.list_plans(page=0, per_page=5, query="Transformer Attention", tag="ml")
    assert result["total"] == 0, (
        f"expected 0 (query matches plan 1 which has no ml tag), got {result['total']}"
    )

    # Second query + correct tag: matches plan 2
    result = store.list_plans(page=0, per_page=5, query="Deep Learning", tag="ml")
    assert result["total"] == 1

    # First query + nonexistent tag: no match
    result = store.list_plans(page=0, per_page=5, query="Transformer Attention", tag="nope")
    assert result["total"] == 0


def test_api_plans_query_param_via_http(fresh_store, monkeypatch):
    """GET /api/plans?query= is wired end-to-end through the FastAPI route."""
    store.save_plan(_plan_entry("Transformer Attention"))

    from app.main import app

    # Plain TestClient, NOT `with TestClient(...)`: the context manager fires
    # the app startup event, which spawns the real embedding-model probe —
    # it downloads the 64 MB model and races with other tests' fastembed
    # fakes (observed: corrupted test_prod1's global state). This endpoint
    # needs no startup state; the other test files use the same pattern.
    client = TestClient(app, base_url="http://127.0.0.1:8181")
    # Case-insensitive match
    r = client.get("/api/plans?query=TRANSFORMER%20attention")
    assert r.status_code == 200
    d = r.json()
    assert d["total"] == 1, f"expected 1 via HTTP, got {d['total']}"
    assert d["plans"][0]["query"] == "Transformer Attention"

    # No match
    r2 = client.get("/api/plans?query=unrelated")
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["total"] == 0

    # No filter → all plans returned
    r3 = client.get("/api/plans")
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["total"] == 1
