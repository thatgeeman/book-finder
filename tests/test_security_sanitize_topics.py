"""Security tests: F1 server-side sanitization of topic strings.

Topics stored in the searches/plans tables are later rendered into HTML by
the frontend.  A malicious or prompt-injected LLM can emit topic strings
containing HTML/JS-dangerous characters that — without sanitization — create
XSS in the inline onclick handlers identified in finding F1.

These tests verify that dangerous characters are stripped at the point of
storage (store.upsert_search / store.save_plan) and are *not* present in
what is read back.

Run:
    .venv/bin/pytest tests/test_security_sanitize_topics.py -v

Isolation: conftest.py sets BOOKS_DIR/RAG_DIR to temp dirs, and the
fresh_store fixture (imported pattern from test_bug_regressions.py) rebinds
every module-global DB path to a fresh temp DB per test.
"""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import store  # noqa: E402
from app import ingest  # noqa: E402  (needed so monkeypatch covers ingest paths)


# ---------------------------------------------------------------------------
# shared fixture (same pattern as test_bug_regressions.py)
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
    monkeypatch.setattr(store, "_VEC_MEM", {"mat": None, "meta": None, "count": -1})
    store.init_db()
    return books


# ---------------------------------------------------------------------------
# helper — characters that must never survive into stored topics
# ---------------------------------------------------------------------------

DANGEROUS = [
    '"double-quote"',
    "single'quote",
    "<script>alert(1)</script>",
    "`backtick`",
    "back\\slash",
    'mix"and\'<both>',
]

SAFE = [
    "gradient descent",
    "transformer architecture",
    "C++ templates",      # plus is fine
    "pre-training",       # hyphen is fine
    "zero-shot learning",
    "NLP",
    "deep learning 101",
]


# ---------------------------------------------------------------------------
# F1-a: upsert_search strips dangerous chars from stored topics
# ---------------------------------------------------------------------------

class TestUpsertSearchTopicSanitization:
    def test_dangerous_chars_removed_from_search_topics(self, fresh_store):
        """Topics written via upsert_search must not contain quote/angle/
        backslash/backtick characters when read back from the DB."""
        for raw in DANGEROUS:
            store.upsert_search(
                query=f"q-{raw[:10]}", k=5, ms=1, chunks_searched=0,
                out={"results": [], "groups": []},
                topics=[raw],
            )

        with store.connect() as conn:
            rows = conn.execute("SELECT topics FROM searches").fetchall()

        for row in rows:
            topics = json.loads(row["topics"])
            for t in topics:
                assert '"' not in t, f"double-quote survived in stored topic: {t!r}"
                assert "'" not in t, f"single-quote survived in stored topic: {t!r}"
                assert "<" not in t, f"< survived in stored topic: {t!r}"
                assert ">" not in t, f"> survived in stored topic: {t!r}"
                assert "\\" not in t, f"backslash survived in stored topic: {t!r}"
                assert "`" not in t, f"backtick survived in stored topic: {t!r}"

    def test_safe_topics_survive_unchanged_in_search(self, fresh_store):
        """Legitimate topic phrases must not be mangled."""
        store.upsert_search(
            query="safe-topics-search", k=5, ms=1, chunks_searched=0,
            out={"results": [], "groups": []},
            topics=SAFE[:],
        )
        with store.connect() as conn:
            row = conn.execute(
                "SELECT topics FROM searches WHERE query_norm='safe-topics-search'"
            ).fetchone()
        stored = json.loads(row["topics"])
        assert stored == SAFE, (
            f"safe topic phrases were altered: {stored!r} != {SAFE!r}"
        )

    def test_dangerous_topics_also_stripped_in_results_json(self, fresh_store):
        """The topics list is also embedded in the results JSON blob; it must
        be sanitized there too (this is what the history page renders from)."""
        store.upsert_search(
            query="embedded-topics", k=5, ms=1, chunks_searched=0,
            out={"results": [], "groups": []},
            topics=['<img src=x onerror=alert(1)>', 'normal'],
        )
        with store.connect() as conn:
            row = conn.execute(
                "SELECT results FROM searches WHERE query_norm='embedded-topics'"
            ).fetchone()
        results_blob = json.loads(row["results"])
        for t in results_blob.get("topics", []):
            assert "<" not in t and ">" not in t, (
                f"angle brackets survived in results blob topic: {t!r}"
            )


# ---------------------------------------------------------------------------
# F1-a: save_plan strips dangerous chars from stored topics
# ---------------------------------------------------------------------------

class TestSavePlanTopicSanitization:
    def _make_entry(self, topics, query="plan-probe"):
        return {
            "ts": "2026-01-01T00:00:00+00:00",
            "base_url": "",
            "model": "test-model",
            "query": query,
            "num_refs": 0,
            "ok": True,
            "plan": "test plan",
            "chunks_count": 0,
            "topics": topics,
        }

    def test_dangerous_chars_removed_from_plan_topics(self, fresh_store):
        """Topics written via save_plan must not contain dangerous chars."""
        for i, raw in enumerate(DANGEROUS):
            store.save_plan(self._make_entry([raw], query=f"plan-{i}"))

        with store.connect() as conn:
            rows = conn.execute("SELECT topics FROM plans").fetchall()

        for row in rows:
            topics = json.loads(row["topics"])
            for t in topics:
                assert '"' not in t, f"double-quote survived in plan topic: {t!r}"
                assert "'" not in t, f"single-quote survived in plan topic: {t!r}"
                assert "<" not in t, f"< survived in plan topic: {t!r}"
                assert ">" not in t, f"> survived in plan topic: {t!r}"
                assert "\\" not in t, f"backslash survived in plan topic: {t!r}"
                assert "`" not in t, f"backtick survived in plan topic: {t!r}"

    def test_safe_topics_survive_unchanged_in_plan(self, fresh_store):
        """Legitimate topic phrases must survive save_plan unmodified."""
        store.save_plan(self._make_entry(SAFE[:], query="safe-plan-topics"))
        with store.connect() as conn:
            row = conn.execute(
                "SELECT topics FROM plans WHERE query='safe-plan-topics'"
            ).fetchone()
        stored = json.loads(row["topics"])
        assert stored == SAFE, (
            f"safe topic phrases were altered in plan: {stored!r} != {SAFE!r}"
        )

    def test_empty_topic_strings_are_dropped(self, fresh_store):
        """A topic that becomes empty after stripping dangerous chars must be
        dropped entirely (an empty chip is useless noise in the UI)."""
        store.save_plan(self._make_entry(['<>', '""', "ok"], query="drop-empty"))
        with store.connect() as conn:
            row = conn.execute(
                "SELECT topics FROM plans WHERE query='drop-empty'"
            ).fetchone()
        stored = json.loads(row["topics"])
        assert "" not in stored, f"empty string left in topics after stripping: {stored!r}"
        assert "ok" in stored, "non-empty topic was incorrectly dropped"


# ---------------------------------------------------------------------------
# F1-a: sanitize_topic helper — unit-level checks
# ---------------------------------------------------------------------------

class TestSanitizeTopicHelper:
    """Directly test the store.sanitize_topic function (the unit boundary)."""

    def test_strips_double_quote(self):
        from app.store import sanitize_topic
        assert '"' not in sanitize_topic('"hello"')

    def test_strips_single_quote(self):
        from app.store import sanitize_topic
        assert "'" not in sanitize_topic("it's")

    def test_strips_angle_brackets(self):
        from app.store import sanitize_topic
        result = sanitize_topic("<script>")
        assert "<" not in result and ">" not in result

    def test_strips_backslash(self):
        from app.store import sanitize_topic
        assert "\\" not in sanitize_topic("back\\slash")

    def test_strips_backtick(self):
        from app.store import sanitize_topic
        assert "`" not in sanitize_topic("`cmd`")

    def test_preserves_safe_content(self):
        from app.store import sanitize_topic
        for phrase in SAFE:
            assert sanitize_topic(phrase) == phrase, (
                f"sanitize_topic mangled a safe phrase: {phrase!r}"
            )

    def test_returns_stripped_string_not_none(self):
        from app.store import sanitize_topic
        # A fully-dangerous topic should become empty string, not None
        result = sanitize_topic('<>"\'\\`')
        assert isinstance(result, str)
        assert result == ""


# ---------------------------------------------------------------------------
# F1-a (review gap): the JSONL backfill path must sanitize too
# ---------------------------------------------------------------------------

class TestBackfillTopicsSanitization:
    """The call log is written before/independently of the store-level
    sanitization, and backfill_plans_from_jsonl inserts topics directly —
    so a poisoned LLM topic could re-enter the plans table through it."""

    def test_jsonl_backfill_sanitizes_topics(self, fresh_store, tmp_path):
        jl = tmp_path / "plans.jsonl"
        jl.write_text(json.dumps({
            "ts": "2026-01-01T00:00:00+00:00", "base_url": "", "model": "m",
            "query": "backfill-probe", "num_refs": 0, "ok": True, "plan": "p",
            "topics": ['<script>x</script>', "safe topic"],
        }) + "\n", encoding="utf-8")
        store.backfill_plans_from_jsonl(str(jl))
        with store.connect() as conn:
            row = conn.execute(
                "SELECT topics FROM plans WHERE query='backfill-probe'").fetchone()
        topics = json.loads(row["topics"])
        joined = "".join(topics)
        assert "<" not in joined and ">" not in joined, (
            f"backfill imported unsanitized topics: {topics!r}")
        assert "safe topic" in topics, "legitimate topic was lost in backfill"
