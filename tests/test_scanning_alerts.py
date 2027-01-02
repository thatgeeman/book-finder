"""Security-scanning alert regression tests.

Each group tests one GitHub code-scanning alert fix (CWE numbers in headings).
Tests are written red-first: they describe the DESIRED post-fix behaviour and
fail against the unfixed code.

Isolation follows the existing pattern in tests/test_bug_regressions.py:
- conftest.py already redirects BOOKS_DIR / RAG_DIR to a temp dir before any
  import, so no real library is touched.
- The fresh_store fixture rebinds every module-level path per test.
- TestClient uses base_url="http://127.0.0.1:8181" so the host guard accepts
  the default Host header supplied by the TestClient.
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import ingest, store  # noqa: E402

# ---------------------------------------------------------------------------
# shared fresh_store fixture (same pattern as test_bug_regressions.py)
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


# ===========================================================================
# FIX 1 — GET /api/search and live report path are unauthenticated (CWE-352)
# ===========================================================================

class TestSearchAuth:
    """GET /api/search must require the session token (Fix 1a)."""

    def test_search_no_token_returns_403(self, fresh_store):
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app, base_url="http://127.0.0.1:8181", raise_server_exceptions=False)
        r = client.get("/api/search?q=test")
        assert r.status_code == 403

    def test_search_with_token_returns_200(self, fresh_store):
        from fastapi.testclient import TestClient
        from app.main import app, TOKEN
        client = TestClient(app, base_url="http://127.0.0.1:8181", raise_server_exceptions=False)
        r = client.get("/api/search?q=test", headers={"X-Book-Finder-Token": TOKEN})
        assert r.status_code == 200
        assert "results" in r.json()


class TestLiveReportAuth:
    """Live (non-history) /api/report/pdf must require the session token (Fix 1b)."""

    def test_live_report_no_token_returns_403(self, fresh_store):
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app, base_url="http://127.0.0.1:8181", raise_server_exceptions=False)
        r = client.get("/api/report/pdf?q=test")
        assert r.status_code == 403

    def test_live_report_with_token_returns_pdf(self, fresh_store):
        from fastapi.testclient import TestClient
        from app.main import app, TOKEN
        client = TestClient(app, base_url="http://127.0.0.1:8181", raise_server_exceptions=False)
        r = client.get("/api/report/pdf?q=test", headers={"X-Book-Finder-Token": TOKEN})
        assert r.status_code == 200
        assert r.headers["content-type"] == "application/pdf"

    def test_history_report_no_token_returns_404_not_403(self, fresh_store):
        """History (read-only) PDF exports must stay open — no token required.
        A missing rid should give 404, not 403, proving the path is ungated."""
        from fastapi.testclient import TestClient
        from app.main import app
        client = TestClient(app, base_url="http://127.0.0.1:8181", raise_server_exceptions=False)
        r = client.get("/api/report/pdf?kind=search&rid=999999")
        assert r.status_code == 404


# ===========================================================================
# FIX 2 — scan_files follows symlinks out of the library (CWE-59)
# ===========================================================================

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
class TestScanFilesSymlinks:
    """scan_files must exclude symlinks that resolve outside BOOKS_DIR (Fix 2)."""

    def test_symlinks_outside_library_excluded(self, fresh_store, tmp_path):
        """real.pdf is indexed; outside.pdf (points outside books dir) and
        into_rag.pdf (points into the RAG dir) must both be skipped."""
        books = fresh_store          # Path to books dir
        rag = tmp_path / "rag"       # RAG dir created by fresh_store

        # a legitimate regular file
        real = books / "real.pdf"
        real.write_bytes(b"%PDF-1.4")

        # a symlink pointing to a file OUTSIDE the books dir
        outside_target = tmp_path / "outside_target.pdf"
        outside_target.write_bytes(b"%PDF-1.4 outside")
        outside_link = books / "outside.pdf"
        outside_link.symlink_to(outside_target)

        # a symlink pointing INTO the RAG dir (should be excluded too)
        rag_target = rag / "secret.pdf"
        rag_target.write_bytes(b"%PDF-1.4 secret")
        rag_link = books / "into_rag.pdf"
        rag_link.symlink_to(rag_target)

        # fresh_store already rebound ingest.BOOKS_DIR/RAG_DIR via monkeypatch,
        # so scan_files sees these dirs (and the rebind is undone after the test)
        found = ingest.scan_files()
        assert set(found.keys()) == {"real.pdf"}, (
            f"expected only real.pdf but got: {set(found.keys())}"
        )


# ===========================================================================
# FIX 3 — llm_available() returns a dict; truthiness always True (CWE-201)
# ===========================================================================

class TestLlmAvailableTruthiness:
    """All three sites that check llm_available() must use ["available"] (Fix 3)."""

    def test_search_does_not_rewrite_when_llm_unavailable(self, fresh_store, monkeypatch):
        """When LLM is unavailable, rewrite_query must NOT be called during search."""
        from app import main, llm as app_llm
        # patch llm_available on the main module (imported at module level)
        monkeypatch.setattr(main, "llm_available",
                            lambda: {"available": False, "error": "test", "at": 0.0})
        called = []
        monkeypatch.setattr(app_llm, "rewrite_query", lambda q: called.append(q) or [])

        from fastapi.testclient import TestClient
        from app.main import TOKEN
        client = TestClient(main.app, base_url="http://127.0.0.1:8181",
                            raise_server_exceptions=False)
        r = client.get("/api/search?q=test",
                       headers={"X-Book-Finder-Token": TOKEN})
        assert r.status_code == 200
        assert called == [], (
            "rewrite_query was called even though LLM is unavailable — "
            "dict truthiness bug: llm_available() must check ['available']"
        )

    def test_enhance_returns_400_when_llm_unavailable(self, fresh_store, monkeypatch):
        """POST /api/history/enhance with no LLM must return 400, not 404/502."""
        from app import main
        monkeypatch.setattr(main, "llm_available",
                            lambda: {"available": False, "error": "test", "at": 0.0})

        from fastapi.testclient import TestClient
        from app.main import TOKEN
        client = TestClient(main.app, base_url="http://127.0.0.1:8181",
                            raise_server_exceptions=False)
        r = client.post("/api/history/enhance",
                        json={"id": 999999},
                        headers={"X-Book-Finder-Token": TOKEN})
        assert r.status_code == 400
        assert "no LLM configured" in r.json().get("detail", ""), (
            f"expected 400 'no LLM configured' but got {r.status_code}: {r.text}"
        )

    def test_report_label_retrieval_only_when_llm_unavailable(self, monkeypatch):
        """_report_from_out with llm=True but unavailable LLM must say 'retrieval only'."""
        from app import main
        monkeypatch.setattr(main, "llm_available",
                            lambda: {"available": False, "error": "test", "at": 0.0})
        result = main._report_from_out({"groups": []}, llm=True, q="x")
        assert "retrieval only" in result["model_label"], (
            f"expected 'retrieval only' in model_label but got: {result['model_label']!r}"
        )


# ===========================================================================
# FIX 4 — test-llm endpoint sends saved key to caller-chosen base_url (CWE-522)
# ===========================================================================

class TestTestLlmKeyConfinement:
    """The saved API key must never be sent to a foreign base_url (Fix 4)."""

    def _make_fake_openai(self, recorded: list):
        """Build a sys.modules["openai"] fake that records (base_url, api_key)
        passed to OpenAI() and raises on the actual API call so test_llm
        handles it gracefully."""
        class _FakeCompletion:
            def create(self, **kw):
                raise Exception("fake network")

        class _FakeWithRaw:
            def create(self, **kw):
                raise Exception("fake network")

        class _FakeChatCompletions:
            with_raw_response = _FakeWithRaw()

        class _FakeChat:
            completions = _FakeChatCompletions()

        class _FakeClient:
            chat = _FakeChat()

        class FakeOpenAI:
            def __init__(self, base_url, api_key, timeout=None):
                recorded.append({"base_url": base_url, "api_key": api_key})
                # attach chat so settings.test_llm can call the method
                self.chat = _FakeClient().chat

        class FakeAPIStatusError(Exception):
            def __init__(self, msg, status_code=400, response=None):
                super().__init__(msg)
                self.status_code = status_code
                self.response = response

        mod = types.ModuleType("openai")
        mod.OpenAI = FakeOpenAI
        mod.APIStatusError = FakeAPIStatusError
        return mod

    def test_saved_key_not_sent_to_foreign_url(self, monkeypatch):
        """Saved key must NOT go to an attacker-controlled base_url."""
        from app import config, settings
        monkeypatch.setattr(config, "LLM_API_KEY", "sk-secret")
        monkeypatch.setattr(config, "LLM_BASE_URL", "https://api.openai.com/v1")

        recorded: list = []
        monkeypatch.setitem(sys.modules, "openai", self._make_fake_openai(recorded))

        settings.test_llm({"base_url": "http://evil.example/v1"})
        assert recorded, "OpenAI() was never called"
        assert recorded[0]["api_key"] == settings.PLACEHOLDER_KEY, (
            f"saved key was leaked to foreign URL; got api_key={recorded[0]['api_key']!r}"
        )

    def test_saved_key_used_for_configured_url(self, monkeypatch):
        """The saved key IS allowed when the target matches the configured endpoint."""
        from app import config, settings
        monkeypatch.setattr(config, "LLM_API_KEY", "sk-secret")
        monkeypatch.setattr(config, "LLM_BASE_URL", "http://local.test/v1")

        recorded: list = []
        monkeypatch.setitem(sys.modules, "openai", self._make_fake_openai(recorded))

        settings.test_llm({"base_url": "http://local.test/v1"})
        assert recorded, "OpenAI() was never called"
        assert recorded[0]["api_key"] == "sk-secret", (
            f"expected saved key for matching URL; got api_key={recorded[0]['api_key']!r}"
        )

    def test_no_saved_key_foreign_url_uses_placeholder(self, monkeypatch):
        """With no saved key, a foreign URL still gets the placeholder, not empty string."""
        from app import config, settings
        monkeypatch.setattr(config, "LLM_API_KEY", "")
        monkeypatch.setattr(config, "LLM_BASE_URL", "https://api.openai.com/v1")

        recorded: list = []
        monkeypatch.setitem(sys.modules, "openai", self._make_fake_openai(recorded))

        settings.test_llm({"base_url": "http://evil.example/v1"})
        assert recorded, "OpenAI() was never called"
        assert recorded[0]["api_key"] == settings.PLACEHOLDER_KEY, (
            f"expected placeholder key; got api_key={recorded[0]['api_key']!r}"
        )


# ===========================================================================
# FIX 5 — allow_remote disables host guard entirely → DNS rebinding (CWE-346)
# ===========================================================================

class TestHostGuardRemoteMode:
    """In remote mode the host guard must still reject domain-name Host headers (Fix 5)."""

    def test_domain_host_rejected_in_remote_mode(self, monkeypatch, fresh_store):
        from app import main
        monkeypatch.setattr(main, "ALLOW_REMOTE", True)

        from fastapi.testclient import TestClient
        client = TestClient(main.app, base_url="http://127.0.0.1:8181",
                            raise_server_exceptions=False)
        r = client.get("/api/status", headers={"host": "evil.example"})
        assert r.status_code == 403, (
            f"domain Host header must be rejected in remote mode, got {r.status_code}"
        )

    def test_ip_host_accepted_in_remote_mode(self, monkeypatch, fresh_store):
        from app import main
        monkeypatch.setattr(main, "ALLOW_REMOTE", True)

        from fastapi.testclient import TestClient
        client = TestClient(main.app, base_url="http://127.0.0.1:8181",
                            raise_server_exceptions=False)
        r = client.get("/api/status", headers={"host": "192.168.1.50"})
        assert r.status_code == 200

    def test_loopback_host_accepted_in_remote_mode(self, monkeypatch, fresh_store):
        from app import main
        monkeypatch.setattr(main, "ALLOW_REMOTE", True)

        from fastapi.testclient import TestClient
        client = TestClient(main.app, base_url="http://127.0.0.1:8181",
                            raise_server_exceptions=False)
        # explicit loopback IP still accepted
        r = client.get("/api/status", headers={"host": "127.0.0.1:8181"})
        assert r.status_code == 200

    def test_domain_host_rejected_when_remote_disabled(self, monkeypatch, fresh_store):
        """Regression guard: the non-remote default must still block domains."""
        from app import main
        monkeypatch.setattr(main, "ALLOW_REMOTE", False)

        from fastapi.testclient import TestClient
        client = TestClient(main.app, base_url="http://127.0.0.1:8181",
                            raise_server_exceptions=False)
        r = client.get("/api/status", headers={"host": "evil.example"})
        assert r.status_code == 403


# ===========================================================================
# FIX 6 — config.yaml created world-readable (CWE-732)
# ===========================================================================

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX only")
class TestConfigFilePermissions:
    """config.yaml must be owner-only (0o600) after creation and save (Fix 6)."""

    def test_ensure_private_config_helper_tightens_permissions(self, tmp_path):
        """_ensure_private_config must chmod a 0644 file to 0600."""
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("books_dir: ~/books\n")
        cfg_file.chmod(0o644)

        from app import config as app_config
        app_config._ensure_private_config(cfg_file)

        mode = cfg_file.stat().st_mode & 0o777
        assert mode & 0o077 == 0, (
            f"expected 0o600 after _ensure_private_config, got 0o{mode:03o}"
        )

    def test_save_updates_produces_private_config(self, tmp_path, monkeypatch):
        """save_updates must leave config.yaml at 0o600, not 0o644."""
        cfg_file = tmp_path / "config.yaml"
        cfg_file.write_text("books_dir: ~/books\n")
        cfg_file.chmod(0o644)  # simulate a pre-existing loose-permission file

        from app import config as app_config, settings
        monkeypatch.setattr(app_config, "CONFIG_PATH", cfg_file)
        # save_updates reassigns these globals; restore them so later tests in
        # the session see the startup config, not this test's values
        monkeypatch.setattr(app_config, "_CFG", dict(app_config._CFG))
        monkeypatch.setattr(app_config, "LLM_MODEL", app_config.LLM_MODEL)

        settings.save_updates({"llm": {"model": "m"}})

        mode = cfg_file.stat().st_mode & 0o777
        assert mode & 0o077 == 0, (
            f"expected 0o600 after save_updates, got 0o{mode:03o}"
        )
