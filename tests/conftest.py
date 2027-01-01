"""Pytest setup for book-finder unit tests.

Runs before any test module is imported: puts the repo root on sys.path and
points the app at an isolated temp library/config so tests can never touch
the real book library or the user's config.yaml.
"""
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

_TMP = Path(tempfile.mkdtemp(prefix="bf-unit-"))
# An empty config file resolves to built-in defaults (no user settings leak in).
_EMPTY_CONFIG = _TMP / "config.yaml"
_EMPTY_CONFIG.write_text("")
os.environ["BOOK_FINDER_CONFIG"] = str(_EMPTY_CONFIG)
os.environ["BOOKS_DIR"] = str(_TMP / "books")
os.environ["RAG_DIR"] = str(_TMP / "rag")