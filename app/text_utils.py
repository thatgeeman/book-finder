"""Shared tokenization helpers.

Stopwords come from NLTK's corpus (auto-downloaded on first use). Token
*splitting* deliberately stays a permissive pattern instead of
word_tokenize: queries are technical ("0-1 BFS", "c++", "GRPO-v2") and
punkt-style splitting loses them. If NLTK or its data is unavailable (for
example offline first run), a small builtin list is used instead.
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#._-]*")

_BUILTIN_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "how", "what", "when",
    "where", "why", "are", "was", "were", "into", "your", "you", "about", "can",
    "could", "should", "would", "have", "has", "had", "not", "but", "all", "any",
    "than", "then", "them", "they", "their", "there", "these", "those", "out",
    "over", "under", "more", "most", "some", "such", "only", "also", "just",
    "like", "much", "many", "read", "book", "books", "chapter",
}

_stopwords: frozenset | None = None
_nltk_failed = False


def _get_stopwords() -> frozenset:
    global _stopwords, _nltk_failed
    if _stopwords is not None:
        return _stopwords
    if not _nltk_failed:
        try:
            import nltk
            from nltk.corpus import stopwords as nltk_sw

            try:
                words = nltk_sw.words("english")
            except LookupError:
                nltk.download("stopwords", quiet=True)
                words = nltk_sw.words("english")
            _stopwords = frozenset(words)
        except Exception:
            _nltk_failed = True
    if _stopwords is None:
        _stopwords = frozenset(_BUILTIN_STOPWORDS)
    return _stopwords


# Book-structure noise: useful signal is rare under these words in every book.
_DOMAIN_FILLER = {
    "chapter", "introduction", "overview", "example", "examples", "appendix",
    "table", "figure", "exercise", "exercises", "summary", "index", "preface",
    "glossary", "contents", "section", "pages", "part", "edition", "press",
    "copyright", "publication", "published", "author", "authors", "title",
}


def book_tags(title: str, chapters: list[str], texts: list[str], max_tags: int = 5,
              df: dict | None = None, docs: int = 1) -> list[str]:
    """Keyword topics for one book: chapter titles count 3x, title 5x, body 1x.
    Book-structure filler words are dropped; when a document-frequency table
    is supplied, corpus-generic terms are damped with an idf factor so
    library-specific topics win. Used at ingest and by the tag backfill."""
    import math
    from collections import Counter

    def toks(text: str, min_len: int = 3):
        return [w for w in tokenize(text, min_len=min_len) if w not in _DOMAIN_FILLER]

    counts: Counter = Counter()
    for w in toks(" ".join(texts), min_len=4):
        counts[w] += 1
    for w in toks(" ".join(chapters)):
        counts[w] += 3
    for w in toks(title):
        counts[w] += 5
    if df:
        docs = max(docs, 1)
        scored = {
            w: c * math.log((1 + docs) / (1 + df.get(w, 0)))
            for w, c in counts.items()
        }
        return [w for w, _ in sorted(scored.items(), key=lambda kv: -kv[1])[:max_tags]]
    return [w for w, _ in counts.most_common(max_tags)]


def tokenize(text: str, *, drop_stopwords: bool = True, min_len: int = 3) -> list[str]:
    """Lowercase alnum-ish tokens (tech-term friendly), optionally filtered."""
    words = [
        w.strip(".-_") for w in _TOKEN_RE.findall(text.lower())
    ]
    out = []
    stop = _get_stopwords() if drop_stopwords else frozenset()
    for w in words:
        if len(w) < min_len or w.isdigit() or w in stop:
            continue
        out.append(w)
    return out
