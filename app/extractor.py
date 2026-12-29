"""Extract chapter-level structured content from PDF and EPUB books.

Best effort: PDFs use their TOC/bookmarks (falling back to fixed page windows),
EPUBs use spine documents split on headings. Every returned chunk knows its
book-relative chapter title and page range so search results can point at
"chapter X, pages A-B".
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from .config import (
    FALLBACK_PAGES_PER_CHUNK,
    MAX_CHUNK_CHARS,
    MIN_CHAPTER_CHARS,
)


@dataclass
class ChapterText:
    chapter: str
    chapter_idx: int
    pages: list[tuple[int, str]] = field(default_factory=list)  # (1-based page, text)
    plain: str = ""  # epubs: no page numbers


@dataclass
class Chunk:
    chapter: str
    chapter_idx: int
    page_start: int | None
    page_end: int | None
    text: str


@dataclass
class BookContent:
    title: str
    authors: str
    fmt: str
    page_count: int
    chunks: list[Chunk]
    note: str = ""


# ---------------------------------------------------------------------------
# text helpers
# ---------------------------------------------------------------------------

def clean_page_text(text: str) -> str:
    """Join hard-wrapped lines into paragraphs, fix hyphenation."""
    blocks = re.split(r"\n\s*\n", text)
    out = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        para = lines[0]
        for ln in lines[1:]:
            if para.endswith("-") and ln[:1].islower():
                para = para[:-1] + ln
            else:
                para += " " + ln
        out.append(para)
    return "\n\n".join(out).strip()


def split_text(text: str, max_chars: int = MAX_CHUNK_CHARS) -> list[str]:
    """Greedy paragraph packing with hard split for oversized paragraphs."""
    parts: list[str] = []
    buf: list[str] = []
    size = 0
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        while len(para) > max_chars:
            cut = para.rfind(". ", 0, max_chars)
            if cut < max_chars // 2:
                cut = max_chars - 1  # keep head at <= max_chars (no off-by-one)
            head, para = para[: cut + 1].strip(), para[cut + 1 :].strip()
            if buf:
                parts.append("\n\n".join(buf))
                buf, size = [], 0
            if head:
                parts.append(head)
        if size + len(para) > max_chars and buf:
            parts.append("\n\n".join(buf))
            buf, size = [], 0
        buf.append(para)
        size += len(para)
    if buf:
        parts.append("\n\n".join(buf))
    return [p for p in parts if p.strip()]


def chunk_chapter(ch: ChapterText) -> list[Chunk]:
    """Split a chapter into <=MAX_CHUNK_CHARS chunks, tracking page ranges."""
    if ch.plain:  # epub: no pages
        return [
            Chunk(ch.chapter, ch.chapter_idx, None, None, t)
            for t in split_text(ch.plain)
            if len(t) >= MIN_CHAPTER_CHARS
        ]

    chunks: list[Chunk] = []
    buf: list[str] = []
    pages: list[int] = []
    size = 0

    def flush():
        nonlocal buf, pages, size
        text = "\n\n".join(buf).strip()
        if len(text) >= MIN_CHAPTER_CHARS and pages:
            chunks.append(Chunk(ch.chapter, ch.chapter_idx, pages[0], pages[-1], text))
        buf, pages, size = [], [], 0

    for pageno, text in ch.pages:
        if size + len(text) > MAX_CHUNK_CHARS and buf:
            flush()
        if len(text) > MAX_CHUNK_CHARS:
            flush()
            for piece in split_text(text):
                if len(piece) >= MIN_CHAPTER_CHARS:
                    chunks.append(Chunk(ch.chapter, ch.chapter_idx, pageno, pageno, piece))
            continue
        buf.append(text)
        pages.append(pageno)
        size += len(text)
    flush()
    return chunks


# ---------------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------------

def extract_pdf(path: Path, progress_cb=None) -> BookContent:
    import pymupdf

    doc = pymupdf.open(path)
    try:
        meta = doc.metadata or {}
        title = (meta.get("title") or "").strip() or path.stem
        authors = (meta.get("author") or "").strip()
        page_count = doc.page_count
        pages_text = [""] * page_count
        for i in range(page_count):
            try:
                pages_text[i] = clean_page_text(doc.load_page(i).get_text("text"))
            except Exception:
                pages_text[i] = ""
            if progress_cb and (i % 25 == 24 or i == page_count - 1):
                progress_cb(i + 1, page_count)

        chapters: list[ChapterText] = []
        toc = [(lvl, t.strip(), p) for lvl, t, p in doc.get_toc(simple=True) if t.strip() and p >= 1]
        depth = 2
        entries = [e for e in toc if e[0] <= depth]
        if len(entries) < 3:
            entries = toc  # shallow books: take everything

        if entries:
            bounds = []
            for lvl, t, p in entries:
                p = min(p, page_count)
                if bounds and p < bounds[-1][1]:
                    continue  # out-of-order bookmark
                if bounds and p == bounds[-1][1]:
                    # same start page as previous entry (e.g. "Ch. 5" then "5.1"):
                    # keep the first (higher level) title, avoid duplicate pages
                    continue
                bounds.append((t, p))
            for idx, (t, start) in enumerate(bounds):
                end = (bounds[idx + 1][1] - 1) if idx + 1 < len(bounds) else page_count
                end = max(end, start)
                pts = [(p, pages_text[p - 1]) for p in range(start, end + 1) if pages_text[p - 1]]
                if pts:
                    chapters.append(ChapterText(t, idx, pages=pts))
        else:
            idx = 0
            for s in range(0, page_count, FALLBACK_PAGES_PER_CHUNK):
                e = min(s + FALLBACK_PAGES_PER_CHUNK, page_count)
                pts = [(p + 1, pages_text[p]) for p in range(s, e) if pages_text[p]]
                if pts:
                    chapters.append(ChapterText(f"Pages {s + 1}-{e}", idx, pages=pts))
                    idx += 1

        chunks = [c for ch in chapters for c in chunk_chapter(ch)]
        note = ""
        if not chunks:
            note = "no extractable text (scanned book?)"
        return BookContent(title, authors, "pdf", page_count, chunks, note)
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# EPUB
# ---------------------------------------------------------------------------

def extract_epub(path: Path) -> BookContent:
    import ebooklib
    from bs4 import BeautifulSoup
    from ebooklib import epub

    book = epub.read_epub(str(path), options={"ignore_ncx": True})

    def dc(name):
        vals = book.get_metadata("DC", name)
        return vals[0][0].strip() if vals and vals[0][0] else ""

    title = dc("title") or path.stem
    authors = dc("creator")

    # TOC: href (without fragment) -> first title seen
    toc_titles: dict[str, str] = {}

    def walk_toc(items):
        for it in items:
            if isinstance(it, tuple):  # (Section, children)
                walk_toc([it[0]])
                walk_toc(it[1])
            else:
                href = getattr(it, "href", "") or ""
                base = href.split("#")[0].split("/")[-1]
                label = (getattr(it, "title", "") or "").strip()
                if base and label and base not in toc_titles:
                    toc_titles[base] = label

    walk_toc(book.toc)

    import warnings

    try:
        import lxml  # noqa: F401
        from bs4 import XMLParsedAsHTMLWarning

        parser = "lxml"  # 10-50x faster than html.parser on large documents
        warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
    except ImportError:
        parser = "html.parser"

    chapters: list[ChapterText] = []
    idx = 0
    for item in book.get_items_of_type(ebooklib.ITEM_DOCUMENT):
        soup = BeautifulSoup(item.get_content(), parser)
        for tag in soup(["script", "style"]):
            tag.decompose()
        name = item.get_name().split("/")[-1]
        headings = soup.find_all(["h1", "h2"])
        sections: list[tuple[str, str]] = []
        if headings:
            for h in headings:
                texts = []
                for sib in h.next_siblings:
                    if getattr(sib, "name", None) in ("h1", "h2"):
                        break
                    if hasattr(sib, "get_text"):
                        texts.append(sib.get_text(" "))
                sec = clean_page_text("\n\n".join(texts))
                if sec:
                    sections.append((h.get_text(" ").strip(), sec))
        if not sections:
            text = clean_page_text(soup.get_text("\n\n"))
            if text:
                first = next(iter(text.splitlines()), "").strip()
                label = toc_titles.get(name) or (first[:80] if len(first) < 80 else "") or f"Section {idx + 1}"
                sections.append((label, text))
        for label, text in sections:
            if len(text) < MIN_CHAPTER_CHARS:
                continue
            chapters.append(ChapterText(label[:120], idx, plain=text))
            idx += 1

    chunks = [c for ch in chapters for c in chunk_chapter(ch)]
    note = "" if chunks else "no extractable text"
    return BookContent(title, authors, "epub", 0, chunks, note)


def extract_book(path: Path, progress_cb=None) -> BookContent:
    if path.suffix.lower() == ".pdf":
        return extract_pdf(path, progress_cb=progress_cb)
    if path.suffix.lower() == ".epub":
        return extract_epub(path)
    raise ValueError(f"unsupported format: {path.suffix}")
