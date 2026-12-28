"""Generate a small fixture corpus for tests/smoke_test.py.

Usage:
    .venv/bin/python tests/make_fixtures.py /path/to/corpus

Creates three PDFs (real TOC outlines, so chapters get actual titles and page
ranges) and one EPUB (heading-split chapters), with dense topic-vocabulary
text so the smoke test's semantic-search probes have something to rank.
Re-running overwrites the corpus. The books are synthetic filler text, not
real publications.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

PAGES_PER_CHAPTER = 5

BOOKS = [
    {
        "file": "Optimization Methods for Machine Learning.pdf",
        "kind": "pdf",
        "title": "Optimization Methods for Machine Learning",
        "author": "Fixture Author",
        "vocab": ["gradient descent", "optimization", "learning rate",
                  "loss function", "convergence", "bayesian optimization"],
        "chapters": ["Gradient Descent Fundamentals",
                     "Stochastic and Mini-Batch Variants",
                     "Bayesian Optimization"],
    },
    {
        "file": "Pattern Recognition and Machine Learning.pdf",
        "kind": "pdf",
        "title": "Pattern Recognition and Machine Learning",
        "author": "Fixture Author",
        "vocab": ["gaussian mixture models", "pattern recognition",
                  "EM algorithm", "latent variables", "vector embeddings"],
        "chapters": ["Gaussian Mixture Models", "The EM Algorithm",
                     "Model-Based Clustering"],
    },
    {
        "file": "Causal Inference with Observational Data.pdf",
        "kind": "pdf",
        "title": "Causal Inference with Observational Data",
        "author": "Fixture Author",
        "vocab": ["causal inference", "confounding", "treatment effect",
                  "potential outcomes", "back-door adjustment"],
        "chapters": ["Potential Outcomes", "Confounding and Adjustment"],
    },
    {
        "file": "Bayesian Statistics Essentials.epub",
        "kind": "epub",
        "title": "Bayesian Statistics Essentials",
        "author": "Fixture Author",
        "vocab": ["bayesian probability", "prior", "posterior",
                  "likelihood", "markov chain monte carlo"],
        "chapters": ["Bayesian Probability", "Priors and Posteriors",
                     "Markov Chain Monte Carlo"],
    },
]


def _make_text(spec: dict, chapter: str, ci: int, pi: int) -> str:
    """Deterministic, topic-vocabulary-rich paragraphs for one page/section."""
    vocab = spec["vocab"]
    lines = [f"{chapter}"]
    for i in range(6):
        a, b, c = vocab[(ci + pi + i) % len(vocab)], vocab[(i + 1) % len(vocab)], \
            vocab[(i + 2) % len(vocab)]
        lines.append(
            f"{a.title()} in {chapter.lower()} connects directly to {b} and "
            f"to {c}. This section of {spec['title']} explains how {a} is "
            f"used in practice, with worked examples, derivations and notes "
            f"on common mistakes that practitioners make when applying {a}."
        )
    return "\n\n".join(lines)


def write_pdf(spec: dict, path: Path) -> None:
    import fitz

    doc = fitz.open()
    toc = []
    page_no = 1
    for ci, chapter in enumerate(spec["chapters"]):
        toc.append([1, chapter, page_no])
        for pi in range(PAGES_PER_CHAPTER):
            pg = doc.new_page()
            rect = fitz.Rect(50, 50, 545, 792)
            text = _make_text(spec, chapter, ci, pi)
            if pg.insert_textbox(rect, text, fontsize=9.5) < 0:
                pg.insert_textbox(rect, text, fontsize=8.5)
            page_no += 1
    doc.set_toc(toc)
    doc.save(str(path))
    doc.close()


def write_epub(spec: dict, path: Path) -> None:
    from ebooklib import epub

    book = epub.EpubBook()
    book.set_identifier("book-finder-fixture")
    book.set_title(spec["title"])
    book.set_language("en")
    book.add_author(spec["author"])

    chapters = []
    for ci, chapter in enumerate(spec["chapters"]):
        body = "\n".join(
            f"<p>{_make_text(spec, chapter, ci, p).replace(chr(10), ' ')}</p>"
            for p in range(4)
        )
        c = epub.EpubHtml(title=chapter, file_name=f"ch{ci}.xhtml", lang="en")
        c.set_content(
            f"<html><body><h1>{spec['title']}</h1>"
            f"<h2>{chapter}</h2>{body}</body></html>"
        )
        book.add_item(c)
        chapters.append(c)

    nav = epub.EpubNav()
    book.add_item(nav)
    book.spine = [nav] + chapters
    book.toc = tuple(chapters)
    epub.write_epub(str(path), book)


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for spec in BOOKS:
        path = out / spec["file"]
        if spec["kind"] == "pdf":
            write_pdf(spec, path)
        else:
            write_epub(spec, path)
        print(f"wrote {path}")
    print(f"fixture corpus ready: {out}")


if __name__ == "__main__":
    main()