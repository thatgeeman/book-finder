"""PDF report generation (fpdf2 + vendored DejaVu fonts, assets/fonts/).

Builds a complete, self-contained report of a reading plan (or a plain
search): title, provenance (repo link, commit hash, model, timestamp,
library root), the learning path, and the retrieved references grouped by
book with chapter numbers, page ranges and file paths.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

GRAY = (120, 128, 140)


def _trunc(s: str | None, n: int = 100) -> str:
    s = (s or "").strip()
    return s if len(s) <= n else s[:n - 1].rstrip() + "…"


def _md_to_text(md: str) -> str:
    """Minimal Markdown → plain text for PDF: drop emphasis/heading/code
    markers, keep structure (numbered lists, bullets)."""
    out = []
    for ln in (md or "").splitlines():
        s = ln.strip()
        if not s:
            continue
        s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = s.replace("`", "")
        if s.startswith("- "):
            s = "• " + s[2:]
        out.append(s)
    return "\n".join(out)


class _Report(FPDF):
    def __init__(self, footer: str):
        super().__init__()
        self._footer = footer
        self.set_auto_page_break(True, margin=16)

    def footer(self):
        self.set_y(-14)
        self.set_font("DejaVu", "", 7)
        self.set_text_color(*GRAY)
        self.cell(0, 4, self._footer, align="L")
        self.cell(0, 4, f"page {self.page_no()}", align="R",
                  new_x="LMARGIN", new_y="NEXT")


def build_report_pdf(data: dict) -> bytes:
    now = datetime.now(timezone.utc)
    is_plan = bool(data.get("plan_md"))
    footer = (f"{data.get('repo_url') or 'n/a'} · commit "
              f"{data.get('commit') or 'n/a'} · model "
              f"{data.get('model_label') or 'n/a'}")

    pdf = _Report(footer)
    pdf.add_font("DejaVu", "", str(FONT_DIR / "DejaVuSans.ttf"))
    pdf.add_font("DejaVu", "B", str(FONT_DIR / "DejaVuSans-Bold.ttf"))
    pdf.add_page()

    # title + provenance block
    pdf.set_font("DejaVu", "B", 16)
    pdf.cell(0, 9, "Reading plan report" if is_plan else "Search report",
             new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("DejaVu", "", 8.5)
    pdf.set_text_color(*GRAY)
    meta = [
        f"Generated: {now:%Y-%m-%d %H:%M:%S} UTC" +
        (f"  (entry: {data.get('entry_ts') or ''})" if data.get("entry_ts") else ""),
    ]
    if data.get("question"):
        meta.append(f"Topic: {_trunc(data['question'], 50)}")
    meta.append(f"Library: {data.get('library_root') or 'n/a'}")
    for line in meta:
        pdf.cell(0, 4.6, line, new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(3)

    if data.get("concepts"):
        pdf.set_font("DejaVu", "B", 11)
        pdf.cell(0, 6, "Concept path (validated)", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 9)
        pdf.multi_cell(0, 4.6, " -> ".join(data["concepts"]),
                       new_x="LMARGIN", new_y="NEXT")
    if data.get("already_known"):
        pdf.set_font("DejaVu", "", 9)
        pdf.set_text_color(*GRAY)
        pdf.multi_cell(0, 4.6, "Skipped — already known: " + ", ".join(data["already_known"]),
                       new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)

    if is_plan:
        pdf.ln(2)
        pdf.set_font("DejaVu", "B", 11)
        pdf.cell(0, 6, "Learning path", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 9)
        pdf.multi_cell(0, 4.6, _md_to_text(data["plan_md"]),
                       new_x="LMARGIN", new_y="NEXT")

    # references grouped by book, preserving reference order
    pdf.ln(2)
    pdf.set_font("DejaVu", "B", 11)
    pdf.cell(0, 6, "References by book", new_x="LMARGIN", new_y="NEXT")
    by_book: dict[str, list[dict]] = {}
    for ref in data.get("refs") or []:
        by_book.setdefault(ref.get("book_title") or "?", []).append(ref)
    for title, refs in by_book.items():
        first = refs[0]
        pdf.set_font("DejaVu", "B", 9.5)
        authors = f" — {first['authors']}" if first.get("authors") else ""
        fmt = f" ({first['format']})" if first.get("format") else ""
        pdf.multi_cell(0, 4.8, f"{title}{authors}{fmt}", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("DejaVu", "", 7.5)
        pdf.set_text_color(*GRAY)
        pdf.cell(0, 4, first.get("rel_path") or "", new_x="LMARGIN", new_y="NEXT")
        pdf.set_text_color(0, 0, 0)
        pdf.set_font("DejaVu", "", 8.5)
        for ref in refs:
            pages = ""
            if ref.get("page_start"):
                pages = f", pp. {ref['page_start']}"
                if ref.get("page_end") and ref["page_end"] != ref["page_start"]:
                    pages += f"-{ref['page_end']}"
            via = f"  (via {ref['concept']})" if ref.get("concept") else ""
            pdf.multi_cell(0, 4.4, f"  [{ref.get('n')}] {ref.get('chapter')}"
                                   f"{pages}{via}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1.5)

    return pdf.output()