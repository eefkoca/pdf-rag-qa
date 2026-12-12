"""Read PDF files into plain text, page by page."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Document:
    """The text of one PDF file, kept per page so answers can cite page numbers."""

    source: str
    pages: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(self.pages)

    @property
    def word_count(self) -> int:
        return sum(len(page.split()) for page in self.pages)


def _repeated_lines(pages: list[list[str]], min_share: float) -> set[str]:
    """Lines that appear on many pages (running headers and footers)."""
    if len(pages) < 2:
        return set()
    counts = Counter(line for lines in pages for line in set(lines) if line)
    limit = max(2, round(min_share * len(pages)))
    return {line for line, n in counts.items() if n >= limit}


def load_pdf(path: str | Path, strip_headers: bool = True, min_share: float = 0.5) -> Document:
    """Extract the text of every page of a PDF.

    With ``strip_headers`` on, lines that repeat on at least ``min_share`` of the
    pages (a running title, "Page 3 of 8" style footers are handled separately)
    are removed, because they add the same words to every chunk and blur retrieval.
    """
    path = Path(path)
    reader = PdfReader(str(path))
    raw_pages = [(page.extract_text() or "") for page in reader.pages]
    page_lines = [[line.strip() for line in text.splitlines()] for text in raw_pages]

    drop = _repeated_lines(page_lines, min_share) if strip_headers else set()
    page_number_pattern = re.compile(r"^(page\s+)?\d+(\s+of\s+\d+)?$", re.IGNORECASE)

    pages = []
    for lines in page_lines:
        kept = [
            line
            for line in lines
            if line and line not in drop and not (strip_headers and page_number_pattern.match(line))
        ]
        pages.append("\n".join(kept))
    return Document(source=path.name, pages=pages)


def load_pdfs(folder: str | Path, **kwargs) -> list[Document]:
    """Load every ``*.pdf`` file in a folder, sorted by name."""
    files = sorted(Path(folder).glob("*.pdf"))
    if not files:
        raise FileNotFoundError(f"No PDF files found in {folder}")
    return [load_pdf(f, **kwargs) for f in files]
