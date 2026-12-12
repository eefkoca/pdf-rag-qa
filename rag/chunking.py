"""Split documents into chunks.

Three strategies, from the simplest to the most structure-aware:

* ``fixed``    - every N words, optionally with an overlap of M words. Cuts sentences in half.
* ``sentence`` - packs whole sentences until N words; ``overlap`` repeats the last sentences.
* ``section``  - one chunk per heading section; long sections are split by sentence and every
                 piece keeps its heading, so "Library" stays attached to "opens at 9 AM".
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

STRATEGIES = ("fixed", "sentence", "section")

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
_TERMINAL = (".", "!", "?", ":", ";")


@dataclass(frozen=True)
class Chunk:
    id: int
    text: str
    source: str
    page: int  # 1-based page where the chunk starts
    heading: str = ""

    def __len__(self) -> int:
        return len(self.text.split())


@dataclass(frozen=True)
class _Unit:
    """A heading or a sentence, with the page it came from."""

    kind: str  # "heading" | "sentence"
    text: str
    page: int


def _is_heading(line: str, previous: str, following: str) -> bool:
    words = line.split()
    return (
        0 < len(words) <= 6
        and line[0].isupper()
        and not line.endswith(_TERMINAL)
        and (not previous or previous.endswith(_TERMINAL) or _looks_like_title(previous))
        and (not following or following[0].isupper())
    )


def _looks_like_title(line: str) -> bool:
    return len(line.split()) <= 6 and not line.endswith(_TERMINAL)


def _units(doc: Document) -> list[_Unit]:
    units: list[_Unit] = []
    for page_no, page in enumerate(doc.pages, start=1):
        lines = [line.strip() for line in page.splitlines() if line.strip()]
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                paragraph = re.sub(r"\s+", " ", " ".join(buffer)).strip()
                for sentence in _SENTENCE_END.split(paragraph):
                    if sentence.strip():
                        units.append(_Unit("sentence", sentence.strip(), page_no))
                buffer.clear()

        for i, line in enumerate(lines):
            previous = buffer[-1] if buffer else (units[-1].text if units else "")
            following = lines[i + 1] if i + 1 < len(lines) else ""
            if _is_heading(line, previous, following):
                flush()
                units.append(_Unit("heading", line, page_no))
            else:
                buffer.append(line)
        flush()
    return units


def _fixed(units: list[_Unit], size: int, overlap: int) -> list[tuple[str, int, str]]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than the chunk size")
    words = [(word, u.page) for u in units for word in u.text.split()]
    step = size - overlap
    pieces = []
    for start in range(0, len(words), step):
        window = words[start : start + size]
        pieces.append((" ".join(w for w, _ in window), window[0][1], ""))
        if start + size >= len(words):
            break
    return pieces


def _pack(units: list[_Unit], size: int, overlap: int, heading: str = "") -> list[tuple[str, int, str]]:
    """Greedily pack whole units into chunks of at most ``size`` words."""
    pieces: list[tuple[str, int, str]] = []
    current: list[_Unit] = []
    prefix = f"{heading}: " if heading else ""

    def words(items: list[_Unit]) -> int:
        return sum(len(u.text.split()) for u in items)

    for unit in units:
        if current and words(current) + len(unit.text.split()) > size:
            # a heading belongs to the text after it, so never leave it at the end of a chunk
            carried = []
            while current and current[-1].kind == "heading":
                carried.insert(0, current.pop())
            if current:
                pieces.append((prefix + " ".join(u.text for u in current), current[0].page, heading))
            current = (current[-overlap:] if overlap else []) + carried
        current.append(unit)
    if current:
        pieces.append((prefix + " ".join(u.text for u in current), current[0].page, heading))
    return pieces


def _sections(units: list[_Unit], size: int, overlap: int) -> list[tuple[str, int, str]]:
    sections: list[tuple[str, list[_Unit]]] = [("", [])]
    for unit in units:
        if unit.kind == "heading":
            sections.append((unit.text, []))
        else:
            sections[-1][1].append(unit)
    pieces = []
    for heading, body in sections:
        if body:
            pieces.extend(_pack(body, size, overlap, heading))
    return pieces


def chunk_document(doc: Document, strategy: str = "section", size: int = 100, overlap: int = 0) -> list[Chunk]:
    """Split one document into chunks.

    ``size`` is the maximum number of words per chunk. ``overlap`` is counted in
    words for ``fixed`` and in sentences for ``sentence`` and ``section``.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; choose one of {STRATEGIES}")
    if size <= 0:
        raise ValueError("size must be positive")
    units = _units(doc)
    if strategy == "fixed":
        pieces = _fixed(units, size, overlap)
    elif strategy == "sentence":
        pieces = _pack(units, size, overlap)
    else:
        pieces = _sections(units, size, overlap)
    return [Chunk(i, text, doc.source, page, heading) for i, (text, page, heading) in enumerate(pieces)]


def chunk_documents(docs: list[Document], strategy: str = "section", size: int = 100, overlap: int = 0) -> list[Chunk]:
    """Chunk several documents and number the chunks across all of them."""
    chunks: list[Chunk] = []
    for doc in docs:
        for c in chunk_document(doc, strategy, size, overlap):
            chunks.append(Chunk(len(chunks), c.text, c.source, c.page, c.heading))
    return chunks
