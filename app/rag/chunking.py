"""Splitting one document's prepared text into ordered, overlapping chunks.

Sizes are in characters, which needs no tokenizer and maps predictably to
embedding-model input limits (roughly 4 characters per token for English).

Rules:

* A chunk is at most ``size`` characters and never empty; it starts and
  ends on non-whitespace.
* A chunk ends at the best boundary in the second half of its window:
  paragraph break, then sentence end, then line break, then any space;
  only a single "word" longer than the window is cut hard.
* The next chunk starts at most ``overlap`` characters before the end of
  the previous one, moved forward to the start of a word. Consecutive
  chunks therefore share at most ``overlap`` characters.
* Chunks never combine text of different documents: the input is one
  document. Pages: segments are joined with a paragraph break, and each
  chunk records the first and last page it covers (``None`` for formats
  without pages).
* Chunk IDs are deterministic (UUID 5 of document ID, index and content
  hash): processing the same document with the same settings yields the
  same IDs, so a future vector index can upsert idempotently.
"""

import bisect
import hashlib
import re
import uuid
from dataclasses import dataclass

from app.rag.preprocessing import PreparedText

SEGMENT_SEPARATOR = "\n\n"
# Namespace for chunk IDs (a fixed random UUID; never change it).
CHUNK_ID_NAMESPACE = uuid.UUID("6f1d9a3c-2b7e-4c58-9a41-0d3e8b5f7c21")

_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*(?=\s)")
_WHITESPACE = re.compile(r"\s")


@dataclass(frozen=True, slots=True)
class Chunk:
    index: int
    text: str
    char_start: int
    char_end: int
    page_start: int | None
    page_end: int | None

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def chunk_id(document_id: uuid.UUID, chunk: Chunk) -> uuid.UUID:
    return uuid.uuid5(CHUNK_ID_NAMESPACE, f"{document_id}:{chunk.index}:{chunk.sha256}")


class _PageMap:
    """Maps offsets in the joined text to page numbers."""

    def __init__(self, starts: list[int], pages: list[int | None]) -> None:
        self._starts = starts
        self._pages = pages

    def page_at(self, offset: int) -> int | None:
        position = bisect.bisect_right(self._starts, offset) - 1
        return self._pages[max(position, 0)] if self._pages else None


def join_segments(prepared: PreparedText) -> tuple[str, _PageMap]:
    parts: list[str] = []
    starts: list[int] = []
    pages: list[int | None] = []
    offset = 0
    for segment in prepared.segments:
        if parts:
            parts.append(SEGMENT_SEPARATOR)
            offset += len(SEGMENT_SEPARATOR)
        starts.append(offset)
        pages.append(segment.page)
        parts.append(segment.text)
        offset += len(segment.text)
    return "".join(parts), _PageMap(starts, pages)


def chunk_text(prepared: PreparedText, *, size: int, overlap: int) -> list[Chunk]:
    if size < 1 or overlap < 0 or overlap > size // 2:
        raise ValueError("chunk size must be positive and overlap at most half of it")
    text, page_map = join_segments(prepared)
    length = len(text)
    chunks: list[Chunk] = []
    start = _skip_whitespace(text, 0)
    while start < length:
        end = _chunk_end(text, start, size)
        content = text[start:end].rstrip()
        content_end = start + len(content)
        chunks.append(
            Chunk(
                index=len(chunks),
                text=content,
                char_start=start,
                char_end=content_end,
                page_start=page_map.page_at(start),
                page_end=page_map.page_at(content_end - 1),
            )
        )
        if end >= length:
            break
        start = _next_start(text, start, content_end, end, overlap)
    return chunks


def _skip_whitespace(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _chunk_end(text: str, start: int, size: int) -> int:
    """Exclusive end of the chunk starting at ``start``."""
    limit = start + size
    if limit >= len(text):
        return len(text)
    window = text[start:limit]
    earliest = size // 2  # do not end in the first half of the window

    paragraph = window.rfind(SEGMENT_SEPARATOR, earliest)
    if paragraph != -1:
        return start + paragraph
    sentence_ends = [m.end() for m in _SENTENCE_END.finditer(window, earliest)]
    if sentence_ends:
        return start + sentence_ends[-1]
    line = window.rfind("\n", earliest)
    if line != -1:
        return start + line
    # A space right after the window also ends a word cleanly.
    if text[limit].isspace():
        return limit
    spaces = [m.start() for m in _WHITESPACE.finditer(window, earliest)]
    if spaces:
        return start + spaces[-1]
    return limit  # one unbroken run of characters: cut hard


def _next_start(text: str, start: int, content_end: int, end: int, overlap: int) -> int:
    if overlap == 0:
        return _skip_whitespace(text, end)
    candidate = max(content_end - overlap, start + 1)
    # Do not start in the middle of a word: move to the next word start.
    if not text[candidate - 1].isspace() and not text[candidate].isspace():
        while candidate < content_end and not text[candidate].isspace():
            candidate += 1
    candidate = _skip_whitespace(text, candidate)
    if candidate >= content_end:
        # No whole word fits in the overlap: continue without overlap.
        candidate = _skip_whitespace(text, end)
    return candidate
