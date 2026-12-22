"""Text clean-up between extraction and chunking.

Conservative by design: it removes artifacts of file formats and text
extraction, never words. In order:

1. Unicode NFC normalisation (canonical composition: "e" + combining acute
   becomes "é"). Not NFKC, which would change meaning, for example "x²"
   into "x2" or "½" into "1⁄2".
2. Typographic ligatures from PDF fonts are expanded ("ﬁ" to "fi").
3. Line breaks are unified to "\\n"; other control characters, zero-width
   spaces, the byte-order mark and soft hyphens are removed. Zero-width
   joiners (meaningful in several scripts) are kept.
4. Unusual spaces (no-break, thin, ideographic, ...) become plain spaces.
5. Runs of spaces and tabs collapse to one space; spaces at line ends go.
6. Three or more line breaks collapse to a paragraph break ("\\n\\n").

Not done, because it can alter meaning: hyphenation repair across lines
("infor-\\nmation"), spelling or case changes, removing headers, footers
or page numbers.
"""

import re
import unicodedata
from dataclasses import dataclass

from app.rag.extraction import ExtractedText, TextSegment

_LIGATURES = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "st",
        "\ufb06": "st",
    }
)
# Removed outright: zero-width space, word joiner, byte-order mark, soft hyphen.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u2060\ufeff\u00ad"))
# Kept: tab and line feed; zero-width (non-)joiners are format characters
# with meaning, handled by _KEEP_FORMAT.
_KEEP_FORMAT = {"\u200c", "\u200d"}

_LINE_BREAKS = re.compile(r"\r\n|\r|[\u2028\u2029\x0b\x0c\x85]")
_HORIZONTAL_SPACE = re.compile(r"[^\S\n]+")
_TRAILING_SPACE = re.compile(r" +\n")
_LEADING_SPACE = re.compile(r"\n +")
_EXCESS_BREAKS = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Apply the clean-up rules above to one piece of text."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_LIGATURES).translate(_INVISIBLE)
    text = _LINE_BREAKS.sub("\n", text)
    text = "".join(
        ch
        for ch in text
        if ch in "\n\t" or ch in _KEEP_FORMAT or not unicodedata.category(ch).startswith("C")
    )
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = _TRAILING_SPACE.sub("\n", text)
    text = _LEADING_SPACE.sub("\n", text)
    text = _EXCESS_BREAKS.sub("\n\n", text)
    return text.strip()


def has_meaningful_text(text: str) -> bool:
    """True when the text contains at least one letter or digit."""
    return any(ch.isalnum() for ch in text)


@dataclass(frozen=True, slots=True)
class PreparedText:
    """Clean segments, in order; empty segments (blank pages) removed."""

    segments: list[TextSegment]
    page_count: int | None

    @property
    def character_count(self) -> int:
        return sum(len(segment.text) for segment in self.segments)


def prepare(extracted: ExtractedText) -> PreparedText:
    segments = []
    for segment in extracted.segments:
        clean = normalize_text(segment.text)
        if clean:
            segments.append(TextSegment(clean, segment.page))
    return PreparedText(segments, extracted.page_count)
