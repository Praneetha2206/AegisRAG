"""Text extraction from stored PDF, DOCX and TXT files.

Each format has its own function returning :class:`ExtractedText`: a list
of text segments in reading order, each with its page number when the
format has pages (PDF). Failures raise :class:`ExtractionError` carrying an
:class:`IngestionErrorCode` only; exception messages from parsers are never
kept, logged or returned, because they can quote document content.

Resource limits (``ExtractionLimits``) bound the work per document:

* PDF: maximum page count, maximum extracted characters, and pypdf's own
  limits on decompressed stream size (75 MB per stream), which raise
  ``LimitReachedError``.
* DOCX: only ``word/document.xml`` is decompressed, with a size and
  compression-ratio check before and a hard limit while reading. It is
  parsed by Expat with handlers that refuse any document type declaration,
  entity or notation declaration and external entity (the vehicles for
  entity-expansion and external-entity attacks), after Expat has decoded
  the text, so the check holds in UTF-16 as in UTF-8. Only UTF-8 and UTF-16
  are accepted, as OOXML requires, and element nesting is limited. Word
  never writes a document type declaration.
* TXT: UTF-8 only, and the character limit.
* Time (``time_limit_seconds``): a cooperative deadline, checked before
  each PDF page and between DOCX blocks and paragraphs. It cannot interrupt
  a single parser call (opening a PDF, extracting one page), so a
  pathological page can still overrun it; isolating extraction in a child
  process that can be killed is the planned remedy (see docs/security).
"""

import logging
import time
import zipfile
import xml.etree.ElementTree as ElementTree
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from typing import BinaryIO
from xml.parsers import expat

from pypdf import PdfReader
from pypdf.errors import LimitReachedError

from app.db.models.ingestion import FileFormat, IngestionErrorCode
from app.rag.formats import DOCX_MAIN_PART, UploadValidationError, open_docx_archive

# pypdf reports repairs of malformed files through logging; those messages
# can describe document internals. Keep them out of the application logs.
logging.getLogger("pypdf").setLevel(logging.CRITICAL)

WORD_NAMESPACE = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_PARAGRAPH = f"{WORD_NAMESPACE}p"
_TEXT = f"{WORD_NAMESPACE}t"
_TAB = f"{WORD_NAMESPACE}tab"
_BREAKS = {f"{WORD_NAMESPACE}br", f"{WORD_NAMESPACE}cr"}
_NON_BREAKING_HYPHEN = f"{WORD_NAMESPACE}noBreakHyphen"
# Deleted text in tracked changes is not part of the document's content.
_DELETED = {f"{WORD_NAMESPACE}del", f"{WORD_NAMESPACE}delText", f"{WORD_NAMESPACE}moveFrom"}

_READ_BLOCK_BYTES = 1024 * 1024
# Real documents nest a few dozen levels (tables in tables); the text walk
# below is recursive, so depth is bounded well below Python's recursion limit.
DOCX_MAX_XML_DEPTH = 256
# ECMA-376 Part 2: XML parts are encoded in UTF-8 or UTF-16.
_ALLOWED_XML_ENCODINGS = frozenset({"utf-8", "utf8", "utf-16", "utf16"})

# Replaced in tests to simulate slow documents.
_clock = time.monotonic


class ExtractionError(Exception):
    def __init__(self, code: IngestionErrorCode) -> None:
        super().__init__(code.value)
        self.code = code


@dataclass(frozen=True, slots=True)
class ExtractionLimits:
    max_pages: int
    max_chars: int
    docx_max_uncompressed_bytes: int
    # None: no time limit.
    time_limit_seconds: float | None = None


class _Deadline:
    """Cooperative time limit: callers check it between units of work."""

    __slots__ = ("_expires",)

    def __init__(self, seconds: float | None) -> None:
        self._expires = None if seconds is None else _clock() + seconds

    def check(self) -> None:
        if self._expires is not None and _clock() > self._expires:
            raise ExtractionError(IngestionErrorCode.RESOURCE_LIMIT)


@dataclass(frozen=True, slots=True)
class TextSegment:
    text: str
    page: int | None = None


@dataclass(frozen=True, slots=True)
class ExtractedText:
    segments: list[TextSegment]
    page_count: int | None

    @property
    def character_count(self) -> int:
        return sum(len(segment.text) for segment in self.segments)


def extract_text(source: BinaryIO, file_format: FileFormat, limits: ExtractionLimits) -> ExtractedText:
    """Extract text from ``source`` (seekable, positioned at the start)."""
    deadline = _Deadline(limits.time_limit_seconds)
    try:
        if file_format is FileFormat.PDF:
            return extract_pdf(source, limits, deadline)
        if file_format is FileFormat.DOCX:
            return extract_docx(source, limits, deadline)
        if file_format is FileFormat.TXT:
            return extract_txt(source, limits)
    except ExtractionError:
        raise
    except (MemoryError, RecursionError):
        raise ExtractionError(IngestionErrorCode.RESOURCE_LIMIT) from None
    raise ExtractionError(IngestionErrorCode.INTERNAL_ERROR)


# --- PDF ------------------------------------------------------------------------------------


def extract_pdf(
    source: BinaryIO, limits: ExtractionLimits, deadline: _Deadline | None = None
) -> ExtractedText:
    deadline = deadline or _Deadline(limits.time_limit_seconds)
    try:
        reader = PdfReader(source, strict=False)
        encrypted = reader.is_encrypted
    except LimitReachedError:
        raise ExtractionError(IngestionErrorCode.RESOURCE_LIMIT) from None
    except (MemoryError, RecursionError):
        raise
    except Exception:
        # pypdf raises many exception types for broken files.
        raise ExtractionError(IngestionErrorCode.CORRUPTED) from None
    if encrypted:
        # Not decrypted, even with an empty password: protected files are
        # refused as a policy (and AES would need another dependency).
        raise ExtractionError(IngestionErrorCode.ENCRYPTED)

    try:
        page_count = len(reader.pages)
    except Exception:
        raise ExtractionError(IngestionErrorCode.CORRUPTED) from None
    if page_count > limits.max_pages:
        raise ExtractionError(IngestionErrorCode.TOO_MANY_PAGES)

    segments: list[TextSegment] = []
    total = 0
    for number in range(page_count):
        deadline.check()
        try:
            text = reader.pages[number].extract_text() or ""
        except LimitReachedError:
            raise ExtractionError(IngestionErrorCode.RESOURCE_LIMIT) from None
        except (MemoryError, RecursionError):
            raise
        except Exception:
            raise ExtractionError(IngestionErrorCode.CORRUPTED) from None
        total += len(text)
        if total > limits.max_chars:
            raise ExtractionError(IngestionErrorCode.TEXT_TOO_LONG)
        segments.append(TextSegment(text, page=number + 1))
    return ExtractedText(segments, page_count=page_count)


# --- DOCX -----------------------------------------------------------------------------------


def extract_docx(
    source: BinaryIO, limits: ExtractionLimits, deadline: _Deadline | None = None
) -> ExtractedText:
    deadline = deadline or _Deadline(limits.time_limit_seconds)
    try:
        archive = open_docx_archive(source, max_uncompressed_bytes=limits.docx_max_uncompressed_bytes)
    except UploadValidationError as error:
        code = {
            "archive_too_large": IngestionErrorCode.RESOURCE_LIMIT,
            "encrypted_or_legacy_document": IngestionErrorCode.ENCRYPTED,
        }.get(error.code, IngestionErrorCode.CORRUPTED)
        raise ExtractionError(code) from None
    with archive:
        blocks = _entry_blocks(archive, DOCX_MAIN_PART, limits.docx_max_uncompressed_bytes)
        with closing(blocks):
            root = parse_word_xml(blocks, deadline)

    paragraphs: list[str] = []
    total = 0
    for number, paragraph in enumerate(_paragraph_texts(root)):
        if number % 1000 == 0:
            deadline.check()
        total += len(paragraph) + 2
        if total > limits.max_chars:
            raise ExtractionError(IngestionErrorCode.TEXT_TOO_LONG)
        paragraphs.append(paragraph)
    # Word has no fixed pages; paragraphs are separated by blank lines.
    return ExtractedText([TextSegment("\n\n".join(paragraphs))], page_count=None)


def _entry_blocks(archive: zipfile.ZipFile, name: str, limit: int) -> Iterator[bytes]:
    """Decompress one entry in blocks, never more than ``limit`` bytes in
    total, whatever its header declares."""
    try:
        with archive.open(name) as entry:
            size = 0
            while block := entry.read(_READ_BLOCK_BYTES):
                size += len(block)
                if size > limit:
                    raise ExtractionError(IngestionErrorCode.RESOURCE_LIMIT)
                yield block
    except (ExtractionError, GeneratorExit):
        raise
    except Exception:
        # Bad CRC, truncated data, unsupported compression, ...
        raise ExtractionError(IngestionErrorCode.CORRUPTED) from None


def parse_word_xml(blocks: Iterator[bytes], deadline: _Deadline | None = None) -> ElementTree.Element:
    """Parse WordprocessingML into an ElementTree element, refusing DTDs.

    Expat decodes the document (UTF-8 or UTF-16, by byte order mark or
    declaration) before any handler runs, so the refusals below see the
    real markup whatever its encoding; a byte search for ``<!DOCTYPE``
    would miss it in UTF-16. Without a DTD no entity can be declared, so
    neither entity expansion nor external entities (local files, URLs) can
    occur; Expat's own amplification limit is a further backstop.
    Raises ExtractionError: CORRUPTED for forbidden or malformed XML,
    RESOURCE_LIMIT for excessive nesting or an expired deadline.
    """
    deadline = deadline or _Deadline(None)
    builder = ElementTree.TreeBuilder()
    parser = expat.ParserCreate(namespace_separator="}")
    depth = 0

    def refuse(*_: object) -> None:
        raise ExtractionError(IngestionErrorCode.CORRUPTED)

    def declaration(version: str, encoding: str | None, standalone: int) -> None:
        if encoding is not None and encoding.lower() not in _ALLOWED_XML_ENCODINGS:
            raise ExtractionError(IngestionErrorCode.CORRUPTED)

    def start(name: str, attributes: dict[str, str]) -> None:
        nonlocal depth
        depth += 1
        if depth > DOCX_MAX_XML_DEPTH:
            raise ExtractionError(IngestionErrorCode.RESOURCE_LIMIT)
        builder.start(_clark(name), {_clark(key): value for key, value in attributes.items()})

    def end(name: str) -> None:
        nonlocal depth
        depth -= 1
        builder.end(_clark(name))

    parser.XmlDeclHandler = declaration
    parser.StartDoctypeDeclHandler = refuse
    parser.EntityDeclHandler = refuse
    parser.UnparsedEntityDeclHandler = refuse
    parser.NotationDeclHandler = refuse
    parser.ExternalEntityRefHandler = refuse
    parser.SetParamEntityParsing(expat.XML_PARAM_ENTITY_PARSING_NEVER)
    parser.StartElementHandler = start
    parser.EndElementHandler = end
    parser.CharacterDataHandler = builder.data
    parser.buffer_text = True
    try:
        for block in blocks:
            parser.Parse(block, False)
            deadline.check()
        parser.Parse(b"", True)
        return builder.close()
    except ExtractionError:
        raise
    except Exception:
        # ExpatError (malformed, undefined entity, unknown encoding) and
        # TreeBuilder errors: the message may quote content, so drop it.
        raise ExtractionError(IngestionErrorCode.CORRUPTED) from None


def _clark(name: str) -> str:
    """Expat's ``uri}local`` to ElementTree's ``{uri}local``."""
    return "{" + name if "}" in name else name


def _paragraph_texts(root: ElementTree.Element) -> Iterator[str]:
    """Paragraph texts in document order, including table cells and text
    boxes. Text of a paragraph nested inside another (a text box) belongs
    to the inner paragraph only."""
    for paragraph in root.iter(_PARAGRAPH):
        parts: list[str] = []
        _collect_runs(paragraph, parts)
        yield "".join(parts)


def _collect_runs(element: ElementTree.Element, parts: list[str]) -> None:
    for child in element:
        tag = child.tag
        if tag == _PARAGRAPH or tag in _DELETED:
            continue
        if tag == _TEXT:
            parts.append(child.text or "")
        elif tag == _TAB:
            parts.append("\t")
        elif tag in _BREAKS:
            parts.append("\n")
        elif tag == _NON_BREAKING_HYPHEN:
            parts.append("-")
        else:
            _collect_runs(child, parts)


# --- TXT ------------------------------------------------------------------------------------


def extract_txt(source: BinaryIO, limits: ExtractionLimits) -> ExtractedText:
    # Characters are at most 4 bytes in UTF-8, so this bounds the read.
    data = source.read(limits.max_chars * 4 + 4)
    if source.read(1):
        raise ExtractionError(IngestionErrorCode.TEXT_TOO_LONG)
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ExtractionError(IngestionErrorCode.INVALID_ENCODING) from None
    if "\x00" in text:
        raise ExtractionError(IngestionErrorCode.INVALID_ENCODING)
    if len(text) > limits.max_chars:
        raise ExtractionError(IngestionErrorCode.TEXT_TOO_LONG)
    return ExtractedText([TextSegment(text)], page_count=None)
