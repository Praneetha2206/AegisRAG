"""Supported upload formats and validation of uploaded files.

An upload is accepted only when its filename extension, its declared media
type and its actual content all agree on one supported format. The content
check never trusts the client: it reads the file's signature (magic bytes)
and, for DOCX, the ZIP structure; for TXT, the whole file must be valid
UTF-8 text.

Validation is cheap and happens before the file is stored. Full parsing
(and therefore detection of corrupted or encrypted content) happens later,
during processing (``app.rag.extraction``).
"""

import codecs
import hashlib
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import BinaryIO

from app.db.models.ingestion import FileFormat

DOCX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

EXTENSIONS: dict[str, FileFormat] = {
    ".pdf": FileFormat.PDF,
    ".docx": FileFormat.DOCX,
    ".txt": FileFormat.TXT,
}
MEDIA_TYPES: dict[FileFormat, str] = {
    FileFormat.PDF: "application/pdf",
    FileFormat.DOCX: DOCX_MEDIA_TYPE,
    FileFormat.TXT: "text/plain",
}

PDF_SIGNATURE = b"%PDF-"
# The PDF header may follow some leading bytes; readers search the first 1 KiB.
PDF_HEADER_SEARCH_BYTES = 1024
ZIP_SIGNATURE = b"PK\x03\x04"
# OLE compound files: legacy .doc, and encrypted (password-protected) OOXML.
OLE_SIGNATURE = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

DOCX_REQUIRED_PARTS = ("[Content_Types].xml", "word/document.xml")
DOCX_MAIN_PART = "word/document.xml"
DOCX_MAX_ENTRIES = 5_000
# A main document compressing better than this is treated as a ZIP bomb.
DOCX_MAX_COMPRESSION_RATIO = 200
DOCX_RATIO_CHECK_MIN_BYTES = 1024 * 1024

MAX_FILENAME_LENGTH = 255
_READ_BLOCK_BYTES = 1024 * 1024


class UploadValidationError(Exception):
    """An upload was refused. ``code`` is safe to show to the client."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class UnsupportedFileTypeError(UploadValidationError):
    """The extension or the declared media type is not supported."""


class FileTooLargeError(UploadValidationError):
    pass


@dataclass(frozen=True, slots=True)
class ValidatedUpload:
    file_format: FileFormat
    filename: str  # sanitised, for display and downloads only
    size_bytes: int
    sha256: str


# --- Filenames -------------------------------------------------------------------------

_PATH_SEPARATORS = re.compile(r"[/\\]")


def sanitize_filename(raw: str | None) -> str:
    """A display-safe version of a client-supplied filename.

    Keeps only the last path component, normalises Unicode (NFC), removes
    control and format characters (including bidirectional overrides that
    can disguise an extension), trims spaces and dots, and limits the length
    while keeping the extension. The result is never used as a path.
    Returns an empty string when nothing usable remains.
    """
    if not raw:
        return ""
    name = _PATH_SEPARATORS.split(raw)[-1]
    name = unicodedata.normalize("NFC", name)
    name = "".join(ch for ch in name if not unicodedata.category(ch).startswith("C"))
    name = name.strip().strip(".").strip()
    if len(name) > MAX_FILENAME_LENGTH:
        suffix = PurePosixPath(name).suffix
        if 0 < len(suffix) <= 10:
            name = name[: MAX_FILENAME_LENGTH - len(suffix)].rstrip() + suffix
        else:
            name = name[:MAX_FILENAME_LENGTH].rstrip()
    return name


def format_for_filename(filename: str) -> FileFormat:
    suffix = PurePosixPath(filename).suffix.lower()
    file_format = EXTENSIONS.get(suffix)
    if file_format is None:
        raise UnsupportedFileTypeError(
            "unsupported_file_type", "Only PDF, DOCX and TXT files are supported."
        )
    return file_format


def check_media_type(file_format: FileFormat, declared: str | None) -> None:
    """The declared media type (parameters such as charset ignored) must
    be the one registered for the format."""
    base = (declared or "").split(";", 1)[0].strip().lower()
    if base != MEDIA_TYPES[file_format]:
        raise UnsupportedFileTypeError(
            "media_type_mismatch",
            "The file's media type does not match its extension.",
        )


# --- Content ------------------------------------------------------------------------------


def validate_upload(
    source: BinaryIO,
    *,
    filename: str | None,
    media_type: str | None,
    max_bytes: int,
    docx_max_uncompressed_bytes: int,
) -> ValidatedUpload:
    """Check an uploaded file before it is stored.

    ``source`` must be seekable; it is read once completely (for the size,
    the SHA-256 and the content checks) and left at position 0.
    """
    clean_name = sanitize_filename(filename)
    if not clean_name:
        raise UploadValidationError("missing_filename", "The upload needs a filename.")
    file_format = format_for_filename(clean_name)
    check_media_type(file_format, media_type)

    source.seek(0)
    digest = hashlib.sha256()
    head = b""
    size = 0
    text_decoder = codecs.getincrementaldecoder("utf-8-sig")() if file_format is FileFormat.TXT else None
    while block := source.read(_READ_BLOCK_BYTES):
        size += len(block)
        if size > max_bytes:
            raise FileTooLargeError("file_too_large", "The file exceeds the upload size limit.")
        digest.update(block)
        if len(head) < PDF_HEADER_SEARCH_BYTES:
            head += block[: PDF_HEADER_SEARCH_BYTES - len(head)]
        if text_decoder is not None:
            _check_text_block(text_decoder, block)
    if text_decoder is not None:
        _check_text_block(text_decoder, b"", final=True)
    if size == 0:
        raise UploadValidationError("empty_file", "The file is empty.")

    if file_format is FileFormat.PDF:
        if PDF_SIGNATURE not in head:
            raise _signature_mismatch()
    elif file_format is FileFormat.DOCX:
        if head.startswith(OLE_SIGNATURE):
            raise UploadValidationError(
                "encrypted_or_legacy_document",
                "Password-protected and legacy Word (.doc) files are not supported.",
            )
        if not head.startswith(ZIP_SIGNATURE):
            raise _signature_mismatch()
        source.seek(0)
        with open_docx_archive(source, max_uncompressed_bytes=docx_max_uncompressed_bytes):
            pass
    source.seek(0)
    return ValidatedUpload(file_format, clean_name, size, digest.hexdigest())


def _check_text_block(decoder: codecs.IncrementalDecoder, block: bytes, *, final: bool = False) -> None:
    try:
        text = decoder.decode(block, final)
    except UnicodeDecodeError:
        raise UploadValidationError(
            "invalid_text_encoding", "Text files must be UTF-8 encoded."
        ) from None
    if "\x00" in text:
        raise UploadValidationError(
            "invalid_text_encoding", "The text file contains binary data."
        )


def _signature_mismatch() -> UploadValidationError:
    return UploadValidationError(
        "signature_mismatch", "The file's content does not match its type."
    )


# --- DOCX archives --------------------------------------------------------------------------


class DocxArchiveError(UploadValidationError):
    pass


def open_docx_archive(source: BinaryIO, *, max_uncompressed_bytes: int) -> zipfile.ZipFile:
    """Open a DOCX file as a ZIP archive after structural and size checks.

    Only the main document part is ever decompressed, so the checks concern
    that part: present, not encrypted, within the size limit and not
    suspiciously compressible. Refuses archives with too many entries.
    """
    try:
        archive = zipfile.ZipFile(source)
    except (zipfile.BadZipFile, zipfile.LargeZipFile, ValueError, OSError, EOFError):
        raise DocxArchiveError("invalid_docx", "The file is not a valid DOCX document.") from None
    try:
        entries = archive.infolist()
        if len(entries) > DOCX_MAX_ENTRIES:
            raise DocxArchiveError("invalid_docx", "The DOCX archive has too many entries.")
        names = {entry.filename for entry in entries}
        if not all(part in names for part in DOCX_REQUIRED_PARTS):
            raise DocxArchiveError("invalid_docx", "The file is not a valid DOCX document.")
        main = archive.getinfo(DOCX_MAIN_PART)
        if main.flag_bits & 0x1:
            raise DocxArchiveError(
                "encrypted_or_legacy_document", "Password-protected documents are not supported."
            )
        if main.file_size > max_uncompressed_bytes or (
            main.file_size > DOCX_RATIO_CHECK_MIN_BYTES
            and main.file_size > DOCX_MAX_COMPRESSION_RATIO * max(main.compress_size, 1)
        ):
            raise DocxArchiveError(
                "archive_too_large", "The DOCX document is too large when decompressed."
            )
    except BaseException:
        archive.close()
        raise
    return archive
