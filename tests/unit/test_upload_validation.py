"""Upload validation: filenames, extensions, media types, signatures, sizes."""

import hashlib
import io
import zipfile

import pytest

from app.db.models.ingestion import FileFormat
from app.rag.formats import (
    FileTooLargeError,
    UnsupportedFileTypeError,
    UploadValidationError,
    sanitize_filename,
    validate_upload,
)
from tests.document_factory import DOCX_MEDIA_TYPE, OLE_FILE, make_docx, make_pdf

MiB = 1024 * 1024
PDF = make_pdf([["Quarterly report"]])
DOCX = make_docx(["Meeting notes"])
TYPES = {"pdf": "application/pdf", "docx": DOCX_MEDIA_TYPE, "txt": "text/plain"}


def validate(data: bytes, filename: str | None, media_type: str | None = None, *, max_bytes: int = MiB, docx_limit: int = MiB):
    if media_type is None and filename and "." in filename:
        media_type = TYPES.get(filename.rsplit(".", 1)[1].lower())
    return validate_upload(
        io.BytesIO(data), filename=filename, media_type=media_type,
        max_bytes=max_bytes, docx_max_uncompressed_bytes=docx_limit,
    )


def code_of(data: bytes, filename: str | None, media_type: str | None = None, **kwargs: int) -> str:
    with pytest.raises(UploadValidationError) as caught:
        validate(data, filename, media_type, **kwargs)
    return caught.value.code


# --- Filenames ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("report.pdf", "report.pdf"),
        ("../../etc/passwd.txt", "passwd.txt"),
        ("..\\..\\Windows\\system.ini.txt", "system.ini.txt"),
        ("/var/data/notes.txt", "notes.txt"),
        ("C:\\Users\\x\\cv.docx", "cv.docx"),
        ("  spaced name.txt  ", "spaced name.txt"),
        ("evil\u202etxt.exe", "eviltxt.exe"),  # right-to-left override removed
        ("line\nbreak\r\x00.txt", "linebreak.txt"),
        ("Cafe\u0301.txt", "Café.txt"),  # NFC
        ("..", ""),
        ("", ""),
        (None, ""),
    ],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_long_filenames_keep_their_extension() -> None:
    name = sanitize_filename("a" * 400 + ".docx")
    assert len(name) == 255 and name.endswith(".docx")


def test_traversal_filename_is_accepted_but_only_as_a_display_name() -> None:
    validated = validate(b"hello", "../../../../tmp/evil.txt")
    assert validated.filename == "evil.txt"


# --- Types ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "filename", "file_format"),
    [(PDF, "a.pdf", FileFormat.PDF), (PDF, "A.PDF", FileFormat.PDF), (DOCX, "b.docx", FileFormat.DOCX), (b"hi", "c.txt", FileFormat.TXT)],
)
def test_valid_uploads(data: bytes, filename: str, file_format: FileFormat) -> None:
    source = io.BytesIO(data)
    validated = validate_upload(
        source, filename=filename, media_type=TYPES[file_format.value],
        max_bytes=MiB, docx_max_uncompressed_bytes=MiB,
    )
    assert validated.file_format is file_format
    assert validated.size_bytes == len(data)
    assert validated.sha256 == hashlib.sha256(data).hexdigest()
    assert source.tell() == 0  # ready to be stored


@pytest.mark.parametrize("filename", ["virus.exe", "page.html", "x.pdf.exe", "noextension", "archive.zip", "old.doc", "script.txt.js"])
def test_unsupported_extensions(filename: str) -> None:
    with pytest.raises(UnsupportedFileTypeError) as caught:
        validate(PDF, filename, "application/pdf")
    assert caught.value.code == "unsupported_file_type"


@pytest.mark.parametrize(
    ("filename", "media_type"),
    [
        ("a.pdf", "text/plain"),
        ("a.pdf", "application/octet-stream"),
        ("a.docx", "application/zip"),
        ("a.txt", "text/html"),
        ("a.txt", ""),
    ],
)
def test_media_type_must_match_the_extension(filename: str, media_type: str) -> None:
    with pytest.raises(UnsupportedFileTypeError) as caught:
        validate(b"%PDF-1.4 x", filename, media_type)
    assert caught.value.code == "media_type_mismatch"


def test_media_type_parameters_and_case_are_ignored() -> None:
    assert validate(b"hello", "a.txt", "Text/Plain; charset=utf-8").file_format is FileFormat.TXT


def test_missing_filename() -> None:
    assert code_of(b"x", None, "text/plain") == "missing_filename"
    assert code_of(b"x", "/", "text/plain") == "missing_filename"


# --- Signatures and structure ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "filename"),
    [
        (b"plain text pretending", "fake.pdf"),
        (b"MZ\x90\x00 executable", "fake.pdf"),
        (b"%PDF-1.4 but a docx name", "fake.docx"),
        (PDF, "fake.docx"),
        (b"<html><script>", "fake.docx"),
    ],
)
def test_content_must_match_the_claimed_type(data: bytes, filename: str) -> None:
    assert code_of(data, filename) == "signature_mismatch"


def test_pdf_header_may_follow_leading_bytes() -> None:
    assert validate(b"\n\n" + PDF, "a.pdf").file_format is FileFormat.PDF


def test_encrypted_or_legacy_word_files() -> None:
    assert code_of(OLE_FILE, "protected.docx") == "encrypted_or_legacy_document"


@pytest.mark.parametrize(
    "data",
    [
        make_docx(omit_document=True),
        b"PK\x03\x04 not really a zip",
        # A valid ZIP that is not a Word document.
        (lambda b: (zipfile.ZipFile(b, "w").writestr("x.txt", "x"), b.getvalue())[1])(io.BytesIO()),
    ],
)
def test_invalid_docx(data: bytes) -> None:
    assert code_of(data, "bad.docx") == "invalid_docx"


def test_docx_decompression_bomb_is_refused_before_storage() -> None:
    bomb = make_docx(document_xml="<w:document>" + " " * (3 * MiB) + "</w:document>")
    assert len(bomb) < 50_000
    assert code_of(bomb, "bomb.docx", docx_limit=2 * MiB) == "archive_too_large"


def test_highly_compressible_docx_is_refused() -> None:
    # Within the absolute limit, but compressed more than 200:1.
    bomb = make_docx(document_xml="<w:document>" + "a" * (5 * MiB) + "</w:document>")
    assert code_of(bomb, "ratio.docx", docx_limit=50 * MiB) == "archive_too_large"


# --- Text files ----------------------------------------------------------------------------------


@pytest.mark.parametrize("data", [b"\xff\xfeh\x00i\x00", b"caf\xe9", b"\xc3"])
def test_text_must_be_utf8(data: bytes) -> None:
    assert code_of(data, "a.txt") == "invalid_text_encoding"


def test_text_must_not_contain_binary_data() -> None:
    assert code_of(b"abc\x00def", "a.txt") == "invalid_text_encoding"


def test_utf8_with_byte_order_mark_and_multibyte_split_across_blocks() -> None:
    # A 4-byte character straddling the 1 MiB read-block boundary.
    data = "\ufeff".encode() + b"a" * (MiB - 5) + "😀 ok".encode()
    assert validate(data, "a.txt", max_bytes=2 * MiB).size_bytes == len(data)


# --- Size -----------------------------------------------------------------------------------------


def test_empty_files() -> None:
    assert code_of(b"", "a.txt") == "empty_file"


def test_size_limit_is_exact() -> None:
    assert validate(b"x" * 100, "a.txt", max_bytes=100).size_bytes == 100
    with pytest.raises(FileTooLargeError) as caught:
        validate(b"x" * 101, "a.txt", max_bytes=100)
    assert caught.value.code == "file_too_large"
