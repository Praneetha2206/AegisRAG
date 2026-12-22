"""Text extraction: correctness, damaged and hostile files, limits."""

import io
import socket
import threading
import xml.etree.ElementTree as ElementTree
from typing import Any

import pytest

from app.db.models.ingestion import FileFormat, IngestionErrorCode
from app.rag import extraction
from app.rag.extraction import (
    DOCX_MAX_XML_DEPTH,
    ExtractionError,
    ExtractionLimits,
    extract_text,
    parse_word_xml,
)
from tests.document_factory import (
    OLE_FILE,
    WORD_NS,
    docx_document_xml,
    encrypt_pdf,
    make_docx,
    make_pdf,
)

MiB = 1024 * 1024
LIMITS = ExtractionLimits(max_pages=50, max_chars=100_000, docx_max_uncompressed_bytes=MiB)


def extract(data: bytes, file_format: FileFormat, limits: ExtractionLimits = LIMITS):
    return extract_text(io.BytesIO(data), file_format, limits)


def failure(data: bytes, file_format: FileFormat, limits: ExtractionLimits = LIMITS) -> IngestionErrorCode:
    with pytest.raises(ExtractionError) as caught:
        extract(data, file_format, limits)
    # The exception carries the code only, never parser messages.
    assert str(caught.value) == caught.value.code.value
    return caught.value.code


# --- PDF ------------------------------------------------------------------------------------------


def test_pdf_text_and_page_numbers() -> None:
    pdf = make_pdf([["Introduction", "AegisRAG (secure)."], [], ["Conclusion"]])

    result = extract(pdf, FileFormat.PDF)

    assert result.page_count == 3
    assert [(s.page, s.text.split()) for s in result.segments] == [
        (1, ["Introduction", "AegisRAG", "(secure)."]),
        (2, []),
        (3, ["Conclusion"]),
    ]


def test_encrypted_pdf_is_refused_even_with_an_empty_user_password() -> None:
    pdf = make_pdf([["Secret"]])
    assert failure(encrypt_pdf(pdf), FileFormat.PDF) is IngestionErrorCode.ENCRYPTED
    assert failure(encrypt_pdf(pdf, user_password=""), FileFormat.PDF) is IngestionErrorCode.ENCRYPTED


@pytest.mark.parametrize(
    "data",
    [
        b"%PDF-1.4\nthis is not a pdf body",
        b"%PDF-1.7\n" + bytes(range(256)) * 20,
        make_pdf([["Text"]])[:60],  # truncated
        b"%PDF-",
    ],
)
def test_corrupted_pdfs(data: bytes) -> None:
    assert failure(data, FileFormat.PDF) is IngestionErrorCode.CORRUPTED


def test_pdf_page_limit() -> None:
    pdf = make_pdf([["x"]] * 3)
    limits = ExtractionLimits(max_pages=2, max_chars=1000, docx_max_uncompressed_bytes=MiB)
    assert failure(pdf, FileFormat.PDF, limits) is IngestionErrorCode.TOO_MANY_PAGES


def test_pdf_text_limit() -> None:
    pdf = make_pdf([["word " * 100]] * 5)
    limits = ExtractionLimits(max_pages=10, max_chars=1000, docx_max_uncompressed_bytes=MiB)
    assert failure(pdf, FileFormat.PDF, limits) is IngestionErrorCode.TEXT_TOO_LONG


# --- DOCX -------------------------------------------------------------------------------------------


def test_docx_paragraphs_in_order() -> None:
    result = extract(make_docx(["First paragraph", "Second & <third>"]), FileFormat.DOCX)

    assert result.page_count is None
    assert [s.text for s in result.segments] == ["First paragraph\n\nSecond & <third>"]
    assert result.segments[0].page is None


def test_docx_runs_tabs_breaks_tables_and_text_boxes() -> None:
    w = "w:"
    body = (
        f"<{w}p><{w}r><{w}t>Hel</{w}t></{w}r><{w}r><{w}t>lo</{w}t><{w}tab/><{w}t>world</{w}t><{w}br/>"
        f"<{w}t>next line</{w}t></{w}r></{w}p>"
        f"<{w}tbl><{w}tr><{w}tc><{w}p><{w}r><{w}t>Cell A</{w}t></{w}r></{w}p></{w}tc>"
        f"<{w}tc><{w}p><{w}r><{w}t>Cell B</{w}t></{w}r></{w}p></{w}tc></{w}tr></{w}tbl>"
        # A text box: its paragraph is nested inside an outer paragraph.
        f"<{w}p><{w}r><{w}t>Outer</{w}t><{w}pict><{w}txbxContent><{w}p><{w}r><{w}t>Boxed</{w}t></{w}r></{w}p>"
        f"</{w}txbxContent></{w}pict></{w}r></{w}p>"
        # Tracked changes: deleted text is not content; inserted text is.
        f"<{w}p><{w}del><{w}r><{w}delText>removed</{w}delText></{w}r></{w}del>"
        f"<{w}ins><{w}r><{w}t>added</{w}t></{w}r></{w}ins><{w}r><{w}t>-x</{w}t><{w}noBreakHyphen/><{w}t>y</{w}t></{w}r></{w}p>"
    )
    result = extract(make_docx(document_xml=docx_document_xml([], extra_body=body)), FileFormat.DOCX)

    assert result.segments[0].text.split("\n\n") == [
        "Hello\tworld\nnext line", "Cell A", "Cell B", "Outer", "Boxed", "added-x-y",
    ]


def test_docx_entity_expansion_is_refused() -> None:
    billion_laughs = (
        '<?xml version="1.0"?><!DOCTYPE lolz [<!ENTITY lol "lol">'
        '<!ENTITY lol2 "&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;&lol;">]>'
        f'<w:document xmlns:w="{WORD_NS}"><w:body><w:p><w:r><w:t>&lol2;</w:t></w:r></w:p></w:body></w:document>'
    )
    assert failure(make_docx(document_xml=billion_laughs), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


def test_docx_external_entities_are_refused() -> None:
    xxe = (
        '<?xml version="1.0"?><!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
        f'<w:document xmlns:w="{WORD_NS}"><w:body><w:p><w:r><w:t>&x;</w:t></w:r></w:p></w:body></w:document>'
    )
    assert failure(make_docx(document_xml=xxe), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (make_docx(document_xml="<w:document><unclosed>"), IngestionErrorCode.CORRUPTED),
        (make_docx(omit_document=True), IngestionErrorCode.CORRUPTED),
        (b"PK\x03\x04garbage", IngestionErrorCode.CORRUPTED),
        (OLE_FILE, IngestionErrorCode.CORRUPTED),
        (make_docx(document_xml="<x>" + " " * (2 * MiB) + "</x>"), IngestionErrorCode.RESOURCE_LIMIT),
    ],
)
def test_damaged_and_oversized_docx(data: bytes, code: IngestionErrorCode) -> None:
    assert failure(data, FileFormat.DOCX) is code


def test_docx_text_limit() -> None:
    limits = ExtractionLimits(max_pages=1, max_chars=1000, docx_max_uncompressed_bytes=MiB)
    assert failure(make_docx(["word " * 300]), FileFormat.DOCX, limits) is IngestionErrorCode.TEXT_TOO_LONG


def test_docx_with_a_corrupted_compressed_stream() -> None:
    data = bytearray(make_docx(["A paragraph long enough to compress " * 50]))
    position = data.find(b"word/document.xml") + len("word/document.xml") + 10
    data[position : position + 20] = b"\x00" * 20  # damage the compressed data
    assert failure(bytes(data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


# --- TXT --------------------------------------------------------------------------------------------


def test_txt_utf8_with_bom() -> None:
    result = extract("\ufeffΓεια σου\nκόσμε".encode(), FileFormat.TXT)
    assert [s.text for s in result.segments] == ["Γεια σου\nκόσμε"]


@pytest.mark.parametrize("data", [b"caf\xe9", b"a\x00b"])
def test_txt_invalid_content(data: bytes) -> None:
    assert failure(data, FileFormat.TXT) is IngestionErrorCode.INVALID_ENCODING


def test_txt_limit_counts_characters() -> None:
    limits = ExtractionLimits(max_pages=1, max_chars=10, docx_max_uncompressed_bytes=MiB)
    assert extract(("é" * 10).encode(), FileFormat.TXT, limits).character_count == 10
    assert failure(("é" * 11).encode(), FileFormat.TXT, limits) is IngestionErrorCode.TEXT_TOO_LONG
    assert failure(b"x" * 100, FileFormat.TXT, limits) is IngestionErrorCode.TEXT_TOO_LONG


# --- DOCX XML hardening (encodings, DTDs, entities, structure) ----------------------------



def word_xml(body: str = "<w:p><w:r><w:t>Safe text</w:t></w:r></w:p>", *, prolog: str = "", encoding: str = "UTF-8") -> str:
    declaration = f'<?xml version="1.0" encoding="{encoding}" standalone="yes"?>' if encoding else ""
    return f'{declaration}{prolog}<w:document xmlns:w="{WORD_NS}"><w:body>{body}</w:body></w:document>'


def paragraph(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


# Encodings in which "<!DOCTYPE" is not the ASCII byte sequence, so a byte
# search for it finds nothing.
UTF16_VARIANTS = {
    "utf-16 (BOM, little endian)": lambda text: text.encode("utf-16"),
    "utf-16-le with BOM": lambda text: b"\xff\xfe" + text.encode("utf-16-le"),
    "utf-16-be with BOM": lambda text: b"\xfe\xff" + text.encode("utf-16-be"),
}

DTD_PAYLOADS = {
    "internal entity": ('<!DOCTYPE d [<!ENTITY x "INJECTED">]>', paragraph("&x;")),
    "billion laughs": (
        '<!DOCTYPE d [<!ENTITY a "aaaaaaaaaa">'
        + "".join(f'<!ENTITY {chr(98 + i)} "' + f"&{chr(97 + i)};" * 10 + '">' for i in range(8))
        + "]>",
        paragraph("&i;"),
    ),
    "external file entity": ('<!DOCTYPE d [<!ENTITY x SYSTEM "file:///etc/passwd">]>', paragraph("&x;")),
    "external parameter entity": ('<!DOCTYPE d [<!ENTITY % p SYSTEM "http://127.0.0.1:9/x.dtd"> %p;]>', paragraph("t")),
    "external DTD subset": ('<!DOCTYPE d SYSTEM "http://127.0.0.1:9/x.dtd">', paragraph("t")),
    "doctype without subset": ("<!DOCTYPE w:document>", paragraph("t")),
    "unparsed entity and notation": (
        '<!DOCTYPE d [<!NOTATION n SYSTEM "x"><!ENTITY u SYSTEM "x" NDATA n>]>', paragraph("t"),
    ),
}


@pytest.mark.parametrize("encode", UTF16_VARIANTS.values(), ids=UTF16_VARIANTS.keys())
@pytest.mark.parametrize("payload", DTD_PAYLOADS.values(), ids=DTD_PAYLOADS.keys())
def test_dtd_payloads_are_refused_in_utf16(encode: Any, payload: tuple[str, str]) -> None:
    prolog, body = payload
    data = encode(word_xml(body, prolog=prolog, encoding="UTF-16"))
    assert b"<!DOCTYPE" not in data and b"<!ENTITY" not in data  # invisible to a byte search

    assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


@pytest.mark.parametrize("payload", DTD_PAYLOADS.values(), ids=DTD_PAYLOADS.keys())
def test_dtd_payloads_are_refused_in_utf8(payload: tuple[str, str]) -> None:
    prolog, body = payload
    assert failure(make_docx(document_xml=word_xml(body, prolog=prolog)), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


def test_dtd_is_refused_without_an_xml_declaration() -> None:
    data = ('<!DOCTYPE d [<!ENTITY x "INJECTED">]>' + word_xml(paragraph("&x;"), encoding="")).encode("utf-16")
    assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


def test_entities_never_reach_the_network() -> None:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.settimeout(0.5)
    port = listener.getsockname()[1]
    connections: list[object] = []

    def accept() -> None:
        try:
            connections.append(listener.accept())
        except OSError:
            pass

    watcher = threading.Thread(target=accept)
    watcher.start()
    url = f"http://127.0.0.1:{port}/evil.dtd"
    for prolog in (f'<!DOCTYPE d SYSTEM "{url}">', f'<!DOCTYPE d [<!ENTITY % p SYSTEM "{url}"> %p;]>',
                   f'<!DOCTYPE d [<!ENTITY x SYSTEM "{url}">]>'):
        for encode in UTF16_VARIANTS.values():
            data = encode(word_xml(paragraph("&x;" if "ENTITY x" in prolog else "t"), prolog=prolog, encoding="UTF-16"))
            assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED
    watcher.join()
    listener.close()

    assert connections == []


def test_local_files_are_never_read(tmp_path: Any) -> None:
    secret = tmp_path / "secret.txt"
    secret.write_text("TOP-SECRET-CANARY")
    prolog = f'<!DOCTYPE d [<!ENTITY x SYSTEM "{secret.as_uri()}">]>'

    for data in (word_xml(paragraph("&x;"), prolog=prolog).encode(),
                 word_xml(paragraph("&x;"), prolog=prolog, encoding="UTF-16").encode("utf-16")):
        assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


@pytest.mark.parametrize("encode", UTF16_VARIANTS.values(), ids=UTF16_VARIANTS.keys())
def test_valid_utf16_documents_are_extracted(encode: Any) -> None:
    data = encode(word_xml(paragraph("Grüße aus Köln") + paragraph("第二段"), encoding="UTF-16"))

    result = extract(make_docx(document_xml=data), FileFormat.DOCX)

    assert result.segments[0].text == "Grüße aus Köln\n\n第二段"


@pytest.mark.parametrize("encoding", ["ISO-8859-1", "US-ASCII", "UTF-7", "Shift_JIS", "UTF-32", "windows-1252", "x-unknown"])
def test_only_utf8_and_utf16_are_accepted(encoding: str) -> None:
    data = word_xml(paragraph("text"), encoding=encoding).encode("ascii")
    assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


def test_utf32_bytes_are_refused() -> None:
    data = word_xml(paragraph("text"), encoding="").encode("utf-32")
    assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


@pytest.mark.parametrize(
    "data",
    [
        word_xml(paragraph("&undeclared;")).encode(),
        word_xml("<w:p><w:r><w:t>unclosed</w:r></w:p>").encode(),
        word_xml(paragraph("cut"))[:-20].encode(),
        word_xml(paragraph("text")).encode() + b"<trailing/>",
        b"",
        b"\x00\x01\x02 not xml",
        word_xml(paragraph("declared UTF-16, written UTF-8"), encoding="UTF-16").encode(),
        "<?xml version='1.0'?>".encode("utf-16") + word_xml(paragraph("x"), encoding="").encode(),  # mixed
        b"\xef\xbb\xbf" + word_xml(paragraph("bad \xff byte")).encode("latin-1"),
    ],
    ids=["undeclared entity", "mismatched tags", "truncated", "two roots", "empty", "binary",
         "declared utf-16 written utf-8", "mixed encodings", "invalid utf-8"],
)
def test_malformed_xml_is_corrupted(data: bytes) -> None:
    assert failure(make_docx(document_xml=data), FileFormat.DOCX) is IngestionErrorCode.CORRUPTED


def test_predefined_and_character_references_still_work() -> None:
    data = word_xml(paragraph("a &amp; b &lt;c&gt; &#233; &#x4E2D;")).encode()
    assert extract(make_docx(document_xml=data), FileFormat.DOCX).segments[0].text == "a & b <c> é 中"


def test_nesting_is_limited() -> None:
    def nested(depth: int) -> bytes:
        # document > body > tbl... ; 2 levels are document and body.
        inner = paragraph("deep")
        for _ in range(depth - 3):
            inner = f"<w:sdt>{inner}</w:sdt>"
        return word_xml(inner).encode()

    assert extract(make_docx(document_xml=nested(DOCX_MAX_XML_DEPTH - 3)), FileFormat.DOCX).segments[0].text == "deep"
    assert failure(make_docx(document_xml=nested(DOCX_MAX_XML_DEPTH + 50)), FileFormat.DOCX) is IngestionErrorCode.RESOURCE_LIMIT


def test_parsing_in_blocks_matches_parsing_at_once() -> None:
    text = "".join(paragraph(f"Paragraph {i} äöü 中文") for i in range(40_000))  # several MiB
    data = word_xml(text, encoding="UTF-16").encode("utf-16")
    whole = parse_word_xml(iter([data]))
    # Split at odd offsets: inside multi-byte characters and inside tags.
    blocks = [data[i : i + 7919] for i in range(0, len(data), 7919)]
    split = parse_word_xml(iter(blocks))

    assert ElementTree.tostring(whole) == ElementTree.tostring(split)
    result = extract(make_docx(document_xml=data), FileFormat.DOCX, ExtractionLimits(1, 10_000_000, 50 * MiB))
    assert result.segments[0].text.count("Paragraph") == 40_000


# --- Time limit (cooperative deadline) ----------------------------------------------------


class FakeClock:
    def __init__(self, step: float) -> None:
        self.now, self.step = 0.0, step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def test_pdf_time_limit_is_checked_between_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extraction, "_clock", FakeClock(step=1.0))  # each check: one "second"
    pdf = make_pdf([["page"]] * 20)

    slow = ExtractionLimits(max_pages=50, max_chars=100_000, docx_max_uncompressed_bytes=MiB, time_limit_seconds=5)
    assert failure(pdf, FileFormat.PDF, slow) is IngestionErrorCode.RESOURCE_LIMIT

    generous = ExtractionLimits(max_pages=50, max_chars=100_000, docx_max_uncompressed_bytes=MiB, time_limit_seconds=1000)
    assert extract(pdf, FileFormat.PDF, generous).page_count == 20


def test_docx_time_limit_is_checked_while_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = FakeClock(step=1.0)
    monkeypatch.setattr(extraction, "_clock", clock)
    # One paragraph, so only the checks between parser blocks can stop it.
    runs = "".join(f"<w:r><w:t>run {i}</w:t></w:r>" for i in range(150_000))
    data = word_xml(f"<w:p>{runs}</w:p>").encode()
    assert len(data) > 4 * MiB  # several 1 MiB blocks
    limits = ExtractionLimits(max_pages=1, max_chars=10_000_000, docx_max_uncompressed_bytes=50 * MiB, time_limit_seconds=2)

    assert failure(make_docx(document_xml=data), FileFormat.DOCX, limits) is IngestionErrorCode.RESOURCE_LIMIT
    assert clock.now <= 4  # stopped after the third block, not at the end


def test_no_time_limit_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(extraction, "_clock", FakeClock(step=10_000.0))
    assert extract(make_pdf([["x"]] * 5), FileFormat.PDF).page_count == 5
