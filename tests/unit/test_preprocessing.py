"""Text preprocessing: normalisation without changing meaning."""

import pytest

from app.rag.extraction import ExtractedText, TextSegment
from app.rag.preprocessing import has_meaningful_text, normalize_text, prepare


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Cafe\u0301", "Café"),  # NFC composition
        ("\ufb01nancial \ufb02ow e\ufb03cient", "financial flow efficient"),  # ligatures
        ("a\r\nb\rc\u2028d", "a\nb\nc\nd"),
        ("zero\u200bwidth\ufeff soft\u00adhyphen", "zerowidth softhyphen"),
        ("no\u00a0break\u2009thin\u3000wide", "no break thin wide"),
        ("many    spaces\t\tand tabs", "many spaces and tabs"),
        ("trailing   \nleading", "trailing\nleading"),
        ("para one\n\n\n\n\npara two", "para one\n\npara two"),
        ("bell\x07 escape\x1b[31m", "bell escape[31m"),
        ("  \n\n  surrounded  \n\n ", "surrounded"),
    ],
)
def test_normalize_text(raw: str, expected: str) -> None:
    assert normalize_text(raw) == expected


@pytest.mark.parametrize(
    "meaningful",
    [
        "x² + y² = r²",  # superscripts are not flattened (no NFKC)
        "½ cup",
        "Ⅳ chapter",
        "well-\nknown",  # hyphenation is not "repaired"
        "न\u094d\u200dक",  # zero-width joiner is meaningful in Indic scripts
        "می\u200cخواهم",  # zero-width non-joiner in Persian
        "Line one\nLine two",
    ],
)
def test_meaning_is_preserved(meaningful: str) -> None:
    assert normalize_text(meaningful) == meaningful


def test_prepare_drops_empty_segments_and_keeps_pages() -> None:
    extracted = ExtractedText(
        [TextSegment("Page  one", 1), TextSegment(" \n\t ", 2), TextSegment("Page three\r\n", 3)],
        page_count=3,
    )

    prepared = prepare(extracted)

    assert prepared.segments == [TextSegment("Page one", 1), TextSegment("Page three", 3)]
    assert prepared.page_count == 3 and prepared.character_count == 18


@pytest.mark.parametrize(("text", "expected"), [("", False), (" .,-–— \n", False), ("...!?", False), ("a", True), ("٣", True), ("数", True)])
def test_has_meaningful_text(text: str, expected: bool) -> None:
    assert has_meaningful_text(text) is expected
