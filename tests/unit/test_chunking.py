"""Chunking: boundaries, overlap, ordering, pages, deterministic IDs."""

import random
import uuid

import pytest

from app.rag.chunking import Chunk, chunk_id, chunk_text, join_segments
from app.rag.extraction import TextSegment
from app.rag.preprocessing import PreparedText


def prepared(*texts: str, pages: bool = False) -> PreparedText:
    segments = [TextSegment(t, i + 1 if pages else None) for i, t in enumerate(texts)]
    return PreparedText(segments, len(texts) if pages else None)


def check_invariants(source: PreparedText, chunks: list[Chunk], size: int, overlap: int) -> None:
    text, _ = join_segments(source)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert 0 < len(chunk.text) <= size
        assert chunk.text == text[chunk.char_start : chunk.char_end]
        assert not chunk.text[0].isspace() and not chunk.text[-1].isspace()
    for previous, current in zip(chunks, chunks[1:]):
        assert current.char_start > previous.char_start  # always moves forward
        assert previous.char_end - current.char_start <= overlap  # bounded overlap
    # Nothing is lost: every non-space character lies in some chunk.
    covered = [False] * len(text)
    for chunk in chunks:
        covered[chunk.char_start : chunk.char_end] = [True] * (chunk.char_end - chunk.char_start)
    assert all(covered[i] for i, ch in enumerate(text) if not ch.isspace())


def test_short_text_is_one_chunk() -> None:
    [chunk] = chunk_text(prepared("Just one sentence."), size=100, overlap=10)
    assert (chunk.index, chunk.text, chunk.char_start, chunk.char_end) == (0, "Just one sentence.", 0, 18)


def test_prefers_paragraph_then_sentence_then_word_boundaries() -> None:
    paragraphs = prepared("A" * 60 + "\n\n" + "B" * 60)
    assert [c.text for c in chunk_text(paragraphs, size=100, overlap=0)] == ["A" * 60, "B" * 60]

    sentences = prepared("The first sentence is right here. Second sentence follows it closely.")
    first = chunk_text(sentences, size=50, overlap=0)[0]
    assert first.text == "The first sentence is right here."

    # A sentence end in the first half of the window is not used, so chunks
    # are not needlessly small: the chunk ends at a later word instead.
    early = prepared("Short one. Then a much longer sentence continues well past the limit.")
    first = chunk_text(early, size=50, overlap=0)[0]
    assert first.text != "Short one." and len(first.text) >= 25

    words = prepared("alpha beta gamma delta epsilon zeta eta theta iota kappa")
    assert all(not c.text.endswith(("alph", "bet")) for c in chunk_text(words, size=20, overlap=0))


def test_a_word_longer_than_the_chunk_is_cut() -> None:
    chunks = chunk_text(prepared("x" * 250), size=100, overlap=0)
    assert [len(c.text) for c in chunks] == [100, 100, 50]


def test_overlap_repeats_whole_words() -> None:
    text = " ".join(f"word{i:03d}" for i in range(60))
    chunks = chunk_text(prepared(text), size=100, overlap=30)

    check_invariants(prepared(text), chunks, 100, 30)
    for previous, current in zip(chunks, chunks[1:]):
        shared = text[current.char_start : previous.char_end]
        assert shared and previous.text.endswith(shared)
        assert current.char_start == 0 or text[current.char_start - 1] == " "  # starts at a word


def test_no_overlap() -> None:
    text = " ".join(["token"] * 100)
    chunks = chunk_text(prepared(text), size=60, overlap=0)
    for previous, current in zip(chunks, chunks[1:]):
        assert current.char_start >= previous.char_end


def test_pages_are_tracked_across_segments() -> None:
    source = prepared("one " * 30, "two " * 30, "three " * 30, pages=True)
    source = PreparedText([TextSegment(s.text.strip(), s.page) for s in source.segments], 3)

    chunks = chunk_text(source, size=150, overlap=20)

    assert chunks[0].page_start == 1
    assert chunks[-1].page_end == 3
    for chunk in chunks:
        assert chunk.page_start is not None and chunk.page_end is not None
        assert chunk.page_start <= chunk.page_end
        words = set(chunk.text.split())
        expected = {p for p, w in ((1, "one"), (2, "two"), (3, "three")) if w in words}
        assert set(range(chunk.page_start, chunk.page_end + 1)) == expected


def test_formats_without_pages_have_none() -> None:
    assert all(c.page_start is None and c.page_end is None for c in chunk_text(prepared("text " * 100), size=100, overlap=10))


def test_empty_input_gives_no_chunks() -> None:
    assert chunk_text(PreparedText([], None), size=100, overlap=10) == []


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, -1), (100, 51)])
def test_invalid_parameters(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_text(prepared("text"), size=size, overlap=overlap)


def test_chunk_ids_are_deterministic_and_document_specific() -> None:
    chunks = chunk_text(prepared("some text " * 50), size=100, overlap=20)
    again = chunk_text(prepared("some text " * 50), size=100, overlap=20)
    document, other = uuid.uuid4(), uuid.uuid4()

    ids = [chunk_id(document, c) for c in chunks]
    assert ids == [chunk_id(document, c) for c in again]
    assert len(set(ids)) == len(ids)
    assert not set(ids) & {chunk_id(other, c) for c in chunks}


@pytest.mark.parametrize("seed", range(300))
def test_invariants_hold_for_random_documents(seed: int) -> None:
    rng = random.Random(seed)
    words = ["a", "lorem", "ipsum.", "dolor", "sit?", "amet!", "x" * 40, "ünïcode", "数据", "\n", "\n\n"]
    segments = [
        " ".join(rng.choice(words) for _ in range(rng.randint(1, 120))).strip() or "z"
        for _ in range(rng.randint(1, 5))
    ]
    source = prepared(*segments, pages=rng.random() < 0.5)
    size = rng.randint(20, 300)
    overlap = rng.randint(0, size // 2)

    check_invariants(source, chunk_text(source, size=size, overlap=overlap), size, overlap)
