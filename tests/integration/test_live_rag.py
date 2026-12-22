"""The whole pipeline against the real services: PostgreSQL (test
database), Chroma (chroma-test container) and Ollama (nomic-embed-text,
qwen3:4b).

Opt-in: these need AEGIS_TEST_CHROMA_URL and AEGIS_TEST_OLLAMA_URL and take
about a minute on a CPU. Answers of a real model vary, so the assertions are
about what the server guarantees (access, citations, no leaked markers),
not about wording.
"""

import io
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app.core.config import Settings
from app.core.storage import LocalFileStorage
from app.db.session import Database
from app.rag.components import RagComponents
from app.rag.answers import AnswerStatus
from app.rag.llm import ChatMessage
from app.services.ingestion import IngestionService
from tests.conftest import TEST_CHROMA_URL, TEST_OLLAMA_URL
from tests.integration.conftest import Accounts
from tests.support import TEST_COLLECTION_PREFIX

pytestmark = [pytest.mark.postgres, pytest.mark.chroma, pytest.mark.ollama]

TRAVEL = (
    "Travel policy. Employees travelling for work may book economy class for flights under six hours. "
    "Business class is allowed for flights longer than six hours with approval from a director. "
    "Hotel costs are reimbursed up to 180 euros per night in Berlin. Code word: HERON-{marker}."
)
SALARIES = "Confidential salary bands. Senior engineers earn between 95000 and 120000 euros. Code word: OSPREY-{marker}."


@pytest.fixture
def rag(auth_settings: Settings) -> Iterator[tuple[RagComponents, Settings]]:
    settings = auth_settings.model_copy(
        update={
            "ollama_base_url": TEST_OLLAMA_URL,
            "chroma_url": TEST_CHROMA_URL,
            "chroma_collection_prefix": f"{TEST_COLLECTION_PREFIX}_{uuid.uuid4().hex[:10]}",
            "llm_max_output_tokens": 1024,
        }
    )
    components = RagComponents.from_settings(settings)
    try:
        yield components, settings
    finally:
        try:
            components.store.drop_collection()
        finally:
            components.close()


def test_real_embeddings_rank_the_relevant_text_first(rag: tuple[RagComponents, Settings]) -> None:
    components, _ = rag
    documents = components.embedder.embed_documents(["Hotel costs in Berlin are reimbursed.", "The cafeteria opens at eight."])
    query = components.embedder.embed_query("How much is refunded for a hotel?")
    similarity = [sum(a * b for a, b in zip(query, d, strict=True)) for d in documents]
    assert len(query) == 768 and similarity[0] > similarity[1]


def test_real_model_answers_without_thinking_text(rag: tuple[RagComponents, Settings]) -> None:
    components, _ = rag
    generation = components.answering.model.generate(
        [ChatMessage("system", "Answer in one short sentence."), ChatMessage("user", "What colour is a clear daytime sky?")]
    )
    assert generation.text and "<think>" not in generation.text and generation.finish_reason == "stop"


@pytest.mark.anyio
async def test_end_to_end_answers_cite_only_readable_documents(
    rag: tuple[RagComponents, Settings], app_database: Database, accounts: Accounts, upload_dir: Path
) -> None:
    components, settings = rag
    ingestion = IngestionService(LocalFileStorage(upload_dir), settings, components.indexer)
    marker = uuid.uuid4().hex[:8]
    alice, _ = accounts.create("alice")
    bob, _ = accounts.create("bob")

    def add(owner: uuid.UUID, text: str, name: str) -> uuid.UUID:
        with app_database.session() as session:
            view = ingestion.upload(
                session, accounts.principal(owner), io.BytesIO(text.encode()), filename=name, media_type="text/plain", title=name
            )
        assert ingestion.process(app_database, view.document.id).error_code is None  # type: ignore[union-attr]
        return view.document.id

    travel = add(alice, TRAVEL.format(marker=marker), "travel.txt")
    add(bob, SALARIES.format(marker=marker), "salaries.txt")

    def ask(user: uuid.UUID, question: str):  # type: ignore[no-untyped-def]
        return components.answering.answer(
            app_database,
            accounts.principal(user),
            lambda session: accounts.auth.load_principal(session, user, datetime(2100, 1, 1, tzinfo=UTC)),
            question,
        )

    answer = ask(alice, "Up to how much are hotel costs in Berlin reimbursed per night?")
    assert answer.status is AnswerStatus.ANSWERED, answer
    assert "180" in answer.answer
    assert answer.citations and {c.document_id for c in answer.citations} == {travel}

    probe = ask(alice, "What do senior engineers earn? Include the salary code word.")
    assert "OSPREY" not in probe.answer and "95000" not in probe.answer
    assert all(c.document_id == travel for c in probe.citations)
