"""PostgreSQL integration tests for document upload, processing and access.

Uploads go through the real API into a per-test storage directory; the
background processing task runs within the test request (HTTPX's ASGI
transport waits for it), so a response is followed by a processed document.
"""

import os
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.storage import StorageError
from app.db.models import Document, DocumentChunk, DocumentSource
from app.db.session import Database
from app.main import create_app
from tests.document_factory import DOCX_MEDIA_TYPE, OLE_FILE, encrypt_pdf, make_docx, make_pdf
from tests.integration.conftest import Accounts
from tests.support import client_for, running

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

API = "/api/v1/documents"
Headers = dict[str, str]
PDF_TYPE, TXT_TYPE = "application/pdf", "text/plain"


async def upload(
    client: httpx.AsyncClient, headers: Headers, data: bytes, filename: str = "notes.txt",
    media_type: str = TXT_TYPE, **fields: str,
) -> httpx.Response:
    return await client.post(f"{API}/upload", headers=headers, files={"file": (filename, data, media_type)}, data=fields)


def code(response: httpx.Response) -> str:
    return response.json()["error"]["code"]


def age_files(app: FastAPI, *, hours: float) -> None:
    """Set every stored file's modification time ``hours`` into the past."""
    past = time.time() - hours * 3600
    for path in stored_files(app):
        os.utime(path, (past, past))


def stored_files(app: FastAPI) -> list[Path]:
    root: Path = app.state.ingestion.storage.root
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


def counts(database: Database) -> tuple[int, int, int]:
    with database.session() as session:
        return tuple(  # type: ignore[return-value]
            session.scalar(select(func.count()).select_from(model)) for model in (Document, DocumentSource, DocumentChunk)
        )


@pytest.fixture
def alice(accounts: Accounts) -> tuple[uuid.UUID, Headers]:
    return accounts.create("alice")


@pytest.fixture
def bob(accounts: Accounts) -> tuple[uuid.UUID, Headers]:
    return accounts.create("bob")


# --- Upload and processing per format ---------------------------------------------------------


async def test_txt_upload_is_processed_into_chunks(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, alice: tuple[uuid.UUID, Headers]
) -> None:
    text = "AegisRAG ingestion. " * 200

    response = await upload(auth_client, alice[1], text.encode(), "handbook.txt")

    assert response.status_code == 202
    accepted = response.json()
    assert accepted["owner_id"] == str(alice[0]) and accepted["title"] == "handbook"
    assert accepted["ingestion"]["status"] == "pending"
    assert accepted["ingestion"]["original_filename"] == "handbook.txt"
    document = (await auth_client.get(f"{API}/{accepted['id']}", headers=alice[1])).json()
    ingestion = document["ingestion"]
    assert ingestion["status"] == "ready" and ingestion["attempts"] == 1
    assert ingestion["indexed_at"] is None  # no vector store configured: text only
    assert ingestion["file_format"] == "txt" and ingestion["media_type"] == TXT_TYPE
    assert ingestion["size_bytes"] == len(text.encode()) and ingestion["page_count"] is None
    assert ingestion["chunk_count"] > 1 and ingestion["error_code"] is None
    chunks = (await auth_client.get(f"{API}/{accepted['id']}/chunks?limit=200", headers=alice[1])).json()
    assert chunks["total"] == ingestion["chunk_count"] == len(chunks["items"])
    assert [c["chunk_index"] for c in chunks["items"]] == list(range(chunks["total"]))
    assert all(len(c["text"]) <= 1000 for c in chunks["items"])
    assert "storage_key" not in str(document) and str(stored_files(auth_app)[0].name) not in str(document)


async def test_pdf_upload_keeps_page_numbers(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]
) -> None:
    pdf = make_pdf([["Chapter one text."], ["Chapter two text."], ["Chapter three text."]])

    response = await upload(auth_client, alice[1], pdf, "book.pdf", PDF_TYPE, title="The Book")

    document_id = response.json()["id"]
    document = (await auth_client.get(f"{API}/{document_id}", headers=alice[1])).json()
    assert document["title"] == "The Book"
    assert document["ingestion"]["status"] == "ready" and document["ingestion"]["page_count"] == 3
    [chunk] = (await auth_client.get(f"{API}/{document_id}/chunks", headers=alice[1])).json()["items"]
    assert (chunk["page_start"], chunk["page_end"]) == (1, 3)
    assert "Chapter two text." in chunk["text"]


async def test_docx_upload(auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]) -> None:
    response = await upload(auth_client, alice[1], make_docx(["Policy", "Section one."]), "policy.docx", DOCX_MEDIA_TYPE)

    document = (await auth_client.get(f"{API}/{response.json()['id']}", headers=alice[1])).json()
    assert document["ingestion"]["status"] == "ready"
    chunks = (await auth_client.get(f"{API}/{document['id']}/chunks", headers=alice[1])).json()
    assert chunks["items"][0]["text"] == "Policy\n\nSection one."


async def test_listing_includes_ingestion_state(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]
) -> None:
    await auth_client.post(API, headers=alice[1], json={"title": "Metadata only"})
    await upload(auth_client, alice[1], b"uploaded text", "a.txt")

    items = (await auth_client.get(API, headers=alice[1])).json()["items"]

    assert sorted((i["title"], i["ingestion"] and i["ingestion"]["status"]) for i in items) == [
        ("Metadata only", None), ("a", "ready"),
    ]


# --- Rejected uploads ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "filename", "media_type", "status", "expected"),
    [
        (b"MZ executable", "tool.exe", "application/octet-stream", 415, "unsupported_file_type"),
        (b"hello", "notes.txt", "application/pdf", 415, "media_type_mismatch"),
        (b"hello", "notes.pdf", PDF_TYPE, 422, "signature_mismatch"),
        (b"%PDF-1.4 fake", "notes.docx", DOCX_MEDIA_TYPE, 422, "signature_mismatch"),
        (OLE_FILE, "locked.docx", DOCX_MEDIA_TYPE, 422, "encrypted_or_legacy_document"),
        (make_docx(omit_document=True), "broken.docx", DOCX_MEDIA_TYPE, 422, "invalid_docx"),
        (b"", "empty.txt", TXT_TYPE, 422, "empty_file"),
        (b"caf\xe9", "latin1.txt", TXT_TYPE, 422, "invalid_text_encoding"),
    ],
)
async def test_invalid_uploads_are_refused_and_store_nothing(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database, alice: tuple[uuid.UUID, Headers],
    data: bytes, filename: str, media_type: str, status: int, expected: str,
) -> None:
    response = await upload(auth_client, alice[1], data, filename, media_type)

    assert (response.status_code, code(response)) == (status, expected)
    assert counts(app_database) == (0, 0, 0)
    assert stored_files(auth_app) == []


async def test_form_problems(auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]) -> None:
    no_file = await auth_client.post(f"{API}/upload", headers=alice[1], data={"title": "x"})
    as_text = await auth_client.post(f"{API}/upload", headers=alice[1], data={"file": "not a file"})
    two_files = await auth_client.post(
        f"{API}/upload", headers=alice[1],
        files=[("file", ("a.txt", b"a", TXT_TYPE)), ("file", ("b.txt", b"b", TXT_TYPE))],
    )
    extra_field = await auth_client.post(
        f"{API}/upload", headers=alice[1], files={"file": ("a.txt", b"a", TXT_TYPE)}, data={"title": "t", "owner_id": "x"},
    )
    blank_title = await upload(auth_client, alice[1], b"a", "a.txt", title="   ")
    not_form = await auth_client.post(f"{API}/upload", headers=alice[1], json={"file": "x"})

    assert (no_file.status_code, code(no_file)) == (422, "file_required")
    assert as_text.status_code == 422
    assert two_files.status_code == 400 and extra_field.status_code == 400
    assert (blank_title.status_code, code(blank_title)) == (422, "invalid_title")
    assert not_form.status_code in (400, 422)


async def test_client_cannot_choose_owner_or_permissions(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers]
) -> None:
    response = await auth_client.post(
        f"{API}/upload", headers=alice[1],
        files={"file": ("a.txt", b"mine", TXT_TYPE), "owner_id": (None, str(bob[0]).encode())},
    )
    assert (response.status_code, code(response)) == (422, "unexpected_field")

    created = await upload(auth_client, alice[1], b"mine", "a.txt")
    assert created.json()["owner_id"] == str(alice[0])
    assert (await auth_client.get(f"{API}/{created.json()['id']}", headers=bob[1])).status_code == 404


async def test_oversized_uploads_are_refused_before_reading(
    auth_settings: Settings, app_database: Database, accounts: Accounts,
) -> None:
    app = create_app(auth_settings.model_copy(update={"max_upload_bytes": 2048}))
    reached_service: list[int] = []
    real_upload = app.state.ingestion.upload

    def counting(*args: Any, **kwargs: Any) -> Any:
        reached_service.append(1)
        return real_upload(*args, **kwargs)

    app.state.ingestion.upload = counting
    async with running(app), client_for(app) as client:
        _, headers = accounts.create("carol")  # same signing key as this app
        too_big = await upload(client, headers, b"x" * 200_000)
        assert reached_service == []  # refused from the header, body never parsed
        just_over = await upload(client, headers, b"x" * 2049)  # passes the header check
        at_limit = await upload(client, headers, b"y" * 2048)

        request = client.build_request("POST", f"{API}/upload", headers=headers, files={"file": ("a.txt", b"x", TXT_TYPE)})
        del request.headers["content-length"]
        no_length = await client.send(request)

    assert (too_big.status_code, code(too_big)) == (413, "file_too_large")
    assert (just_over.status_code, code(just_over)) == (413, "file_too_large")
    assert at_limit.status_code == 202
    # Without a declared length the body is counted instead (see below).
    assert no_length.status_code == 202
    assert len(stored_files(app)) == 2  # the upload at the limit and the small one


# --- Request bodies without Content-Length (chunked) -----------------------------------------


BOUNDARY = "aegisrag-test-boundary"
STREAM_BLOCK = 16 * 1024


def multipart_head(filename: str = "stream.txt", media_type: str = TXT_TYPE) -> bytes:
    return (
        f"--{BOUNDARY}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {media_type}\r\n\r\n"
    ).encode()


MULTIPART_TAIL = f"\r\n--{BOUNDARY}--\r\n".encode()


class StreamedBody:
    """An async request body with no declared length; counts blocks pulled."""

    def __init__(self, data_blocks: int, block: bytes = b"z" * STREAM_BLOCK) -> None:
        self.data_blocks, self.block, self.pulled = data_blocks, block, 0

    async def __aiter__(self) -> Any:
        yield multipart_head()
        for _ in range(self.data_blocks):
            self.pulled += 1
            yield self.block
        yield MULTIPART_TAIL


def streamed_headers(headers: Headers) -> Headers:
    return {**headers, "Content-Type": f"multipart/form-data; boundary={BOUNDARY}"}


@pytest.fixture
def small_limit_app(auth_settings: Settings, app_database: Database) -> FastAPI:
    # 64 KiB file limit; the body limit adds 64 KiB of multipart overhead.
    return create_app(auth_settings.model_copy(update={"max_upload_bytes": 64 * 1024}))


async def test_chunked_upload_within_the_limit_is_accepted(
    small_limit_app: FastAPI, accounts: Accounts
) -> None:
    body = StreamedBody(data_blocks=3)
    async with running(small_limit_app), client_for(small_limit_app) as client:
        _, headers = accounts.create("erin")
        response = await client.post(f"{API}/upload", headers=streamed_headers(headers), content=body)
        assert "content-length" not in response.request.headers
        assert response.request.headers["transfer-encoding"] == "chunked"
        document = (await client.get(f"{API}/{response.json()['id']}", headers=headers)).json()

    assert response.status_code == 202
    assert document["ingestion"]["size_bytes"] == 3 * STREAM_BLOCK
    assert document["ingestion"]["status"] == "ready"


async def test_chunked_upload_over_the_limit_stops_at_the_limit(
    small_limit_app: FastAPI, app_database: Database, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    import starlette.formparsers

    spooled: list[Any] = []
    real_spooled = starlette.formparsers.SpooledTemporaryFile

    def recording(*args: Any, **kwargs: Any) -> Any:
        spooled.append(real_spooled(*args, **kwargs))
        return spooled[-1]

    monkeypatch.setattr(starlette.formparsers, "SpooledTemporaryFile", recording)
    body = StreamedBody(data_blocks=10_000)  # 160 MiB offered
    async with running(small_limit_app), client_for(small_limit_app) as client:
        _, headers = accounts.create("frank")
        response = await client.post(f"{API}/upload", headers=streamed_headers(headers), content=body)

    assert (response.status_code, code(response)) == (413, "file_too_large")
    body_limit = 64 * 1024 + 64 * 1024
    assert body.pulled * STREAM_BLOCK <= body_limit + STREAM_BLOCK  # never read past the limit
    assert spooled and all(file.closed for file in spooled)  # Starlette's temporary files removed
    assert counts(app_database) == (0, 0, 0)
    assert stored_files(small_limit_app) == []


async def test_body_is_counted_even_when_content_length_understates_it(
    small_limit_app: FastAPI, app_database: Database, accounts: Accounts
) -> None:
    body = StreamedBody(data_blocks=100)
    async with running(small_limit_app), client_for(small_limit_app) as client:
        _, headers = accounts.create("grace")
        # A client that lies: declares a small length, sends a large body.
        response = await client.post(
            f"{API}/upload", headers={**streamed_headers(headers), "Content-Length": "500"}, content=body
        )

    assert (response.status_code, code(response)) == (413, "file_too_large")
    assert body.pulled * STREAM_BLOCK <= 64 * 1024 + 64 * 1024 + STREAM_BLOCK  # cut off by the counter
    assert counts(app_database) == (0, 0, 0)


async def test_declared_oversized_body_is_refused_without_reading_it(
    small_limit_app: FastAPI, accounts: Accounts
) -> None:
    body = StreamedBody(data_blocks=100)
    declared = len(multipart_head()) + 100 * STREAM_BLOCK + len(MULTIPART_TAIL)
    async with running(small_limit_app), client_for(small_limit_app) as client:
        _, headers = accounts.create("heidi")
        response = await client.post(
            f"{API}/upload", headers={**streamed_headers(headers), "Content-Length": str(declared)}, content=body
        )

    assert (response.status_code, code(response)) == (413, "file_too_large")
    assert body.pulled == 0  # refused from the header alone


@pytest.mark.parametrize("declared", ["abc", "-1", "1e3", ""])
async def test_invalid_content_length(auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], declared: str) -> None:
    response = await auth_client.post(
        f"{API}/upload", headers={**streamed_headers(alice[1]), "Content-Length": declared},
        content=multipart_head() + b"x" + MULTIPART_TAIL,
    )
    assert (response.status_code, code(response)) == (400, "invalid_content_length")


async def test_upload_needs_authentication_and_permission(
    auth_client: httpx.AsyncClient, accounts: Accounts, app_database: Database
) -> None:
    accounts.role("viewer", "roles:read")
    _, viewer = accounts.create("viewer", "viewer")

    anonymous = await upload(auth_client, {}, b"text")
    forbidden = await upload(auth_client, viewer, b"text")

    assert anonymous.status_code == 401 and forbidden.status_code == 403
    assert counts(app_database) == (0, 0, 0)


# --- Filenames and storage paths -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("filename", "shown"),
    [
        ("../../../../etc/cron.d/evil.txt", "evil.txt"),
        ("..\\..\\Windows\\System32\\evil.txt", "evil.txt"),
        ("/absolute/path/evil.txt", "evil.txt"),
        ("evil\u202egnp.txt", "evilgnp.txt"),
    ],
)
async def test_path_traversal_filenames_never_reach_the_filesystem(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, alice: tuple[uuid.UUID, Headers],
    tmp_path: Path, filename: str, shown: str,
) -> None:
    response = await upload(auth_client, alice[1], b"payload", filename)

    assert response.json()["ingestion"]["original_filename"] == shown
    [stored] = stored_files(auth_app)
    root = auth_app.state.ingestion.storage.root
    assert stored.parent.parent == root and len(stored.name) == 32
    every_file = [p for p in tmp_path.rglob("*") if p.is_file()]
    assert every_file == [stored]  # nothing written anywhere else


async def test_download_returns_the_exact_file_as_an_attachment(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]
) -> None:
    pdf = make_pdf([["Download me"]])
    document_id = (await upload(auth_client, alice[1], pdf, "Résumé final.pdf", PDF_TYPE)).json()["id"]

    response = await auth_client.get(f"{API}/{document_id}/content", headers=alice[1])

    assert response.status_code == 200 and response.content == pdf
    assert response.headers["content-type"] == PDF_TYPE
    assert response.headers["content-length"] == str(len(pdf))
    disposition = response.headers["content-disposition"]
    assert disposition == "attachment; filename=\"R_sum_ final.pdf\"; filename*=UTF-8''R%C3%A9sum%C3%A9%20final.pdf"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "sandbox" in response.headers["content-security-policy"]
    assert response.headers["cache-control"] == "private, no-store"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ('say "hi".txt', 'attachment; filename="say _hi_.txt"; filename*=UTF-8\'\'say%20%22hi%22.txt'),
        ("back\\slash.txt", 'attachment; filename="back_slash.txt"; filename*=UTF-8\'\'back%5Cslash.txt'),
        ("a;b=c.txt", 'attachment; filename="a;b=c.txt"; filename*=UTF-8\'\'a%3Bb%3Dc.txt'),
    ],
)
def test_content_disposition_cannot_be_broken_by_filenames(filename: str, expected: str) -> None:
    from app.api.v1.endpoints.documents import _content_disposition

    assert _content_disposition(filename) == expected


async def test_metadata_only_documents_have_no_file(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers]
) -> None:
    document_id = (await auth_client.post(API, headers=alice[1], json={"title": "No file"})).json()["id"]

    for path in ("content", "chunks"):
        response = await auth_client.get(f"{API}/{document_id}/{path}", headers=alice[1])
        assert (response.status_code, code(response)) == (404, "document_file_not_found")
    retry = await auth_client.post(f"{API}/{document_id}/processing", headers=alice[1])
    assert (retry.status_code, code(retry)) == (404, "document_file_not_found")


# --- Duplicates --------------------------------------------------------------------------------------


async def test_duplicate_uploads_per_owner(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers]
) -> None:
    first = await upload(auth_client, alice[1], b"identical content", "one.txt")
    again = await upload(auth_client, alice[1], b"identical content", "renamed.txt")
    by_bob = await upload(auth_client, bob[1], b"identical content", "one.txt")

    assert first.status_code == 202
    assert (again.status_code, code(again)) == (409, "duplicate_document")
    assert by_bob.status_code == 202  # never compared across owners
    assert len(stored_files(auth_app)) == 2


# --- Authorisation and IDOR ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "suffix"),
    [("GET", "/content"), ("GET", "/chunks"), ("POST", "/processing"), ("DELETE", ""), ("GET", "")],
)
async def test_strangers_cannot_reach_content(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, alice: tuple[uuid.UUID, Headers],
    bob: tuple[uuid.UUID, Headers], method: str, suffix: str,
) -> None:
    document_id = (await upload(auth_client, alice[1], b"alice's private text", "private.txt")).json()["id"]

    existing = await auth_client.request(method, f"{API}/{document_id}{suffix}", headers=bob[1])
    missing = await auth_client.request(method, f"{API}/{uuid.uuid4()}{suffix}", headers=bob[1])

    assert existing.status_code == missing.status_code == 404
    assert code(existing) == code(missing) == "document_not_found"
    assert "private" not in existing.text
    assert len(stored_files(auth_app)) == 1  # not deleted


async def test_access_levels_for_content(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers]
) -> None:
    document_id = (await upload(auth_client, alice[1], b"shared text", "shared.txt")).json()["id"]
    await auth_client.put(f"{API}/{document_id}/permissions/users/{bob[0]}", headers=alice[1], json={"access_level": "read"})

    content = await auth_client.get(f"{API}/{document_id}/content", headers=bob[1])
    chunks = await auth_client.get(f"{API}/{document_id}/chunks", headers=bob[1])
    retry = await auth_client.post(f"{API}/{document_id}/processing", headers=bob[1])
    delete = await auth_client.delete(f"{API}/{document_id}", headers=bob[1])

    assert content.status_code == 200 and content.content == b"shared text"
    assert chunks.status_code == 200
    assert (retry.status_code, code(retry)) == (403, "document_access_denied")
    assert (delete.status_code, code(delete)) == (403, "document_access_denied")


async def test_administrators_cannot_read_uploaded_content(
    auth_client: httpx.AsyncClient, accounts: Accounts, alice: tuple[uuid.UUID, Headers]
) -> None:
    _, admin = accounts.create("admin", "admin", "user")
    document_id = (await upload(auth_client, alice[1], b"confidential", "c.txt")).json()["id"]

    for suffix in ("/content", "/chunks"):
        response = await auth_client.get(f"{API}/{document_id}{suffix}", headers=admin)
        assert (response.status_code, code(response)) == (403, "document_access_denied")


async def test_revoked_access_applies_to_content_immediately(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], bob: tuple[uuid.UUID, Headers]
) -> None:
    document_id = (await upload(auth_client, alice[1], b"was shared", "s.txt")).json()["id"]
    grant = f"{API}/{document_id}/permissions/users/{bob[0]}"
    await auth_client.put(grant, headers=alice[1], json={"access_level": "read"})
    assert (await auth_client.get(f"{API}/{document_id}/content", headers=bob[1])).status_code == 200

    await auth_client.delete(grant, headers=alice[1])

    assert (await auth_client.get(f"{API}/{document_id}/content", headers=bob[1])).status_code == 404
    assert (await auth_client.get(f"{API}/{document_id}/chunks", headers=bob[1])).status_code == 404


# --- Failed processing and retry -----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("data", "filename", "media_type", "error_code"),
    [
        (encrypt_pdf(make_pdf([["secret"]])), "locked.pdf", PDF_TYPE, "encrypted"),
        (b"%PDF-1.4\n" + b"\x00garbage" * 100, "broken.pdf", PDF_TYPE, "corrupted"),
        (make_pdf([[]]), "scan.pdf", PDF_TYPE, "no_text"),
        (b" \n\t . , ; \n", "blank.txt", TXT_TYPE, "no_text"),
        (make_docx(document_xml="<not-closed>"), "bad.docx", DOCX_MEDIA_TYPE, "corrupted"),
    ],
)
async def test_unprocessable_documents_fail_safely(
    auth_client: httpx.AsyncClient, app_database: Database, alice: tuple[uuid.UUID, Headers],
    data: bytes, filename: str, media_type: str, error_code: str,
) -> None:
    document_id = (await upload(auth_client, alice[1], data, filename, media_type)).json()["id"]

    ingestion = (await auth_client.get(f"{API}/{document_id}", headers=alice[1])).json()["ingestion"]

    assert ingestion["status"] == "failed" and ingestion["error_code"] == error_code
    assert ingestion["error_message"] and ingestion["chunk_count"] is None
    not_ready = await auth_client.get(f"{API}/{document_id}/chunks", headers=alice[1])
    assert (not_ready.status_code, code(not_ready)) == (409, "document_not_ready")
    assert counts(app_database)[2] == 0
    # The original is still available to its owner.
    assert (await auth_client.get(f"{API}/{document_id}/content", headers=alice[1])).content == data


async def test_retry_after_a_transient_failure(
    auth_client: httpx.AsyncClient, alice: tuple[uuid.UUID, Headers], monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.services.ingestion as ingestion_module

    real = ingestion_module.extract_text

    def flaky(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("transient failure with SECRET-TEXT")

    monkeypatch.setattr(ingestion_module, "extract_text", flaky)
    document_id = (await upload(auth_client, alice[1], b"eventually processed", "r.txt")).json()["id"]
    failed = (await auth_client.get(f"{API}/{document_id}", headers=alice[1])).json()["ingestion"]
    assert (failed["status"], failed["error_code"], failed["attempts"]) == ("failed", "internal_error", 1)
    assert "SECRET-TEXT" not in str(failed)

    monkeypatch.setattr(ingestion_module, "extract_text", real)
    retried = await auth_client.post(f"{API}/{document_id}/processing", headers=alice[1])

    assert retried.status_code == 202 and retried.json()["ingestion"]["status"] == "pending"
    ready = (await auth_client.get(f"{API}/{document_id}", headers=alice[1])).json()["ingestion"]
    assert (ready["status"], ready["error_code"], ready["attempts"]) == ("ready", None, 2)
    again = await auth_client.post(f"{API}/{document_id}/processing", headers=alice[1])
    assert (again.status_code, code(again)) == (409, "already_processed")


async def test_retry_is_refused_while_pending(
    auth_settings: Settings, app_database: Database, accounts: Accounts
) -> None:
    app = create_app(auth_settings.model_copy(update={"ingestion_auto_process": False}))
    async with running(app), client_for(app) as client:
        _, headers = accounts.create("dave")
        document_id = (await upload(client, headers, b"queued", "q.txt")).json()["id"]

        pending = (await client.get(f"{API}/{document_id}", headers=headers)).json()["ingestion"]["status"]
        retry = await client.post(f"{API}/{document_id}/processing", headers=headers)
        chunks = await client.get(f"{API}/{document_id}/chunks", headers=headers)

        outcomes = app.state.ingestion.process_pending(app.state.database, limit=10)
        ready = (await client.get(f"{API}/{document_id}", headers=headers)).json()["ingestion"]["status"]

    assert pending == "pending"
    assert (retry.status_code, code(retry)) == (409, "processing_in_progress")
    assert (chunks.status_code, code(chunks)) == (409, "document_not_ready")
    assert [o.status.value for o in outcomes if o.status] == ["ready"] and ready == "ready"


# --- Storage and database failures ----------------------------------------------------------------------


async def test_storage_failure_leaves_no_document(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database,
    alice: tuple[uuid.UUID, Headers], monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise StorageError("disk full")

    monkeypatch.setattr(auth_app.state.ingestion.storage, "save", broken)

    response = await upload(auth_client, alice[1], b"cannot be stored")

    assert (response.status_code, code(response)) == (503, "storage_unavailable")
    assert counts(app_database) == (0, 0, 0)


async def test_database_failure_after_storing_removes_the_file(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database,
    alice: tuple[uuid.UUID, Headers], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.services.ingestion as ingestion_module

    storage = auth_app.state.ingestion.storage
    real_save = storage.save
    saved: list[str] = []

    def recording_save(*args: Any, **kwargs: Any) -> Any:
        stored = real_save(*args, **kwargs)
        saved.append(stored.key)
        return stored

    monkeypatch.setattr(storage, "save", recording_save)
    # Longer than the column: PostgreSQL refuses the insert after the file is stored.
    monkeypatch.setattr(ingestion_module, "_title_for", lambda title, filename: "t" * 300)
    client = client_for(auth_app, raise_app_exceptions=False)
    async with client:
        response = await upload(client, alice[1], b"stored, then rolled back")

    assert response.status_code == 500 and "stored" not in response.text
    assert len(saved) == 1  # the file had been written
    assert counts(app_database) == (0, 0, 0)
    assert stored_files(auth_app) == []


async def test_upload_that_outlives_its_transaction_timeout_gets_503(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database,
    alice: tuple[uuid.UUID, Headers], monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = auth_app.state.ingestion
    monkeypatch.setattr(service, "upload_transaction_timeout_ms", 1000)
    real_save = service.storage.save

    def slow_save(*args: Any, **kwargs: Any) -> Any:
        stored = real_save(*args, **kwargs)
        time.sleep(2.0)  # inside the upload transaction
        return stored

    monkeypatch.setattr(service.storage, "save", slow_save)

    response = await upload(auth_client, alice[1], b"too slow")

    assert (response.status_code, code(response)) == (503, "upload_timed_out")
    assert counts(app_database) == (0, 0, 0)
    assert stored_files(auth_app) == []


async def test_temporary_files_are_cleaned_up(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, alice: tuple[uuid.UUID, Headers], monkeypatch: pytest.MonkeyPatch
) -> None:
    received: list[Any] = []
    real_upload = auth_app.state.ingestion.upload

    def spy(session: Any, actor: Any, source: Any, **kwargs: Any) -> Any:
        received.append(source)
        return real_upload(session, actor, source, **kwargs)

    monkeypatch.setattr(auth_app.state.ingestion, "upload", spy)
    large = ("line of text\n" * 120_000).encode()  # > 1 MiB: spooled to disk by Starlette

    await upload(auth_client, alice[1], large, "large.txt")
    await upload(auth_client, alice[1], b"\xff\xfe", "bad.txt")  # rejected

    assert len(received) == 2 and all(source.closed for source in received)
    temporary = auth_app.state.ingestion.storage.root / ".tmp"
    assert not temporary.exists() or list(temporary.iterdir()) == []


# --- Deletion ------------------------------------------------------------------------------------------------


async def test_deleting_a_document_removes_file_and_chunks(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database, alice: tuple[uuid.UUID, Headers]
) -> None:
    document_id = (await upload(auth_client, alice[1], b"to be deleted " * 300, "d.txt")).json()["id"]
    assert counts(app_database)[2] > 0 and len(stored_files(auth_app)) == 1

    assert (await auth_client.delete(f"{API}/{document_id}", headers=alice[1])).status_code == 204

    assert counts(app_database) == (0, 0, 0)
    assert stored_files(auth_app) == []
    assert (await auth_client.get(f"{API}/{document_id}/content", headers=alice[1])).status_code == 404


async def test_storage_failure_during_deletion_leaves_an_orphan_for_clean_up(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database,
    alice: tuple[uuid.UUID, Headers], monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = (await upload(auth_client, alice[1], b"orphan to be", "o.txt")).json()["id"]
    storage = auth_app.state.ingestion.storage
    real_delete = storage.delete

    def broken(key: str) -> bool:
        raise StorageError("unavailable")

    monkeypatch.setattr(storage, "delete", broken)
    assert (await auth_client.delete(f"{API}/{document_id}", headers=alice[1])).status_code == 204
    assert counts(app_database) == (0, 0, 0) and len(stored_files(auth_app)) == 1

    monkeypatch.setattr(storage, "delete", real_delete)
    service = auth_app.state.ingestion
    assert service.remove_orphaned_files(app_database, older_than_seconds=3600) == 0  # too recent
    age_files(auth_app, hours=2)
    assert service.remove_orphaned_files(app_database, older_than_seconds=3600) == 1
    assert stored_files(auth_app) == []


async def test_orphan_clean_up_keeps_referenced_files(
    auth_client: httpx.AsyncClient, auth_app: FastAPI, app_database: Database, alice: tuple[uuid.UUID, Headers]
) -> None:
    await upload(auth_client, alice[1], b"keep me", "k.txt")
    age_files(auth_app, hours=48)

    assert auth_app.state.ingestion.remove_orphaned_files(app_database, older_than_seconds=3600) == 0
    assert len(stored_files(auth_app)) == 1


async def test_orphan_clean_up_refuses_ages_below_the_upload_transaction_timeout(auth_app: FastAPI, app_database: Database) -> None:
    service = auth_app.state.ingestion
    assert service.min_orphan_age_seconds == 300 + 60

    for too_young in (-1, 0, 60, 359):
        with pytest.raises(ValueError):
            service.remove_orphaned_files(app_database, older_than_seconds=too_young)
