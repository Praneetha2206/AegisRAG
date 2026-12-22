"""Local file storage: keys, atomic saves, temporary files, path safety."""

import hashlib
import io
import os
import time
from pathlib import Path

import pytest

from app.core.storage import (
    LocalFileStorage,
    ObjectNotFoundError,
    ObjectTooLargeError,
    StorageError,
    check_storage_key,
    new_storage_key,
)


@pytest.fixture
def storage(tmp_path: Path) -> LocalFileStorage:
    return LocalFileStorage(tmp_path / "uploads")


def files_below(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file()) if root.exists() else []


def test_save_open_delete_round_trip(storage: LocalFileStorage) -> None:
    data = b"hello storage" * 1000

    stored = storage.save(io.BytesIO(data), max_bytes=len(data))

    assert stored.size_bytes == len(data) and stored.sha256 == hashlib.sha256(data).hexdigest()
    assert check_storage_key(stored.key) == stored.key
    with storage.open(stored.key) as stream:
        assert stream.read() == data
    assert storage.exists(stored.key)
    assert [item.key for item in storage.list_keys()] == [stored.key]
    assert storage.delete(stored.key) is True
    assert storage.delete(stored.key) is False
    assert not storage.exists(stored.key)
    assert files_below(storage.root) == []


def test_files_are_named_by_random_keys_only(storage: LocalFileStorage) -> None:
    keys = {storage.save(io.BytesIO(b"same"), max_bytes=10).key for _ in range(5)}

    assert len(keys) == 5
    for path in files_below(storage.root):
        assert path.parent.parent == storage.root
        assert path.name in keys and path.parent.name == path.name[:2]


@pytest.mark.parametrize(
    "key",
    [
        "../../etc/passwd",
        "..\\..\\windows\\win.ini",
        "/absolute/path",
        "C:\\Windows\\system32",
        "A" * 32,  # uppercase hex
        "0" * 31,
        "0" * 33,
        "0" * 30 + "/x",
        "",
        "0" * 32 + "\x00",
    ],
)
def test_malformed_keys_are_refused_everywhere(storage: LocalFileStorage, key: str) -> None:
    for operation in (storage.open, storage.delete, storage.exists):
        with pytest.raises(ValueError):
            operation(key)


def test_new_keys_have_128_random_bits() -> None:
    key = new_storage_key()
    assert check_storage_key(key) == key and len(key) == 32


def test_oversized_save_leaves_nothing(storage: LocalFileStorage) -> None:
    with pytest.raises(ObjectTooLargeError):
        storage.save(io.BytesIO(b"x" * 101), max_bytes=100)

    assert files_below(storage.root) == []


class FailingStream(io.RawIOBase):
    def __init__(self) -> None:
        self.calls = 0

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        self.calls += 1
        if self.calls > 2:
            raise OSError("disconnected")
        return b"partial data "


def test_interrupted_save_removes_its_temporary_file(storage: LocalFileStorage) -> None:
    with pytest.raises(StorageError):
        storage.save(FailingStream(), max_bytes=10_000)  # type: ignore[arg-type]

    assert files_below(storage.root) == []


def test_non_io_errors_also_remove_the_temporary_file(storage: LocalFileStorage) -> None:
    class Exploding(io.BytesIO):
        def read(self, size: int | None = -1) -> bytes:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        storage.save(Exploding(), max_bytes=10)

    assert files_below(storage.root) == []


def test_never_overwrites_an_existing_object(storage: LocalFileStorage, monkeypatch: pytest.MonkeyPatch) -> None:
    first = storage.save(io.BytesIO(b"original"), max_bytes=100)
    monkeypatch.setattr("app.core.storage.new_storage_key", lambda: first.key)

    with pytest.raises(StorageError):
        storage.save(io.BytesIO(b"replacement"), max_bytes=100)

    with storage.open(first.key) as stream:
        assert stream.read() == b"original"
    assert [p.name for p in files_below(storage.root)] == [first.key]


def test_missing_objects(storage: LocalFileStorage) -> None:
    with pytest.raises(ObjectNotFoundError):
        storage.open(new_storage_key())
    assert storage.exists(new_storage_key()) is False
    assert list(storage.list_keys()) == []  # root does not exist yet


def test_listing_ignores_foreign_files(storage: LocalFileStorage) -> None:
    stored = storage.save(io.BytesIO(b"data"), max_bytes=10)
    (storage.root / "notes.txt").write_text("x")
    (storage.root / stored.key[:2] / "not-a-key").write_text("x")
    (storage.root / "zz").mkdir()
    (storage.root / "zz" / ("0" * 32)).write_text("x")  # wrong prefix directory

    assert [item.key for item in storage.list_keys()] == [stored.key]


def test_stale_temporary_files_are_removed(storage: LocalFileStorage) -> None:
    temporary = storage.root / LocalFileStorage.TEMPORARY_DIRECTORY
    temporary.mkdir(parents=True)
    old, recent = temporary / "old.part", temporary / "recent.part"
    old.write_bytes(b"x")
    recent.write_bytes(b"x")
    an_hour_ago = time.time() - 3600
    os.utime(old, (an_hour_ago, an_hour_ago))

    assert storage.remove_stale_temporary_files(older_than_seconds=600) == 1
    assert not old.exists() and recent.exists()
