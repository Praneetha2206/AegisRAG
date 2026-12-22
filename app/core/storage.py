"""Storage for uploaded document files.

Services depend on the :class:`DocumentStorage` protocol, never on the
filesystem, so a different backend (for example S3-compatible object
storage) can replace :class:`LocalFileStorage` without changing them.

Rules every backend follows:

* Objects are named by **storage keys** that the storage itself generates:
  32 lowercase hex characters (128 random bits). Original filenames and
  other user input are never part of a key or a path, and every method
  rejects anything that is not a well-formed key, so path traversal is
  impossible by construction.
* ``save`` writes the whole object or nothing: data goes to a temporary
  object first and becomes visible under its key only when complete. On
  any failure the temporary data is removed.
* Storage has no notion of access control. Callers must authorise the
  request in PostgreSQL (``app.services.document_access``) before opening
  an object, and storage keys are never exposed through the API.
"""

import hashlib
import logging
import os
import re
import secrets
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Protocol

logger = logging.getLogger("aegisrag.storage")

STORAGE_KEY_PATTERN = re.compile(r"^[0-9a-f]{32}$")
_COPY_BUFFER_BYTES = 1024 * 1024


class StorageError(Exception):
    """A storage operation failed (I/O error, unavailable backend)."""


class ObjectNotFoundError(StorageError):
    """No object is stored under the key."""


class ObjectTooLargeError(StorageError):
    """The data exceeds the size limit given to ``save``."""


@dataclass(frozen=True, slots=True)
class StoredObject:
    key: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class StoredKey:
    key: str
    modified_at: float  # POSIX timestamp


def new_storage_key() -> str:
    return secrets.token_hex(16)


def check_storage_key(key: str) -> str:
    if not isinstance(key, str) or not STORAGE_KEY_PATTERN.fullmatch(key):
        raise ValueError("invalid storage key")
    return key


class DocumentStorage(Protocol):
    def save(self, source: BinaryIO, *, max_bytes: int) -> StoredObject:
        """Copy ``source`` (from its current position) to a new object."""

    def open(self, key: str) -> BinaryIO:
        """Open an object for reading. The caller closes it."""

    def delete(self, key: str) -> bool:
        """Remove an object. False if it did not exist."""

    def exists(self, key: str) -> bool: ...

    def list_keys(self) -> Iterator[StoredKey]:
        """Every stored object, for maintenance (orphan clean-up)."""

    def remove_stale_temporary_files(self, *, older_than_seconds: float) -> int:
        """Remove leftovers of interrupted saves. Returns how many."""


class LocalFileStorage:
    """Files below one root directory: ``<root>/<key[:2]>/<key>``.

    Temporary files are written to ``<root>/.tmp`` (same filesystem, so the
    final rename is atomic) and created exclusively, never reused.
    """

    TEMPORARY_DIRECTORY = ".tmp"

    def __init__(self, root: Path) -> None:
        self.root = Path(root).resolve()

    # --- Paths ---------------------------------------------------------------------

    def _path(self, key: str) -> Path:
        key = check_storage_key(key)
        return self.root / key[:2] / key

    def _temporary_directory(self) -> Path:
        return self.root / self.TEMPORARY_DIRECTORY

    # --- Operations ------------------------------------------------------------------

    def save(self, source: BinaryIO, *, max_bytes: int) -> StoredObject:
        key = new_storage_key()
        final_path = self._path(key)
        temporary_directory = self._temporary_directory()
        try:
            temporary_directory.mkdir(parents=True, exist_ok=True)
            final_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise StorageError("storage directory unavailable") from error

        temporary_path = temporary_directory / f"{secrets.token_hex(16)}.part"
        digest = hashlib.sha256()
        size = 0
        try:
            # "xb": fail rather than overwrite anything that already exists.
            with open(temporary_path, "xb") as target:
                while block := source.read(_COPY_BUFFER_BYTES):
                    size += len(block)
                    if size > max_bytes:
                        raise ObjectTooLargeError("object exceeds the size limit")
                    digest.update(block)
                    target.write(block)
                target.flush()
                os.fsync(target.fileno())
            # Keys are random, so an existing target means a key collision or
            # tampering; never replace it.
            if final_path.exists():
                raise StorageError("storage key already in use")
            os.replace(temporary_path, final_path)
        except ObjectTooLargeError:
            self._discard(temporary_path)
            raise
        except OSError as error:
            self._discard(temporary_path)
            raise StorageError("could not write object") from error
        except BaseException:
            self._discard(temporary_path)
            raise
        return StoredObject(key=key, size_bytes=size, sha256=digest.hexdigest())

    def open(self, key: str) -> BinaryIO:
        try:
            return open(self._path(key), "rb")
        except FileNotFoundError:
            raise ObjectNotFoundError("object not found") from None
        except OSError as error:
            raise StorageError("could not open object") from error

    def delete(self, key: str) -> bool:
        path = self._path(key)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        except OSError as error:
            raise StorageError("could not delete object") from error
        try:
            path.parent.rmdir()  # only succeeds when empty
        except OSError:
            pass
        return True

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_keys(self) -> Iterator[StoredKey]:
        if not self.root.is_dir():
            return
        for prefix in self.root.iterdir():
            if not prefix.is_dir() or len(prefix.name) != 2:
                continue
            for entry in prefix.iterdir():
                if STORAGE_KEY_PATTERN.fullmatch(entry.name) and entry.name[:2] == prefix.name:
                    try:
                        modified_at = entry.stat().st_mtime
                    except OSError:
                        continue
                    yield StoredKey(entry.name, modified_at)

    def remove_stale_temporary_files(self, *, older_than_seconds: float) -> int:
        directory = self._temporary_directory()
        if not directory.is_dir():
            return 0
        cutoff = time.time() - older_than_seconds
        removed = 0
        for entry in directory.iterdir():
            try:
                if entry.is_file() and entry.stat().st_mtime < cutoff:
                    entry.unlink()
                    removed += 1
            except OSError:
                continue
        return removed

    @staticmethod
    def _discard(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            # Left for remove_stale_temporary_files; never fails the caller.
            logger.warning("temporary_file_not_removed")
