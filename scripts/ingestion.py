"""Document ingestion maintenance: process waiting documents, clean storage.

The API processes each upload in a background task after responding. This
script covers what that cannot: documents left pending when the server
stopped, claims that expired because a process crashed, and stored files
without a database row (a crash between storing and committing, or a failed
file deletion).

Usage (from the project root, with the virtual environment active):

    python -m scripts.ingestion process [--limit 100]
    python -m scripts.ingestion clean-storage [--older-than-hours 24]
    python -m scripts.ingestion check-index [--repair]
    python -m scripts.ingestion requeue-outdated

With AEGIS_OLLAMA_BASE_URL and AEGIS_CHROMA_URL set, ``process`` also
indexes (embeds and stores vectors); a document becomes ``ready`` only once
its vectors are verified in the vector store. For continuous processing run
``python -m scripts.worker`` instead.

``check-index`` compares the vector store with PostgreSQL (the source of
truth): vectors missing for ready documents, vectors whose metadata does not
match, vectors of deleted or re-processed documents, documents indexed with
another embedding model. ``--repair`` deletes the stray vectors and queues the
affected documents for processing again. ``requeue-outdated`` queues every
document indexed with another embedding model (after changing the model).
Exit code 2 means check-index found inconsistencies (without ``--repair``).

``process`` handles pending documents and documents whose claim expired
(``AEGIS_INGESTION_LEASE_SECONDS``), oldest first. It is safe to run while
the API is running, or as several copies: each document is claimed by one
worker only. Set ``AEGIS_INGESTION_AUTO_PROCESS=false`` to leave processing
entirely to this command, for example from a scheduler.

``clean-storage`` deletes stored files that no document refers to and that
are older than the given age, plus stale temporary files. The age keeps it
away from uploads that are still being committed.

Uses AEGIS_DATABASE_URL and the upload settings from the environment or .env.
Prints counts only, never filenames or content.
"""

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from typing import TextIO

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.storage import LocalFileStorage
from app.db.session import Database
from app.rag.components import RagComponents
from app.services.index_maintenance import check_index
from app.services.ingestion import IngestionService

EXIT_OK, EXIT_ERROR, EXIT_INCONSISTENT = 0, 1, 2
NEEDS_INDEXING = {"check-index", "requeue-outdated"}


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.ingestion", description="AegisRAG document ingestion maintenance."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    process = commands.add_parser("process", help="Process pending documents and expired claims.")
    process.add_argument("--limit", type=int, default=100, help="Most documents to process (default 100).")
    clean = commands.add_parser("clean-storage", help="Delete stored files no document refers to.")
    clean.add_argument(
        "--older-than-hours", type=float, default=24.0, help="Only files older than this (default 24)."
    )
    check = commands.add_parser("check-index", help="Compare the vector store with PostgreSQL.")
    check.add_argument("--repair", action="store_true", help="Delete stray vectors and re-queue documents.")
    commands.add_parser("requeue-outdated", help="Queue documents indexed with another embedding model.")
    args = parser.parse_args(argv)
    if args.command == "process" and not 1 <= args.limit <= 10_000:
        parser.error("--limit must be between 1 and 10000")
    if args.command == "clean-storage" and args.older_than_hours < 1:
        parser.error("--older-than-hours must be at least 1")
    return args


def run(argv: Sequence[str] | None = None, *, settings: Settings | None = None, out: TextIO = sys.stdout) -> int:
    args = _parse_args(argv)
    settings = settings or get_settings()
    if settings.database_url is None:
        print("AEGIS_DATABASE_URL is not set.", file=out)
        return EXIT_ERROR
    if args.command in NEEDS_INDEXING and not settings.rag_enabled:
        print("AEGIS_OLLAMA_BASE_URL and AEGIS_CHROMA_URL must be set.", file=out)
        return EXIT_ERROR
    configure_logging(debug=settings.debug)
    rag = RagComponents.from_settings(settings) if settings.rag_enabled else None
    service = IngestionService(LocalFileStorage(settings.upload_dir), settings, rag.indexer if rag else None)
    database = Database.from_settings(settings)
    try:
        if args.command == "check-index":
            report = check_index(database, service, repair=args.repair)
            print(
                f"Chunks: {report.current_chunks}, vectors: {report.stored_vectors}, "
                f"missing: {report.missing_vectors}, mismatched: {report.mismatched_vectors}, "
                f"orphaned: {report.orphaned_vectors}, outdated documents: {report.outdated_documents}.",
                file=out,
            )
            if args.repair:
                print(
                    f"Deleted {report.vectors_deleted} vector(s), queued {report.documents_requeued} document(s).",
                    file=out,
                )
                return EXIT_OK
            return EXIT_OK if report.consistent else EXIT_INCONSISTENT
        if args.command == "requeue-outdated":
            print(f"Queued {service.requeue_outdated(database)} document(s) for re-indexing.", file=out)
            return EXIT_OK
        if args.command == "process":
            outcomes = service.process_pending(database, limit=args.limit)
            by_status = Counter(o.status.value if o.status else "superseded" for o in outcomes)
            summary = ", ".join(f"{status}: {count}" for status, count in sorted(by_status.items()))
            print(f"Processed {len(outcomes)} document(s). {summary}".rstrip(), file=out)
        else:
            try:
                removed = service.remove_orphaned_files(database, older_than_seconds=args.older_than_hours * 3600)
            except ValueError as error:
                print(str(error), file=out)
                return EXIT_ERROR
            print(f"Removed {removed} orphaned file(s).", file=out)
        return EXIT_OK
    finally:
        database.dispose()
        if rag is not None:
            rag.close()


if __name__ == "__main__":
    sys.exit(run())
