"""The ingestion worker: processes and indexes documents until stopped.

    python -m scripts.worker [--once]

PostgreSQL is the queue (``document_sources.status``). Each round claims up
to ``AEGIS_WORKER_BATCH_SIZE`` documents (pending, expired claims, and
temporary indexing failures due for a retry), processes them one at a time,
and sleeps ``AEGIS_WORKER_POLL_INTERVAL_SECONDS`` when nothing was waiting.
Any number of workers can run side by side: every document is claimed by
one of them only, and a crashed worker's claims expire after the lease.

SIGTERM or SIGINT (Ctrl+C) stops the worker after the current document; a
document interrupted harder than that is picked up again when its claim
expires. Database or service outages are logged and retried with a growing
pause; nothing here logs document content.

Run it with ``AEGIS_INGESTION_AUTO_PROCESS=false`` on the API, so all
processing happens in workers (the deployment default in docker-compose).
"""

import argparse
import logging
import signal
import sys
import threading
from collections.abc import Sequence
from types import FrameType

from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.core.storage import LocalFileStorage
from app.db.session import Database
from app.rag.components import RagComponents
from app.services.ingestion import IngestionService

log = logging.getLogger("aegisrag.worker")

EXIT_OK, EXIT_ERROR = 0, 1
MAX_BACKOFF_SECONDS = 60.0


class Worker:
    def __init__(self, service: IngestionService, database: Database, *, batch_size: int, poll_interval: float) -> None:
        self.service = service
        self.database = database
        self.batch_size = batch_size
        self.poll_interval = poll_interval
        self.stopping = threading.Event()

    def run_once(self) -> int:
        processed = 0
        with self.database.session() as session:
            ids = self.service.claimable_document_ids(session, limit=self.batch_size)
        for document_id in ids:
            if self.stopping.is_set():
                break
            self.service.process(self.database, document_id)
            processed += 1
        return processed

    def run(self) -> None:
        failures = 0
        log.info("worker_started", extra={"batch_size": self.batch_size})
        while not self.stopping.is_set():
            try:
                processed = self.run_once()
                failures = 0
            except Exception as error:  # noqa: BLE001 - keep the worker alive; the cause is logged
                failures += 1
                pause = min(MAX_BACKOFF_SECONDS, self.poll_interval * 2**failures)
                log.error("worker_round_failed", extra={"error_type": type(error).__name__, "retry_in_seconds": pause})
                self.stopping.wait(pause)
                continue
            if processed:
                log.info("worker_round_finished", extra={"processed": processed})
            else:
                self.stopping.wait(self.poll_interval)
        log.info("worker_stopped")

    def stop(self, signum: int | None = None, frame: FrameType | None = None) -> None:
        self.stopping.set()


def run(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.worker", description="AegisRAG ingestion worker.")
    parser.add_argument("--once", action="store_true", help="Process one round, then exit.")
    args = parser.parse_args(argv)
    settings = settings or get_settings()
    if settings.database_url is None:
        print("AEGIS_DATABASE_URL is not set.", file=sys.stderr)
        return EXIT_ERROR
    configure_logging(debug=settings.debug)
    if not settings.rag_enabled:
        log.warning("worker_without_indexing")
    rag = RagComponents.from_settings(settings) if settings.rag_enabled else None
    service = IngestionService(LocalFileStorage(settings.upload_dir), settings, rag.indexer if rag else None)
    database = Database.from_settings(settings)
    worker = Worker(
        service, database, batch_size=settings.worker_batch_size, poll_interval=settings.worker_poll_interval_seconds
    )
    try:
        if args.once:
            worker.run_once()
        else:
            signal.signal(signal.SIGINT, worker.stop)
            signal.signal(signal.SIGTERM, worker.stop)
            worker.run()
        return EXIT_OK
    finally:
        database.dispose()
        if rag is not None:
            rag.close()


if __name__ == "__main__":
    sys.exit(run())
