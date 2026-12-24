"""Small logging helpers shared by every entrypoint."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_CONFIGURED = False
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-22s | %(message)s"


def configure_logging(level: str | None = None) -> None:
    """Configure root logging once (idempotent, safe to call from any module)."""
    global _CONFIGURED
    if _CONFIGURED:
        return
    resolved = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%H:%M:%S"))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(getattr(logging, resolved, logging.INFO))
    # Third-party noise control
    for noisy in ("httpx", "urllib3", "pymongo", "sentence_transformers", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)


class TraceLogger:
    """
    Append-only JSONL trace of every RAG call.

    Used for debugging retrieval quality (scores, chosen chunks, latency) and
    consumed by ``evaluation/evaluate.py`` when producing failure analysis.
    """

    def __init__(self, path: Path | str | None) -> None:
        self.path = Path(path) if path else None

    def log(self, event: str, payload: dict[str, Any]) -> None:
        if not self.path:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "event": event,
                **payload,
            }
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        except OSError:  # never let tracing break a request
            pass
