"""
Conversation history store.

Backends, resolved automatically:

* **MongoDB** (primary, ``MONGO_URI``) — collection ``turns``, one document per
  question/answer pair, indexed by ``(session_id, created_at)``.
* **SQLite** (fallback, ``data/history.db``) — same schema, zero infrastructure.
* **In-memory** (last resort) — used when even SQLite cannot be written.

All backends expose the same tiny interface, so multi-turn context keeps working
whatever is available.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from .config import PROJECT_ROOT, Settings, get_settings
from .logging_utils import get_logger

logger = get_logger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _new_turn_id() -> str:
    return uuid.uuid4().hex[:16]


class BaseHistoryStore(ABC):
    backend = "base"

    @abstractmethod
    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        *,
        sources: Sequence[dict[str, Any]] | None = None,
        latency_ms: float | None = None,
        provider: str | None = None,
        refused: bool = False,
    ) -> dict[str, Any]: ...

    @abstractmethod
    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]: ...

    @abstractmethod
    def clear(self, session_id: str) -> int: ...

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        return []

    def health(self) -> dict[str, Any]:
        return {"backend": self.backend, "status": "ok"}

    def close(self) -> None:
        return None


class MongoHistoryStore(BaseHistoryStore):
    backend = "mongo"

    def __init__(self, settings: Settings) -> None:
        from pymongo import ASCENDING, MongoClient

        self.settings = settings
        self._client = MongoClient(
            settings.mongo_uri,
            serverSelectionTimeoutMS=settings.mongo_timeout_ms,
            connectTimeoutMS=settings.mongo_timeout_ms,
            uuidRepresentation="standard",
        )
        self._client.admin.command("ping")  # fail fast if unreachable
        self._collection = self._client[settings.mongo_db]["turns"]
        self._collection.create_index([("session_id", ASCENDING), ("created_at", ASCENDING)])
        logger.info("Conversation history: MongoDB (%s)", settings.mongo_db)

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        *,
        sources: Sequence[dict[str, Any]] | None = None,
        latency_ms: float | None = None,
        provider: str | None = None,
        refused: bool = False,
    ) -> dict[str, Any]:
        record = {
            "turn_id": _new_turn_id(),
            "session_id": session_id,
            "created_at": _utc_now(),
            "question": question,
            "answer": answer,
            "sources": [
                {"source": s.get("source"), "page": s.get("page"), "score": s.get("score")}
                for s in (sources or [])
            ],
            "latency_ms": latency_ms,
            "provider": provider,
            "refused": refused,
        }
        self._collection.insert_one(dict(record))
        return record

    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        cursor = (
            self._collection.find({"session_id": session_id}, {"_id": 0})
            .sort("created_at", -1)
            .limit(int(limit))
        )
        return list(reversed(list(cursor)))

    def clear(self, session_id: str) -> int:
        result = self._collection.delete_many({"session_id": session_id})
        return int(result.deleted_count)

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        pipeline = [
            {"$sort": {"created_at": -1}},
            {
                "$group": {
                    "_id": "$session_id",
                    "turns": {"$sum": 1},
                    "last": {"$first": "$created_at"},
                }
            },
            {"$sort": {"last": -1}},
            {"$limit": int(limit)},
        ]
        return [
            {"session_id": row["_id"], "turns": row["turns"], "last_active": row["last"]}
            for row in self._collection.aggregate(pipeline)
        ]

    def health(self) -> dict[str, Any]:
        try:
            self._client.admin.command("ping")
            return {"backend": self.backend, "status": "ok", "turns": self._collection.estimated_document_count()}
        except Exception as exc:  # noqa: BLE001
            return {"backend": self.backend, "status": f"error: {exc}"}

    def close(self) -> None:
        self._client.close()


class SqliteHistoryStore(BaseHistoryStore):
    backend = "sqlite"

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS turns (
        turn_id     TEXT PRIMARY KEY,
        session_id  TEXT NOT NULL,
        created_at  TEXT NOT NULL,
        question    TEXT NOT NULL,
        answer      TEXT NOT NULL,
        sources     TEXT,
        latency_ms  REAL,
        provider    TEXT,
        refused     INTEGER DEFAULT 0
    );
    CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, created_at);
    """

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path or (PROJECT_ROOT / "data" / "history.db"))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.executescript(self.SCHEMA)
        logger.info("Conversation history: SQLite (%s)", self.path)

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        *,
        sources: Sequence[dict[str, Any]] | None = None,
        latency_ms: float | None = None,
        provider: str | None = None,
        refused: bool = False,
    ) -> dict[str, Any]:
        record = {
            "turn_id": _new_turn_id(),
            "session_id": session_id,
            "created_at": _utc_now(),
            "question": question,
            "answer": answer,
            "sources": [
                {"source": s.get("source"), "page": s.get("page"), "score": s.get("score")}
                for s in (sources or [])
            ],
            "latency_ms": latency_ms,
            "provider": provider,
            "refused": refused,
        }
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO turns (turn_id, session_id, created_at, question, answer, sources, "
                "latency_ms, provider, refused) VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    record["turn_id"],
                    session_id,
                    record["created_at"],
                    question,
                    answer,
                    json.dumps(record["sources"]),
                    latency_ms,
                    provider,
                    int(refused),
                ),
            )
        return record

    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM turns WHERE session_id = ? ORDER BY created_at DESC LIMIT ?",
                (session_id, int(limit)),
            ).fetchall()
        return [self._row_to_dict(row) for row in reversed(rows)]

    def clear(self, session_id: str) -> int:
        with self._lock, self._conn:
            cursor = self._conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        return int(cursor.rowcount or 0)

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT session_id, COUNT(*) AS turns, MAX(created_at) AS last_active "
                "FROM turns GROUP BY session_id ORDER BY last_active DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [dict(row) for row in rows]

    def health(self) -> dict[str, Any]:
        try:
            with self._lock:
                count = self._conn.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
            return {"backend": self.backend, "status": "ok", "turns": int(count), "path": str(self.path)}
        except Exception as exc:  # noqa: BLE001
            return {"backend": self.backend, "status": f"error: {exc}"}

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        data = dict(row)
        try:
            data["sources"] = json.loads(data.get("sources") or "[]")
        except json.JSONDecodeError:
            data["sources"] = []
        data["refused"] = bool(data.get("refused"))
        return data


class InMemoryHistoryStore(BaseHistoryStore):
    backend = "memory"

    def __init__(self) -> None:
        self._turns: dict[str, list[dict[str, Any]]] = {}
        self._lock = threading.Lock()
        logger.warning("Conversation history: in-memory (not persisted across restarts)")

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        *,
        sources: Sequence[dict[str, Any]] | None = None,
        latency_ms: float | None = None,
        provider: str | None = None,
        refused: bool = False,
    ) -> dict[str, Any]:
        record = {
            "turn_id": _new_turn_id(),
            "session_id": session_id,
            "created_at": _utc_now(),
            "question": question,
            "answer": answer,
            "sources": [
                {"source": s.get("source"), "page": s.get("page"), "score": s.get("score")}
                for s in (sources or [])
            ],
            "latency_ms": latency_ms,
            "provider": provider,
            "refused": refused,
        }
        with self._lock:
            self._turns.setdefault(session_id, []).append(record)
        return record

    def get_history(self, session_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._turns.get(session_id, []))[-int(limit) :]

    def clear(self, session_id: str) -> int:
        with self._lock:
            return len(self._turns.pop(session_id, []))

    def list_sessions(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"session_id": sid, "turns": len(turns), "last_active": turns[-1]["created_at"]}
                for sid, turns in list(self._turns.items())[-int(limit) :]
            ]

    def health(self) -> dict[str, Any]:
        with self._lock:
            total = sum(len(v) for v in self._turns.values())
        return {"backend": self.backend, "status": "ok", "turns": total}


def build_history_store(settings: Settings | None = None) -> BaseHistoryStore:
    """Resolve the history backend: Mongo -> SQLite -> in-memory."""
    settings = settings or get_settings()
    choice = settings.history_backend

    if choice in ("auto", "mongo"):
        try:
            return MongoHistoryStore(settings)
        except Exception as exc:  # noqa: BLE001 - fall back silently
            if choice == "mongo":
                logger.error("MongoDB unavailable (%s); falling back to SQLite", exc)
            else:
                logger.info("MongoDB unavailable (%s); using SQLite history store", exc)

    if choice in ("auto", "sqlite", "mongo"):
        try:
            return SqliteHistoryStore()
        except Exception as exc:  # noqa: BLE001
            logger.error("SQLite history store unavailable (%s); using memory", exc)

    return InMemoryHistoryStore()
