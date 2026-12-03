from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ConversationTurn(BaseModel):
    """A single turn in a procurement conversation."""

    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)
    route: str | None = None
    invoice_number: str | None = None
    vendor_name: str | None = None


class ConversationStore:
    """SQLite-backed storage for multi-turn conversation context."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = str(database_path)
        self._lock = RLock()
        self._memory_connection: sqlite3.Connection | None = None

        if self.database_path == ":memory:":
            self._memory_connection = sqlite3.connect(
                ":memory:",
                check_same_thread=False,
            )
            self._memory_connection.row_factory = sqlite3.Row
        else:
            Path(self.database_path).parent.mkdir(
                parents=True,
                exist_ok=True,
            )

        self._initialize_database()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        if self._memory_connection is not None:
            with self._lock:
                yield self._memory_connection
            return

        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def _initialize_database(self) -> None:
        with self._connection() as connection:
            with connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS conversation_turns (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        conversation_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        route TEXT,
                        invoice_number TEXT,
                        vendor_name TEXT,
                        created_at TEXT NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_conversation_turns_cid
                    ON conversation_turns(conversation_id, id)
                    """
                )

    def append_turn(self, conversation_id: str, turn: ConversationTurn) -> int:
        """Persist a conversation turn and return its row ID."""
        cleaned_id = conversation_id.strip()
        if not cleaned_id:
            raise ValueError("conversation_id must not be empty.")

        created_at = datetime.now(UTC).isoformat()

        with self._connection() as connection:
            with connection:
                cursor = connection.execute(
                    """
                    INSERT INTO conversation_turns (
                        conversation_id,
                        role,
                        content,
                        route,
                        invoice_number,
                        vendor_name,
                        created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        cleaned_id,
                        turn.role,
                        turn.content,
                        turn.route,
                        turn.invoice_number,
                        turn.vendor_name,
                        created_at,
                    ),
                )
                return int(cursor.lastrowid)

    def get_history(
        self,
        conversation_id: str,
        limit: int = 20,
    ) -> tuple[ConversationTurn, ...]:
        """Return the most recent turns for a conversation in chronological order."""
        cleaned_id = conversation_id.strip()
        if not cleaned_id:
            raise ValueError("conversation_id must not be empty.")
        if limit <= 0:
            raise ValueError("limit must be positive.")

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT role, content, route, invoice_number, vendor_name
                FROM (
                    SELECT id, role, content, route, invoice_number, vendor_name
                    FROM conversation_turns
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                )
                ORDER BY id ASC
                """,
                (cleaned_id, limit),
            ).fetchall()

        return tuple(
            ConversationTurn(
                role=row["role"],
                content=row["content"],
                route=row["route"],
                invoice_number=row["invoice_number"],
                vendor_name=row["vendor_name"],
            )
            for row in rows
        )

    def clear(self, conversation_id: str) -> int:
        """Delete all stored turns for a conversation and return deleted count."""
        cleaned_id = conversation_id.strip()
        if not cleaned_id:
            raise ValueError("conversation_id must not be empty.")

        with self._connection() as connection:
            with connection:
                cursor = connection.execute(
                    "DELETE FROM conversation_turns WHERE conversation_id = ?",
                    (cleaned_id,),
                )
                return int(cursor.rowcount)
