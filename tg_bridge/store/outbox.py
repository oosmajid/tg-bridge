"""OutboxRepo (outbox table): durable outbound queue for answers, recovery notices and spool messages.

When Telegram or the local egress proxy fails transiently while sending an answer or a notice, the delivery is stored
here with exponential backoff and retried by the Poller once Telegram is reachable again.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

from tg_bridge.clock import Clock, utc_stamp
from tg_bridge.store.db import Database

STATE_PENDING = "pending"
STATE_SENT = "sent"
STATE_FAILED = "failed"
MAX_ATTEMPTS = 8
OUTBOX_RETENTION = timedelta(days=7)
RETRY_SCHEDULE_SECONDS = (5.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0)


@dataclass(frozen=True)
class OutboxRecord:
    """One durable outbound delivery job."""

    id: int
    chat_id: int
    thread_id: int
    kind: str
    payload: dict[str, Any]
    attempts: int
    next_try: float
    status: str
    last_error: str
    created: str

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "OutboxRecord":
        raw = str(row["payload"] or "{}")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {}
        payload = parsed if isinstance(parsed, dict) else {}
        return cls(
            id=int(row["id"]),
            chat_id=int(row["chat_id"]),
            thread_id=int(row["thread_id"]),
            kind=str(row["kind"] or ""),
            payload=payload,
            attempts=int(row["attempts"] or 0),
            next_try=float(row["next_try"] or 0.0),
            status=str(row["status"] or STATE_PENDING),
            last_error=str(row["last_error"] or ""),
            created=str(row["created"] or ""),
        )


def retry_delay(attempts: int) -> float:
    """Backoff delay in seconds for the given 1-based failed attempt count."""
    idx = max(0, min(attempts - 1, len(RETRY_SCHEDULE_SECONDS) - 1))
    return RETRY_SCHEDULE_SECONDS[idx]


class OutboxRepo:
    """Durable outbound queue backed by the outbox table."""

    def __init__(self, db: Database, clock: Clock) -> None:
        self._db = db
        self._clock = clock

    def enqueue(self, chat_id: int | str, thread_id: int | str, kind: str, payload: Mapping[str, Any]) -> int:
        """Queues a message for delivery and returns its row id."""
        now = self._clock.now()
        with self._db.tx() as conn:
            cursor = conn.execute(
                "INSERT INTO outbox(chat_id, thread_id, kind, payload, attempts, next_try, status, last_error, created) "
                "VALUES(?,?,?,?,0,?,?,?,?)",
                (int(chat_id), int(thread_id), kind, json.dumps(dict(payload), ensure_ascii=False),
                 now, STATE_PENDING, "", utc_stamp(now)),
            )
            return int(cursor.lastrowid or 0)

    def due(self, limit: int = 20) -> list[OutboxRecord]:
        """Pending items whose next_try has arrived, oldest first."""
        now = self._clock.now()
        rows = self._db.query(
            "SELECT * FROM outbox WHERE status=? AND next_try<=? ORDER BY id LIMIT ?",
            (STATE_PENDING, now, limit),
        )
        return [OutboxRecord.from_row(row) for row in rows]

    def is_pending(self, row_id: int) -> bool:
        """True only while this outbox row still exists and is pending (not sent, failed, or forgotten)."""
        rows = self._db.query("SELECT 1 FROM outbox WHERE id=? AND status=?", (row_id, STATE_PENDING))
        return bool(rows)

    def update_payload(self, row_id: int, payload: Mapping[str, Any]) -> None:
        """Replaces a pending row's payload (used to persist only undelivered answer chunks after partial send)."""
        self._db.execute(
            "UPDATE outbox SET payload=? WHERE id=? AND status=?",
            (json.dumps(dict(payload), ensure_ascii=False), row_id, STATE_PENDING),
        )

    def mark_sent(self, row_id: int) -> None:
        self._db.execute("UPDATE outbox SET status=?, last_error='' WHERE id=?", (STATE_SENT, row_id))

    def record_failure(self, row_id: int, attempts_so_far: int, error: str) -> bool:
        """Increments attempts and schedules a retry, or marks permanently failed after MAX_ATTEMPTS.
        Returns True when kept pending for retry, False when permanently failed."""
        new_attempts = attempts_so_far + 1
        err_short = str(error or "")[:300]
        if new_attempts >= MAX_ATTEMPTS:
            self._db.execute(
                "UPDATE outbox SET attempts=?, status=?, last_error=? WHERE id=?",
                (new_attempts, STATE_FAILED, err_short, row_id),
            )
            return False
        next_at = self._clock.now() + retry_delay(new_attempts)
        self._db.execute(
            "UPDATE outbox SET attempts=?, next_try=?, last_error=? WHERE id=?",
            (new_attempts, next_at, err_short, row_id),
        )
        return True

    def pending_count(self) -> int:
        rows = self._db.query("SELECT COUNT(*) AS n FROM outbox WHERE status=?", (STATE_PENDING,))
        return int(rows[0]["n"]) if rows else 0

    def failed_count(self) -> int:
        rows = self._db.query("SELECT COUNT(*) AS n FROM outbox WHERE status=?", (STATE_FAILED,))
        return int(rows[0]["n"]) if rows else 0

    def prune(self) -> int:
        cutoff = utc_stamp(self._clock.now() - OUTBOX_RETENTION.total_seconds())
        return self._db.execute(
            "DELETE FROM outbox WHERE status IN (?,?) AND created < ?", (STATE_SENT, STATE_FAILED, cutoff)
        )

    def delete_thread(self, thread_id: int) -> int:
        return self._db.execute("DELETE FROM outbox WHERE thread_id=?", (thread_id,))
