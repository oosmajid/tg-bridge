"""ArtifactRepo (turn_artifacts table): backend-neutral conversation records, changed files and diff summaries.

Powers cross-backend handoff (including Agy), /history, /search (Persian-normalized), /last, /diff and /files.
"""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from tg_bridge.clock import Clock, utc_stamp
from tg_bridge.store.db import Database

KIND_EXCHANGE = "exchange"
KIND_FILES = "files"
MAX_PROMPT_STORE = 20000
MAX_ANSWER_STORE = 200000
_ARABIC_FROM = "يكة۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩"
_ARABIC_TO = "یکه01234567890123456789"
_WS_RE = re.compile(r"\s+")


def normalize_search(text: str) -> str:
    """Normalizes Arabic/Persian variants, digits and whitespace for search matching only."""
    return _WS_RE.sub(" ", (text or "").translate(str.maketrans(_ARABIC_FROM, _ARABIC_TO))).strip().lower()


@dataclass(frozen=True)
class ArtifactRecord:
    """One row of turn_artifacts."""

    id: int
    thread_id: int
    turn_id: int | None
    kind: str
    summary: str
    payload: dict[str, Any]
    created: str

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> "ArtifactRecord":
        raw = str(row["payload"] or "{}")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {}
        payload = parsed if isinstance(parsed, dict) else {}
        tid = row["turn_id"]
        return cls(
            id=int(row["id"]),
            thread_id=int(row["thread_id"]),
            turn_id=None if tid is None else int(tid),
            kind=str(row["kind"] or ""),
            summary=str(row["summary"] or ""),
            payload=payload,
            created=str(row["created"] or ""),
        )


class ArtifactRepo:
    """Stores and queries turn exchanges and file-change artifacts in SQLite."""

    def __init__(self, db: Database, clock: Clock) -> None:
        self._db = db
        self._clock = clock

    def record_exchange(
        self,
        thread_id: int,
        *,
        turn_id: int | None,
        backend: str,
        prompt: str,
        answer: str,
        changed_files: Sequence[str] = (),
        session_id: str = "",
    ) -> int:
        """Stores one finished turn's prompt, full answer, session_id and changed file paths."""
        summary = " ".join((prompt or "").split())[:120]
        payload = {
            "backend": backend,
            "session_id": session_id or "",
            "prompt": (prompt or "")[:MAX_PROMPT_STORE],
            "answer": (answer or "")[:MAX_ANSWER_STORE],
            "files": list(dict.fromkeys(str(p) for p in changed_files if p))[:100],
        }
        with self._db.tx() as conn:
            cursor = conn.execute(
                "INSERT INTO turn_artifacts(thread_id, turn_id, kind, summary, payload, created) VALUES(?,?,?,?,?,?)",
                (thread_id, turn_id, KIND_EXCHANGE, summary, json.dumps(payload, ensure_ascii=False),
                 utc_stamp(self._clock.now())),
            )
            return int(cursor.lastrowid or 0)

    def recent_exchanges(self, thread_id: int, limit: int = 10) -> list[ArtifactRecord]:
        """Newest exchanges of a topic, newest first."""
        rows = self._db.query(
            "SELECT * FROM turn_artifacts WHERE thread_id=? AND kind=? ORDER BY id DESC LIMIT ?",
            (thread_id, KIND_EXCHANGE, limit),
        )
        return [ArtifactRecord.from_row(row) for row in rows]

    def session_exchanges(self, thread_id: int, backend: str, session_id: str, limit: int = 8) -> list[ArtifactRecord]:
        """Newest exchanges matching thread_id, backend and session_id (prevents cross-session leakage in handoff)."""
        if not session_id:
            return []
        matches: list[ArtifactRecord] = []
        for rec in self.recent_exchanges(thread_id, limit=50):
            if rec.payload.get("backend") == backend and rec.payload.get("session_id") == session_id:
                matches.append(rec)
                if len(matches) >= limit:
                    break
        return matches

    def last_exchange(self, thread_id: int) -> ArtifactRecord | None:
        items = self.recent_exchanges(thread_id, limit=1)
        return items[0] if items else None

    def last_answer(self, thread_id: int) -> ArtifactRecord | None:
        """Newest exchange of a topic that actually has a non-empty answer (not hidden by files-only turns)."""
        for rec in self.recent_exchanges(thread_id, limit=20):
            if str(rec.payload.get("answer") or "").strip():
                return rec
        return None

    def search(self, query: str, *, thread_id: int | None = None, limit: int = 10) -> list[ArtifactRecord]:
        """Persian-normalized substring search over recent exchanges (across one topic or all topics)."""
        needle = normalize_search(query)
        if not needle:
            return []
        if thread_id is not None:
            rows = self._db.query(
                "SELECT * FROM turn_artifacts WHERE thread_id=? AND kind=? ORDER BY id DESC LIMIT 200",
                (thread_id, KIND_EXCHANGE),
            )
        else:
            rows = self._db.query(
                "SELECT * FROM turn_artifacts WHERE kind=? ORDER BY id DESC LIMIT 300",
                (KIND_EXCHANGE,),
            )
        matches: list[ArtifactRecord] = []
        for row in rows:
            rec = ArtifactRecord.from_row(row)
            hay = normalize_search(
                f"{rec.summary} {rec.payload.get('prompt', '')} {rec.payload.get('answer', '')}"
            )
            if needle in hay:
                matches.append(rec)
                if len(matches) >= limit:
                    break
        return matches

    def delete_thread(self, thread_id: int) -> int:
        return self._db.execute("DELETE FROM turn_artifacts WHERE thread_id=?", (thread_id,))
