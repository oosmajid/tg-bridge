"""OutboxDrainer: retries pending durable outbox messages once Telegram is reachable."""

import threading
from collections.abc import Callable

from tg_bridge.clock import Clock
from tg_bridge.config import Config
from tg_bridge.core.removals import Removals
from tg_bridge.core.workers import WorkerPool
from tg_bridge.logging_ import Logger
from tg_bridge.store.outbox import OutboxRepo
from tg_bridge.telegram.answers import AnswerSender
from tg_bridge.telegram.messenger import Messenger

KIND_ANSWER = "answer"
KIND_TEXT = "text"
DRAIN_BATCH = 10
PRUNE_INTERVAL_SECONDS = 6 * 3600.0


class OutboxDrainer:
    """Drains due rows from OutboxRepo using AnswerSender / Messenger. Never raises."""

    def __init__(
        self,
        *,
        outbox: OutboxRepo,
        answers: AnswerSender,
        messenger: Messenger,
        config: Config,
        logger: Logger,
        pool: WorkerPool | None = None,
        clock: Clock | None = None,
        prune_media: Callable[[], int] | None = None,
        removals: Removals | None = None,
    ) -> None:
        self._outbox = outbox
        self._answers = answers
        self._messenger = messenger
        self._config = config
        self._logger = logger
        self._pool = pool
        self._clock = clock
        self._prune_media = prune_media
        self._removals = removals
        self._lock = threading.Lock()
        self._in_flight = False
        self._last_prune = -1e9

    def trigger(self) -> None:
        """Schedules a non-blocking drain + periodic prune pass on the worker pool (coalesced if already running)."""
        if self._pool is None:
            self._run_cycle()
            return
        with self._lock:
            if self._in_flight:
                return
            self._in_flight = True
        try:
            self._pool.submit(self._run_cycle)
        except Exception:
            with self._lock:
                self._in_flight = False

    def _run_cycle(self) -> None:
        try:
            self.drain_once()
            self._maybe_prune()
        finally:
            with self._lock:
                self._in_flight = False

    def _maybe_prune(self) -> None:
        if self._clock is None:
            return
        now = self._clock.monotonic()
        if now - self._last_prune < PRUNE_INTERVAL_SECONDS:
            return
        self._last_prune = now
        try:
            self._outbox.prune()
        except Exception as exc:
            self._logger.log(f"outbox prune failed: {str(exc)[:120]}")
        if self._prune_media is not None:
            try:
                self._prune_media()
            except Exception as exc:
                self._logger.log(f"media prune failed: {str(exc)[:120]}")

    def drain_once(self) -> int:
        """Attempts up to DRAIN_BATCH due outbox rows. Returns how many were delivered."""
        sent = 0
        for item in self._outbox.due(limit=DRAIN_BATCH):
            if not self._outbox.is_pending(item.id):
                continue
            if self._removals is not None and self._removals.active(item.thread_id):
                continue
            ok = False
            err = "delivery returned False"
            try:
                text = str(item.payload.get("text") or "")
                if item.kind == KIND_ANSWER:
                    ok = self._answers.send_answer(
                        item.chat_id,
                        item.thread_id,
                        text,
                        self._config.answer_doc_threshold(),
                        remainder_sink=lambda rem, rid=item.id: self._outbox.update_payload(rid, {"text": rem}),
                    )
                else:
                    ok = self._messenger.send_text(item.chat_id, item.thread_id, text)
            except Exception as exc:
                err = str(exc)
                ok = False
            if ok:
                self._outbox.mark_sent(item.id)
                sent += 1
            elif self._outbox.is_pending(item.id):
                kept = self._outbox.record_failure(item.id, item.attempts, err)
                if not kept:
                    self._logger.log(f"outbox {item.id}: permanently failed for thread {item.thread_id}: {err[:120]}")
        return sent
