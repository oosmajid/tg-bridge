"""AnswerSender: a turn's final answer as HTML messages, a plain-text resend on a 400, or one .md document (C08).

Port of the live file's send_answer() and _send_answer_doc() (C08). The rules are the live ones:

- an answer longer than doc_threshold, or one that does not fit ANSWER_MAX_MESSAGES HTML messages, goes out as one
  answer-<timestamp>.md document with its first 900 characters as the caption;
- otherwise each chunk is sent as Telegram HTML; an HTTP 400 (TelegramBadRequest) resends that chunk as plain text;
  any other failure is logged and the remaining chunks are dropped (the old behaviour);
- when the document upload fails, the answer is sent as plain text through Messenger.send_text instead.

Collaborators are injected: the JSON client for sendMessage, a DocumentSender for uploads, the Messenger for the
text fallback, the Logger, and the Clock (the document name is stamped from it, so tests are deterministic).
"""

import datetime
from collections.abc import Callable

from tg_bridge.clock import Clock
from tg_bridge.logging_ import Logger
from tg_bridge.telegram.client import TelegramBadRequest, TelegramClient
from tg_bridge.telegram.messenger import SEND_CHUNK, Messenger
from tg_bridge.telegram.render import ANSWER_MAX_MESSAGES, _answer_chunks, render_answer_html
from tg_bridge.telegram.upload import DocumentSender

DOC_THRESHOLD = 9000  # characters; a longer answer always goes out as a document
CAPTION_CHARS = 900
PLAIN_LIMIT = 4096  # characters of a chunk resent as plain text
ERROR_TEXT_LIMIT = 150
EMPTY_ANSWER = "(empty)"
DOCUMENT_NAME = "answer-%Y%m%d-%H%M%S.md"
DOCUMENT_MIME = "text/markdown"


class AnswerSender:
    """Sends one turn's final answer to a topic. Holds no state between answers."""

    def __init__(
        self,
        client: TelegramClient,
        documents: DocumentSender,
        messenger: Messenger,
        logger: Logger,
        clock: Clock,
        on_answer: Callable[[int | str, int | str, str], None] | None = None,
        *,
        max_chunks: int = ANSWER_MAX_MESSAGES,
        on_failed: Callable[[int | str, int | str, str], None] | None = None,
        allow_truncate: bool | None = None,
    ) -> None:
        self._client = client
        self._on_answer = on_answer  # told of every answer once it was sent (driving mode speaks it)
        self._on_failed = on_failed  # durable outbox hook when delivery fails
        self._allow_truncate = (on_failed is None) if allow_truncate is None else allow_truncate
        self._max_chunks = max(1, max_chunks)
        self._documents = documents
        self._messenger = messenger
        self._logger = logger
        self._clock = clock

    def send_answer(
        self,
        chat_id: int | str,
        thread_id: int | str,
        text: str,
        doc_threshold: int = DOC_THRESHOLD,
        *,
        remainder_sink: Callable[[str], None] | None = None,
    ) -> bool:
        """The answer to a topic. Never raises: returns True when fully delivered, False when failed (queueing or
        persisting only the undelivered remainder so retries never duplicate earlier chunks)."""
        body = (text or "").strip() or EMPTY_ANSWER
        chunks = _answer_chunks(body, self._max_chunks, rich=True) if len(body) <= doc_threshold else None
        remainder: str | None = None
        if chunks is None:
            ok = self._send_document(chat_id, thread_id, body)
            if not ok:
                remainder = body
        else:
            failed_idx = self._send_html(chat_id, thread_id, chunks)
            ok = failed_idx is None
            if failed_idx is not None:
                remainder = "\n\n".join(chunks[failed_idx:])
        if not ok:
            if remainder:
                if remainder_sink is not None:
                    try:
                        remainder_sink(remainder)
                    except Exception as exc:
                        self._logger.log(f"answer remainder persist failed: {str(exc)[:ERROR_TEXT_LIMIT]}")
                elif self._on_failed is not None:
                    try:
                        self._on_failed(chat_id, thread_id, remainder)
                    except Exception as exc:
                        self._logger.log(f"answer outbox enqueue failed: {str(exc)[:ERROR_TEXT_LIMIT]}")
            return False
        if self._on_answer is not None:
            try:
                self._on_answer(chat_id, thread_id, body)
            except Exception as exc:  # the listener never breaks the answer
                self._logger.log(f"answer listener: {str(exc)[:ERROR_TEXT_LIMIT]}")
        return True

    def _send_html(self, chat_id: int | str, thread_id: int | str, chunks: list[str]) -> int | None:
        """Returns None on full success, or the 0-based index of the first chunk that failed."""
        for idx, md in enumerate(chunks):
            try:
                self._client.call(
                    "sendMessage",
                    chat_id=chat_id,
                    message_thread_id=thread_id,
                    text=render_answer_html(md),
                    parse_mode="HTML",
                )
            except TelegramBadRequest:
                self._logger.log("answer HTML refused (400), sending plain text")
                if not self._send_plain(chat_id, thread_id, md):
                    return idx
            except Exception as exc:
                self._logger.log(f"answer send failed: {str(exc)[:ERROR_TEXT_LIMIT]}")
                return idx
        return None

    def _send_plain(self, chat_id: int | str, thread_id: int | str, md: str) -> bool:
        """One chunk as plain text. False when that send failed too (logged)."""
        try:
            self._client.call("sendMessage", chat_id=chat_id, message_thread_id=thread_id, text=md[:PLAIN_LIMIT])
        except Exception as exc:
            self._logger.log(f"answer send failed: {str(exc)[:ERROR_TEXT_LIMIT]}")
            return False
        return True

    def _send_document(self, chat_id: int | str, thread_id: int | str, body: str) -> bool:
        """The whole answer as one .md document. If upload fails and plain text would truncate, return False so the
        outbox retains the complete document for retry instead of silently losing text."""
        name = datetime.datetime.fromtimestamp(self._clock.now()).strftime(DOCUMENT_NAME)
        caption = body[:CAPTION_CHARS] + ("…" if len(body) > CAPTION_CHARS else "")
        try:
            self._documents.send_doc_bytes(
                chat_id, thread_id, body.encode("utf-8"), name, DOCUMENT_MIME, caption=caption
            )
            return True
        except Exception as exc:
            self._logger.log(f"answer document failed: {str(exc)[:ERROR_TEXT_LIMIT]}")
            if not self._allow_truncate:
                return False
            return self._messenger.send_text(chat_id, thread_id, body)
