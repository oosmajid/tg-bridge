"""Multipart uploads: send_doc_bytes and send_file (C23), the bodies shared by the CLI and the answer documents.

Port of the live file's send_doc_bytes() and send_file() (C23). Uploads bypass the JSON client on purpose, as they did
in the live file: a multipart body cannot go through TelegramClient.call. They keep the rest of the contract though:
the token is re-read from Paths.token for every request, the request goes through the shared egress proxy
(OpenerCache), and a failure never shows the request URL, so the token cannot reach an exception text or the log.

send_file refuses a missing file and anything over the 50 MB Bot API upload cap with UploadRefused before any request.
An image goes out as a photo; when Telegram refuses the photo the same file is sent again as a document.
"""

import json
import os
import secrets
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

from tg_bridge.clock import Clock
from tg_bridge.logging_ import Logger
from tg_bridge.paths import Paths
from tg_bridge.telegram.client import API_BASE, BAD_REQUEST, TOO_MANY_REQUESTS, TelegramError
from tg_bridge.telegram.policy import assert_chat_allowed
from tg_bridge.telegram.proxy import OpenerCache
from tg_bridge.telegram.ratelimit import RateGate

UPLOAD_LIMIT_BYTES = 50 * 1024 * 1024  # the Bot API upload cap
UPLOAD_TIMEOUT = 120  # seconds for one multipart request
UPLOAD_RETRY_PAUSE = 3.0  # seconds between transient upload retries
CAPTION_LIMIT = 1024  # characters Telegram keeps of a caption
DESCRIPTION_LIMIT = 200
PHOTO_LOG_LIMIT = 150
PHOTO_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp")
MIME_TYPES = MappingProxyType({
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".webp": "image/webp",
})
DEFAULT_MIME = "application/octet-stream"


class UploadRefused(ValueError):
    """A local refusal, before anything was sent: no such file, or larger than UPLOAD_LIMIT_BYTES."""


@runtime_checkable
class DocumentSender(Protocol):
    """What the answer sender and the CLI need from an uploader. Implemented by Uploader and FakeUploader."""

    def send_doc_bytes(
        self,
        chat_id: int | str,
        thread_id: int | str,
        data: bytes,
        filename: str,
        mime: str,
        caption: str = "",
        method: str = "sendDocument",
        field_name: str = "document",
    ) -> dict[str, Any]:
        """One upload of in-memory bytes into a topic. Returns the sent message."""
        ...

    def send_file(self, chat_id: int | str, thread_id: int | str, path: str, caption: str = "") -> None:
        """A local file into a topic: a photo for images (with a document fallback), a document otherwise."""
        ...


def build_multipart(
    boundary: str,
    form: Sequence[tuple[str, str]],
    field_name: str,
    filename: str,
    mime: str,
    data: bytes,
) -> bytes:
    """The multipart/form-data body: the plain form fields first, then the file under field_name. Pure."""
    parts = []
    for name, value in form:
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode())
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{field_name}"; '
        f'filename="{_safe_filename(filename)}"\r\nContent-Type: {mime}\r\n\r\n'.encode()
    )
    parts.append(data)
    parts.append(f"\r\n--{boundary}--\r\n".encode())
    return b"".join(parts)


def _safe_filename(filename: str) -> str:
    """The file name as it may sit inside a quoted header: quotes and line breaks become underscores."""
    return "".join("_" if ch in '"\r\n' else ch for ch in filename)


def mime_for(path: str) -> str:
    """The media type sent with a local file, by extension."""
    return MIME_TYPES.get(os.path.splitext(path)[1].lower(), DEFAULT_MIME)


class Uploader:
    """The real uploader: one urllib multipart POST per call, through the shared egress proxy.

    Collaborators are injected: Paths (token file), OpenerCache (proxy), Logger (photo fallback line). api_base
    exists so tests can point the uploader at a local stub server.
    """

    def __init__(
        self,
        paths: Paths,
        openers: OpenerCache,
        logger: Logger,
        api_base: str = API_BASE,
        *,
        rate: RateGate | None = None,
        clock: Clock | None = None,
        attempts: int = 1,
        allowed_chat: Callable[[], str | None] | None = None,
    ) -> None:
        self._paths = paths
        self._openers = openers
        self._logger = logger
        self._api_base = api_base.rstrip("/")
        self._rate = rate
        self._clock = clock
        self._attempts = max(1, attempts)
        self._allowed_chat = allowed_chat

    def send_doc_bytes(
        self,
        chat_id: int | str,
        thread_id: int | str,
        data: bytes,
        filename: str,
        mime: str,
        caption: str = "",
        method: str = "sendDocument",
        field_name: str = "document",
    ) -> dict[str, Any]:
        """One multipart upload into a topic. Enforces ChatPolicy before building or sending the request."""
        cb = getattr(self, "_allowed_chat", None)
        assert_chat_allowed(chat_id, allowed_chat=cb() if cb is not None else None)
        boundary = "----tgbridge" + secrets.token_hex(8)
        form = [("chat_id", str(chat_id)), ("message_thread_id", str(thread_id))]
        if caption:
            form.append(("caption", caption[:CAPTION_LIMIT]))
        body = build_multipart(boundary, form, field_name, filename, mime, data)
        return self._post(method, body, boundary)

    def send_file(self, chat_id: int | str, thread_id: int | str, path: str, caption: str = "") -> None:
        """Photo or file into a topic. Images ride sendPhoto (inline preview), everything else sendDocument. A
        refused photo is logged and the same file is sent as a document. Refuses a missing or oversized file."""
        if not os.path.isfile(path):
            raise UploadRefused(f"no such file {path!r}")
        if os.path.getsize(path) > UPLOAD_LIMIT_BYTES:
            raise UploadRefused("file exceeds the Bot API 50 MB upload limit")
        with open(path, "rb") as f:
            data = f.read()
        name, mime = os.path.basename(path), mime_for(path)
        if os.path.splitext(path)[1].lower() not in PHOTO_EXTENSIONS:
            self.send_doc_bytes(chat_id, thread_id, data, name, mime, caption, "sendDocument", "document")
            return
        try:
            self.send_doc_bytes(chat_id, thread_id, data, name, mime, caption, "sendPhoto", "photo")
        except Exception as exc:
            self._logger.log(f"sendPhoto failed, retrying as document: {str(exc)[:PHOTO_LOG_LIMIT]}")
            self.send_doc_bytes(chat_id, thread_id, data, name, mime, caption, "sendDocument", "document")

    def _post(self, method: str, body: bytes, boundary: str) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self._attempts):
            if self._rate is not None:
                self._rate.slot()
            url = f"{self._api_base}/bot{self._read_token()}/{method}"
            request = urllib.request.Request(
                url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
            )
            try:
                with self._openers.get().open(request, timeout=UPLOAD_TIMEOUT) as response:
                    payload = _json_object(response.read())
                if not payload.get("ok"):
                    raise TelegramError(method, None, str(payload)[:DESCRIPTION_LIMIT])
                result = payload.get("result")
                return result if isinstance(result, dict) else {}
            except urllib.error.HTTPError as exc:
                payload = _json_object(exc.read())
                desc = str(payload.get("description") or "")[:DESCRIPTION_LIMIT]
                if exc.code == BAD_REQUEST:
                    raise TelegramError(method, exc.code, desc) from None
                if exc.code == TOO_MANY_REQUESTS and self._rate is not None and self._clock is not None:
                    params = payload.get("parameters")
                    retry_after = params.get("retry_after") if isinstance(params, dict) else None
                    wait = self._rate.flood_wait(retry_after)
                    if attempt + 1 < self._attempts:
                        self._clock.sleep(wait)
                        continue
                last_exc = TelegramError(method, exc.code, desc)
                if attempt + 1 >= self._attempts:
                    raise last_exc from None
            except Exception as exc:
                last_exc = exc
                if attempt + 1 >= self._attempts:
                    raise
            if self._clock is not None:
                self._clock.sleep(UPLOAD_RETRY_PAUSE)
        assert last_exc is not None
        raise last_exc

    def _read_token(self) -> str:
        with open(self._paths.token, encoding="utf-8") as f:
            return f.read().strip()


def _json_object(raw: bytes | None) -> dict[str, Any]:
    """The JSON object in a Telegram response body, or an empty dict when there is none."""
    try:
        data = json.loads(raw or b"{}")
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}
