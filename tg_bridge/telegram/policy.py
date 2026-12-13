"""Unified chat and group access policy for Telegram transports and inbox ingestion.

Enforces TG_ALLOWED_CHAT_ID (or an explicitly configured allowed chat id) identically across:
- inbound updates (daemon/inbox.py)
- outbound JSON API calls (telegram/client.py)
- outbound multipart uploads (telegram/upload.py)
"""

import os
from collections.abc import Mapping

ALLOWED_CHAT_ENV = "TG_ALLOWED_CHAT_ID"
RESTRICTED_MESSAGE = "tg-bridge is restricted to its configured group"


def configured_allowed_chat(env: Mapping[str, str] | None = None) -> str | None:
    """The configured allowed chat id from env (or os.environ), stripped, or None when unset."""
    source = os.environ if env is None else env
    raw = source.get(ALLOWED_CHAT_ENV)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


def is_chat_allowed(chat_id: int | str | None, *, allowed_chat: str | None = None,
                    env: Mapping[str, str] | None = None) -> bool:
    """True when no chat restriction is configured, or when chat_id matches the effective allowed group.
    Explicit TG_ALLOWED_CHAT_ID in env always takes precedence over a learned/fallback allowed_chat."""
    env_allowed = configured_allowed_chat(env)
    expected = env_allowed if env_allowed is not None else (str(allowed_chat).strip() if allowed_chat else None)
    if not expected:
        return True
    if chat_id is None:
        return False
    return str(chat_id).strip() == expected


def assert_chat_allowed(chat_id: int | str | None, *, allowed_chat: str | None = None,
                        env: Mapping[str, str] | None = None) -> None:
    """Raises ValueError when a chat restriction is active and chat_id does not match it."""
    if not is_chat_allowed(chat_id, allowed_chat=allowed_chat, env=env):
        raise ValueError(RESTRICTED_MESSAGE)


class ChatPolicy:
    """Reusable policy object bound to an optional explicit allowed_chat or environment mapping."""

    def __init__(self, *, allowed_chat: str | None = None, env: Mapping[str, str] | None = None) -> None:
        self._allowed_chat = allowed_chat
        self._env = env

    @property
    def allowed_chat_id(self) -> str | None:
        if self._allowed_chat is not None:
            return self._allowed_chat or None
        return configured_allowed_chat(self._env)

    def allows_chat(self, chat_id: int | str | None) -> bool:
        return is_chat_allowed(chat_id, allowed_chat=self._allowed_chat, env=self._env)

    def assert_allowed(self, chat_id: int | str | None) -> None:
        assert_chat_allowed(chat_id, allowed_chat=self._allowed_chat, env=self._env)
