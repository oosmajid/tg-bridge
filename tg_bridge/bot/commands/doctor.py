"""/doctor: live runtime diagnostics for proxy, backends, media tools, queues and config."""

import os
import shutil
import urllib.parse
from collections.abc import Callable

from tg_bridge.bot.commands.base import Command, CommandContext, CommandRegistry
from tg_bridge.config import Config
from tg_bridge.paths import Paths
from tg_bridge.store.inbox import InboxRepo
from tg_bridge.store.outbox import OutboxRepo
from tg_bridge.store.sessions import SessionRepo
from tg_bridge.telegram.policy import configured_allowed_chat

DOCTOR_HELP = "check bridge health: proxy, backends, voice tools and queues"


def _safe_proxy_label(proxy: str | None) -> str:
    """Returns scheme://host[:port] with credentials, path and query stripped, or 'direct'."""
    if not proxy:
        return "direct"
    parsed = urllib.parse.urlsplit(proxy)
    if not parsed.hostname:
        return "configured"
    scheme = parsed.scheme or "http"
    port = f":{parsed.port}" if parsed.port else ""
    auth_note = " (auth)" if (parsed.username or parsed.password) else ""
    return f"{scheme}://{parsed.hostname}{port}{auth_note}"


def _bin_status(cmd: str) -> str:
    if not cmd:
        return "❌ empty"
    if os.path.sep in cmd:
        return "✅ ok" if os.path.isfile(cmd) and os.access(cmd, os.X_OK) else f"❌ missing ({cmd})"
    found = shutil.which(cmd)
    return "✅ ok" if found else f"❌ not on PATH ({cmd})"


class DoctorCommand:
    """Reports live daemon capabilities and health in one concise card."""

    def __init__(
        self,
        *,
        paths: Paths,
        config: Config,
        sessions: SessionRepo,
        inbox: InboxRepo,
        outbox: OutboxRepo,
        proxy: Callable[[], str | None],
        is_offline: Callable[[], bool] | None = None,
        commands_synced: Callable[[], bool] | None = None,
    ) -> None:
        self._paths = paths
        self._config = config
        self._sessions = sessions
        self._inbox = inbox
        self._outbox = outbox
        self._proxy = proxy
        self._is_offline = is_offline
        self._commands_synced = commands_synced

    def register(self, registry: CommandRegistry) -> None:
        registry.register(Command("doctor", DOCTOR_HELP, self._run))

    def _run(self, ctx: CommandContext, args: str) -> None:
        proxy = _safe_proxy_label(self._proxy())
        offline = self._is_offline() if self._is_offline is not None else False
        synced = self._commands_synced() if self._commands_synced is not None else True
        allowed = configured_allowed_chat() or "auto (learned group)"

        lines = [
            "🩺 Bridge Doctor",
            f"• Telegram: {'🔴 offline' if offline else '🟢 online'} · menu {'✅' if synced else '⏳ pending'}",
            f"• Proxy: {proxy}",
            f"• Group scope: {allowed}",
            "",
            "Launchers:",
        ]
        for name, spec in self._config.launcher_specs().items():
            binary = spec.argv[0] if spec.argv else ""
            lines.append(f"• {name} ({spec.backend}): {_bin_status(binary)}")

        soniox_ok = os.path.isfile(self._paths.soniox_key)
        lines += [
            "",
            "Media & Terminal:",
            f"• Soniox STT key: {'✅ configured' if soniox_ok else '⚠️ missing (~/.local/state/tg-bridge/soniox-key)'}",
            f"• edge-tts (/drive): {_bin_status('edge-tts')}",
            f"• ffmpeg: {_bin_status('ffmpeg')}",
            f"• tmux (view): {_bin_status('tmux')}",
            "",
            "State & Queues:",
            f"• Topics: {len(self._sessions.all_records())}",
            f"• Inbox pending: {len(self._inbox.pending())}",
            f"• Outbox pending: {self._outbox.pending_count()} · failed: {self._outbox.failed_count()}",
        ]
        ctx.say("\n".join(lines))
