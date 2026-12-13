"""/board: live editable overview of all topics, running turns, queues and backends."""

from tg_bridge.agents.registry import BackendRegistry
from tg_bridge.bot.callbacks.router import CallbackRouter, Tap
from tg_bridge.bot.commands.base import ButtonRows, Command, CommandContext, CommandRegistry
from tg_bridge.config import Config
from tg_bridge.core.dispatcher import Dispatcher
from tg_bridge.core.linger import LingerService
from tg_bridge.core.live import LiveRegistry
from tg_bridge.core.topic_backend import topic_backend
from tg_bridge.store.outbox import OutboxRepo
from tg_bridge.store.sessions import SessionRepo
from tg_bridge.telegram.keyboards import CallbackData

BOARD_HELP = "overview of all topics, running turns and queues"
BOARD_PREFIX = "bd"
REFRESH_ARG = "refresh"
MAX_TOPICS_SHOWN = 20


class BoardCommand:
    """Renders and refreshes the single-card mobile control board."""

    def __init__(
        self,
        *,
        config: Config,
        sessions: SessionRepo,
        backends: BackendRegistry,
        live: LiveRegistry,
        dispatcher: Dispatcher,
        linger: LingerService | None = None,
        outbox: OutboxRepo | None = None,
    ) -> None:
        self._config = config
        self._sessions = sessions
        self._backends = backends
        self._live = live
        self._dispatcher = dispatcher
        self._linger = linger
        self._outbox = outbox

    def register(self, registry: CommandRegistry) -> None:
        registry.register(Command("board", BOARD_HELP, self._run))

    def register_taps(self, router: CallbackRouter) -> None:
        router.on(BOARD_PREFIX, self._tap)

    def _run(self, ctx: CommandContext, args: str) -> None:
        text, rows = self.render()
        ctx.say_buttons(text, rows)

    def _tap(self, tap: Tap) -> None:
        text, rows = self.render()
        tap.edit(text, rows)
        tap.toast("🔄 Refreshed")

    def render(self) -> tuple[str, ButtonRows]:
        records = self._sessions.all_records()
        running_count = 0
        total_queued = 0
        entries: list[tuple[int, str]] = []

        for row in records:
            running = self._live.running(row.thread_id)
            ling = self._linger.status(row.thread_id) if self._linger is not None else None
            qlen = len(self._dispatcher.queue_snapshot(row.thread_id))
            total_queued += qlen
            backend = topic_backend(self._config, self._backends, row, row.name).name
            model = row.model or "default"
            effort = f"/{row.effort}" if row.effort else ""
            if running is not None:
                running_count += 1
                icon = "🟢"
                state = f"running · {running.feed.tools} tools"
                rank = 0
            elif ling is not None:
                icon = "🟡"
                state = f"bg ({ling.pending} pending)" if ling.pending else "bg idle"
                rank = 1
            elif qlen > 0:
                icon = "📥"
                state = f"{qlen} queued"
                rank = 2
            else:
                icon = "⚪"
                state = "idle"
                rank = 3
            qtag = f" · 📥{qlen}" if qlen and rank != 2 else ""
            label = row.name or str(row.thread_id)
            line = f"{icon} {label} ({backend}:{model}{effort}) — {state}{qtag}"
            entries.append((rank, line))

        entries.sort(key=lambda item: item[0])
        header = f"🎛 Bridge Board · {running_count} running · {len(records)} topics"
        lines = [header, ""]
        if not entries:
            lines.append("No active topics yet.")
        else:
            lines.extend(line for _, line in entries[:MAX_TOPICS_SHOWN])
            if len(entries) > MAX_TOPICS_SHOWN:
                lines.append(f"… and {len(entries) - MAX_TOPICS_SHOWN} more")

        footer_parts: list[str] = []
        if total_queued:
            footer_parts.append(f"📥 {total_queued} queued")
        if self._outbox is not None:
            pending = self._outbox.pending_count()
            if pending:
                footer_parts.append(f"📤 {pending} outbox pending")
        if footer_parts:
            lines += ["", " · ".join(footer_parts)]

        rows: ButtonRows = [[("🔄 Refresh", CallbackData(BOARD_PREFIX, (REFRESH_ARG,)))]]
        return "\n".join(lines), rows
