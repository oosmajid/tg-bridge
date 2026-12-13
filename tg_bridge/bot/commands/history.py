"""/history, /search, /last and /fork: searchable backend-neutral history and cross-agent handoff."""

import datetime
from zoneinfo import ZoneInfo

from tg_bridge.bot.commands.base import Command, CommandContext, CommandRegistry
from tg_bridge.bot.keep_guard import WHAT_LAUNCHER, ApplyResult, KeepGuard
from tg_bridge.config import Config
from tg_bridge.core.launcher_switch import KIND_CHANGED, LauncherSwitch
from tg_bridge.core.live import LiveRegistry
from tg_bridge.feed.format import short
from tg_bridge.store.artifacts import ArtifactRecord, ArtifactRepo
from tg_bridge.store.sessions import SessionRepo
from tg_bridge.telegram.answers import AnswerSender

HISTORY_HELP = "show recent turns recorded for this topic"
SEARCH_HELP = "search turns (Persian-normalized): /search [all] <query>"
LAST_HELP = "resend the last answer of this topic without rerunning the agent"
FORK_HELP = "switch to another launcher carrying recent context: /fork <launcher>"
TIMEZONE = "Asia/Tehran"
NO_HISTORY_TEXT = "no recorded turns in this topic yet."


def _stamp(iso: str) -> str:
    try:
        return datetime.datetime.fromisoformat(iso).astimezone(ZoneInfo(TIMEZONE)).strftime("%m-%d %H:%M")
    except (TypeError, ValueError):
        return "--"


def _format_item(rec: ArtifactRecord, index: int, topic_label: str = "") -> str:
    backend = str(rec.payload.get("backend") or "?")
    files = rec.payload.get("files") or []
    ftag = f" · {len(files)} file(s)" if files else ""
    prefix = f"[{topic_label}] " if topic_label else ""
    prompt = short(rec.summary or str(rec.payload.get("prompt") or ""), 80)
    return f"{index}. {prefix}{_stamp(rec.created)} · {backend}{ftag}\n   {prompt}"


class HistoryCommands:
    """Provides /history, /search, /last and /fork over ArtifactRepo and LauncherSwitch."""

    def __init__(
        self,
        *,
        config: Config,
        sessions: SessionRepo,
        artifacts: ArtifactRepo,
        answers: AnswerSender,
        launchers: LauncherSwitch,
        live: LiveRegistry,
        keep: KeepGuard | None = None,
    ) -> None:
        self._config = config
        self._sessions = sessions
        self._artifacts = artifacts
        self._answers = answers
        self._launchers = launchers
        self._live = live
        self._keep = keep

    def register(self, registry: CommandRegistry) -> None:
        registry.register(Command("history", HISTORY_HELP, self._history))
        registry.register(Command("search", SEARCH_HELP, self._search))
        registry.register(Command("last", LAST_HELP, self._last))
        registry.register(Command("fork", FORK_HELP, self._fork))

    def _history(self, ctx: CommandContext, args: str) -> None:
        items = self._artifacts.recent_exchanges(ctx.thread_id, limit=8)
        if not items:
            ctx.say(NO_HISTORY_TEXT)
            return
        lines = ["🕘 Recent turns:"] + [_format_item(rec, i) for i, rec in enumerate(items, 1)]
        ctx.say("\n".join(lines))

    def _search(self, ctx: CommandContext, args: str) -> None:
        query = args.strip()
        if not query:
            ctx.say("usage: /search <query> or /search all <query>")
            return
        search_all = False
        if query.lower().startswith("all "):
            search_all = True
            query = query[4:].strip()
        if not query:
            ctx.say("usage: /search <query> or /search all <query>")
            return
        hits = self._artifacts.search(query, thread_id=None if search_all else ctx.thread_id, limit=8)
        if not hits:
            ctx.say(f"🔎 No matches for «{query}».")
            return
        names = {r.thread_id: r.name for r in self._sessions.all_records()} if search_all else {}
        lines = [f"🔎 Matches for «{query}»:"]
        for i, rec in enumerate(hits, 1):
            lines.append(_format_item(rec, i, topic_label=names.get(rec.thread_id, "") if search_all else ""))
        ctx.say("\n".join(lines))

    def _last(self, ctx: CommandContext, args: str) -> None:
        rec = self._artifacts.last_answer(ctx.thread_id)
        if rec is None or not str(rec.payload.get("answer") or "").strip():
            ctx.say(NO_HISTORY_TEXT)
            return
        answer = str(rec.payload["answer"])
        ctx.deps.out.submit(
            self._answers.send_answer, ctx.chat_id, ctx.thread_id, answer, self._config.answer_doc_threshold()
        )

    def _fork(self, ctx: CommandContext, args: str) -> None:
        target = args.strip()
        names = self._config.launcher_choices()
        if not target or target not in names:
            ctx.say(f"usage: /fork <launcher> (available: {', '.join(names)})")
            return
        if self._live.running(ctx.thread_id) is None and self._keep is not None:
            card = self._keep.hold(
                ctx.thread_id, WHAT_LAUNCHER, lambda: self._fork_apply(ctx.thread_id, ctx.topic, target)
            )
            if card is not None:
                ctx.say_buttons(card.text, card.rows)
                return
        running = self._live.running(ctx.thread_id)
        _, reply = self._launchers.set(ctx.thread_id, ctx.topic, running.session if running else None, target)
        ctx.say(reply)

    def _fork_apply(self, thread_id: int, topic: str, target: str) -> ApplyResult:
        running = self._live.running(thread_id)
        kind, reply = self._launchers.set(thread_id, topic, running.session if running else None, target)
        return ApplyResult(kind == KIND_CHANGED, reply)
