"""AgyBackend: the Antigravity (`agy`) adapter of AgentBackend."""

import datetime
import re
import shlex
import subprocess
import threading
from collections.abc import Sequence

from tg_bridge.agents.agy.session import AgySession
from tg_bridge.agents.base import (
    AgentBackend,
    AgentSession,
    Capabilities,
    DiskSession,
    EventSink,
    ModeChoice,
    SessionSpec,
)
from tg_bridge.agents.events import ApprovalRequest
from tg_bridge.agents.rules import RuleGrammar
from tg_bridge.clock import Clock
from tg_bridge.config import BACKEND_AGY, Config, LauncherSpec
from tg_bridge.logging_ import Logger

AGY_CAPABILITIES = Capabilities(
    live_mode=False,
    live_model=False,
    questions=False,
    cost_usd=False,
    images=False,
    preassigned_id=False,
    linger=False,
    readable_tail=True,
)
AGY_MODE_NOTE = "applies from your next message (headless agy has no interactive approval cards)"
AGY_MODES = (
    ModeChoice(key="bypassPermissions", label="bypass", note=AGY_MODE_NOTE),
    ModeChoice(key="acceptEdits", label="acceptEdits", note=AGY_MODE_NOTE),
    ModeChoice(key="default", label="default", note=AGY_MODE_NOTE),
    ModeChoice(key="plan", label="plan", note=AGY_MODE_NOTE),
)
AGY_MODELS = (
    "gemini-4-neon-high",
    "gemini-4-neon-xhigh",
    "gemini-4-neon-medium",
    "gemini-4-carbon-high",
    "gemini-4-carbon-medium",
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-xhigh",
    "gemini-4-hydrogen-medium",
    "claude-opus-5-5-high",
    "claude-sonnet-5-5-high",
    "default",
)
_CONV_ROW_RE = re.compile(
    r"^([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})\s+"
    r"\S+\s+\S+\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2})\s+\S+\s+(.*)$"
)
MODEL_DISCOVERY_TIMEOUT = 10.0
MODEL_CACHE_TTL = 300.0
CONVERSATIONS_TIMEOUT = 10.0
TITLE_MAX_CHARS = 60


def parse_models_output(raw: str) -> tuple[str, ...]:
    """Parses `agy models` stdout lines (`<id>\\t<display>`) into a deduplicated tuple ending with 'default'."""
    found: list[str] = []
    for line in (raw or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.lower().startswith("fetching"):
            continue
        model_id = stripped.split("\t", 1)[0].split(None, 1)[0].strip()
        if model_id and model_id not in found:
            found.append(model_id)
    if found and "default" not in found:
        found.append("default")
    return tuple(found)


def parse_conversations_output(raw: str, exclude: frozenset[str], limit: int) -> tuple[DiskSession, ...]:
    """Parses `agy conversations list` output into DiskSession entries."""
    out: list[DiskSession] = []
    for line in (raw or "").splitlines():
        match = _CONV_ROW_RE.match(line.strip())
        if not match:
            continue
        cid, stamp, title = match.group(1), match.group(2), match.group(3).strip()
        if cid in exclude:
            continue
        try:
            modified = datetime.datetime.strptime(stamp, "%Y-%m-%d %H:%M").timestamp()
        except ValueError:
            modified = 0.0
        out.append(DiskSession(uuid=cid, title=title[:60], modified=modified))
        if len(out) >= limit:
            break
    return tuple(out)


class AgyRules:
    """RuleMatcher for agy: shared RuleGrammar matching, no interactive Always rules."""

    def __init__(self) -> None:
        self._grammar = RuleGrammar()

    def matches(self, rule: str, req: ApprovalRequest, cwd: str) -> bool:
        return self._grammar.matches(rule, req, cwd)

    def rule_for(self, req: ApprovalRequest) -> str | None:
        return None


class AgyBackend(AgentBackend):
    """Stateless adapter for the Antigravity CLI (`agy`)."""

    name = BACKEND_AGY
    capabilities = AGY_CAPABILITIES

    def __init__(self, *, logger: Logger, clock: Clock) -> None:
        self._logger = logger
        self._clock = clock
        self.rules = AgyRules()
        self._cache_lock = threading.Lock()
        self._model_cache: dict[tuple[str, ...], tuple[float, tuple[str, ...]]] = {}

    def modes(self) -> tuple[ModeChoice, ...]:
        return AGY_MODES

    def models(self, cfg: Config) -> tuple[str, ...]:
        return AGY_MODELS

    def discover_models(self, argv: Sequence[str]) -> tuple[str, ...]:
        """Queries `<agy> models` live with a 5-minute TTL cache; returns () on failure."""
        key = tuple(argv)
        now = self._clock.monotonic()
        with self._cache_lock:
            cached = self._model_cache.get(key)
            if cached is not None and now - cached[0] < MODEL_CACHE_TTL:
                return cached[1]
        try:
            proc = subprocess.run(
                [*key, "models"],
                check=True,
                capture_output=True,
                text=True,
                timeout=MODEL_DISCOVERY_TIMEOUT,
                stdin=subprocess.DEVNULL,
            )
            parsed = parse_models_output(proc.stdout)
        except (OSError, subprocess.SubprocessError):
            parsed = ()
        with self._cache_lock:
            self._model_cache[key] = (self._clock.monotonic(), parsed)
        return parsed

    def open_session(self, spec: SessionSpec, sink: EventSink) -> AgentSession:
        return AgySession(spec, sink, logger=self._logger, clock=self._clock)

    def list_sessions(self, spec: LauncherSpec, cwd: str, limit: int,
                      exclude: frozenset[str] = frozenset()) -> tuple[DiskSession, ...]:
        try:
            proc = subprocess.run(
                [*spec.argv, "conversations", "list"],
                check=True,
                capture_output=True,
                text=True,
                timeout=CONVERSATIONS_TIMEOUT,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return ()
        return parse_conversations_output(proc.stdout, exclude, limit)

    def one_shot(self, prompt: str, timeout: float, argv: Sequence[str] = ("agy",)) -> str | None:
        try:
            proc = subprocess.run(
                [*argv, "-p", prompt, "--output-format", "text", "--disable-slash-commands"],
                check=False,
                capture_output=True,
                text=True,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        title = " ".join((proc.stdout or "").split())[:TITLE_MAX_CHARS].strip()
        return title or None

    def resume_hint(self, session_id: str, cwd: str) -> str:
        cmd = f"agy --conversation {shlex.quote(session_id)}"
        return f"cd {shlex.quote(cwd)} && {cmd}" if cwd else cmd
