"""AgyBackend: the Antigravity (`agy`) adapter of AgentBackend."""

import shlex

from tg_bridge.agents.agy.session import AgySession
from tg_bridge.agents.base import (
    AgentBackend,
    AgentSession,
    Capabilities,
    EventSink,
    ModeChoice,
    SessionSpec,
)
from tg_bridge.agents.events import ApprovalRequest
from tg_bridge.agents.rules import RuleGrammar
from tg_bridge.clock import Clock
from tg_bridge.config import BACKEND_AGY, Config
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
AGY_MODE_NOTE = "applies from your next message"
AGY_MODES = (
    ModeChoice(key="bypassPermissions", label="bypass", note=AGY_MODE_NOTE),
    ModeChoice(key="acceptEdits", label="acceptEdits", note=AGY_MODE_NOTE),
    ModeChoice(key="default", label="default", note=AGY_MODE_NOTE),
    ModeChoice(key="plan", label="plan", note=AGY_MODE_NOTE),
)
AGY_MODELS = (
    "gemini-4-hydrogen-high",
    "gemini-4-hydrogen-medium",
    "gemini-4-neon-high",
    "gemini-4-argon-high",
    "gemini-3.8-flash-high",
    "claude-opus-5-5-high",
    "claude-sonnet-5-5-high",
    "default",
)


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

    def modes(self) -> tuple[ModeChoice, ...]:
        return AGY_MODES

    def models(self, cfg: Config) -> tuple[str, ...]:
        return AGY_MODELS

    def open_session(self, spec: SessionSpec, sink: EventSink) -> AgentSession:
        return AgySession(spec, sink, logger=self._logger, clock=self._clock)

    def resume_hint(self, session_id: str, cwd: str) -> str:
        cmd = f"agy --conversation {shlex.quote(session_id)}"
        return f"cd {shlex.quote(cwd)} && {cmd}" if cwd else cmd
