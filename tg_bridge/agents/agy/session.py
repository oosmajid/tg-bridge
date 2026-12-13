"""AgySession: one headless `agy` CLI process driven over stream-json stdio."""

import json
import signal
import threading
from typing import Any

from tg_bridge.agents.agy.translate import AgyTranslator
from tg_bridge.agents.base import AgentSession, EventSink, SessionSpec
from tg_bridge.agents.events import ApprovalRequest, Decision, TurnResult, TurnStatus
from tg_bridge.agents.process import ProcessSession
from tg_bridge.clock import Clock
from tg_bridge.logging_ import Logger

RULES_OPEN = "<tg-bridge-rules>"
RULES_CLOSE = "</tg-bridge-rules>"
DEFAULT_MODEL = "default"
BYPASS_MODE = "bypassPermissions"
ACCEPT_EDITS_MODE = "acceptEdits"
PLAN_MODE = "plan"


def wrap_rules(rules: str) -> str:
    """Wrap system rules so the model treats them as standing instructions."""
    return f"{RULES_OPEN}\n{rules}\n{RULES_CLOSE}"


def build_args(spec: SessionSpec) -> list[str]:
    """Build the `agy` CLI argv for one session."""
    args = [
        *spec.launcher.argv,
        "--input-format",
        "stream-json",
        "--output-format",
        "stream-json",
        "--disable-slash-commands",
    ]
    if spec.mode == BYPASS_MODE:
        args.append("--dangerously-skip-permissions")
    elif spec.mode == ACCEPT_EDITS_MODE:
        args += ["--mode", "accept-edits"]
    elif spec.mode == PLAN_MODE:
        args += ["--mode", "plan"]
    if spec.resume_id:
        args += ["--conversation", spec.resume_id]
    if spec.model and spec.model != DEFAULT_MODEL:
        args += ["--model", spec.model]
    if spec.effort and spec.effort != DEFAULT_MODEL:
        args += ["--effort", spec.effort]
    return args


class AgySession(ProcessSession, AgentSession):
    """One `agy` child process running over stream-json stdin/stdout."""

    def __init__(
        self,
        spec: SessionSpec,
        sink: EventSink,
        *,
        logger: Logger,
        clock: Clock,
        translator: AgyTranslator | None = None,
    ) -> None:
        super().__init__(
            name=str(spec.thread_id),
            cwd=spec.cwd,
            env=spec.env,
            errfile_dir=spec.errfile_dir,
            sink=sink,
            logger=logger,
            clock=clock,
        )
        self._spec = spec
        self._translator = (
            translator
            if translator is not None
            else AgyTranslator(cwd=spec.cwd, expected_id=spec.resume_id)
        )
        self.session_id: str | None = None
        self._state_lock = threading.Lock()
        self._in_turn = False
        self._rules_sent = False
        self._failed = False

    def _argv(self) -> list[str]:
        return build_args(self._spec)

    def _graceful_close(self) -> None:
        with self._state_lock:
            in_turn = self._in_turn
        if in_turn:
            # An active agy turn will wait for completion on EOF alone; send SIGINT so Stop aborts immediately.
            self._killpg(signal.SIGINT)
        self.close_stdin()

    def _on_line(self, line: str) -> None:
        stripped = line.strip()
        if not stripped.startswith("{"):
            return
        try:
            frame = json.loads(stripped)
        except ValueError:
            return
        if not isinstance(frame, dict):
            return
        self._learn_session_id(frame)
        try:
            events = self._translator.translate(frame)
        except Exception as exc:
            self._log(f"translate: {exc!r}")
            events = []
        for event in events:
            if isinstance(event, TurnResult):
                with self._state_lock:
                    self._in_turn = False
            self._emit(event)

    def _learn_session_id(self, frame: dict[str, Any]) -> None:
        sid = frame.get("conversation_id")
        if not isinstance(sid, str) or not sid:
            res = frame.get("result")
            if isinstance(res, dict):
                sid = res.get("conversation_id")
        if isinstance(sid, str) and sid and (self.session_id is None or frame.get("event") in ("init", "result")):
            self.session_id = sid

    # ---- AgentSession ---------------------------------------------------------------------------------

    def start(self) -> None:
        try:
            super().start()
        except OSError as exc:
            self._failed = True
            self._emit(TurnResult(status=TurnStatus.ERROR, answer=None, error=f"agy could not start: {exc}"))

    def send_user(self, text: str, images: tuple[str, ...] = ()) -> None:
        if images:
            raise ValueError("Agy sessions take text only: capabilities.images is False")
        if self._failed:
            return
        with self._state_lock:
            include_rules = bool(self._spec.system_rules and not self._rules_sent)
            self._rules_sent = True
            self._in_turn = True
        content = f"{wrap_rules(self._spec.system_rules)}\n\n{text}" if include_rules else text
        frame = {"event": "user", "message": {"content": content}}
        if not self.write(frame):
            with self._state_lock:
                self._in_turn = False

    def answer(
        self,
        req: ApprovalRequest,
        decision: Decision,
        *,
        updated_input: dict | None = None,
        answers: dict | None = None,
        deny_message: str | None = None,
    ) -> None:
        self._log(f"answer ignored for {req.approval_id}: agy headless does not support interactive approvals")

    def interrupt(self) -> bool:
        return False

    def set_mode(self, mode: str) -> bool:
        return False

    def set_model(self, model: str) -> bool:
        return False
