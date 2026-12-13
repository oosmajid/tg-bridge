"""AgyTranslator: one decoded agy stream-json object -> zero or more AgentEvents.

Pure anti-corruption layer between `agy --output-format stream-json` NDJSON frames and tg-bridge's
normalized AgentEvents. No I/O, no clock, no logging.

Stream events handled:
  init        -> SessionStarted (and warning StatusEvent if resumed id was missing and rotated)
  step_update -> buffered agent_response deltas -> TextEvent on DONE;
                 tool ACTIVE/DONE -> ToolStart / ToolEnd;
                 subagent_info -> ToolStart / ToolEnd;
                 per-step usage & duration accumulated for this turn
  result      -> UsageEvent + TurnResult
"""

from types import MappingProxyType
from typing import Any

from tg_bridge.agents.agy.tools import tool_label
from tg_bridge.agents.events import (
    AgentEvent,
    SessionStarted,
    StatusEvent,
    TextEvent,
    ToolEnd,
    ToolStart,
    TurnResult,
    TurnStatus,
    UsageEvent,
)

RESULT_DETAIL_CHARS = 1500
TOOL_ERROR_CHARS = 200
MODE_MAP = MappingProxyType({
    "always-proceed": "bypassPermissions",
    "accept-edits": "acceptEdits",
    "request-review": "default",
    "plan": "plan",
})


class AgyTranslator:
    """Translates agy stream-json lines for one turn into normalized AgentEvents."""

    def __init__(self, cwd: str | None = None, *, expected_id: str | None = None) -> None:
        self._cwd = cwd
        self._expected_id = expected_id
        self._session_emitted: str | None = None
        self._text_buffers: dict[int, list[str]] = {}
        self._announced_tools: set[str] = set()
        self._ended_tools: set[str] = set()
        self._step_usages: dict[int, dict[str, Any]] = {}
        self._step_durations: dict[int, float] = {}

    def translate(self, event: dict[str, Any]) -> list[AgentEvent]:
        kind = event.get("event")
        if kind == "init":
            return self._init(event)
        if kind == "step_update":
            return self._step_update(event)
        if kind == "result":
            return self._result(event)
        return []

    def _init(self, event: dict[str, Any]) -> list[AgentEvent]:
        sid = event.get("conversation_id")
        if not isinstance(sid, str) or not sid:
            return []
        init = event.get("init")
        info = init if isinstance(init, dict) else {}
        perm = info.get("permission_mode")
        mode = MODE_MAP.get(perm) if isinstance(perm, str) else None
        resumed = bool(self._expected_id and sid == self._expected_id)
        out: list[AgentEvent] = []
        if self._expected_id and sid != self._expected_id:
            out.append(StatusEvent(
                kind="warning",
                detail=f"earlier conversation {self._expected_id} was not found; started {sid}",
            ))
        out.append(SessionStarted(
            session_id=sid,
            model=_text_or_none(info.get("model")),
            mode=mode,
            cwd=_text_or_none(info.get("cwd")),
            resumed=resumed,
        ))
        self._session_emitted = sid
        return out

    def _step_update(self, event: dict[str, Any]) -> list[AgentEvent]:
        raw = event.get("step_update")
        if not isinstance(raw, dict):
            return []
        step_index = _int(raw.get("step_index"))
        state = str(raw.get("state") or "")
        step_type = str(raw.get("step_type") or "")

        if step_index is not None:
            usage = raw.get("usage")
            if isinstance(usage, dict):
                self._step_usages[step_index] = usage
            dur = raw.get("duration_seconds")
            if state == "DONE" and _is_number(dur):
                self._step_durations[step_index] = float(dur)

        if step_type == "agent_response":
            return self._agent_response(step_index, state, raw)
        if step_type == "tool" or isinstance(raw.get("tool_info"), dict):
            return self._tool_step(step_index, state, raw)
        if isinstance(raw.get("subagent_info"), dict):
            return self._subagent_step(step_index, state, raw)
        return []

    def _agent_response(self, step_index: int | None, state: str, raw: dict[str, Any]) -> list[AgentEvent]:
        key = -1 if step_index is None else step_index
        delta = raw.get("text_delta")
        if isinstance(delta, str) and delta:
            self._text_buffers.setdefault(key, []).append(delta)
        if state != "DONE":
            return []
        text = "".join(self._text_buffers.pop(key, ()))
        if not text.strip():
            return []
        return [TextEvent(text=text, final=False, item_id=f"step-{key}")]

    def _tool_step(self, step_index: int | None, state: str, raw: dict[str, Any]) -> list[AgentEvent]:
        tool_info = raw.get("tool_info")
        info = tool_info if isinstance(tool_info, dict) else {}
        tool_id = f"step-{step_index}" if step_index is not None else str(raw.get("tool_name") or "tool")
        name = str(raw.get("tool_name") or info.get("name") or "tool")
        params = info.get("parameters") if isinstance(info.get("parameters"), dict) else {}
        out: list[AgentEvent] = []
        if tool_id not in self._announced_tools:
            self._announced_tools.add(tool_id)
            out.append(ToolStart(
                tool_id=tool_id,
                name=name,
                label=tool_label(name, params, self._cwd),
                input=params,
            ))
        if state == "DONE" and tool_id not in self._ended_tools:
            self._ended_tools.add(tool_id)
            err = info.get("error")
            if err:
                out.append(ToolEnd(tool_id=tool_id, ok=False, detail=_tool_error(err)))
            else:
                out.append(ToolEnd(tool_id=tool_id, ok=True))
        return out

    def _subagent_step(self, step_index: int | None, state: str, raw: dict[str, Any]) -> list[AgentEvent]:
        tool_id = f"subagent-{step_index}" if step_index is not None else "subagent"
        sinfo = raw.get("subagent_info")
        subs = sinfo.get("subagents") if isinstance(sinfo, dict) else None
        role = ""
        if isinstance(subs, list) and subs and isinstance(subs[0], dict):
            role = str(subs[0].get("role") or subs[0].get("type_name") or "")
        label = f"Agent {role}".strip()
        out: list[AgentEvent] = []
        if tool_id not in self._announced_tools:
            self._announced_tools.add(tool_id)
            out.append(ToolStart(tool_id=tool_id, name="subagent", label=label, input={}))
        if state == "DONE" and tool_id not in self._ended_tools:
            self._ended_tools.add(tool_id)
            out.append(ToolEnd(tool_id=tool_id, ok=True))
        return out

    def _result(self, event: dict[str, Any]) -> list[AgentEvent]:
        raw = event.get("result")
        res = raw if isinstance(raw, dict) else {}
        status_str = str(res.get("status") or "")
        response = res.get("response") if isinstance(res.get("response"), str) else ""
        error_msg = res.get("error") if isinstance(res.get("error"), str) else ""

        if status_str == "SUCCESS":
            status = TurnStatus.OK
            answer = response or None
            error = None
        elif status_str in ("INTERRUPTED", "CANCELED"):
            status = TurnStatus.INTERRUPTED
            answer = None
            error = None
        else:
            status = TurnStatus.ERROR
            answer = None
            error = (error_msg or response or status_str or "no detail")[:RESULT_DETAIL_CHARS]

        duration_ms = self._turn_duration_ms(res)
        usage = self._turn_usage(res)
        out: list[AgentEvent] = []
        sid = _text_or_none(res.get("conversation_id")) or _text_or_none(event.get("conversation_id"))
        if sid and sid != self._session_emitted:
            resumed = bool(self._expected_id and sid == self._expected_id)
            if self._expected_id and sid != self._expected_id:
                out.append(StatusEvent(
                    kind="warning",
                    detail=f"earlier conversation {self._expected_id} was not found; started {sid}",
                ))
            out.append(SessionStarted(session_id=sid, resumed=resumed))
            self._session_emitted = sid
        turn = TurnResult(
            status=status,
            answer=answer,
            duration_ms=duration_ms,
            num_turns=_int(res.get("num_turns")),
            subtype=status_str.lower() or "error",
            error=error,
        )
        self._reset_turn()
        out.extend((usage, turn))
        return out

    def _turn_duration_ms(self, res: dict[str, Any]) -> int | None:
        if self._step_durations:
            return int(sum(self._step_durations.values()) * 1000)
        dur = res.get("duration_seconds")
        return int(float(dur) * 1000) if _is_number(dur) else None

    def _turn_usage(self, res: dict[str, Any]) -> UsageEvent:
        if self._step_usages:
            in_tok = sum(_int(u.get("input_tokens")) or 0 for u in self._step_usages.values())
            out_tok = sum(_int(u.get("output_tokens")) or 0 for u in self._step_usages.values())
            cached = sum(_int(u.get("cache_read_tokens")) or 0 for u in self._step_usages.values())
        else:
            u = res.get("usage") if isinstance(res.get("usage"), dict) else {}
            in_tok = _int(u.get("input_tokens")) or 0
            out_tok = _int(u.get("output_tokens")) or 0
            cached = _int(u.get("cache_read_tokens")) or 0
        return UsageEvent(
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached,
            cost_usd=None,
            cost_known=False,
        )

    def _reset_turn(self) -> None:
        self._text_buffers.clear()
        self._announced_tools.clear()
        self._ended_tools.clear()
        self._step_usages.clear()
        self._step_durations.clear()


def _text_or_none(value: Any) -> str | None:
    return value if isinstance(value, str) and value else None


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _tool_error(err: Any) -> str:
    text = err.get("message") if isinstance(err, dict) else str(err)
    first = next((line.strip() for line in str(text or "tool failed").splitlines() if line.strip()), "tool failed")
    return first[:TOOL_ERROR_CHARS]
