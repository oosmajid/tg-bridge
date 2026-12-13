import unittest

from tg_bridge.agents.agy.backend import AGY_CAPABILITIES, AGY_MODES, AGY_MODELS, AgyBackend
from tg_bridge.agents.agy.session import AgySession, build_args
from tg_bridge.agents.agy.tools import tool_label
from tg_bridge.agents.agy.translate import AgyTranslator
from tg_bridge.agents.base import SessionSpec
from tg_bridge.agents.defaults import build_default_registry
from tg_bridge.agents.events import (
    SessionStarted,
    StatusEvent,
    TextEvent,
    ToolEnd,
    ToolStart,
    TurnResult,
    TurnStatus,
    UsageEvent,
)
from tg_bridge.clock import SystemClock
from tg_bridge.config import BACKEND_AGY, Config, LauncherSpec
from tg_bridge.logging_ import Logger


def _spec(
    *,
    mode: str = "acceptEdits",
    model: str | None = "gemini-4-hydrogen-high",
    resume_id: str | None = None,
    system_rules: str = "rules",
) -> SessionSpec:
    launcher = LauncherSpec(
        name="agy",
        backend=BACKEND_AGY,
        command="agy",
        argv=("agy",),
        config_dir="/tmp/agy",
    )
    return SessionSpec(
        thread_id=42,
        chat_id=-1001,
        topic="test",
        launcher=launcher,
        cwd="/tmp/proj",
        mode=mode,
        model=model,
        resume_id=resume_id,
        new_id=None,
        allow_rules=(),
        deny_tools=(),
        system_rules=system_rules,
        env={},
        errfile_dir="/tmp",
    )


class AgyConfigAndRegistryTests(unittest.TestCase):
    def test_config_parses_agy_agent_launcher(self):
        cfg = Config(
            {
                "agent_launchers": {
                    "agy": {
                        "backend": "agy",
                        "command": "/usr/local/bin/agy",
                        "models": ["gemini-4-hydrogen-high", "default"],
                    }
                }
            },
            home="/home/u",
        )
        spec = cfg.launcher_specs()["agy"]
        self.assertEqual(spec.backend, BACKEND_AGY)
        self.assertEqual(spec.config_dir, "/home/u/.gemini/antigravity-cli")
        self.assertEqual(cfg.launcher_models("agy"), ("gemini-4-hydrogen-high", "default"))

    def test_default_registry_includes_agy(self):
        cfg = Config({}, home="/home/u")
        reg = build_default_registry(cfg, Logger(""), SystemClock())
        self.assertIn(BACKEND_AGY, reg.names())
        backend = reg.get(BACKEND_AGY)
        self.assertIsInstance(backend, AgyBackend)
        self.assertEqual(backend.capabilities, AGY_CAPABILITIES)
        self.assertEqual(backend.modes(), AGY_MODES)
        self.assertEqual(backend.models(cfg), AGY_MODELS)
        self.assertIn("agy --conversation abc-123", backend.resume_hint("abc-123", "/tmp/p"))


class AgyArgsAndToolsTests(unittest.TestCase):
    def test_build_args_for_modes_and_resume(self):
        args = build_args(_spec(mode="acceptEdits", resume_id="cid-1", model="gemini-4-neon-high"))
        self.assertEqual(
            args,
            [
                "agy",
                "--input-format", "stream-json",
                "--output-format", "stream-json",
                "--disable-slash-commands",
                "--mode", "accept-edits",
                "--conversation", "cid-1",
                "--model", "gemini-4-neon-high",
            ],
        )
        bypass = build_args(_spec(mode="bypassPermissions", model="default"))
        self.assertIn("--dangerously-skip-permissions", bypass)
        self.assertNotIn("--model", bypass)
        plan = build_args(_spec(mode="plan", model=None))
        self.assertIn("--mode", plan)
        self.assertIn("plan", plan)

    def test_tool_labels(self):
        self.assertEqual(tool_label("run_command", {"CommandLine": "git status"}, "/tmp/proj"), "$ git status")
        self.assertEqual(tool_label("view_file", {"AbsolutePath": "/tmp/proj/src/a.py"}, "/tmp/proj"), "Read src/a.py")
        self.assertEqual(tool_label("write_to_file", {"TargetFile": "/tmp/proj/b.py"}, "/tmp/proj"), "Write b.py")
        self.assertEqual(tool_label("replace_file_content", {"TargetFile": "/tmp/proj/c.py"}, "/tmp/proj"), "Edit c.py")
        self.assertEqual(tool_label("call_mcp_tool", {"ServerName": "gh", "ToolName": "issue_read"}, None), "gh:issue_read")


class AgyTranslatorTests(unittest.TestCase):
    def test_stream_sequence_accumulates_text_tools_and_step_usage(self):
        tr = AgyTranslator(cwd="/tmp/proj", expected_id="conv-1")
        ev1 = tr.translate({
            "event": "init",
            "conversation_id": "conv-1",
            "init": {"cwd": "/tmp/proj", "permission_mode": "accept-edits", "model": "gemini-4-hydrogen-high"},
        })
        self.assertEqual(
            ev1,
            [SessionStarted(session_id="conv-1", model="gemini-4-hydrogen-high", mode="acceptEdits", cwd="/tmp/proj", resumed=True)],
        )

        # Tool ACTIVE then DONE
        t_start = tr.translate({
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "pytest -q"}},
            },
        })
        self.assertEqual(len(t_start), 1)
        self.assertIsInstance(t_start[0], ToolStart)
        self.assertEqual(t_start[0].label, "$ pytest -q")

        t_end = tr.translate({
            "event": "step_update",
            "step_update": {
                "step_index": 1,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "duration_seconds": 1.2,
                "tool_info": {"name": "run_command", "error": {"message": "exit code 1"}},
            },
        })
        self.assertEqual(t_end, [ToolEnd(tool_id="step-1", ok=False, detail="exit code 1")])

        # Streaming response deltas -> emitted on DONE
        self.assertEqual(tr.translate({
            "event": "step_update",
            "step_update": {"step_index": 2, "state": "ACTIVE", "step_type": "agent_response", "text_delta": "Hello "},
        }), [])
        txt = tr.translate({
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "agent_response",
                "text_delta": "world",
                "duration_seconds": 2.0,
                "usage": {"input_tokens": 100, "output_tokens": 20, "cache_read_tokens": 50},
            },
        })
        self.assertEqual(txt, [TextEvent(text="Hello world", final=False, item_id="step-2")])

        # Result uses per-step usage/duration rather than cumulative conversation totals
        res = tr.translate({
            "event": "result",
            "result": {
                "conversation_id": "conv-1",
                "status": "SUCCESS",
                "response": "Hello world",
                "duration_seconds": 999.0,
                "num_turns": 4,
                "usage": {"input_tokens": 9000, "output_tokens": 500, "cache_read_tokens": 2000},
            },
        })
        self.assertEqual(res[0], UsageEvent(input_tokens=100, output_tokens=20, cached_tokens=50, cost_usd=None, cost_known=False))
        self.assertEqual(
            res[1],
            TurnResult(status=TurnStatus.OK, answer="Hello world", duration_ms=3200, num_turns=4, subtype="success", error=None),
        )

    def test_rotated_conversation_emits_warning(self):
        tr = AgyTranslator(expected_id="missing-id")
        events = tr.translate({"event": "init", "conversation_id": "new-id", "init": {}})
        self.assertIsInstance(events[0], StatusEvent)
        self.assertEqual(events[1], SessionStarted(session_id="new-id", resumed=False))


class AgySessionTests(unittest.TestCase):
    def test_send_user_wraps_rules_once_and_rejects_images(self):
        written: list[dict] = []
        sess = AgySession(_spec(system_rules="Be brief."), lambda _e: None, logger=Logger(""), clock=SystemClock())
        sess.write = lambda obj: (written.append(obj) or True)  # type: ignore[method-assign]

        with self.assertRaises(ValueError):
            sess.send_user("hi", images=("/tmp/a.png",))

        sess.send_user("first")
        sess.send_user("second")
        self.assertEqual(len(written), 2)
        self.assertIn("<tg-bridge-rules>\nBe brief.\n</tg-bridge-rules>", written[0]["message"]["content"])
        self.assertTrue(written[0]["message"]["content"].endswith("first"))
        self.assertEqual(written[1]["message"]["content"], "second")
