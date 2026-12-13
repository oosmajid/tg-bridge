"""Tests for the v2 overhaul: ChatPolicy, Outbox, Inbox claimed recovery, Codex/Agy parity, RTL render, and cockpit commands."""

import os
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from tests.fakes.clock import FakeClock
from tests.fakes.telegram import FakeTelegram
from tests.support import TempHome
from tg_bridge.agents.agy.backend import AGY_MODELS, AgyBackend, parse_conversations_output, parse_models_output
from tg_bridge.agents.agy.session import build_args as agy_build_args
from tg_bridge.agents.agy.tools import tool_label as agy_tool_label
from tg_bridge.agents.agy.translate import AgyTranslator
from tg_bridge.agents.base import SessionSpec
from tg_bridge.agents.codex import approvals as codex_approvals
from tg_bridge.agents.codex.backend import CODEX_DEFAULT_MODELS, CodexBackend
from tg_bridge.agents.codex.translate import RESUME as CODEX_RESUME
from tg_bridge.agents.codex.translate import CodexTranslator
from tg_bridge.agents.events import ApprovalRequest, Decision, SessionStarted, StatusEvent, TurnResult, TurnStatus
from tg_bridge.app import App
from tg_bridge.bot.commands.base import Command, CommandContext, CommandDeps, CommandRegistry
from tg_bridge.bot.commands.diff import _dir_identity, _read_confined_file, parse_porcelain_z
from tg_bridge.bot.commands.doctor import _safe_proxy_label
from tg_bridge.bot.commands.info import launcher_state
from tg_bridge.bot.inbound import Disposition, MessageHandler
from tg_bridge.config import BACKEND_AGY, Config, LauncherSpec
from tg_bridge.core import cards, process_tree
from tg_bridge.core.handoff import HandoffService
from tg_bridge.core.launcher_switch import LauncherSwitch
from tg_bridge.core.outbox_drain import KIND_ANSWER, OutboxDrainer
from tg_bridge.core.removals import Removals
from tg_bridge.core.speech import EN_FEMALE_VOICE, EN_MALE_VOICE, FEMALE_VOICE, MALE_VOICE, _detail, voice_for_text
from tg_bridge.core.turn_listeners import SessionRecorder
from tg_bridge.daemon.inbox import GROUP_KEY
from tg_bridge.feed.format import status_text
from tg_bridge.logging_ import Logger
from tg_bridge.paths import Paths
from tg_bridge.store.artifacts import ArtifactRepo, normalize_search
from tg_bridge.store.asks import AskRepo
from tg_bridge.store.db import Database
from tg_bridge.store.forget import TopicForget
from tg_bridge.store.inbox import STATE_CLAIMED, STATE_DONE, STATE_PENDING, InboxRepo
from tg_bridge.store.kv import KvRepo
from tg_bridge.store.outbox import OutboxRepo
from tg_bridge.store.rules import RuleRepo
from tg_bridge.store.sessions import HistoryRepo, SessionRepo
from tg_bridge.telegram.answers import AnswerSender
from tg_bridge.telegram.client import HttpTelegramClient
from tg_bridge.telegram.messenger import Messenger
from tg_bridge.telegram.policy import ChatPolicy, assert_chat_allowed
from tg_bridge.telegram.proxy import OpenerCache
from tg_bridge.telegram.ratelimit import RateGate
from tg_bridge.telegram.render import md_to_html, render_answer_html
from tg_bridge.telegram.upload import Uploader, UploadRefused


class PolicyAndUploadTests(unittest.TestCase):
    def test_uploader_enforces_allowed_chat_id(self) -> None:
        with TempHome() as home:
            paths = Paths.from_home(home.home)
            uploader = Uploader(paths, OpenerCache(lambda: None), Logger(paths.log))
            with patch.dict(os.environ, {"TG_ALLOWED_CHAT_ID": "-100999"}):
                with self.assertRaisesRegex(ValueError, "restricted"):
                    uploader.send_doc_bytes(-100111, 1, b"hi", "a.txt", "text/plain")

    def test_chat_policy_matches_explicit_group(self) -> None:
        policy = ChatPolicy(allowed_chat="-10042")
        self.assertTrue(policy.allows_chat(-10042))
        self.assertFalse(policy.allows_chat(-10099))
        with self.assertRaises(ValueError):
            assert_chat_allowed(-10099, allowed_chat="-10042")


class OutboxAndInboxRecoveryTests(unittest.TestCase):
    def test_claimed_orphans_reclaimed_unless_active(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                repo = InboxRepo(db, clock)
                repo.ingest(101, {"update_id": 101}, thread_id=10, chat_id=-1)
                repo.ingest(102, {"update_id": 102}, thread_id=20, chat_id=-1)
                repo.claim_many([101, 102])
                self.assertEqual(repo.get(101).state, STATE_CLAIMED)
                reclaimed = repo.reclaim_orphans(active_threads={10})
                self.assertEqual(reclaimed, 1)
                self.assertEqual(repo.get(101).state, STATE_DONE)
                self.assertEqual(repo.get(102).state, STATE_PENDING)
            finally:
                db.close()

    def test_outbox_backoff_and_mark_sent(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                outbox = OutboxRepo(db, clock)
                row_id = outbox.enqueue(-1001, 42, "answer", {"text": "hello"})
                self.assertEqual(outbox.pending_count(), 1)
                due = outbox.due()
                self.assertEqual(len(due), 1)
                self.assertTrue(outbox.record_failure(row_id, 0, "proxy down"))
                self.assertEqual(outbox.due(), [])
                clock.advance(6.0)
                self.assertEqual(len(outbox.due()), 1)
                outbox.mark_sent(row_id)
                self.assertEqual(outbox.pending_count(), 0)
            finally:
                db.close()


class CodexParityTests(unittest.TestCase):
    def test_codex_resume_transient_error_is_not_resume_failed(self) -> None:
        tr = CodexTranslator()
        transient = tr.translate({"id": 0, "error": {"code": -32000, "message": "upstream 503 timeout"}},
                                 method=CODEX_RESUME)
        self.assertEqual(len(transient), 1)
        self.assertIsInstance(transient[0], TurnResult)
        self.assertFalse(transient[0].resume_failed)

        missing = tr.translate({"id": 0, "error": {"code": -32000, "message": "Thread abc not found"}},
                               method=CODEX_RESUME)
        self.assertTrue(missing[0].resume_failed)

    def test_codex_request_user_input_maps_to_question_card(self) -> None:
        req = codex_approvals.request_from_frame(
            codex_approvals.USER_INPUT_METHOD,
            {"questions": [{"id": "q_db", "question": "Which DB?", "options": [{"label": "SQLite"}, {"label": "Postgres"}]}]},
            77,
        )
        self.assertIsNotNone(req)
        assert req is not None
        self.assertEqual(req.kind, "question")
        self.assertEqual(req.questions[0].options, ("SQLite", "Postgres"))
        res = codex_approvals.result_for(req, Decision.ALLOW_ONCE, answers={"Which DB?": "SQLite"})
        self.assertEqual(res, {"answers": {"q_db": {"answers": ["SQLite"]}}})

    def test_codex_backend_defaults_and_resume_hint(self) -> None:
        backend = CodexBackend(logger=Logger(""), clock=FakeClock())
        self.assertEqual(backend.models(Config({}, home="/tmp")), CODEX_DEFAULT_MODELS)
        self.assertIn("codex resume th-1", backend.resume_hint("th-1", "/tmp/work"))
        self.assertTrue(backend.capabilities.questions)

    def test_codex_file_change_card_renders_paths_not_raw_json(self) -> None:
        req = ApprovalRequest(
            approval_id="rpc:1", kind="file", tool="fileChange",
            input={"paths": ["/tmp/a.py", "/tmp/b.py"], "reason": "apply patch"},
            summary="✏️ a.py, b.py", choices=frozenset({Decision.ALLOW_ONCE, Decision.DENY}),
        )
        text = cards._card_text(req)
        self.assertIn("• /tmp/a.py", text)
        self.assertNotIn('{"paths":', text)


class AgyParityTests(unittest.TestCase):
    def test_agy_effort_tools_and_parsers(self) -> None:
        launcher = LauncherSpec("agy", BACKEND_AGY, "agy", ("agy",), "/tmp/agy")
        spec = SessionSpec(
            thread_id=1, chat_id=-1, topic="t", launcher=launcher, cwd="/tmp/p", mode="bypassPermissions",
            model="gemini-4-neon-high", resume_id=None, new_id=None, allow_rules=(), deny_tools=(),
            system_rules="", env={}, errfile_dir="/tmp", effort="high",
        )
        argv = agy_build_args(spec)
        self.assertIn("--effort", argv)
        self.assertIn("high", argv)
        self.assertEqual(agy_tool_label("read_file", {"Path": "/tmp/p/a.py"}, "/tmp/p"), "Read a.py")
        self.assertEqual(agy_tool_label("edit_file", {"Path": "/tmp/p/a.py"}, "/tmp/p"), "Edit a.py")
        self.assertEqual(agy_tool_label("swarm", {"action": "add", "name": "reviewer"}, "/tmp/p"), "Swarm add reviewer")

        models = parse_models_output("Fetching available models...\ngemini-4-neon-high\tGemini 4 Neon\nclaude-opus-5-5-high\tOpus\n")
        self.assertEqual(models, ("gemini-4-neon-high", "claude-opus-5-5-high", "default"))

        convs = parse_conversations_output(
            "4f5744f8-51f8-4a94-8ece-4e9be648382e  544.0 KB  2026-11-23 15:58  idle    تست فارسی\n",
            frozenset(), 10,
        )
        self.assertEqual(len(convs), 1)
        self.assertEqual(convs[0].title, "تست فارسی")

    def test_agy_result_only_conversation_id_emits_session_started_and_warning_renders(self) -> None:
        tr = AgyTranslator(expected_id="old-id")
        events = tr.translate({"event": "result", "result": {"conversation_id": "new-id", "status": "SUCCESS", "response": "ok"}})
        self.assertIsInstance(events[0], StatusEvent)
        self.assertIn("⚠️", status_text(events[0]) or "")
        self.assertEqual(events[1], SessionStarted(session_id="new-id", resumed=False))


class RenderAndBilingualTests(unittest.TestCase):
    def test_markdown_link_with_underscores_is_not_corrupted(self) -> None:
        md = "مشاهده [راهنما](https://example.org/_docs_/v1)"
        out = md_to_html(md)
        self.assertIn('<a href="https://example.org/_docs_/v1">راهنما</a>', out)
        self.assertNotIn("<i>docs</i>", out)

    def test_rich_answer_html_supports_lang_blockquote_strike_and_persian_bidi(self) -> None:
        md = "> نقل‌قول مهم\n\nفایل `src/app.py` با ~~قدیمی~~ جدید شد.\n\n```python\nx = 1\n```"
        out = render_answer_html(md)
        self.assertIn("<blockquote>", out)
        self.assertIn("<s>قدیمی</s>", out)
        self.assertIn('<pre><code class="language-python">x = 1</code></pre>', out)
        self.assertIn("\u2066<code>src/app.py</code>\u2069", out)

    def test_bilingual_voice_detection(self) -> None:
        self.assertEqual(voice_for_text("سلام دنیا", FEMALE_VOICE), FEMALE_VOICE)
        self.assertEqual(voice_for_text("Hello world, build passed.", FEMALE_VOICE), EN_FEMALE_VOICE)
        self.assertEqual(voice_for_text("Tests are green now.", MALE_VOICE), EN_MALE_VOICE)


class MiscPhase0AndCockpitTests(unittest.TestCase):
    def test_command_registry_ignores_other_bot_mentions(self) -> None:
        reg = CommandRegistry()
        seen: list[str] = []
        reg.register(Command("stop", "stop", lambda ctx, args: seen.append(args)))
        reg.set_bot_username("my_bridge_bot")
        self.assertFalse(reg.dispatch(None, -1, 1, "t", "/stop@OtherBot"))  # type: ignore[arg-type]
        self.assertEqual(seen, [])
        self.assertTrue(reg.dispatch(None, -1, 1, "t", "/stop@my_bridge_bot now"))  # type: ignore[arg-type]
        self.assertEqual(seen, ["now"])

    def test_messenger_rename_throttle_is_per_topic(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            tg = FakeTelegram(clock)
            m = Messenger(tg, Logger(os.path.join(home.state, "b.log")), clock)
            m.rename_topic(-1001, 10, "same")
            m.rename_topic(-1001, 20, "same")
            edits = [c.params["message_thread_id"] for c in tg.calls if c.method == "editForumTopic"]
            self.assertEqual(edits, [10, 20])

    def test_reply_context_prepends_quoted_message(self) -> None:
        msg = {"reply_to_message": {"from": {"first_name": "Majid"}, "text": "خط اول کد"}}
        out = MessageHandler._with_reply_context(msg, "این رو اصلاح کن")
        self.assertIn("[Replying to Majid: خط اول کد]", out)
        self.assertTrue(out.endswith("این رو اصلاح کن"))

    def test_artifact_persian_normalized_search_and_cockpit_commands(self) -> None:
        self.assertEqual(normalize_search("كلاس ۱۲۳ ي"), "کلاس 123 ی")
        with TempHome() as home:
            paths = Paths.from_home(home.home)
            cfg = Config({"allow_user_ids": [1], "default_topic": {"launcher": "claude", "cwd": home.home}}, home=home.home)
            clock = FakeClock(2000.0)
            tg = FakeTelegram(clock)
            app = App.build(paths, cfg, telegram=tg, clock=clock)
            try:
                app.sessions.ensure(10, "proj", "claude", home.home, "default", backend="codex")
                art = ArtifactRepo(app.db, clock)
                art.record_exchange(10, turn_id=1, backend="codex", prompt="بررسی كد API", answer="انجام شد", changed_files=["a.py"])
                hits = art.search("کد api", thread_id=10)
                self.assertEqual(len(hits), 1)
                for cmd_name in ("board", "doctor", "diff", "files", "effort", "history", "search", "last", "fork"):
                    self.assertIsNotNone(app.commands.find(cmd_name), f"/{cmd_name} not registered")
            finally:
                app.close()

    def test_process_tree_works_on_current_os(self) -> None:
        anc = process_tree._ancestry()
        self.assertIn(os.getpid(), anc)


class AstraReviewRegressionTests(unittest.TestCase):
    def test_doctor_proxy_label_strips_credentials(self) -> None:
        label = _safe_proxy_label("http://alice:supersecret@127.0.0.1:7890/path?token=xyz")
        self.assertEqual(label, "http://127.0.0.1:7890 (auth)")
        self.assertNotIn("alice", label)
        self.assertNotIn("supersecret", label)
        self.assertNotIn("xyz", label)

    def test_speech_detail_and_agy_tool_label_redact_secrets(self) -> None:
        err = _detail("failed via http://user:pass@10.0.0.1:8080/x")
        self.assertNotIn("user:pass", err)
        self.assertIn("<redacted>@", err)
        url_label = agy_tool_label("read_url_content", {"Url": "https://bob:secret@example.com/a"}, "/tmp")
        self.assertEqual(url_label, "WebFetch example.com")
        self.assertNotIn("secret", url_label)
        cmd_label = agy_tool_label("run_command", {"CommandLine": "curl -H 'Authorization: Bearer tok123' https://u:p@host"}, "/tmp")
        self.assertNotIn("tok123", cmd_label)
        self.assertNotIn("u:p@", cmd_label)

    def test_inbox_enforces_learned_group_key_without_env(self) -> None:
        with TempHome() as home:
            paths = Paths.from_home(home.home)
            cfg = Config({"allow_user_ids": [1], "default_topic": {"launcher": "claude", "cwd": home.home}}, home=home.home)
            clock = FakeClock(1000.0)
            app = App.build(paths, cfg, telegram=FakeTelegram(clock), clock=clock)
            try:
                app.kv.set(GROUP_KEY, "-100111")
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("TG_ALLOWED_CHAT_ID", None)
                    foreign = {
                        "update_id": 501,
                        "message": {"chat": {"id": -100999, "type": "supergroup"}, "message_thread_id": 55,
                                    "from": {"id": 1}, "text": "hi"},
                    }
                    app.inbox.ingest_update(foreign)
                    app.inbox.process_update(foreign)
                    self.assertEqual(app.kv.get(GROUP_KEY), "-100111")
                    self.assertIsNone(app.sessions.get(55))
            finally:
                app.close()

    def test_forget_cleans_outbox_artifacts_and_lmodel(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                sessions = SessionRepo(db, clock)
                history = HistoryRepo(db, clock)
                rules = RuleRepo(db, clock)
                asks = AskRepo(db, clock)
                inbox = InboxRepo(db, clock)
                kv = KvRepo(db)
                outbox = OutboxRepo(db, clock)
                artifacts = ArtifactRepo(db, clock)
                sessions.ensure(10, "t", "claude", "/tmp")
                outbox.enqueue(-1, 10, "answer", {"text": "x"})
                artifacts.record_exchange(10, turn_id=1, backend="agy", prompt="p", answer="a", session_id="s1")
                kv.set("lmodel:10:agy", "gemini-4-neon-high")
                kv.set("lmodel:20:agy", "keep-other-thread")
                forget = TopicForget(db=db, sessions=sessions, history=history, rules=rules, asks=asks,
                                     inbox=inbox, kv=kv, outbox=outbox, artifacts=artifacts)
                forget.forget_topic(10)
                self.assertEqual(outbox.pending_count(), 0)
                self.assertEqual(artifacts.recent_exchanges(10), [])
                self.assertIsNone(kv.get("lmodel:10:agy"))
                self.assertEqual(kv.get("lmodel:20:agy"), "keep-other-thread")
            finally:
                db.close()

    def test_codex_model_not_found_is_not_resume_failed_and_secret_rejected(self) -> None:
        tr = CodexTranslator()
        ev = tr.translate({"id": 0, "error": {"code": -32000, "message": "model gpt-x not found"}}, method=CODEX_RESUME)
        self.assertFalse(ev[0].resume_failed)
        self.assertIsNone(codex_approvals.request_from_frame(
            codex_approvals.USER_INPUT_METHOD,
            {"questions": [{"id": "q1", "question": "API Key?", "isSecret": True}]},
            88,
        ))
        dup = codex_approvals.request_from_frame(
            codex_approvals.USER_INPUT_METHOD,
            {"questions": [{"id": "q1", "question": "Pick one"}, {"id": "q2", "question": "Pick one"}]},
            89,
        )
        assert dup is not None
        self.assertEqual(len({q.text for q in dup.questions}), 2)

    def test_diff_porcelain_z_and_confined_file_reader(self) -> None:
        raw = b" M tests/test_cmd_info.py\x00R  new name.py\x00old name.py\x00"
        self.assertEqual(parse_porcelain_z(raw), [(" M", "tests/test_cmd_info.py"), ("R ", "new name.py")])
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as outside:
            good = os.path.join(root, "ok.txt")
            secret = os.path.join(outside, "secret.txt")
            link = os.path.join(root, "link.txt")
            with open(good, "wb") as f:
                f.write(b"hello")
            with open(secret, "wb") as f:
                f.write(b"topsecret")
            os.symlink(secret, link)
            self.assertEqual(_read_confined_file(root, "ok.txt"), b"hello")
            with self.assertRaises(UploadRefused):
                _read_confined_file(root, "link.txt")
            with self.assertRaises(UploadRefused):
                _read_confined_file(root, "../secret.txt")

    def test_heading_with_bold_renders_balanced_html(self) -> None:
        html = render_answer_html("# **عنوان مهم**\n\nمتن معمولی")
        self.assertIn("<b>عنوان مهم</b>", html)
        self.assertNotIn("<b><b>", html)
        self.assertEqual(html.count("<b>"), html.count("</b>"))

    def test_answer_sender_queues_only_failed_remainder_chunks(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            tg = FakeTelegram(clock)
            calls = 0
            orig_call = tg.call

            def flaky_call(method: str, **params):
                nonlocal calls
                if method == "sendMessage":
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("transient network drop")
                return orig_call(method, **params)

            tg.call = flaky_call  # type: ignore[method-assign]
            logger = Logger(os.path.join(home.state, "b.log"))
            messenger = Messenger(tg, logger, clock)
            queued: list[str] = []
            uploader = Uploader(Paths.from_home(home.home), OpenerCache(lambda: None), logger)
            sender = AnswerSender(tg, uploader, messenger, logger, clock,
                                  on_failed=lambda c, t, b: queued.append(b))
            body = ("A" * 2800) + "\n\n" + ("B" * 2800)
            ok = sender.send_answer(-1001, 10, body, doc_threshold=20000)
            self.assertFalse(ok)
            self.assertEqual(len(queued), 1)
            self.assertNotIn("AAAA", queued[0])
            self.assertIn("BBBB", queued[0])

    def test_handoff_filters_artifacts_by_session_id(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                kv = KvRepo(db)
                art = ArtifactRepo(db, clock)
                art.record_exchange(10, turn_id=1, backend="agy", prompt="old secret", answer="old ans", session_id="s-old")
                art.record_exchange(10, turn_id=2, backend="agy", prompt="new task", answer="new ans", session_id="s-new")
                spec = LauncherSpec("agy", BACKEND_AGY, "agy", ("agy",), "/tmp")
                from tg_bridge.agents.defaults import build_default_registry
                reg = build_default_registry(Config({}, home=home.home), Logger(""), clock)
                hs = HandoffService(kv, reg, Logger(""), artifacts=art)
                self.assertTrue(hs.prepare(10, BACKEND_AGY, spec, "s-new", "/tmp"))
                digest = hs.peek(10) or ""
                self.assertIn("new task", digest)
                self.assertNotIn("old secret", digest)
            finally:
                db.close()

    def test_launcher_switch_default_clears_saved_model_and_config_prefers_exact_command(self) -> None:
        cfg = Config({
            "launchers": {"fast": "claude", "claude": "custom-claude"},
            "agent_launchers": {"agy": {"backend": "agy", "command": "agy"}},
            "default_topic": {"launcher": "claude"},
        }, home="/tmp")
        self.assertEqual(cfg.resolve_launcher("", "claude", "").name, "fast")
        self.assertEqual(launcher_state(cfg, None, "t"), ("fast", "claude"))

        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                sessions = SessionRepo(db, clock)
                history = HistoryRepo(db, clock)
                kv = KvRepo(db)
                from tg_bridge.agents.defaults import build_default_registry
                reg = build_default_registry(cfg, Logger(""), clock)
                hs = HandoffService(kv, reg, Logger(""))
                sw = LauncherSwitch(cfg, sessions, history, hs, reg, kv=kv)
                sessions.ensure(10, "t", "claude", home.home)
                sessions.set_launcher_pick(10, "agy")
                sessions.set_backend(10, "agy")
                kv.set("lmodel:10:agy", "stale-model")
                sessions.set_model(10, "")  # user explicitly cleared to default
                sw.set(10, "t", None, "fast")
                self.assertIsNone(kv.get("lmodel:10:agy"))
            finally:
                db.close()

    def test_foreign_bot_command_dropped_not_enqueued(self) -> None:
        with TempHome() as home:
            paths = Paths.from_home(home.home)
            cfg = Config({"allow_user_ids": [1], "default_topic": {"launcher": "claude", "cwd": home.home}}, home=home.home)
            clock = FakeClock(1000.0)
            app = App.build(paths, cfg, telegram=FakeTelegram(clock), clock=clock)
            try:
                app.commands.set_bot_username("my_bridge_bot")
                app.sessions.ensure(10, "t", "claude", home.home)
                msg = {"chat": {"id": -1001, "type": "supergroup"}, "message_thread_id": 10,
                       "from": {"id": 1}, "text": "/status@OtherBot"}
                disp = app.handler.continue_message(msg, "/status@OtherBot")
                self.assertIs(disp, Disposition.DONE)
                self.assertFalse(app.dispatcher.busy(10))
            finally:
                app.close()

    def test_agy_discover_models_is_cached(self) -> None:
        clock = FakeClock(100.0)
        backend = AgyBackend(logger=Logger(""), clock=clock)
        fake_proc = subprocess.CompletedProcess(args=["agy", "models"], returncode=0,
                                                stdout="m1\tM1\n", stderr="")
        with patch("subprocess.run", return_value=fake_proc) as mocked:
            first = backend.discover_models(("agy",))
            second = backend.discover_models(("agy",))
            self.assertEqual(first, ("m1", "default"))
            self.assertEqual(second, ("m1", "default"))
            self.assertEqual(mocked.call_count, 1)
            clock.advance(301.0)
            backend.discover_models(("agy",))
            self.assertEqual(mocked.call_count, 2)

    def test_learned_group_blocks_private_chat_and_outbound_transports(self) -> None:
        with TempHome() as home:
            paths = Paths.from_home(home.home)
            cfg = Config({"allow_user_ids": [1], "default_topic": {"launcher": "claude", "cwd": home.home}}, home=home.home)
            clock = FakeClock(1000.0)
            app = App.build(paths, cfg, telegram=FakeTelegram(clock), clock=clock)
            try:
                app.kv.set(GROUP_KEY, "-100111")
                with patch.dict(os.environ, {}, clear=False):
                    os.environ.pop("TG_ALLOWED_CHAT_ID", None)
                    priv = {
                        "update_id": 601,
                        "message": {"chat": {"id": 999, "type": "private"}, "message_thread_id": 10,
                                    "from": {"id": 1}, "text": "/history"},
                    }
                    app.inbox.ingest_update(priv)
                    app.inbox.process_update(priv)
                    self.assertIsNone(app.sessions.get(10))
                    client = HttpTelegramClient(paths, clock, Logger(paths.log), RateGate(clock),
                                                OpenerCache(lambda: None), allowed_chat=lambda: app.kv.get(GROUP_KEY))
                    with self.assertRaisesRegex(ValueError, "restricted"):
                        client.call("sendMessage", chat_id=999, text="leak")
                    uploader = Uploader(paths, OpenerCache(lambda: None), Logger(paths.log),
                                        allowed_chat=lambda: app.kv.get(GROUP_KEY))
                    with self.assertRaisesRegex(ValueError, "restricted"):
                        uploader.send_doc_bytes(999, 10, b"x", "a.txt", "text/plain")
            finally:
                app.close()

    def test_diff_confined_reader_rejects_swapped_root_directory(self) -> None:
        with tempfile.TemporaryDirectory() as parent:
            ws = os.path.join(parent, "ws")
            other = os.path.join(parent, "other")
            os.mkdir(ws)
            os.mkdir(other)
            with open(os.path.join(ws, "a.txt"), "wb") as f:
                f.write(b"safe")
            with open(os.path.join(other, "a.txt"), "wb") as f:
                f.write(b"secret")
            real_ws = os.path.realpath(ws)
            dev_ino = _dir_identity(real_ws)
            self.assertEqual(_read_confined_file(real_ws, "a.txt", expected_dev_ino=dev_ino), b"safe")
            os.rename(real_ws, real_ws + ".old")
            os.symlink(os.path.realpath(other), real_ws)
            with self.assertRaises(UploadRefused):
                _read_confined_file(real_ws, "a.txt", expected_dev_ino=dev_ino)

    def test_outbox_retry_persists_remainder_refuses_truncation_and_skips_forgotten(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            paths = Paths.from_home(home.home)
            db = Database(paths)
            try:
                outbox = OutboxRepo(db, clock)
                tg = FakeTelegram(clock)
                calls = 0
                orig_call = tg.call

                def flaky(method: str, **params):
                    nonlocal calls
                    if method == "sendMessage":
                        calls += 1
                        if calls == 2:
                            raise RuntimeError("drop chunk 2")
                    return orig_call(method, **params)

                tg.call = flaky  # type: ignore[method-assign]
                logger = Logger(paths.log)
                messenger = Messenger(tg, logger, clock)
                uploader = Uploader(paths, OpenerCache(lambda: None), logger)
                retry_sender = AnswerSender(tg, uploader, messenger, logger, clock, allow_truncate=False)
                cfg = Config({}, home=home.home)
                removals = Removals(clock)
                drainer = OutboxDrainer(outbox=outbox, answers=retry_sender, messenger=messenger,
                                        config=cfg, logger=logger, removals=removals)
                rid = outbox.enqueue(-1001, 10, KIND_ANSWER, {"text": ("A" * 2800) + "\n\n" + ("B" * 2800)})
                self.assertEqual(drainer.drain_once(), 0)
                clock.advance(10.0)
                due = outbox.due()
                self.assertEqual(len(due), 1)
                self.assertNotIn("AAAA", due[0].payload["text"])
                self.assertIn("BBBB", due[0].payload["text"])
                # Now mark thread 10 as removing -> drainer must skip it
                removals.begin(10)
                self.assertEqual(drainer.drain_once(), 0)
                # Large doc upload failure with allow_truncate=False must return False, not truncated plain text
                big = "X" * 25000
                self.assertFalse(retry_sender.send_answer(-1001, 10, big, doc_threshold=9000))
            finally:
                db.close()

    def test_unknown_bot_identity_blocks_mentions_and_atomic_inbox_active(self) -> None:
        reg = CommandRegistry(require_identity_for_mention=True)
        ran: list[str] = []
        reg.register(Command("new", "new", lambda ctx, args: ran.append(args)))
        self.assertTrue(reg.is_foreign_command("/new@OtherBot"))
        self.assertFalse(reg.dispatch(None, -1, 1, "t", "/new@OtherBot"))  # type: ignore[arg-type]
        self.assertEqual(ran, [])

        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                inbox = InboxRepo(db, clock)
                kv = KvRepo(db)
                inbox.ingest(701, {"update_id": 701}, thread_id=10, chat_id=-1)
                inbox.complete_with_active([701], "active:10", '{"chat_id": -1}')
                self.assertEqual(inbox.get(701).state, STATE_DONE)
                self.assertEqual(kv.get("active:10"), '{"chat_id": -1}')
            finally:
                db.close()

    def test_stale_recorder_cannot_overwrite_switched_backend_uuid_and_codex_agy_checks(self) -> None:
        with TempHome() as home:
            clock = FakeClock(1000.0)
            db = Database(Paths.from_home(home.home))
            try:
                sessions = SessionRepo(db, clock)
                history = HistoryRepo(db, clock)
                kv = KvRepo(db)
                sessions.ensure(10, "t", "claude", home.home, backend="claude")
                recorder = SessionRecorder(sessions=sessions, history=history, kv=kv, thread_id=10,
                                           text="hi", cwd=home.home, launcher="claude", backend="claude", known_uuid="")
                sessions.apply_backend_switch(10, "codex", "codex", "")
                recorder.remember("claude-uuid-999")
                self.assertEqual(sessions.get(10).uuid, "")
                self.assertEqual(sessions.get(10).backend, "codex")
            finally:
                db.close()
        tr = CodexTranslator()
        ev = tr.translate({"id": 0, "error": {"code": -32000, "message": "thread/resume: model not found"}}, method=CODEX_RESUME)
        self.assertFalse(ev[0].resume_failed)
        cmd = agy_tool_label("run_command", {"CommandLine": "curl -u alice:s3cr3t https://example.com"}, "/tmp")
        self.assertNotIn("alice:s3cr3t", cmd)
        self.assertIn("<redacted>", cmd)

    def test_rpc_timeout_and_async_outage_notice(self) -> None:
        from tg_bridge.daemon.poller import OUTAGE_NOTICE_SECONDS, POLL_RETRY_SECONDS, Poller
        from tg_bridge.telegram.client import REQUEST_TIMEOUT, RPC_TIMEOUT, TelegramError, _call_timeout

        self.assertEqual(_call_timeout("sendMessage", {}), RPC_TIMEOUT)
        self.assertEqual(_call_timeout("editMessageText", {}), RPC_TIMEOUT)
        self.assertEqual(_call_timeout("getUpdates", {"timeout": 50}), REQUEST_TIMEOUT)
        self.assertEqual(_call_timeout("getUpdates", {"timeout": 60}), 75)

        scheduled: list[object] = []
        with TempHome() as home:
            from tests.inbox_support import GROUP_CHAT, THREAD, InboxHarness
            from tg_bridge.clock import utc_stamp
            from tg_bridge.store.turns import TurnRepo

            h = InboxHarness(home)
            try:
                h.kv.set("group_id", str(GROUP_CHAT["id"]))
                h.sessions.ensure(THREAD, "side", "claude", "")
                stamp = utc_stamp(h.clock.now())
                TurnRepo(h.db).insert(THREAD, started=stamp, ended=stamp, status="ok")
                polls = OUTAGE_NOTICE_SECONDS // POLL_RETRY_SECONDS
                answers: list[object] = [TelegramError("getUpdates", None, "down") for _ in range(polls)] + [[]]

                class _Client:
                    def call(self, method: str, feed: bool = False, **params: object) -> object:
                        if method != "getUpdates":
                            return h.tg.call(method, feed=feed, **params)
                        ans = answers.pop(0) if answers else []
                        if isinstance(ans, BaseException):
                            raise ans
                        return ans

                poller = Poller(
                    telegram=_Client(), inbox=h.service, kv=h.kv, sessions=h.sessions,
                    messenger=h.messenger, config=Config({"poll_seconds": 50}, home=home.home),
                    clock=h.clock, logger=h.logger, schedule_notice=scheduled.append,
                )
                for _ in range(polls + 1):
                    poller.poll_once()
                # Notice was scheduled asynchronously and has not blocked poll_once
                self.assertEqual(len(scheduled), 1)
                self.assertEqual(h.tg.texts(THREAD), [])
                scheduled[0]()  # type: ignore[operator]
                self.assertEqual(len(h.tg.texts(THREAD)), 1)
            finally:
                h.close()


if __name__ == "__main__":
    unittest.main()
