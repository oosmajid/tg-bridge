import os
import unittest
from unittest.mock import patch
from tests.test_inbox import InboxCase
from tests.inbox_support import CHAT, message_update, callback_update
from tg_bridge.telegram.client import HttpTelegramClient

class GroupScopeTests(InboxCase):
    def test_messages_outside_group_are_not_dispatched(self):
        with patch.dict(os.environ, {"TG_ALLOWED_CHAT_ID": "-999"}):
            update = message_update(99001, 1)
            self.h.service.ingest_update(update)
            self.h.service.process_update(update)
        self.assertEqual(self.h.messages.seen, [])
        self.assertEqual(self.h.state(99001), "done")

    def test_callbacks_outside_group_are_not_dispatched(self):
        with patch.dict(os.environ, {"TG_ALLOWED_CHAT_ID": "-999"}):
            update = callback_update(99002)
            self.h.service.ingest_update(update)
            self.h.service.process_update(update)
        self.assertEqual(self.h.callbacks.queries, [])
        self.assertEqual(self.h.state(99002), "done")

    def test_configured_group_is_dispatched(self):
        update = message_update(99003, 1)
        chat = str(update["message"]["chat"]["id"])
        with patch.dict(os.environ, {"TG_ALLOWED_CHAT_ID": chat}):
            self.h.service.ingest_update(update)
            self.h.service.process_update(update)
        self.assertEqual(len(self.h.messages.seen), 1)

    def test_outgoing_other_chat_is_rejected_before_network(self):
        client = object.__new__(HttpTelegramClient)
        with patch.dict(os.environ, {"TG_ALLOWED_CHAT_ID": "-999"}):
            with self.assertRaisesRegex(ValueError, "restricted"):
                client.call("sendMessage", chat_id=123, text="blocked")
