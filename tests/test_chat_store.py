import tempfile
import time
import unittest
import unittest.mock
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app.main import app
from app.rag.chat_store import ChatStore
from app.rag.memory import create_conversation_chain
from app.security import rate_limiter

SESSION = "customer-a-0123456789"
OTHER = "customer-b-0123456789"


def history_counter():
    return RunnableLambda(lambda inputs: f"history={len(inputs.get('chat_history', []))}")


class ChatStoreTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        self.db_path = Path(self._tmp.name) / "chat.db"

    def open_store(self, retention_days=30):
        store = ChatStore(self.db_path, retention_days=retention_days)
        self.addCleanup(store.close)
        return store

    def ask(self, store, session_id):
        chain = create_conversation_chain(history_counter(), checkpointer=store.saver)
        result = chain.invoke({"question": "Hello"}, config={"configurable": {"session_id": session_id}})
        store.after_turn(session_id)
        return result["answer"]

    def checkpoint_count(self, store, session_id):
        return store.conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", (session_id,)
        ).fetchone()[0]

    def test_history_survives_restart(self):
        first = self.open_store()
        self.assertEqual(self.ask(first, SESSION), "history=0")
        self.assertEqual(self.ask(first, SESSION), "history=2")
        first.close()

        after_restart = self.open_store()
        self.assertEqual(self.ask(after_restart, SESSION), "history=4")
        self.assertEqual(self.ask(after_restart, OTHER), "history=0")

    def test_keeps_one_checkpoint_per_conversation(self):
        store = self.open_store()
        for _ in range(5):
            self.ask(store, SESSION)
        self.assertEqual(self.checkpoint_count(store, SESSION), 1)
        self.assertEqual(self.ask(store, SESSION), "history=10")

    def test_purges_only_expired_conversations(self):
        store = self.open_store(retention_days=30)
        self.ask(store, SESSION)
        self.ask(store, OTHER)
        store.conn.execute(
            "UPDATE session_activity SET last_seen = ? WHERE thread_id = ?",
            (time.time() - 31 * 24 * 3600, SESSION),
        )

        self.assertEqual(store.purge_expired(), 1)
        self.assertEqual(self.checkpoint_count(store, SESSION), 0)
        self.assertEqual(self.ask(store, SESSION), "history=0")  # starts fresh
        self.assertEqual(self.ask(store, OTHER), "history=2")  # kept


class ChatHousekeepingFailureTests(unittest.TestCase):
    def test_reply_still_sent_if_housekeeping_fails(self):
        rate_limiter.reset()
        fake_chain = RunnableLambda(lambda inputs, config=None: "ok")
        broken_store = unittest.mock.Mock()
        broken_store.after_turn.side_effect = OSError("disk full")
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=RunnableLambda(lambda q: [])), \
                patch("app.main.get_chat_store", return_value=broken_store), \
                self.assertLogs("ab_store.api", level="ERROR"):
            response = TestClient(app).post("/api/support/chat", json={"question": "Hi"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "ok")


if __name__ == "__main__":
    unittest.main()
