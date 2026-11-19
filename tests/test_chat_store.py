import os
import uuid
from datetime import datetime, timedelta, timezone

from langchain_core.runnables import RunnableLambda
from sqlalchemy import select

from app.db.models import Feedback
from app.rag.chat_store import delete_inactive_sessions, find_inactive_sessions, open_chat_store
from app.rag.memory import create_conversation_chain
from app.services.feedback import redact_old_feedback
from tests.db_testcase import ROOT, DatabaseTestCase

# Reports how many earlier messages it received, so memory is observable.
HISTORY_COUNTER = RunnableLambda(lambda inputs: f"history={len(inputs.get('chat_history', []))}")


class ChatStoreTests(DatabaseTestCase):
    """Chat memory uses its own connection pool, so rows are cleaned up explicitly."""

    def setUp(self):
        super().setUp()
        self.url = os.environ["TEST_DATABASE_URL"]
        self.saver, self.pool = open_chat_store(self.url)
        self.session_ids: list[str] = []

    def tearDown(self):
        for session_id in self.session_ids:
            self.saver.delete_thread(session_id)
        self.pool.close()
        super().tearDown()

    def _new_session(self) -> str:
        session_id = f"test-{uuid.uuid4()}"
        self.session_ids.append(session_id)
        return session_id

    @staticmethod
    def _ask(chain, session_id):
        return chain.invoke(
            {"question": "Hello", "language": "en"},
            config={"configurable": {"session_id": session_id}},
        )["answer"]

    def test_conversation_survives_restart(self):
        session_id = self._new_session()
        chain = create_conversation_chain(HISTORY_COUNTER, checkpointer=self.saver)
        self.assertEqual(self._ask(chain, session_id), "history=0")
        self.assertEqual(self._ask(chain, session_id), "history=2")

        # Simulate an API restart: close everything and open a fresh store + chain.
        self.pool.close()
        self.saver, self.pool = open_chat_store(self.url)
        restarted_chain = create_conversation_chain(HISTORY_COUNTER, checkpointer=self.saver)

        self.assertEqual(self._ask(restarted_chain, session_id), "history=4")

    def test_only_inactive_sessions_are_deleted(self):
        chain = create_conversation_chain(HISTORY_COUNTER, checkpointer=self.saver)
        old_session, recent_session = self._new_session(), self._new_session()
        self._ask(chain, old_session)
        self._ask(chain, recent_session)

        # Make the old session's messages 100 days old.
        old_ts = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat()
        with self.pool.connection() as conn:
            conn.execute(
                "UPDATE checkpoints SET checkpoint = jsonb_set(checkpoint, '{ts}', to_jsonb(%s::text)) "
                "WHERE thread_id = %s",
                (old_ts, old_session),
            )

        inactive = find_inactive_sessions(self.pool, days=90)
        self.assertIn(old_session, inactive)
        self.assertNotIn(recent_session, inactive)

        self.assertGreaterEqual(delete_inactive_sessions(self.saver, self.pool, days=90), 1)
        self.assertEqual(self._ask(chain, old_session), "history=0")      # history gone
        self.assertEqual(self._ask(chain, recent_session), "history=2")   # history kept

    def test_alembic_ignores_chat_tables(self):
        # The chat tables exist now (setUp ran setup()). If Alembic did not ignore them,
        # `alembic check` would report them as removed and future migrations would DROP them.
        from alembic import command
        from alembic.config import Config

        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("sqlalchemy.url", self.url.replace("%", "%%"))
        command.check(config)  # raises if models and database differ


class FeedbackRetentionTests(DatabaseTestCase):
    def test_old_feedback_loses_chat_text_but_keeps_rating(self):
        old = Feedback(session_id="s-old", helpful=False, comment="Wrong price", question="Q?", answer="A.",
                       created_at=datetime.now(timezone.utc) - timedelta(days=91))
        recent = Feedback(session_id="s-new", helpful=True, question="Q2?", answer="A2.")
        self.session.add_all([old, recent])
        self.session.commit()

        self.assertEqual(redact_old_feedback(self.session, days=90), 1)

        old, recent = (self.session.scalars(select(Feedback).where(Feedback.session_id == s)).one()
                       for s in ("s-old", "s-new"))
        self.assertIsNone(old.question)
        self.assertIsNone(old.answer)
        self.assertFalse(old.helpful)
        self.assertEqual(old.comment, "Wrong price")
        self.assertEqual(recent.question, "Q2?")
