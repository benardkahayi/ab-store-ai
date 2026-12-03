from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.database import get_session
from app.db.models import Feedback
from app.main import app
from tests.db_testcase import DatabaseTestCase


class FeedbackAPITests(DatabaseTestCase):
    def setUp(self):
        super().setUp()
        app.dependency_overrides[get_session] = lambda: self.session
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        super().tearDown()

    def _send(self, **overrides):
        body = {
            "session_id": "chat-42",
            "helpful": False,
            "comment": "  Did not answer my question about customs  ",
            "question": "Who pays customs for air shipping?",
            "answer": "Sea shipping includes customs and clearance.",
            "language": "en",
            **overrides,
        }
        return self.client.post("/api/feedback", json=body)

    def test_saves_feedback_and_thanks_in_customer_language(self):
        response = self._send(language="SW")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"received": True, "message": "Asante kwa maoni yako."})
        saved = self.session.scalars(select(Feedback)).one()
        self.assertFalse(saved.helpful)
        self.assertEqual(saved.session_id, "chat-42")
        self.assertEqual(saved.comment, "Did not answer my question about customs")
        self.assertEqual(saved.language, "sw")

    def test_only_session_and_rating_are_required(self):
        response = self.client.post("/api/feedback", json={"session_id": "chat-1", "helpful": True})

        self.assertEqual(response.status_code, 200)
        saved = self.session.scalars(select(Feedback)).one()
        self.assertTrue(saved.helpful)
        self.assertIsNone(saved.comment)
        self.assertEqual(saved.language, "en")

    def test_rejects_invalid_input(self):
        for overrides in [
            {"session_id": ""},
            {"helpful": "maybe"},
            {"comment": "x" * 1001},
            {"answer": "x" * 8001},
            {"language": "fr"},
        ]:
            with self.subTest(overrides=overrides):
                self.assertEqual(self._send(**overrides).status_code, 422)
        self.assertEqual(self.session.scalar(select(func.count()).select_from(Feedback)), 0)
