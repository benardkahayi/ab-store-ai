import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app import config
from app.handoff import HandoffStore, build_email, new_handoff, send_handoff_email
from app.main import app
from app.security import rate_limiter

VALID_HANDOFF = {
    "issue_type": "payment",
    "customer_email": "customer@example.com",
    "summary": "Paid on Monday but order still shows unpaid.",
    "session_id": "customer-a-0123456789",
}


class HandoffEndpointTests(unittest.TestCase):
    def setUp(self):
        rate_limiter.reset()
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = HandoffStore(Path(self._tmp.name) / "handoffs.db")
        store_patch = patch("app.main.get_handoff_store", return_value=self.store)
        store_patch.start()
        self.addCleanup(store_patch.stop)
        self.client = TestClient(app)

    def test_handoff_is_saved_with_priority_and_session(self):
        with patch.object(config, "SMTP_HOST", ""):
            response = self.client.post("/api/support/handoff", json=VALID_HANDOFF)

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["recommended_channel"], "priority_human_support")
        self.assertFalse(payload["team_notified_by_email"])

        saved = self.store.get(payload["handoff_id"])
        self.assertEqual(saved["customer_email"], "customer@example.com")
        self.assertEqual(saved["session_id"], VALID_HANDOFF["session_id"])
        self.assertEqual(saved["priority"], 1)
        self.assertEqual(saved["status"], "open")

    def test_email_is_sent_in_background_when_smtp_configured(self):
        with patch.object(config, "SMTP_HOST", "smtp.example.com"), \
                patch.object(config, "SUPPORT_EMAIL", "team@example.com"), \
                patch("app.main.send_handoff_email") as send_email:
            response = self.client.post("/api/support/handoff", json=VALID_HANDOFF)

        self.assertTrue(response.json()["team_notified_by_email"])
        send_email.assert_called_once()
        record, store = send_email.call_args.args
        self.assertEqual(record.handoff_id, response.json()["handoff_id"])

    def test_rejects_invalid_email_and_header_injection(self):
        bad_email = self.client.post("/api/support/handoff", json={**VALID_HANDOFF, "customer_email": "not-an-email"})
        injected = self.client.post(
            "/api/support/handoff", json={**VALID_HANDOFF, "issue_type": "payment\nBcc: evil@example.com"}
        )
        self.assertEqual(bad_email.status_code, 422)
        self.assertEqual(injected.status_code, 422)

    def test_returns_503_when_handoff_cannot_be_saved(self):
        with patch.object(self.store, "save", side_effect=OSError("disk full")), \
                self.assertLogs("ab_store.api", level="ERROR"):
            response = self.client.post("/api/support/handoff", json=VALID_HANDOFF)
        self.assertEqual(response.status_code, 503)


class HandoffEmailTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.store = HandoffStore(Path(self._tmp.name) / "handoffs.db")
        self.record = new_handoff("refund", "buyer@example.com", "Wants refund for damaged goods.", None)
        self.store.save(self.record)

    def test_email_contents(self):
        with patch.object(config, "SUPPORT_EMAIL", "team@example.com"), patch.object(config, "SMTP_FROM", "bot@example.com"):
            message = build_email(self.record)
        self.assertIn("[PRIORITY]", message["Subject"])
        self.assertEqual(message["Reply-To"], "buyer@example.com")
        self.assertIn("damaged goods", message.get_content())

    def test_successful_send_marks_email_sent(self):
        with patch.object(config, "SMTP_HOST", "smtp.example.com"), \
                patch.object(config, "SUPPORT_EMAIL", "team@example.com"), \
                patch("app.handoff.smtplib.SMTP") as smtp:
            send_handoff_email(self.record, self.store)
        smtp.return_value.__enter__.return_value.send_message.assert_called_once()
        self.assertEqual(self.store.get(self.record.handoff_id)["email_sent"], 1)

    def test_smtp_failure_is_logged_and_record_kept(self):
        with patch.object(config, "SMTP_HOST", "smtp.example.com"), \
                patch.object(config, "SUPPORT_EMAIL", "team@example.com"), \
                patch("app.handoff.smtplib.SMTP", side_effect=OSError("connection refused")), \
                self.assertLogs("ab_store.handoff", level="ERROR"):
            send_handoff_email(self.record, self.store)
        self.assertEqual(self.store.get(self.record.handoff_id)["email_sent"], 0)


if __name__ == "__main__":
    unittest.main()
