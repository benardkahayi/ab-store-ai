import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.database import get_session
from app.db.models import SupportCase
from app.main import app
from app.services.notifications import LogNotifier, Notification, support_case_notification
from tests.db_testcase import DatabaseTestCase


class RecordingNotifier:
    def __init__(self):
        self.sent: list[Notification] = []

    def send(self, notification: Notification) -> None:
        self.sent.append(notification)


class FailingNotifier:
    def send(self, notification: Notification) -> None:
        raise ConnectionError("WhatsApp API unreachable")


HANDOFF = {
    "name": "Amina Juma",
    "phone": "0712345678",
    "reason": "refund",
    "summary": "Nataka kurudishiwa pesa, bidhaa haikufika.",
    "language": "sw",
}
SOURCING = {
    "name": "Baraka",
    "phone": "0754111222",
    "product_description": "Smart watches, black, model X8",
    "product_links": ["https://www.alibaba.com/a.html", "https://detail.1688.com/b.html"],
    "quantity": 50,
    "shipping_preference": "air",
}


class StaffNotificationTests(DatabaseTestCase):
    def setUp(self):
        super().setUp()
        app.dependency_overrides[get_session] = lambda: self.session
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        super().tearDown()

    def test_handoff_notifies_staff_with_priority_and_contact(self):
        notifier = RecordingNotifier()
        with patch("app.services.notifications.get_notifier", return_value=notifier):
            reference = self.client.post("/api/support/handoff", json=HANDOFF).json()["reference"]

        [notification] = notifier.sent
        self.assertEqual(notification.kind, "support_case")
        self.assertEqual(notification.reference, reference)
        self.assertTrue(notification.priority)
        self.assertIn("PRIORITY support case", notification.message)
        self.assertIn("+255712345678", notification.message)
        self.assertIn("Amina Juma", notification.message)

    def test_sourcing_request_notifies_staff(self):
        notifier = RecordingNotifier()
        with patch("app.services.notifications.get_notifier", return_value=notifier):
            reference = self.client.post("/api/requests/sourcing", json=SOURCING).json()["reference"]

        [notification] = notifier.sent
        self.assertEqual(notification.kind, "sourcing_request")
        self.assertEqual(notification.reference, reference)
        self.assertFalse(notification.priority)
        self.assertIn("Quantity: 50; shipping: air; links: 2", notification.message)

    def test_failed_notification_does_not_affect_customer(self):
        with patch("app.services.notifications.get_notifier", return_value=FailingNotifier()), \
                self.assertLogs("ab_store.notifications", level="ERROR") as logs:
            response = self.client.post("/api/support/handoff", json=HANDOFF)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.session.scalar(select(func.count()).select_from(SupportCase)), 1)
        self.assertIn(response.json()["reference"], logs.output[0])

    def test_rejected_request_sends_nothing(self):
        notifier = RecordingNotifier()
        with patch("app.services.notifications.get_notifier", return_value=notifier):
            response = self.client.post("/api/support/handoff", json={**HANDOFF, "phone": "123"})

        self.assertEqual(response.status_code, 422)
        self.assertEqual(notifier.sent, [])


class LogNotifierTests(unittest.TestCase):
    def test_log_line_contains_no_personal_data(self):
        notification = support_case_notification(
            reference="ABH-TEST2345", reason="payment", priority=True,
            customer_name="Amina Juma", customer_phone="+255712345678", summary="Nimelipa jana",
        )
        with self.assertLogs("ab_store.notifications", level="INFO") as logs:
            LogNotifier().send(notification)

        output = "\n".join(logs.output)
        self.assertIn("ABH-TEST2345", output)
        self.assertIn("PRIORITY", output)
        for personal in ("Amina", "+255712345678", "Nimelipa"):
            self.assertNotIn(personal, output)

    def test_long_summaries_are_shortened_for_staff(self):
        notification = support_case_notification(
            reference="ABH-TEST2345", reason="other", priority=False,
            customer_name="A", customer_phone="+255712345678", summary="word " * 200,
        )
        summary_line = notification.message.splitlines()[-1]
        self.assertLessEqual(len(summary_line), len("Summary: ") + 300)
        self.assertTrue(summary_line.endswith("…"))


class EmailNotifierTests(unittest.TestCase):
    SMTP = {"SMTP_HOST": "smtp.example.com", "SUPPORT_EMAIL": "team@example.com",
            "SMTP_USERNAME": "", "SMTP_FROM": "bot@example.com"}

    def setUp(self):
        from app.services import notifications

        self.notifications = notifications
        notifications.get_notifier.cache_clear()
        self.addCleanup(notifications.get_notifier.cache_clear)

    def _config(self, **values):
        from app import config

        return patch.multiple(config, **values)

    def test_default_is_email_when_smtp_is_set_otherwise_log(self):
        with patch.dict("os.environ", {"NOTIFIER": ""}):
            with self._config(**self.SMTP):
                self.assertIsInstance(self.notifications.get_notifier(), self.notifications.EmailNotifier)
            self.notifications.get_notifier.cache_clear()
            with self._config(SMTP_HOST="", SUPPORT_EMAIL=""):
                self.assertIsInstance(self.notifications.get_notifier(), LogNotifier)

    def test_explicit_log_turns_emails_off(self):
        with patch.dict("os.environ", {"NOTIFIER": "log"}), self._config(**self.SMTP):
            self.assertIsInstance(self.notifications.get_notifier(), LogNotifier)

    def test_email_contains_case_details(self):
        notification = support_case_notification(
            reference="ABH-TEST2345", reason="payment", priority=True,
            customer_name="Amina Juma", customer_phone="+255712345678", summary="Nimelipa jana",
        )
        with self._config(**self.SMTP), patch("app.handoff.smtplib.SMTP") as smtp_class:
            self.notifications.EmailNotifier().send(notification)

        sent = smtp_class.return_value.__enter__.return_value.send_message.call_args.args[0]
        self.assertEqual(sent["To"], "team@example.com")
        self.assertEqual(sent["Subject"], "[PRIORITY] AB Store support case ABH-TEST2345")
        self.assertIn("Amina Juma, +255712345678", sent.get_content())

    def test_smtp_failure_is_logged_not_raised(self):
        notification = support_case_notification(
            reference="ABH-TEST2345", reason="other", priority=False,
            customer_name="A", customer_phone="+255712345678", summary="x",
        )
        with patch.dict("os.environ", {"NOTIFIER": "email"}), self._config(**self.SMTP), \
                patch("app.handoff.smtplib.SMTP", side_effect=OSError("SMTP down")), \
                self.assertLogs("ab_store.notifications", level="ERROR") as logs:
            self.notifications.notify_staff(notification)
        self.assertIn("ABH-TEST2345", logs.output[0])
