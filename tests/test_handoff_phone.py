"""Handoffs with name + phone: saved as a support case linked to the customer.

The email-only form is covered in tests/test_handoff.py.
"""

from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import OperationalError

from app.db.database import get_session
from app.db.models import Customer, SupportCase
from app.main import app
from tests.db_testcase import DatabaseTestCase


class HandoffAPITests(DatabaseTestCase):
    def setUp(self):
        super().setUp()
        app.dependency_overrides[get_session] = lambda: self.session
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        super().tearDown()

    def _handoff(self, **overrides):
        body = {
            "name": "Amina Juma",
            "phone": "0712 345 678",
            "reason": "payment",
            "summary": "Nimelipa jana lakini sijapata jibu.",
            "session_id": "customer-a-0123456789",
            "language": "sw",
            **overrides,
        }
        return self.client.post("/api/support/handoff", json=body)

    def test_saves_case_and_returns_reference_without_personal_data(self):
        response = self._handoff()

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertRegex(payload["reference"], r"^ABH-[2-9A-HJKMNP-Z]{8}$")
        self.assertEqual(payload["status"], "open")
        self.assertTrue(payload["priority"])
        self.assertIn(payload["reference"], payload["message"])
        self.assertIn("limepokelewa", payload["message"])
        self.assertNotIn("0712", response.text)
        self.assertNotIn("Amina", response.text)

        case = self.session.scalars(select(SupportCase).where(SupportCase.reference == payload["reference"])).one()
        self.assertEqual(case.reason, "payment")
        self.assertEqual(case.session_id, "customer-a-0123456789")
        self.assertEqual(case.customer.phone, "+255712345678")

    def test_returning_customer_is_reused_and_name_is_not_overwritten(self):
        self._handoff()
        second = self._handoff(name="Someone Else", phone="+255712345678", email="Amina@Example.com", reason="other")

        self.assertEqual(second.status_code, 200)
        self.assertFalse(second.json()["priority"])
        self.assertEqual(self.session.scalar(select(func.count()).select_from(Customer)), 1)
        customer = self.session.scalars(select(Customer)).one()
        self.assertEqual(customer.name, "Amina Juma")
        self.assertEqual(customer.email, "amina@example.com")
        self.assertEqual(len(customer.support_cases), 2)

    def test_rejects_invalid_input(self):
        for overrides in [
            {"phone": "12345"},
            {"name": "   "},
            {"summary": ""},
            {"reason": "lost_parcel"},
            {"email": "not-an-email"},
            {"language": "fr"},
        ]:
            with self.subTest(overrides=overrides):
                self.assertEqual(self._handoff(**overrides).status_code, 422)
        self.assertEqual(self.session.scalar(select(func.count()).select_from(SupportCase)), 0)

    def test_needs_phone_with_name_or_an_email(self):
        for body in [
            {"summary": "Help please"},
            {"name": "Amina Juma", "summary": "Help please"},
            {"phone": "0712345678", "summary": "Help please"},
        ]:
            with self.subTest(body=body):
                self.assertEqual(self.client.post("/api/support/handoff", json=body).status_code, 422)

    def test_github_issue_type_maps_to_a_case_reason(self):
        payload = self._handoff(reason=None, issue_type="order_dispute").json()
        self.assertEqual(payload["reason"], "complaint")
        self.assertTrue(payload["priority"])
        self.assertNotIn("handoff_id", payload)

    def test_database_failure_returns_503_with_customer_message(self):
        with patch("app.main.create_support_case", side_effect=OperationalError("stmt", {}, Exception("down"))), \
                self.assertLogs("ab_store.api", level="ERROR"):
            response = self._handoff(language="en")

        self.assertEqual(response.status_code, 503)
        self.assertIn("could not save your request", response.json()["detail"])
