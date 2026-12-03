from fastapi.testclient import TestClient
from sqlalchemy import func, select

from app.db.database import get_session
from app.db.models import SOURCING_STATUSES, Customer, SourcingRequest
from app.main import app
from app.services.sourcing_requests import STATUS_LABELS
from tests.db_testcase import DatabaseTestCase


class SourcingRequestAPITests(DatabaseTestCase):
    def setUp(self):
        super().setUp()
        app.dependency_overrides[get_session] = lambda: self.session
        self.client = TestClient(app)

    def tearDown(self):
        app.dependency_overrides.clear()
        super().tearDown()

    def _submit(self, **overrides):
        body = {
            "name": "Baraka Mushi",
            "phone": "0754 111 222",
            "product_description": "Leather shoes, size 42, black and brown",
            "product_links": ["https://detail.1688.com/offer/123456.html"],
            "quantity": 30,
            "shipping_preference": "sea",
            "notes": "Need them before December",
            "language": "en",
            **overrides,
        }
        return self.client.post("/api/requests/sourcing", json=body)

    def _lookup(self, reference, phone="0754111222", language="en"):
        return self.client.post(
            "/api/requests/lookup", json={"reference": reference, "phone": phone, "language": language}
        )

    def test_submit_then_look_up_status(self):
        created = self._submit()
        self.assertEqual(created.status_code, 200)
        payload = created.json()
        self.assertRegex(payload["reference"], r"^ABS-[2-9A-HJKMNP-Z]{8}$")
        self.assertEqual(payload["status"], "new")
        self.assertEqual(payload["status_label"], "Received")
        self.assertIn(payload["reference"], payload["message"])

        # Different phone formatting and lower-case reference still match.
        status = self._lookup(payload["reference"].lower(), phone="+255 754 111 222")
        self.assertEqual(status.status_code, 200)
        body = status.json()
        self.assertEqual(body["reference"], payload["reference"])
        self.assertEqual(body["quantity"], 30)
        self.assertEqual(body["shipping_preference"], "sea")
        self.assertEqual(body["product_links"], ["https://detail.1688.com/offer/123456.html"])

    def test_status_label_follows_lookup_language(self):
        reference = self._submit(language="sw").json()["reference"]
        self.assertEqual(self._lookup(reference, language="sw").json()["status_label"], "Imepokelewa")
        self.assertEqual(self._lookup(reference, language="en").json()["status_label"], "Received")

    def test_wrong_phone_and_wrong_reference_look_identical(self):
        reference = self._submit().json()["reference"]
        wrong_phone = self._lookup(reference, phone="0754999999")
        wrong_reference = self._lookup("ABS-23456789")
        invalid_phone = self._lookup(reference, phone="not-a-phone")

        for response in (wrong_phone, wrong_reference, invalid_phone):
            self.assertEqual(response.status_code, 404)
        self.assertEqual(wrong_phone.json(), wrong_reference.json())
        self.assertEqual(wrong_phone.json(), invalid_phone.json())

    def test_staff_notes_are_never_returned(self):
        reference = self._submit().json()["reference"]
        request = self.session.scalars(select(SourcingRequest).where(SourcingRequest.reference == reference)).one()
        request.staff_notes = "Supplier margin 18% - internal"
        request.status = "quoted"
        self.session.commit()

        response = self._lookup(reference)
        self.assertEqual(response.json()["status_label"], "Quotation sent")
        self.assertNotIn("margin", response.text)
        self.assertNotIn("staff_notes", response.text)

    def test_same_customer_for_handoff_and_sourcing(self):
        self._submit()
        self.client.post("/api/support/handoff", json={
            "name": "Baraka", "phone": "+255754111222", "reason": "order_status", "summary": "Status?",
        })
        customer = self.session.scalars(select(Customer)).one()
        self.assertEqual(len(customer.sourcing_requests), 1)
        self.assertEqual(len(customer.support_cases), 1)

    def test_rejects_invalid_input(self):
        for overrides in [
            {"product_description": "  "},
            {"product_links": ["javascript:alert(1)"]},
            {"product_links": ["ftp://example.com/file"]},
            {"product_links": [f"https://example.com/{i}" for i in range(11)]},
            {"quantity": 0},
            {"shipping_preference": "rail"},
            {"phone": "123"},
        ]:
            with self.subTest(overrides=overrides):
                self.assertEqual(self._submit(**overrides).status_code, 422)
        self.assertEqual(self.session.scalar(select(func.count()).select_from(SourcingRequest)), 0)

    def test_status_labels_cover_every_status(self):
        for language, labels in STATUS_LABELS.items():
            with self.subTest(language=language):
                self.assertEqual(set(labels), set(SOURCING_STATUSES))
