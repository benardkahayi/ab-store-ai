import os
import unittest
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import create_engine, select
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.orm import Session

from app.db.identifiers import (
    REFERENCE_ALPHABET,
    SOURCING_REFERENCE_PREFIX,
    new_reference,
    normalize_phone,
)
from app.db.models import Customer, SourcingRequest, SupportCase

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


class PhoneAndReferenceTests(unittest.TestCase):
    def test_normalizes_tanzanian_and_foreign_numbers(self):
        cases = {
            "0712 345 678": "+255712345678",
            "0655-123-456": "+255655123456",
            "255712345678": "+255712345678",
            "+255 712 345 678": "+255712345678",
            "00255712345678": "+255712345678",
            "+254 712 345 678": "+254712345678",  # Kenya
            "+86 138 0013 8000": "+8613800138000",  # China
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(normalize_phone(raw), expected)

    def test_rejects_invalid_numbers(self):
        for raw in ["", "12345", "0812345678", "712345678", "+0712345678", "phone"]:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_phone(raw)

    def test_references_are_readable_and_unique(self):
        references = {new_reference(SOURCING_REFERENCE_PREFIX) for _ in range(1000)}
        self.assertEqual(len(references), 1000)
        for reference in references:
            prefix, code = reference.split("-")
            self.assertEqual(prefix, "ABS")
            self.assertEqual(len(code), 8)
            self.assertTrue(set(code) <= set(REFERENCE_ALPHABET))


class DatabaseTests(unittest.TestCase):
    """Runs against TEST_DATABASE_URL; every test is rolled back."""

    @classmethod
    def setUpClass(cls):
        url = os.getenv("TEST_DATABASE_URL", "").strip()
        if not url:
            raise unittest.SkipTest("TEST_DATABASE_URL not set")
        cls.engine = create_engine(url)
        try:
            cls.engine.connect().close()
        except OperationalError:
            raise unittest.SkipTest("Test database not reachable; run `docker compose up -d`")

        # Apply migrations so tests use exactly the production schema.
        from alembic import command
        from alembic.config import Config

        config = Config(str(ROOT / "alembic.ini"))
        config.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
        command.upgrade(config, "head")

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def setUp(self):
        self.connection = self.engine.connect()
        self.transaction = self.connection.begin()
        self.session = Session(bind=self.connection, join_transaction_mode="create_savepoint")

    def tearDown(self):
        self.session.close()
        self.transaction.rollback()
        self.connection.close()

    def _customer(self, phone="+255712345678"):
        customer = Customer(name="Amina", phone=phone, preferred_language="sw")
        self.session.add(customer)
        self.session.flush()
        return customer

    def test_sourcing_request_gets_database_defaults(self):
        customer = self._customer()
        request = SourcingRequest(
            reference=new_reference(SOURCING_REFERENCE_PREFIX),
            customer=customer,
            product_description="Viatu vya ngozi, size 42",
            product_links=["https://detail.1688.com/offer/123.html"],
            quantity=20,
        )
        self.session.add(request)
        self.session.flush()
        self.session.refresh(request)

        self.assertEqual(request.status, "new")
        self.assertEqual(request.shipping_preference, "undecided")
        self.assertEqual(request.product_links, ["https://detail.1688.com/offer/123.html"])
        self.assertIsNotNone(request.created_at)
        stored = self.session.scalars(select(SourcingRequest).where(SourcingRequest.customer_id == customer.id)).one()
        self.assertEqual(stored.reference, request.reference)

    def test_database_rejects_invalid_status(self):
        case = SupportCase(
            reference="ABH-TEST0001", customer=self._customer(), reason="payment",
            summary="Paid but no reply", status="lost",
        )
        self.session.add(case)
        with self.assertRaises(IntegrityError) as error:
            self.session.flush()
        self.assertIn("ck_support_cases_status_allowed", str(error.exception))

    def test_database_rejects_invalid_quantity(self):
        self.session.add(SourcingRequest(
            reference="ABS-TEST0001", customer=self._customer(), product_description="Cups", quantity=0,
        ))
        with self.assertRaises(IntegrityError) as error:
            self.session.flush()
        self.assertIn("ck_sourcing_requests_quantity_positive", str(error.exception))

    def test_phone_numbers_are_unique(self):
        self._customer()
        with self.assertRaises(IntegrityError):
            self._customer()

    def test_customer_with_requests_cannot_be_deleted(self):
        customer = self._customer()
        self.session.add(SourcingRequest(reference="ABS-TEST0002", customer=customer, product_description="Phones"))
        self.session.flush()
        self.session.delete(customer)
        with self.assertRaises(IntegrityError):
            self.session.flush()


if __name__ == "__main__":
    unittest.main()
