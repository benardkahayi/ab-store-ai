import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import WEBSITE_KEY_HEADER, app

QUOTE = {"unit_price_usd": 10, "quantity": 2}


class WebsiteKeyTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_api_requires_the_key_when_configured(self):
        with patch.dict(os.environ, {"WEBSITE_API_KEY": "s3cret-key"}):
            missing = self.client.post("/api/shipping/quote", json=QUOTE)
            wrong = self.client.post("/api/shipping/quote", json=QUOTE, headers={WEBSITE_KEY_HEADER: "guess"})
            right = self.client.post("/api/shipping/quote", json=QUOTE, headers={WEBSITE_KEY_HEADER: "s3cret-key"})

        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(right.status_code, 200)
        self.assertEqual(right.json()["total_estimate_usd"], "20.00")

    def test_health_stays_open(self):
        with patch.dict(os.environ, {"WEBSITE_API_KEY": "s3cret-key"}):
            self.assertEqual(self.client.get("/health").status_code, 200)

    def test_open_when_no_key_configured(self):
        with patch.dict(os.environ, {"WEBSITE_API_KEY": ""}):
            self.assertEqual(self.client.post("/api/shipping/quote", json=QUOTE).status_code, 200)
