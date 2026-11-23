"""Fails when a rate in the knowledge base no longer matches the code.

Rates live in app/tools/shipping.py (used by the chatbot's calculators) and in
the knowledge-base text (used to answer customers). Change one, and this test
tells you exactly which file still has the old number.
"""

import re
import unittest
from decimal import Decimal
from pathlib import Path

from app import config
from app.tools.shipping import (
    AIR_RATE_USD_PER_KG,
    AIR_TRANSIT_DAYS,
    FREE_COLLECTION_DAYS,
    LATE_COLLECTION_USD_PER_ITEM_PER_WEEK,
    SEA_RATE_USD_PER_CBM,
    SEA_TRANSIT_DAYS,
)

KNOWLEDGE_BASE = Path(__file__).resolve().parents[1] / "knowledge_base"
NUMBER = r"([\d,]+(?:\.\d+)?)"


def kb_text() -> dict[str, str]:
    # Normalise en/em dashes so "3–5" and "3-5" compare equal.
    return {
        path.name: re.sub(r"[–—]", "-", path.read_text(encoding="utf-8"))
        for path in KNOWLEDGE_BASE.rglob("*.md")
    }


def amounts(pattern: str) -> list[tuple[str, Decimal]]:
    found = []
    for name, text in kb_text().items():
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            found.append((name, Decimal(match.group(1).replace(",", ""))))
    return found


class RatesConsistencyTests(unittest.TestCase):
    def assert_all_equal(self, pattern: str, expected: Decimal, label: str):
        found = amounts(pattern)
        self.assertTrue(found, f"No {label} found in the knowledge base")
        wrong = [(name, value) for name, value in found if value != expected]
        self.assertEqual(wrong, [], f"{label} in the knowledge base differs from code value {expected}")

    def test_air_rate(self):
        self.assert_all_equal(rf"USD\s*{NUMBER}\s*(?:per kilogram|per kg|kwa kilo)", AIR_RATE_USD_PER_KG, "air rate")

    def test_sea_rate(self):
        self.assert_all_equal(rf"USD\s*{NUMBER}\s*(?:per CBM|kwa kila CBM|kwa CBM)", SEA_RATE_USD_PER_CBM, "sea rate")

    def test_late_collection_charge(self):
        self.assert_all_equal(
            rf"USD\s*{NUMBER}\s*(?:per item|kwa kila bidhaa)", LATE_COLLECTION_USD_PER_ITEM_PER_WEEK, "late-collection charge"
        )

    def test_exchange_rate(self):
        self.assert_all_equal(
            rf"1 USD = {NUMBER} TZS", Decimal(str(config.EXCHANGE_RATE_TZS_PER_USD)), "exchange rate"
        )

    def test_transit_times_and_collection_period(self):
        shipping = kb_text()["shipping_rates.md"]
        for days in (AIR_TRANSIT_DAYS, SEA_TRANSIT_DAYS):
            self.assertIn(f"{days} days", shipping)
            self.assertIn(f"siku {days}", shipping)
        words = {7: ("seven", "saba")}[FREE_COLLECTION_DAYS]
        self.assertIn(f"{words[0]} days", shipping)
        self.assertIn(f"siku {words[1]}", shipping)

    def test_late_charge_examples_add_up(self):
        text = kb_text()["collection_delivery_refunds.md"]
        rate = LATE_COLLECTION_USD_PER_ITEM_PER_WEEK
        self.assertIn(f"USD {3 * rate}", text)
        self.assertIn(f"USD {3 * rate * 2}", text)


if __name__ == "__main__":
    unittest.main()
