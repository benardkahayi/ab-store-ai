import unittest
from decimal import Decimal

from app.tools.shipping import (
    calculate_air_shipping,
    calculate_cbm,
    calculate_product_quote,
    calculate_sea_shipping,
    validate_shipping_estimate,
)


class ShippingToolTests(unittest.TestCase):
    def test_calculates_cbm_from_centimetres_and_quantity(self):
        self.assertEqual(calculate_cbm(100, 50, 40, quantity=2), Decimal("0.4"))

    def test_calculates_confirmed_air_and_sea_rates(self):
        self.assertEqual(calculate_air_shipping("2.5"), Decimal("32.50"))
        self.assertEqual(calculate_sea_shipping("0.4"), Decimal("196.00"))

    def test_calculates_product_quote_without_extra_fees(self):
        quote = calculate_product_quote("15.25", quantity=2, shipping_estimate_usd="5")

        self.assertEqual(
            quote,
            {
                "product_subtotal_usd": Decimal("30.50"),
                "shipping_estimate_usd": Decimal("5.00"),
                "total_estimate_usd": Decimal("35.50"),
            },
        )

    def test_validates_estimate_against_standard_rate(self):
        valid = validate_shipping_estimate(
            "AIR", "32.50", actual_weight_kg="2.5"
        )
        invalid = validate_shipping_estimate(
            "sea", "200", volume_cbm="0.4"
        )

        self.assertTrue(valid["valid"])
        self.assertFalse(invalid["valid"])
        self.assertEqual(invalid["variance_usd"], "4.00")

    def test_rejects_invalid_dimensions_and_missing_measurements(self):
        with self.assertRaisesRegex(ValueError, "length_cm"):
            calculate_cbm(0, 20, 30)
        with self.assertRaisesRegex(ValueError, "actual_weight_kg is required"):
            validate_shipping_estimate("air", 13)
        with self.assertRaisesRegex(ValueError, "positive integer"):
            calculate_product_quote(10, quantity=0)


if __name__ == "__main__":
    unittest.main()