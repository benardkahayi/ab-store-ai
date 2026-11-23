from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import TypeAlias


NumericInput: TypeAlias = Decimal | float | int | str
# ---------------------------------------------------------------------------
# AB Store's official rates: the single source of truth in code.
# When a rate changes, update it here AND in the knowledge base
# (knowledge_base/03_shipping/shipping_rates.md and the other .md files that
# mention it). tests/test_rates_consistency.py fails until both match.
# ---------------------------------------------------------------------------
AIR_RATE_USD_PER_KG = Decimal("13")
SEA_RATE_USD_PER_CBM = Decimal("490")
AIR_TRANSIT_DAYS = "3-5"
SEA_TRANSIT_DAYS = "35-40"
FREE_COLLECTION_DAYS = 7
LATE_COLLECTION_USD_PER_ITEM_PER_WEEK = Decimal("2")
MONEY_PRECISION = Decimal("0.01")


def _to_decimal(value: NumericInput, name: str, *, allow_zero: bool = True) -> Decimal:
    try:
        number = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{name} must be a finite number") from None

    if not number.is_finite():
        raise ValueError(f"{name} must be a finite number")
    if number < 0 or (not allow_zero and number == 0):
        qualifier = "greater than zero" if not allow_zero else "zero or greater"
        raise ValueError(f"{name} must be {qualifier}")
    return number


def _money(amount: Decimal) -> Decimal:
    return amount.quantize(MONEY_PRECISION, rounding=ROUND_HALF_UP)


def _validate_quantity(quantity: int) -> int:
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
        raise ValueError("quantity must be a positive integer")
    return quantity


def calculate_cbm(
    length_cm: NumericInput,
    width_cm: NumericInput,
    height_cm: NumericInput,
    quantity: int = 1,
) -> Decimal:
    # Step 1: Validate positive centimetre dimensions and package quantity.
    length = _to_decimal(length_cm, "length_cm", allow_zero=False)
    width = _to_decimal(width_cm, "width_cm", allow_zero=False)
    height = _to_decimal(height_cm, "height_cm", allow_zero=False)
    package_count = _validate_quantity(quantity)

    # Step 2: Convert cubic centimetres to cubic metres using the stated formula.
    return (length * width * height * package_count) / Decimal("1000000")


def calculate_air_shipping(actual_weight_kg: NumericInput) -> Decimal:
    # Step 1: Apply the confirmed USD 13/kg rate to actual package weight.
    weight = _to_decimal(actual_weight_kg, "actual_weight_kg", allow_zero=False)
    return _money(weight * AIR_RATE_USD_PER_KG)


def calculate_sea_shipping(volume_cbm: NumericInput) -> Decimal:
    # Step 1: Apply the confirmed USD 490/CBM rate to shipment volume.
    volume = _to_decimal(volume_cbm, "volume_cbm", allow_zero=False)
    return _money(volume * SEA_RATE_USD_PER_CBM)


def calculate_product_quote(
    unit_price_usd: NumericInput,
    quantity: int,
    shipping_estimate_usd: NumericInput = 0,
) -> dict[str, Decimal]:
    # Step 1: Validate supplied product price, quantity, and optional shipping estimate.
    unit_price = _to_decimal(unit_price_usd, "unit_price_usd")
    package_count = _validate_quantity(quantity)
    shipping = _to_decimal(shipping_estimate_usd, "shipping_estimate_usd")

    # Step 2: Calculate a transparent estimate without inventing sourcing fees or taxes.
    subtotal = _money(unit_price * package_count)
    return {
        "product_subtotal_usd": subtotal,
        "shipping_estimate_usd": _money(shipping),
        "total_estimate_usd": _money(subtotal + shipping),
    }


def validate_shipping_estimate(
    method: str,
    estimated_amount_usd: NumericInput,
    *,
    actual_weight_kg: NumericInput | None = None,
    volume_cbm: NumericInput | None = None,
) -> dict[str, str | bool]:
    # Step 1: Recalculate the standard rate from the required physical measurement.
    normalized_method = method.strip().lower()
    if normalized_method == "air":
        if actual_weight_kg is None:
            raise ValueError("actual_weight_kg is required for air shipping")
        expected = calculate_air_shipping(actual_weight_kg)
    elif normalized_method == "sea":
        if volume_cbm is None:
            raise ValueError("volume_cbm is required for sea shipping")
        expected = calculate_sea_shipping(volume_cbm)
    else:
        raise ValueError("method must be 'air' or 'sea'")

    # Step 2: Compare rounded USD amounts; special-package rates need manual confirmation.
    estimated = _money(_to_decimal(estimated_amount_usd, "estimated_amount_usd"))
    variance = _money(estimated - expected)
    return {
        "method": normalized_method,
        "valid": estimated == expected,
        "expected_usd": str(expected),
        "estimated_usd": str(estimated),
        "variance_usd": str(variance),
    }