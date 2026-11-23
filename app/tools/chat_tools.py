"""Shipping calculators the chat model can call while answering a customer.

Each tool wraps the deterministic Decimal logic in app/tools/shipping.py, so
the model never has to do shipping arithmetic itself.
"""

from decimal import Decimal

from langchain_core.tools import tool

from app import config
from app.tools.shipping import (
    AIR_RATE_USD_PER_KG,
    AIR_TRANSIT_DAYS,
    SEA_RATE_USD_PER_CBM,
    SEA_TRANSIT_DAYS,
    calculate_air_shipping,
    calculate_cbm,
    calculate_sea_shipping,
)


def _error(message: str) -> dict[str, str]:
    return {"error": message}


@tool
def air_shipping_cost(actual_weight_kg: float) -> dict[str, str]:
    """Calculate the standard AB Store air shipping cost from the actual weight in kg.

    Use for normal packages only. Special or oversized packages need a separate
    quotation from AB Store.
    """
    try:
        cost = calculate_air_shipping(actual_weight_kg)
    except ValueError as error:
        return _error(str(error))
    return {
        "method": "air",
        "actual_weight_kg": str(actual_weight_kg),
        "rate": f"USD {AIR_RATE_USD_PER_KG} per kg",
        "estimated_cost_usd": str(cost),
        "transit_time": f"{AIR_TRANSIT_DAYS} days (estimate)",
    }


@tool
def sea_shipping_cost(volume_cbm: float) -> dict[str, str]:
    """Calculate the standard AB Store sea shipping cost from the volume in CBM.

    Includes customs and clearance; delivery ends at the AB Store collection point.
    If the customer gives box dimensions instead of CBM, call cargo_volume_cbm first.
    """
    try:
        cost = calculate_sea_shipping(volume_cbm)
    except ValueError as error:
        return _error(str(error))
    return {
        "method": "sea",
        "volume_cbm": str(volume_cbm),
        "rate": f"USD {SEA_RATE_USD_PER_CBM} per CBM",
        "estimated_cost_usd": str(cost),
        "transit_time": f"{SEA_TRANSIT_DAYS} days (estimate)",
    }


@tool
def cargo_volume_cbm(
    length_cm: float, width_cm: float, height_cm: float, quantity: int = 1
) -> dict[str, str]:
    """Convert box dimensions in centimetres (and number of boxes) to CBM."""
    try:
        volume = calculate_cbm(length_cm, width_cm, height_cm, quantity=quantity)
    except ValueError as error:
        return _error(str(error))
    return {"volume_cbm": f"{volume.normalize():f}"}


@tool
def usd_to_tzs(amount_usd: float) -> dict[str, str]:
    """Convert a USD amount to Tanzanian shillings using AB Store's current rate.

    The result is an estimate; the rate for a real payment is confirmed by the
    AB Store team at the time of payment.
    """
    rate = Decimal(str(config.EXCHANGE_RATE_TZS_PER_USD))
    try:
        amount = Decimal(str(amount_usd))
    except ArithmeticError:
        return _error("amount_usd must be a number")
    if not amount.is_finite() or amount < 0:
        return _error("amount_usd must be zero or greater")
    return {
        "amount_usd": f"{amount:.2f}",
        "rate": f"1 USD = {rate:,.0f} TZS",
        "estimated_tzs": f"{(amount * rate).quantize(Decimal('1')):,}",
    }


SHIPPING_TOOLS = [air_shipping_cost, sea_shipping_cost, cargo_volume_cbm, usd_to_tzs]
