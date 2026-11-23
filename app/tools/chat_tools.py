"""Shipping calculators the chat model can call while answering a customer.

Each tool wraps the deterministic Decimal logic in app/tools/shipping.py, so
the model never has to do shipping arithmetic itself.
"""

from langchain_core.tools import tool

from app.tools.shipping import (
    calculate_air_shipping,
    calculate_cbm,
    calculate_sea_shipping,
)


def _error(message: str) -> dict[str, str]:
    return {"error": message}


@tool
def air_shipping_cost(actual_weight_kg: float) -> dict[str, str]:
    """Calculate the standard AB Store air shipping cost (USD 13 per kg, actual weight).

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
        "rate": "USD 13 per kg",
        "estimated_cost_usd": str(cost),
        "transit_time": "3-5 days (estimate)",
    }


@tool
def sea_shipping_cost(volume_cbm: float) -> dict[str, str]:
    """Calculate the standard AB Store sea shipping cost (USD 490 per CBM).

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
        "rate": "USD 490 per CBM",
        "estimated_cost_usd": str(cost),
        "transit_time": "35-40 days (estimate)",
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


SHIPPING_TOOLS = [air_shipping_cost, sea_shipping_cost, cargo_volume_cbm]
