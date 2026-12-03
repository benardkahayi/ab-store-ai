"""Create and look up product sourcing requests."""

import logging

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.identifiers import SOURCING_REFERENCE_PREFIX
from app.db.models import Customer, SourcingRequest
from app.services.customers import get_or_create_customer
from app.services.references import add_with_unique_reference

logger = logging.getLogger("ab_store.sourcing_requests")

# Customer-facing status labels. Staff-only details are never shown.
STATUS_LABELS = {
    "en": {
        "new": "Received",
        "reviewing": "Being reviewed",
        "quoted": "Quotation sent",
        "confirmed": "Confirmed",
        "purchased": "Purchased from supplier",
        "shipped": "Shipped",
        "arrived": "Arrived in Tanzania",
        "collected": "Collected",
        "cancelled": "Cancelled",
    },
    "sw": {
        "new": "Imepokelewa",
        "reviewing": "Inakaguliwa",
        "quoted": "Bei imetumwa",
        "confirmed": "Imethibitishwa",
        "purchased": "Imenunuliwa kutoka kwa muuzaji",
        "shipped": "Imesafirishwa",
        "arrived": "Imefika Tanzania",
        "collected": "Imechukuliwa",
        "cancelled": "Imesitishwa",
    },
}


def create_sourcing_request(
    session: Session,
    *,
    name: str,
    phone: str,
    email: str | None,
    product_description: str,
    product_links: list[str],
    quantity: int | None,
    shipping_preference: str,
    customer_notes: str | None,
    language: str,
) -> SourcingRequest:
    """Save a sourcing request for the customer and commit. Phone must already be normalized."""
    customer = get_or_create_customer(session, name=name, phone=phone, email=email, language=language)
    request = add_with_unique_reference(
        session,
        SOURCING_REFERENCE_PREFIX,
        lambda reference: SourcingRequest(
            reference=reference,
            customer=customer,
            product_description=product_description,
            product_links=product_links,
            quantity=quantity,
            shipping_preference=shipping_preference,
            customer_notes=customer_notes,
            language=language,
        ),
    )
    session.commit()
    logger.info("Sourcing request %s created (customer_id=%s)", request.reference, customer.id)
    return request


def find_sourcing_request(session: Session, *, reference: str, phone: str) -> SourcingRequest | None:
    """Return the request only if the reference AND the customer's phone match.

    A wrong reference and a wrong phone both return None, so callers cannot
    tell which part was wrong (prevents probing for valid references).
    """
    return session.scalars(
        select(SourcingRequest)
        .join(Customer)
        .where(SourcingRequest.reference == reference.strip().upper(), Customer.phone == phone)
    ).one_or_none()
