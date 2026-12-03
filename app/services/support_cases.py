"""Create human-support cases."""

import logging

from sqlalchemy.orm import Session

from app.db.identifiers import SUPPORT_REFERENCE_PREFIX
from app.db.models import SupportCase
from app.services.customers import get_or_create_customer
from app.services.references import add_with_unique_reference

logger = logging.getLogger("ab_store.support_cases")

# Issues involving money or a dissatisfied customer go to the front of the queue.
PRIORITY_REASONS = {"payment", "refund", "complaint"}


def create_support_case(
    session: Session,
    *,
    name: str,
    phone: str,
    email: str | None,
    reason: str,
    summary: str,
    session_id: str | None,
    language: str,
) -> SupportCase:
    """Save a support case for the customer and commit. Phone must already be normalized."""
    customer = get_or_create_customer(session, name=name, phone=phone, email=email, language=language)
    case = add_with_unique_reference(
        session,
        SUPPORT_REFERENCE_PREFIX,
        lambda reference: SupportCase(
            reference=reference,
            customer=customer,
            reason=reason,
            summary=summary,
            session_id=session_id,
            language=language,
        ),
    )
    session.commit()
    # No personal data in logs: reference, reason and IDs only.
    logger.info("Support case %s created (reason=%s, customer_id=%s)", case.reference, reason, customer.id)
    return case


def is_priority(reason: str) -> bool:
    return reason in PRIORITY_REASONS
