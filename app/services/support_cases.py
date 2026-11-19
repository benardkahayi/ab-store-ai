"""Create human-support cases."""

import logging

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.identifiers import SUPPORT_REFERENCE_PREFIX, new_reference
from app.db.models import SupportCase
from app.services.customers import get_or_create_customer

logger = logging.getLogger("ab_store.support_cases")

# Issues involving money or a dissatisfied customer go to the front of the queue.
PRIORITY_REASONS = {"payment", "refund", "complaint"}
MAX_REFERENCE_ATTEMPTS = 5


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

    for _ in range(MAX_REFERENCE_ATTEMPTS):
        case = SupportCase(
            reference=new_reference(SUPPORT_REFERENCE_PREFIX),
            customer=customer,
            reason=reason,
            summary=summary,
            session_id=session_id,
            language=language,
        )
        session.add(case)
        try:
            # Savepoint: a reference collision (extremely rare) only retries this insert.
            with session.begin_nested():
                session.flush()
            break
        except IntegrityError:
            session.expunge(case)
    else:
        raise RuntimeError("Could not generate a unique support-case reference")

    session.commit()
    # No personal data in logs: reference, reason and IDs only.
    logger.info("Support case %s created (reason=%s, customer_id=%s)", case.reference, reason, customer.id)
    return case


def is_priority(reason: str) -> bool:
    return reason in PRIORITY_REASONS
