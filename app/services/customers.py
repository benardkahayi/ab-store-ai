"""Find or create customers, identified by phone number."""

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import Customer


def get_or_create_customer(
    session: Session,
    *,
    name: str,
    phone: str,
    email: str | None = None,
    language: str = "en",
) -> Customer:
    """Return the customer with this (already normalized) phone, creating one if needed.

    For an existing customer the stored name is kept: requests are not
    authenticated, so anyone who knows a phone number must not be able to
    rename that customer. Email is only filled in when it is missing.
    """
    customer = session.scalars(select(Customer).where(Customer.phone == phone)).one_or_none()
    if customer is None:
        customer = Customer(name=name, phone=phone, email=email, preferred_language=language)
        session.add(customer)
        try:
            # Savepoint: if another request created this phone at the same moment,
            # undo only this insert and use the existing row.
            with session.begin_nested():
                session.flush()
        except IntegrityError:
            customer = session.scalars(select(Customer).where(Customer.phone == phone)).one()
        return customer

    if email and not customer.email:
        customer.email = email
    customer.preferred_language = language
    return customer
