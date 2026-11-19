"""Insert a row with a freshly generated, unique customer reference."""

from collections.abc import Callable
from typing import TypeVar

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.identifiers import new_reference

T = TypeVar("T")
MAX_REFERENCE_ATTEMPTS = 5


def add_with_unique_reference(session: Session, prefix: str, build: Callable[[str], T]) -> T:
    """Add build(reference) to the session, retrying if the reference already exists.

    Each attempt runs in a savepoint, so a collision (extremely rare with
    31^8 combinations) only undoes that one insert.
    """
    for _ in range(MAX_REFERENCE_ATTEMPTS):
        row = build(new_reference(prefix))
        session.add(row)
        try:
            with session.begin_nested():
                session.flush()
            return row
        except IntegrityError:
            session.expunge(row)
    raise RuntimeError(f"Could not generate a unique {prefix} reference")
