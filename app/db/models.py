"""Database tables for AB Store business data.

Allowed values are enforced by CHECK constraints, so invalid statuses can
never be stored. Changing an allowed list needs an Alembic migration.
"""

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

# JSON on SQLite (the default database), JSONB on PostgreSQL.
JsonList = JSON().with_variant(JSONB(), "postgresql")

LANGUAGES = ("en", "sw")

SUPPORT_CASE_REASONS = (
    "payment", "refund", "complaint", "order_status",
    "human_requested", "ai_unavailable", "other",
)
SUPPORT_CASE_STATUSES = ("open", "in_progress", "resolved")

SOURCING_STATUSES = (
    "new", "reviewing", "quoted", "confirmed", "purchased",
    "shipped", "arrived", "collected", "cancelled",
)
SHIPPING_PREFERENCES = ("air", "sea", "undecided")


def _one_of(column: str, values: tuple[str, ...]) -> CheckConstraint:
    allowed = ", ".join(f"'{value}'" for value in values)
    return CheckConstraint(f"{column} IN ({allowed})", name=f"{column}_allowed")


class Base(DeclarativeBase):
    # Predictable, table-specific constraint names (e.g. ck_sourcing_requests_status_allowed)
    # so error messages and future migrations are unambiguous.
    metadata = MetaData(naming_convention={
        "ix": "ix_%(column_0_label)s",
        "uq": "uq_%(table_name)s_%(column_0_name)s",
        "ck": "ck_%(table_name)s_%(constraint_name)s",
        "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
        "pk": "pk_%(table_name)s",
    })


class TimestampMixin:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class Customer(TimestampMixin, Base):
    __tablename__ = "customers"
    __table_args__ = (_one_of("preferred_language", LANGUAGES),)

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    # International format (+255712345678); see app/db/identifiers.normalize_phone.
    phone: Mapped[str] = mapped_column(String(20), unique=True, index=True, nullable=False)
    email: Mapped[str | None] = mapped_column(String(254))
    preferred_language: Mapped[str] = mapped_column(String(2), default="en", server_default="en", nullable=False)

    support_cases: Mapped[list["SupportCase"]] = relationship(back_populates="customer")
    sourcing_requests: Mapped[list["SourcingRequest"]] = relationship(back_populates="customer")


class SupportCase(TimestampMixin, Base):
    """A customer issue handed off to AB Store staff."""

    __tablename__ = "support_cases"
    __table_args__ = (
        _one_of("reason", SUPPORT_CASE_REASONS),
        _one_of("status", SUPPORT_CASE_STATUSES),
        _one_of("language", LANGUAGES),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    reference: Mapped[str] = mapped_column(String(16), unique=True, nullable=False)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), index=True, nullable=False)
    reason: Mapped[str] = mapped_column(String(30), nullable=False)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    session_id: Mapped[str | None] = mapped_column(String(100), index=True)
    language: Mapped[str] = mapped_column(String(2), default="en", server_default="en", nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="open", server_default="open", index=True, nullable=False)
    # Internal only: never returned to customers.
    staff_notes: Mapped[str | None] = mapped_column(Text)

    customer: Mapped[Customer] = relationship(back_populates="support_cases")


class SourcingRequest(TimestampMixin, Base):
    """A customer's request for AB Store to find and buy products in China."""

    __tablename__ = "sourcing_requests"
    __table_args__ = (
        _one_of("status", SOURCING_STATUSES),
        _one_of("shipping_preference", SHIPPING_PREFERENCES),
        _one_of("language", LANGUAGES),
        CheckConstraint("quantity IS NULL OR quantity > 0", name="quantity_positive"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    reference: Mapped[str] = mapped_column(String(16), unique=True, nullable=False)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id", ondelete="RESTRICT"), index=True, nullable=False)
    product_description: Mapped[str] = mapped_column(Text, nullable=False)
    product_links: Mapped[list[str]] = mapped_column(JsonList, default=list, server_default="[]", nullable=False)
    quantity: Mapped[int | None] = mapped_column(Integer)
    shipping_preference: Mapped[str] = mapped_column(
        String(10), default="undecided", server_default="undecided", nullable=False
    )
    customer_notes: Mapped[str | None] = mapped_column(Text)
    # Internal only: never returned to customers.
    staff_notes: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(2), default="en", server_default="en", nullable=False)
    status: Mapped[str] = mapped_column(String(20), default="new", server_default="new", index=True, nullable=False)

    customer: Mapped[Customer] = relationship(back_populates="sourcing_requests")


class Feedback(Base):
    """A customer's rating of one assistant answer (anonymous)."""

    __tablename__ = "feedback"
    __table_args__ = (_one_of("language", LANGUAGES),)

    id: Mapped[int] = mapped_column(primary_key=True)
    session_id: Mapped[str] = mapped_column(String(100), index=True, nullable=False)
    helpful: Mapped[bool] = mapped_column(Boolean, nullable=False)
    comment: Mapped[str | None] = mapped_column(Text)
    question: Mapped[str | None] = mapped_column(Text)
    answer: Mapped[str | None] = mapped_column(Text)
    language: Mapped[str] = mapped_column(String(2), default="en", server_default="en", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
