"""Database reads and staff updates for the /admin dashboard."""

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy import case, func, or_, select
from sqlalchemy.orm import Session, joinedload

from app.db.identifiers import normalize_phone
from app.db.models import (
    SOURCING_STATUSES,
    SUPPORT_CASE_STATUSES,
    Customer,
    Feedback,
    SourcingRequest,
    SupportCase,
)
from app.services.support_cases import PRIORITY_REASONS

logger = logging.getLogger("ab_store.admin")

PAGE_SIZE = 50
STAFF_NOTES_MAX = 5000

# "active" = everything staff still have to act on.
SOURCING_FILTERS = ("active", *SOURCING_STATUSES, "all")
SOURCING_DONE = ("collected", "cancelled")
CASE_FILTERS = ("active", *SUPPORT_CASE_STATUSES, "all")
CASE_DONE = ("resolved",)

# Tanzania has no daylight saving time: East Africa Time is always UTC+3.
EAT = timezone(timedelta(hours=3), "EAT")


def to_eat(value: datetime | str | None) -> str:
    """Show a stored timestamp in Tanzanian time. SQLite returns naive UTC values."""
    if value is None:
        return ""
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(EAT).strftime("%d %b %Y, %H:%M")


@dataclass
class Page:
    items: list
    total: int
    page: int

    @property
    def pages(self) -> int:
        return max(1, -(-self.total // PAGE_SIZE))


def _search_terms(q: str, *columns):
    """Match a reference, a phone number (any format) or part of a name/description."""
    q = q.strip()
    conditions = [column.icontains(q, autoescape=True) for column in (*columns, Customer.name)]
    try:
        conditions.append(Customer.phone == normalize_phone(q))
    except ValueError:
        pass
    return or_(*conditions)


def _paginate(session: Session, query, page: int) -> Page:
    total = session.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
    page = min(max(1, page), max(1, -(-total // PAGE_SIZE)))
    items = session.scalars(query.offset((page - 1) * PAGE_SIZE).limit(PAGE_SIZE)).unique().all()
    return Page(items=list(items), total=total, page=page)


# ---------------------------------------------------------------- overview

def overview(session: Session, handoff_store) -> dict:
    case_counts = dict(session.execute(
        select(SupportCase.status, func.count()).group_by(SupportCase.status)).all())
    sourcing_counts = dict(session.execute(
        select(SourcingRequest.status, func.count()).group_by(SourcingRequest.status)).all())
    priority_open = session.scalar(select(func.count()).select_from(SupportCase).where(
        SupportCase.status != "resolved", SupportCase.reason.in_(PRIORITY_REASONS)))
    since = datetime.now(timezone.utc) - timedelta(days=7)
    feedback_counts = dict(session.execute(
        select(Feedback.helpful, func.count()).where(Feedback.created_at >= since).group_by(Feedback.helpful)).all())
    try:
        open_handoffs = handoff_store.count("open")
    except Exception:
        logger.exception("Could not count email handoffs")
        open_handoffs = None
    return {
        "case_counts": {status: case_counts.get(status, 0) for status in SUPPORT_CASE_STATUSES},
        "priority_open": priority_open,
        "sourcing_counts": {status: sourcing_counts.get(status, 0) for status in SOURCING_STATUSES},
        "sourcing_active": sum(n for s, n in sourcing_counts.items() if s not in SOURCING_DONE),
        "open_handoffs": open_handoffs,
        "feedback_helpful": feedback_counts.get(True, 0),
        "feedback_unhelpful": feedback_counts.get(False, 0),
        "latest_cases": list_cases(session, "active", "", 1).items[:5],
        "latest_sourcing": list_sourcing(session, "new", "", 1).items[:5],
    }


# ---------------------------------------------------------------- sourcing requests

def list_sourcing(session: Session, status: str, q: str, page: int) -> Page:
    query = select(SourcingRequest).join(Customer).options(joinedload(SourcingRequest.customer))
    if status == "active":
        query = query.where(SourcingRequest.status.not_in(SOURCING_DONE))
    elif status in SOURCING_STATUSES:
        query = query.where(SourcingRequest.status == status)
    if q.strip():
        query = query.where(_search_terms(q, SourcingRequest.reference, SourcingRequest.product_description))
    return _paginate(session, query.order_by(SourcingRequest.created_at.desc(), SourcingRequest.id.desc()), page)


def get_sourcing(session: Session, reference: str) -> SourcingRequest | None:
    return session.scalars(select(SourcingRequest).options(joinedload(SourcingRequest.customer))
                           .where(SourcingRequest.reference == reference.upper())).one_or_none()


def update_sourcing(session: Session, request: SourcingRequest, status: str, staff_notes: str) -> None:
    if status not in SOURCING_STATUSES:
        raise ValueError("Unknown status")
    old = request.status
    request.status = status
    request.staff_notes = staff_notes.strip()[:STAFF_NOTES_MAX] or None
    session.commit()
    # No personal data in logs.
    logger.info("Admin updated sourcing request %s (status %s -> %s)", request.reference, old, status)


# ---------------------------------------------------------------- support cases

def _case_order():
    status_rank = case({"open": 0, "in_progress": 1}, value=SupportCase.status, else_=2)
    priority_rank = case((SupportCase.reason.in_(PRIORITY_REASONS), 0), else_=1)
    return status_rank, priority_rank, SupportCase.created_at.desc(), SupportCase.id.desc()


def list_cases(session: Session, status: str, q: str, page: int) -> Page:
    query = select(SupportCase).join(Customer).options(joinedload(SupportCase.customer))
    if status == "active":
        query = query.where(SupportCase.status.not_in(CASE_DONE))
    elif status in SUPPORT_CASE_STATUSES:
        query = query.where(SupportCase.status == status)
    if q.strip():
        query = query.where(_search_terms(q, SupportCase.reference, SupportCase.summary))
    return _paginate(session, query.order_by(*_case_order()), page)


def get_case(session: Session, reference: str) -> SupportCase | None:
    return session.scalars(select(SupportCase).options(joinedload(SupportCase.customer))
                           .where(SupportCase.reference == reference.upper())).one_or_none()


def update_case(session: Session, support_case: SupportCase, status: str, staff_notes: str) -> None:
    if status not in SUPPORT_CASE_STATUSES:
        raise ValueError("Unknown status")
    old = support_case.status
    support_case.status = status
    support_case.staff_notes = staff_notes.strip()[:STAFF_NOTES_MAX] or None
    session.commit()
    logger.info("Admin updated support case %s (status %s -> %s)", support_case.reference, old, status)


def customer_history(session: Session, customer_id: int) -> dict:
    """The customer's other requests and cases, so staff see the whole picture."""
    return {
        "sourcing": session.scalars(select(SourcingRequest).where(SourcingRequest.customer_id == customer_id)
                                    .order_by(SourcingRequest.created_at.desc())).all(),
        "cases": session.scalars(select(SupportCase).where(SupportCase.customer_id == customer_id)
                                 .order_by(SupportCase.created_at.desc())).all(),
    }


# ---------------------------------------------------------------- feedback

def list_feedback(session: Session, helpful: str, page: int) -> Page:
    query = select(Feedback)
    if helpful == "no":
        query = query.where(Feedback.helpful.is_(False))
    elif helpful == "yes":
        query = query.where(Feedback.helpful.is_(True))
    return _paginate(session, query.order_by(Feedback.created_at.desc(), Feedback.id.desc()), page)


# ---------------------------------------------------------------- chat transcript

def chat_transcript(chat_store, session_id: str | None) -> list[dict] | None:
    """The saved conversation for a session, or None if it expired or never existed."""
    if not session_id:
        return None
    try:
        saved = chat_store.saver.get_tuple({"configurable": {"thread_id": session_id, "checkpoint_ns": ""}})
    except Exception:
        logger.exception("Could not read chat transcript")
        return None
    if saved is None:
        return None
    messages = saved.checkpoint.get("channel_values", {}).get("messages", [])
    roles = {"human": "Customer", "ai": "Assistant"}
    return [{"role": roles.get(m.type, m.type), "text": str(m.content)} for m in messages if str(m.content).strip()]
