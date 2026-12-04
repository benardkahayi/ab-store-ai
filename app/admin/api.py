"""Staff JSON API at /api/admin/* for an external admin panel (OrderDesk PHP).

Server-to-server only: every request must send X-Admin-Key = ADMIN_API_KEY.
Without that setting (or with a key under 32 characters) every route is 404.
Uses the same queries as the HTML dashboard (app/admin/queries.py).

Timestamps are returned twice: ISO 8601 in UTC ("created_at") and ready to
show in Tanzanian time ("created_at_eat").
"""

import hmac
import logging
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app import config
from app.admin import queries
from app.db.database import get_session
from app.db.models import SourcingRequest, SupportCase
from app.handoff import HANDOFF_STATUSES
from app.security import client_ip
from app.services.sourcing_requests import STATUS_LABELS
from app.services.support_cases import is_priority

logger = logging.getLogger("ab_store.admin_api")


def admin_api_enabled() -> bool:
    return len(config.ADMIN_API_KEY) >= config.ADMIN_API_KEY_MIN_LENGTH


def warn_if_admin_api_misconfigured() -> None:
    if config.ADMIN_API_KEY and not admin_api_enabled():
        logger.error("ADMIN_API_KEY is shorter than %d characters: /api/admin is disabled",
                     config.ADMIN_API_KEY_MIN_LENGTH)


def require_admin_key(request: Request) -> None:
    if not admin_api_enabled():
        raise HTTPException(status_code=404)
    given = request.headers.get("X-Admin-Key", "")
    if not hmac.compare_digest(given.encode(), config.ADMIN_API_KEY.encode()):
        logger.warning("Rejected /api/admin request with a wrong key (ip=%s)", client_ip(request))
        raise HTTPException(status_code=401, detail="Invalid or missing admin key")


router = APIRouter(prefix="/api/admin", include_in_schema=False, dependencies=[Depends(require_admin_key)])


# ---------------------------------------------------------------- serialization

def _customer(customer) -> dict:
    return {"id": customer.id, "name": customer.name, "phone": customer.phone, "email": customer.email,
            "preferred_language": customer.preferred_language}


def _sourcing(item: SourcingRequest, full: bool = False) -> dict:
    data = {
        "reference": item.reference, "status": item.status,
        "customer_sees": STATUS_LABELS[item.language][item.status],
        "product_description": item.product_description, "quantity": item.quantity,
        "shipping_preference": item.shipping_preference, "language": item.language,
        "created_at": item.created_at.isoformat(), "created_at_eat": queries.to_eat(item.created_at),
        "customer": _customer(item.customer),
    }
    if full:
        data.update(product_links=list(item.product_links), customer_notes=item.customer_notes,
                    staff_notes=item.staff_notes, updated_at=item.updated_at.isoformat(),
                    updated_at_eat=queries.to_eat(item.updated_at))
    return data


def _case(item: SupportCase, full: bool = False) -> dict:
    data = {
        "reference": item.reference, "reason": item.reason, "priority": is_priority(item.reason),
        "status": item.status, "summary": item.summary, "language": item.language,
        "created_at": item.created_at.isoformat(), "created_at_eat": queries.to_eat(item.created_at),
        "customer": _customer(item.customer),
    }
    if full:
        data.update(staff_notes=item.staff_notes, session_id=item.session_id,
                    updated_at=item.updated_at.isoformat(), updated_at_eat=queries.to_eat(item.updated_at))
    return data


def _page(result: queries.Page, convert) -> dict:
    return {"items": [convert(item) for item in result.items], "total": result.total,
            "page": result.page, "pages": result.pages, "page_size": queries.PAGE_SIZE}


def _history(session: Session, customer_id: int, exclude: str) -> dict:
    history = queries.customer_history(session, customer_id)
    return {
        "sourcing": [{"reference": r.reference, "status": r.status, "created_at_eat": queries.to_eat(r.created_at)}
                     for r in history["sourcing"] if r.reference != exclude],
        "cases": [{"reference": c.reference, "reason": c.reason, "status": c.status,
                   "created_at_eat": queries.to_eat(c.created_at)}
                  for c in history["cases"] if c.reference != exclude],
    }


def _handoff_store():
    from app import main  # late import: main imports this module

    return main.get_handoff_store()


def _chat_store():
    from app import main

    return main.get_chat_store()


class SourcingUpdate(BaseModel):
    status: Literal["new", "reviewing", "quoted", "confirmed", "purchased",
                    "shipped", "arrived", "collected", "cancelled"]
    staff_notes: str = Field("", max_length=queries.STAFF_NOTES_MAX)


class CaseUpdate(BaseModel):
    status: Literal["open", "in_progress", "resolved"]
    staff_notes: str = Field("", max_length=queries.STAFF_NOTES_MAX)


class HandoffUpdate(BaseModel):
    status: Literal["open", "resolved"]  # app.handoff.HANDOFF_STATUSES


# ---------------------------------------------------------------- routes

@router.get("/summary")
def summary(session: Session = Depends(get_session)):
    stats = queries.overview(session, _handoff_store())
    return {
        "support_cases": stats["case_counts"], "priority_open": stats["priority_open"],
        "sourcing": stats["sourcing_counts"], "sourcing_active": stats["sourcing_active"],
        "open_email_handoffs": stats["open_handoffs"],
        "feedback_last_7_days": {"helpful": stats["feedback_helpful"], "unhelpful": stats["feedback_unhelpful"]},
        "latest_cases": [_case(c) for c in stats["latest_cases"]],
        "latest_sourcing": [_sourcing(r) for r in stats["latest_sourcing"]],
    }


@router.get("/sourcing")
def sourcing_list(status: str = "active", q: str = "", page: int = 1, session: Session = Depends(get_session)):
    if status not in queries.SOURCING_FILTERS:
        raise HTTPException(status_code=400, detail=f"status must be one of {list(queries.SOURCING_FILTERS)}")
    return _page(queries.list_sourcing(session, status, q[:100], page), _sourcing)


@router.get("/sourcing/{reference}")
def sourcing_detail(reference: str, session: Session = Depends(get_session)):
    item = queries.get_sourcing(session, reference)
    if item is None:
        raise HTTPException(status_code=404, detail="Sourcing request not found")
    return {**_sourcing(item, full=True), "history": _history(session, item.customer_id, item.reference),
            "status_options": [{"value": s, "customer_sees": STATUS_LABELS[item.language][s]}
                               for s in STATUS_LABELS[item.language]]}


@router.post("/sourcing/{reference}")
def sourcing_update(reference: str, update: SourcingUpdate, session: Session = Depends(get_session)):
    item = queries.get_sourcing(session, reference)
    if item is None:
        raise HTTPException(status_code=404, detail="Sourcing request not found")
    queries.update_sourcing(session, item, update.status, update.staff_notes)
    return _sourcing(item, full=True)


@router.get("/cases")
def cases_list(status: str = "active", q: str = "", page: int = 1, session: Session = Depends(get_session)):
    if status not in queries.CASE_FILTERS:
        raise HTTPException(status_code=400, detail=f"status must be one of {list(queries.CASE_FILTERS)}")
    return _page(queries.list_cases(session, status, q[:100], page), _case)


@router.get("/cases/{reference}")
def case_detail(reference: str, session: Session = Depends(get_session)):
    item = queries.get_case(session, reference)
    if item is None:
        raise HTTPException(status_code=404, detail="Support case not found")
    return {**_case(item, full=True), "history": _history(session, item.customer_id, item.reference),
            "transcript": queries.chat_transcript(_chat_store(), item.session_id)}


@router.post("/cases/{reference}")
def case_update(reference: str, update: CaseUpdate, session: Session = Depends(get_session)):
    item = queries.get_case(session, reference)
    if item is None:
        raise HTTPException(status_code=404, detail="Support case not found")
    queries.update_case(session, item, update.status, update.staff_notes)
    return _case(item, full=True)


@router.get("/handoffs")
def handoffs_list(status: str = "open"):
    if status not in (*HANDOFF_STATUSES, "all"):
        raise HTTPException(status_code=400, detail="status must be open, resolved or all")
    rows = _handoff_store().list_handoffs(None if status == "all" else status)
    return {"items": [{**row, "priority": bool(row["priority"]), "email_sent": bool(row["email_sent"]),
                       "created_at_eat": queries.to_eat(row["created_at"])} for row in rows]}


@router.post("/handoffs/{handoff_id}")
def handoff_update(handoff_id: str, update: HandoffUpdate):
    if not _handoff_store().set_status(handoff_id, update.status):
        raise HTTPException(status_code=404, detail="Handoff not found")
    return {"handoff_id": handoff_id, "status": update.status}


@router.get("/feedback")
def feedback_list(helpful: str = "no", page: int = 1, session: Session = Depends(get_session)):
    if helpful not in ("no", "yes", "all"):
        raise HTTPException(status_code=400, detail="helpful must be no, yes or all")

    def convert(f):
        return {"id": f.id, "helpful": f.helpful, "comment": f.comment, "question": f.question,
                "answer": f.answer, "language": f.language, "session_id": f.session_id,
                "created_at": f.created_at.isoformat(), "created_at_eat": queries.to_eat(f.created_at)}

    return _page(queries.list_feedback(session, helpful, page), convert)
