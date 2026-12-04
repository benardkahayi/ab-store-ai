"""Staff dashboard pages at /admin (server-rendered HTML, no JavaScript).

Disabled (404) unless ADMIN_PASSWORD is set; see app/admin/auth.py.
"""

from pathlib import Path
from urllib.parse import urlsplit

from fastapi import APIRouter, Depends, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.admin import queries
from app.admin.auth import (
    AdminSession,
    clear_session_cookie,
    login_allowed,
    password_matches,
    read_session,
    COOKIE_NAME,
    require_admin,
    require_dashboard,
    safe_next,
    set_session_cookie,
    check_same_origin,
    verify_csrf,
)
from app.db.database import get_session
from app.db.models import SOURCING_STATUSES, SUPPORT_CASE_STATUSES
from app.handoff import HANDOFF_STATUSES
from app.services.sourcing_requests import STATUS_LABELS
from app.services.support_cases import PRIORITY_REASONS

templates = Jinja2Templates(directory=Path(__file__).parent / "templates")
templates.env.filters["eat"] = queries.to_eat


def _web_link(url: str) -> str | None:
    """Only http(s) links become clickable; anything else is shown as text."""
    return url if urlsplit(str(url)).scheme in ("http", "https") else None


templates.env.filters["web_link"] = _web_link

STAFF_LABELS = {
    "new": "New", "reviewing": "Reviewing", "quoted": "Quoted", "confirmed": "Confirmed",
    "purchased": "Purchased", "shipped": "Shipped", "arrived": "Arrived", "collected": "Collected",
    "cancelled": "Cancelled", "open": "Open", "in_progress": "In progress", "resolved": "Resolved",
    "active": "Active (not finished)", "all": "All",
}
REASON_LABELS = {
    "payment": "Payment", "refund": "Refund", "complaint": "Complaint", "order_status": "Order status",
    "human_requested": "Asked for a person", "ai_unavailable": "AI unavailable", "other": "Other",
}
templates.env.globals.update(
    STAFF_LABELS=STAFF_LABELS, REASON_LABELS=REASON_LABELS, CUSTOMER_LABELS=STATUS_LABELS,
    PRIORITY_REASONS=PRIORITY_REASONS,
)

router = APIRouter(prefix="/admin", include_in_schema=False)


def _page(request: Request, name: str, admin: AdminSession | None, nav: str, **context) -> HTMLResponse:
    return templates.TemplateResponse(request, name, {"admin": admin, "nav": nav, **context})


def _handoff_store():
    from app import main  # late import: main imports this module

    return main.get_handoff_store()


def _chat_store():
    from app import main

    return main.get_chat_store()


async def admin_security_headers(request: Request, call_next):
    """Middleware: dashboard pages are never cached, framed or indexed, and run no scripts."""
    response = await call_next(request)
    if request.url.path.startswith("/admin"):
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Robots-Tag"] = "noindex, nofollow"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; style-src 'unsafe-inline'; img-src 'self' data:; "
            "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
        )
    return response


# ---------------------------------------------------------------- login

@router.get("/login", dependencies=[Depends(require_dashboard)])
def login_page(request: Request, next: str = "/admin"):
    if read_session(request.cookies.get(COOKIE_NAME)):
        return RedirectResponse(safe_next(next), status_code=303)
    return _page(request, "login.html", None, "login", next=safe_next(next), error=None)


@router.post("/login", dependencies=[Depends(require_dashboard)])
def login(request: Request, password: str = Form(""), next: str = Form("/admin")):
    check_same_origin(request)
    if not login_allowed(request):
        return _page(request, "login.html", None, "login", next=safe_next(next),
                     error="Too many attempts. Wait a minute and try again.")
    if not password_matches(password):
        return _page(request, "login.html", None, "login", next=safe_next(next), error="Wrong password.")
    response = RedirectResponse(safe_next(next), status_code=303)
    set_session_cookie(response, request)
    return response


@router.post("/logout")
def logout(request: Request, csrf_token: str = Form(""), admin: AdminSession = Depends(require_admin)):
    verify_csrf(request, admin, csrf_token)
    response = RedirectResponse("/admin/login", status_code=303)
    clear_session_cookie(response)
    return response


# ---------------------------------------------------------------- overview

@router.get("")
def overview(request: Request, admin: AdminSession = Depends(require_admin), session: Session = Depends(get_session)):
    return _page(request, "overview.html", admin, "overview", stats=queries.overview(session, _handoff_store()))


# ---------------------------------------------------------------- sourcing requests

@router.get("/sourcing")
def sourcing_list(request: Request, status: str = "active", q: str = "", page: int = 1,
                  admin: AdminSession = Depends(require_admin), session: Session = Depends(get_session)):
    status = status if status in queries.SOURCING_FILTERS else "active"
    return _page(request, "sourcing_list.html", admin, "sourcing", status=status, q=q,
                 filters=queries.SOURCING_FILTERS, result=queries.list_sourcing(session, status, q[:100], page))


def _sourcing_or_404(session: Session, reference: str):
    item = queries.get_sourcing(session, reference)
    if item is None:
        raise HTTPException(status_code=404, detail="Sourcing request not found")
    return item


@router.get("/sourcing/{reference}")
def sourcing_detail(request: Request, reference: str, saved: bool = False,
                    admin: AdminSession = Depends(require_admin), session: Session = Depends(get_session)):
    item = _sourcing_or_404(session, reference)
    return _page(request, "sourcing_detail.html", admin, "sourcing", item=item, saved=saved,
                 statuses=SOURCING_STATUSES, history=queries.customer_history(session, item.customer_id))


@router.post("/sourcing/{reference}")
def sourcing_update(request: Request, reference: str, status: str = Form(...), staff_notes: str = Form(""),
                    csrf_token: str = Form(""), admin: AdminSession = Depends(require_admin),
                    session: Session = Depends(get_session)):
    verify_csrf(request, admin, csrf_token)
    item = _sourcing_or_404(session, reference)
    try:
        queries.update_sourcing(session, item, status, staff_notes)
    except ValueError:
        raise HTTPException(status_code=400, detail="Unknown status") from None
    return RedirectResponse(f"/admin/sourcing/{item.reference}?saved=1", status_code=303)


# ---------------------------------------------------------------- support cases

@router.get("/cases")
def cases_list(request: Request, status: str = "active", q: str = "", page: int = 1,
               admin: AdminSession = Depends(require_admin), session: Session = Depends(get_session)):
    status = status if status in queries.CASE_FILTERS else "active"
    return _page(request, "cases_list.html", admin, "cases", status=status, q=q,
                 filters=queries.CASE_FILTERS, result=queries.list_cases(session, status, q[:100], page))


def _case_or_404(session: Session, reference: str):
    item = queries.get_case(session, reference)
    if item is None:
        raise HTTPException(status_code=404, detail="Support case not found")
    return item


@router.get("/cases/{reference}")
def case_detail(request: Request, reference: str, saved: bool = False,
                admin: AdminSession = Depends(require_admin), session: Session = Depends(get_session)):
    item = _case_or_404(session, reference)
    return _page(request, "case_detail.html", admin, "cases", item=item, saved=saved,
                 statuses=SUPPORT_CASE_STATUSES, history=queries.customer_history(session, item.customer_id),
                 transcript=queries.chat_transcript(_chat_store(), item.session_id))


@router.post("/cases/{reference}")
def case_update(request: Request, reference: str, status: str = Form(...), staff_notes: str = Form(""),
                csrf_token: str = Form(""), admin: AdminSession = Depends(require_admin),
                session: Session = Depends(get_session)):
    verify_csrf(request, admin, csrf_token)
    item = _case_or_404(session, reference)
    try:
        queries.update_case(session, item, status, staff_notes)
    except ValueError:
        raise HTTPException(status_code=400, detail="Unknown status") from None
    return RedirectResponse(f"/admin/cases/{item.reference}?saved=1", status_code=303)


# ---------------------------------------------------------------- email handoffs

@router.get("/handoffs")
def handoffs_list(request: Request, status: str = "open", admin: AdminSession = Depends(require_admin)):
    status = status if status in (*HANDOFF_STATUSES, "all") else "open"
    items = _handoff_store().list_handoffs(None if status == "all" else status)
    return _page(request, "handoffs.html", admin, "handoffs", status=status, items=items,
                 filters=(*HANDOFF_STATUSES, "all"))


@router.post("/handoffs/{handoff_id}")
def handoff_update(request: Request, handoff_id: str, status: str = Form(...), csrf_token: str = Form(""),
                   back: str = Form("open"), admin: AdminSession = Depends(require_admin)):
    verify_csrf(request, admin, csrf_token)
    try:
        found = _handoff_store().set_status(handoff_id, status)
    except ValueError:
        raise HTTPException(status_code=400, detail="Unknown status") from None
    if not found:
        raise HTTPException(status_code=404, detail="Handoff not found")
    back = back if back in (*HANDOFF_STATUSES, "all") else "open"
    return RedirectResponse(f"/admin/handoffs?status={back}", status_code=303)


# ---------------------------------------------------------------- feedback

@router.get("/feedback")
def feedback_list(request: Request, helpful: str = "no", page: int = 1,
                  admin: AdminSession = Depends(require_admin), session: Session = Depends(get_session)):
    helpful = helpful if helpful in ("no", "yes", "all") else "no"
    return _page(request, "feedback.html", admin, "feedback", helpful=helpful,
                 result=queries.list_feedback(session, helpful, page))
