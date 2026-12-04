"""Staff dashboard (/admin): login, access control, CSRF, listing and status updates."""

import re
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app import config
from app.admin import auth
from app.db.database import get_session_factory
from app.handoff import HandoffStore, new_handoff
from app.main import app
from app.rag.memory import create_conversation_chain
from app.services.feedback import create_feedback
from app.services.sourcing_requests import create_sourcing_request
from app.services.support_cases import create_support_case

PASSWORD = "correct horse battery"


@pytest.fixture(autouse=True)
def admin_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADMIN_PASSWORD", PASSWORD)
    auth.login_limiter.reset()
    store = HandoffStore(tmp_path / "handoffs.db")
    with patch("app.main.get_handoff_store", return_value=store):
        yield store


@pytest.fixture
def client():
    # https base URL so the Secure cookie is sent back, as on Railway.
    return TestClient(app, base_url="https://testserver")


@pytest.fixture
def staff(client):
    response = client.post("/admin/login", data={"password": PASSWORD, "next": "/admin"}, follow_redirects=False)
    assert response.status_code == 303
    return client


def csrf(page_html: str) -> str:
    return re.search(r'name="csrf_token" value="([^"]+)"', page_html).group(1)


def make_data():
    with get_session_factory()() as session:
        sourcing = create_sourcing_request(
            session, name="Baraka <script>alert(1)</script>", phone="+255754111222", email=None,
            product_description="Leather shoes, size 42", product_links=["https://detail.1688.com/offer/1.html",
                                                                         "javascript:alert(1)"],
            quantity=30, shipping_preference="sea", customer_notes=None, language="sw",
        )
        case = create_support_case(
            session, name="Asha", phone="+255713000111", email=None, reason="payment",
            summary="Paid yesterday, no confirmation", session_id="chat-session-0001", language="en",
        )
        create_feedback(session, session_id="chat-session-0002", helpful=False, comment="Not clear",
                        question="Mnafanya delivery Arusha?", answer="Sina taarifa.", language="sw")
        return sourcing.reference, case.reference


# ---------------------------------------------------------------- access

def test_dashboard_is_hidden_without_password(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_PASSWORD", "")
    assert client.get("/admin/login").status_code == 404
    assert client.get("/admin", follow_redirects=False).status_code == 404


def test_short_password_disables_dashboard(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_PASSWORD", "short")
    assert client.get("/admin/login").status_code == 404
    assert client.post("/admin/login", data={"password": "short"}).status_code == 404


def test_pages_redirect_to_login(client):
    response = client.get("/admin/sourcing?status=new", follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"] == "/admin/login?next=/admin/sourcing%3Fstatus%3Dnew"


def test_wrong_password_and_rate_limit(client):
    assert "Wrong password" in client.post("/admin/login", data={"password": "nope"}).text
    for _ in range(4):
        client.post("/admin/login", data={"password": "nope"})
    blocked = client.post("/admin/login", data={"password": PASSWORD}, follow_redirects=False)
    assert blocked.status_code == 200 and "Too many attempts" in blocked.text


def test_login_sets_strict_httponly_cookie_and_redirects_only_inside_admin(client):
    response = client.post("/admin/login", data={"password": PASSWORD, "next": "https://evil.example/x"},
                           follow_redirects=False)
    assert response.headers["location"] == "/admin"
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie and "secure" in cookie and "path=/admin" in cookie


def test_tampered_or_expired_cookie_is_rejected(client):
    good = auth.new_session_cookie()
    expires, nonce, signature = good.split(".")
    assert auth.read_session(good) is not None
    assert auth.read_session(f"{int(expires) + 999}.{nonce}.{signature}") is None
    assert auth.read_session(auth.new_session_cookie(now=0)) is None
    assert auth.read_session("garbage") is None


def test_password_change_logs_everyone_out(staff, monkeypatch):
    assert staff.get("/admin").status_code == 200
    monkeypatch.setattr(config, "ADMIN_PASSWORD", "a different long password")
    assert staff.get("/admin", follow_redirects=False).status_code == 303


def test_security_headers(staff):
    headers = staff.get("/admin").headers
    assert headers["cache-control"] == "no-store"
    assert "noindex" in headers["x-robots-tag"]
    assert "frame-ancestors 'none'" in headers["content-security-policy"]
    assert "script-src" not in headers["content-security-policy"]  # default-src 'none' blocks scripts


def test_customer_api_is_unaffected(client):
    assert "content-security-policy" not in client.get("/health").headers


# ---------------------------------------------------------------- pages

def test_overview_and_lists(staff):
    sourcing_ref, case_ref = make_data()
    overview = staff.get("/admin").text
    assert sourcing_ref in overview and case_ref in overview and "1 priority" in overview
    assert sourcing_ref in staff.get("/admin/sourcing").text
    assert case_ref in staff.get("/admin/cases").text
    assert "Mnafanya delivery Arusha?" in staff.get("/admin/feedback").text


def test_search_by_phone_name_and_reference(staff):
    sourcing_ref, case_ref = make_data()
    assert sourcing_ref in staff.get("/admin/sourcing", params={"q": "0754 111 222"}).text
    assert sourcing_ref in staff.get("/admin/sourcing", params={"q": sourcing_ref.lower()}).text
    assert sourcing_ref in staff.get("/admin/sourcing", params={"q": "leather"}).text
    assert sourcing_ref not in staff.get("/admin/sourcing", params={"q": "bicycle"}).text
    assert case_ref in staff.get("/admin/cases", params={"q": "asha"}).text


def test_customer_text_is_escaped_and_only_web_links_are_clickable(staff):
    sourcing_ref, _ = make_data()
    page = staff.get(f"/admin/sourcing/{sourcing_ref}").text
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;" in page
    assert 'href="https://detail.1688.com/offer/1.html"' in page
    assert 'href="javascript:' not in page


def test_update_sourcing_status_changes_customer_lookup(staff):
    sourcing_ref, _ = make_data()
    page = staff.get(f"/admin/sourcing/{sourcing_ref}").text
    saved = staff.post(f"/admin/sourcing/{sourcing_ref}",
                       data={"status": "quoted", "staff_notes": "Supplier quote 4.2 USD/pair", "csrf_token": csrf(page)})
    assert saved.status_code == 200 and "Bei imetumwa" in saved.text  # customer's language is Kiswahili
    lookup = staff.post("/api/requests/lookup", json={"reference": sourcing_ref, "phone": "0754111222", "language": "sw"})
    assert lookup.json()["status"] == "quoted"
    assert "Supplier quote" not in lookup.text  # staff notes stay internal


def test_update_requires_csrf_and_same_origin(staff):
    sourcing_ref, _ = make_data()
    token = csrf(staff.get(f"/admin/sourcing/{sourcing_ref}").text)
    assert staff.post(f"/admin/sourcing/{sourcing_ref}", data={"status": "quoted"}).status_code == 403
    assert staff.post(f"/admin/sourcing/{sourcing_ref}", data={"status": "quoted", "csrf_token": token},
                      headers={"Origin": "https://evil.example"}).status_code == 403
    assert staff.post(f"/admin/sourcing/{sourcing_ref}", data={"status": "bogus", "csrf_token": token}).status_code == 400
    assert staff.get("/admin/sourcing/ABS-NOTREAL1").status_code == 404


def test_case_detail_shows_chat_and_updates(staff, temporary_chat_store):
    _, case_ref = make_data()
    chain = create_conversation_chain(RunnableLambda(lambda x: {"answer": "Please use the human support option."}),
                                      checkpointer=temporary_chat_store.saver)
    chain.invoke({"question": "I paid but got no confirmation", "language": "en"},
                 config={"configurable": {"session_id": "chat-session-0001"}})
    page = staff.get(f"/admin/cases/{case_ref}").text
    assert "I paid but got no confirmation" in page and "Please use the human support option." in page
    saved = staff.post(f"/admin/cases/{case_ref}",
                       data={"status": "resolved", "staff_notes": "Payment found", "csrf_token": csrf(page)})
    assert saved.status_code == 200 and "Saved." in saved.text
    assert case_ref not in staff.get("/admin/cases").text           # active filter hides resolved
    assert case_ref in staff.get("/admin/cases?status=resolved").text


def test_email_handoffs_can_be_resolved(staff, admin_enabled):
    record = new_handoff("refund", "mteja@example.com", "Nataka kurudishiwa pesa", None)
    admin_enabled.save(record)
    page = staff.get("/admin/handoffs").text
    assert "mteja@example.com" in page
    staff.post(f"/admin/handoffs/{record.handoff_id}", data={"status": "resolved", "csrf_token": csrf(page)})
    assert admin_enabled.get(record.handoff_id)["status"] == "resolved"
    assert "mteja@example.com" not in staff.get("/admin/handoffs").text


def test_logout(staff):
    token = csrf(staff.get("/admin").text)
    staff.post("/admin/logout", data={"csrf_token": token})
    assert staff.get("/admin", follow_redirects=False).status_code == 303
