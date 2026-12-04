"""Staff JSON API (/api/admin) used by the OrderDesk PHP admin panel."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from app import config
from app.db.database import get_session_factory
from app.handoff import HandoffStore, new_handoff
from app.main import app
from app.rag.memory import create_conversation_chain
from app.services.feedback import create_feedback
from app.services.sourcing_requests import create_sourcing_request
from app.services.support_cases import create_support_case

KEY = "k" * 40
HEADERS = {"X-Admin-Key": KEY}


@pytest.fixture(autouse=True)
def api_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "ADMIN_API_KEY", KEY)
    store = HandoffStore(tmp_path / "handoffs.db")
    with patch("app.main.get_handoff_store", return_value=store):
        yield store


@pytest.fixture
def client():
    return TestClient(app)


@pytest.fixture
def data():
    with get_session_factory()() as session:
        sourcing = create_sourcing_request(
            session, name="Baraka Mushi", phone="+255754111222", email=None,
            product_description="Leather shoes, size 42", product_links=["https://detail.1688.com/offer/1.html"],
            quantity=30, shipping_preference="sea", customer_notes="Before December", language="sw",
        )
        case = create_support_case(
            session, name="Asha", phone="+255713000111", email=None, reason="payment",
            summary="Paid yesterday, no confirmation", session_id="chat-session-0001", language="en",
        )
        create_feedback(session, session_id="chat-session-0002", helpful=False, comment=None,
                        question="Mnafanya delivery Arusha?", answer="Sina taarifa.", language="sw")
        return {"sourcing": sourcing.reference, "case": case.reference}


def test_switched_off_without_key(client, monkeypatch):
    monkeypatch.setattr(config, "ADMIN_API_KEY", "")
    assert client.get("/api/admin/summary", headers=HEADERS).status_code == 404
    monkeypatch.setattr(config, "ADMIN_API_KEY", "too-short")
    assert client.get("/api/admin/summary", headers={"X-Admin-Key": "too-short"}).status_code == 404


def test_wrong_or_missing_key_is_rejected(client, data):
    assert client.get("/api/admin/summary").status_code == 401
    assert client.get("/api/admin/sourcing", headers={"X-Admin-Key": "x" * 40}).status_code == 401
    assert client.post(f"/api/admin/sourcing/{data['sourcing']}", json={"status": "quoted"}).status_code == 401


def test_chat_api_key_cannot_read_customer_records(client, monkeypatch):
    monkeypatch.setattr(config, "API_KEY", "chat-key-" + "c" * 30)
    assert client.get("/api/admin/summary", headers={"X-API-Key": config.API_KEY}).status_code == 401


def test_summary(client, data):
    body = client.get("/api/admin/summary", headers=HEADERS).json()
    assert body["support_cases"]["open"] == 1 and body["priority_open"] == 1
    assert body["sourcing"]["new"] == 1 and body["feedback_last_7_days"]["unhelpful"] == 1
    assert body["latest_cases"][0]["reference"] == data["case"]


def test_sourcing_list_detail_and_update(client, data):
    listing = client.get("/api/admin/sourcing", params={"q": "0754 111 222"}, headers=HEADERS).json()
    assert listing["total"] == 1 and listing["items"][0]["customer"]["name"] == "Baraka Mushi"
    assert "staff_notes" not in listing["items"][0]  # list stays small

    detail = client.get(f"/api/admin/sourcing/{data['sourcing'].lower()}", headers=HEADERS).json()
    assert detail["product_links"] == ["https://detail.1688.com/offer/1.html"]
    assert detail["customer_sees"] == "Imepokelewa"
    assert {"value": "quoted", "customer_sees": "Bei imetumwa"} in detail["status_options"]

    updated = client.post(f"/api/admin/sourcing/{data['sourcing']}", headers=HEADERS,
                          json={"status": "quoted", "staff_notes": "4.2 USD/pair"})
    assert updated.status_code == 200 and updated.json()["customer_sees"] == "Bei imetumwa"
    lookup = client.post("/api/requests/lookup", json={"reference": data["sourcing"], "phone": "0754111222"})
    assert lookup.json()["status"] == "quoted" and "4.2 USD" not in lookup.text


def test_rejects_bad_input(client, data):
    assert client.post(f"/api/admin/sourcing/{data['sourcing']}", headers=HEADERS,
                       json={"status": "bogus"}).status_code == 422
    assert client.post(f"/api/admin/cases/{data['case']}", headers=HEADERS,
                       json={"status": "resolved", "staff_notes": "x" * 5001}).status_code == 422
    assert client.get("/api/admin/sourcing", params={"status": "bogus"}, headers=HEADERS).status_code == 400
    assert client.get("/api/admin/sourcing/ABS-NOTREAL1", headers=HEADERS).status_code == 404


def test_case_detail_with_transcript_and_update(client, data, temporary_chat_store):
    chain = create_conversation_chain(RunnableLambda(lambda x: {"answer": "Please use the human support option."}),
                                      checkpointer=temporary_chat_store.saver)
    chain.invoke({"question": "I paid but got no confirmation", "language": "en"},
                 config={"configurable": {"session_id": "chat-session-0001"}})
    detail = client.get(f"/api/admin/cases/{data['case']}", headers=HEADERS).json()
    assert detail["priority"] is True
    assert detail["transcript"] == [{"role": "Customer", "text": "I paid but got no confirmation"},
                                    {"role": "Assistant", "text": "Please use the human support option."}]
    client.post(f"/api/admin/cases/{data['case']}", headers=HEADERS, json={"status": "resolved", "staff_notes": "Found"})
    assert client.get("/api/admin/cases", headers=HEADERS).json()["total"] == 0  # active only
    assert client.get("/api/admin/cases", params={"status": "resolved"}, headers=HEADERS).json()["total"] == 1


def test_handoffs(client, api_enabled):
    record = new_handoff("refund", "mteja@example.com", "Nataka kurudishiwa pesa", None)
    api_enabled.save(record)
    items = client.get("/api/admin/handoffs", headers=HEADERS).json()["items"]
    assert items[0]["customer_email"] == "mteja@example.com" and items[0]["priority"] is True
    assert client.post(f"/api/admin/handoffs/{record.handoff_id}", headers=HEADERS,
                       json={"status": "resolved"}).status_code == 200
    assert client.get("/api/admin/handoffs", headers=HEADERS).json()["items"] == []
    assert client.post("/api/admin/handoffs/nope", headers=HEADERS, json={"status": "resolved"}).status_code == 404


def test_feedback(client, data):
    items = client.get("/api/admin/feedback", headers=HEADERS).json()["items"]
    assert items[0]["question"] == "Mnafanya delivery Arusha?" and items[0]["helpful"] is False
