import logging
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field, field_validator

from app import config
from app.config import ALLOWED_ORIGINS, DEFAULT_LANGUAGE
from app.handoff import HandoffStore, email_configured, new_handoff, send_handoff_email
from app.rag.hybrid_retriever import create_hybrid_retriever
from app.rag.chat_store import ChatStore
from app.rag.language import detect_language
from app.rag.loader import load_markdown_documents
from app.rag.memory import create_conversation_chain
from app.rag.pipeline import create_rag_chain
from app.rag.splitter import split_documents
from app.rag.vector_store import create_vector_store
from app.security import enforce_rate_limit, require_api_key
from app.tools.shipping import calculate_product_quote, validate_shipping_estimate

logger = logging.getLogger("ab_store.api")

app = FastAPI(
    title="AB Store AI Assistant",
    description="AI Customer Support API for AB Store China Agency",
    version="1.0.0"
)

# Let the AB Store website call the API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

SupportedLanguage = Literal["en", "sw"]


class SupportRequest(BaseModel):
    # Swagger "Try it out" example: no language, so it is detected from the question.
    model_config = {"json_schema_extra": {"examples": [{"question": "Namba za malipo ni zipi?"}]}}

    question: str = Field(..., min_length=1, max_length=2000, description="Customer question")
    session_id: str | None = Field(
        default=None,
        min_length=16,
        max_length=100,
        pattern=r"^[A-Za-z0-9_-]+$",
        description=(
            "Conversation ID returned by a previous reply. Leave it out on the "
            "first message; the server creates a new random one."
        ),
    )
    language: SupportedLanguage | None = Field(
        default=None,
        description="Response language: en or sw. Leave it out to detect it from the question.",
    )

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value):
        # Accept "EN" or " sw " from the website, but still reject unsupported languages.
        return value.strip().lower() if isinstance(value, str) else value


class SupportResponse(BaseModel):
    answer: str
    citations: list[str]
    session_id: str
    language: str
    human_support_required: bool = False


class ShippingQuoteRequest(BaseModel):
    unit_price_usd: float | int | str = Field(..., gt=0, description="Unit price in USD")
    quantity: int = Field(..., gt=0, description="Product quantity")
    shipping_estimate_usd: float | int | str = Field(default=0, ge=0, description="Shipping estimate in USD")


class ShippingQuoteResponse(BaseModel):
    product_subtotal_usd: str
    shipping_estimate_usd: str
    total_estimate_usd: str


class ShippingEstimateRequest(BaseModel):
    method: str = Field(..., description="Shipping method: air or sea")
    estimated_amount_usd: float | int | str = Field(..., description="Estimated shipping cost in USD")
    actual_weight_kg: float | int | str | None = Field(default=None, description="Required for air shipping")
    volume_cbm: float | int | str | None = Field(default=None, description="Required for sea shipping")


class ShippingEstimateResponse(BaseModel):
    method: str
    valid: bool
    expected_usd: str
    estimated_usd: str
    variance_usd: str


class HandoffRequest(BaseModel):
    issue_type: str = Field(
        ..., min_length=1, max_length=50, pattern=r"^[A-Za-z0-9_ -]+$",
        description="Category of the customer issue, e.g. payment, refund, order_dispute",
    )
    customer_email: EmailStr = Field(..., description="Customer email for follow-up")
    summary: str = Field(..., min_length=1, max_length=2000, description="Issue summary for human support")
    session_id: str | None = Field(
        default=None, min_length=16, max_length=100, pattern=r"^[A-Za-z0-9_-]+$",
        description="Chat session ID, so staff can find the conversation",
    )


class HandoffResponse(BaseModel):
    handoff_id: str
    issue_type: str
    status: str
    recommended_channel: str
    customer_email: str
    summary: str
    team_notified_by_email: bool
    follow_up_steps: list[str]


KNOWLEDGE_BASE_DIR = Path(__file__).resolve().parents[1] / "knowledge_base"
RETRIEVAL_TOP_K = 3


@lru_cache(maxsize=1)
def get_retriever():
    """Build the hybrid (vector + BM25) retriever once and reuse it.

    BM25 reads chunks from the Markdown files, while vector search reads the
    ChromaDB index. After editing the knowledge base, run
    scripts/index_knowledge_base.py and restart the API so both stay in sync.
    """
    vector_store = create_vector_store()
    chunks = split_documents(load_markdown_documents(KNOWLEDGE_BASE_DIR))
    return create_hybrid_retriever(vector_store, chunks, top_k=RETRIEVAL_TOP_K)


@lru_cache(maxsize=1)
def get_chat_store() -> ChatStore:
    """SQLite chat memory shared by all requests (survives restarts)."""
    return ChatStore(config.CHAT_DB_PATH, retention_days=config.CHAT_RETENTION_DAYS)


@lru_cache(maxsize=1)
def get_conversation_chain():
    """Build the conversation chain once; history is saved in SQLite per session.

    With several API servers, each needs to reach the same database file;
    move to a Postgres checkpointer at that point.
    """
    return create_conversation_chain(
        create_rag_chain(get_retriever()),
        checkpointer=get_chat_store().saver,
    )


@lru_cache(maxsize=1)
def get_handoff_store() -> HandoffStore:
    return HandoffStore(config.HANDOFF_DB_PATH)


# Shown when the AI cannot answer. No support contact details are invented here.
FALLBACK_ANSWERS = {
    "en": (
        "Sorry, I cannot answer your question right now. "
        "Please use the human support option and the AB Store team will assist you."
    ),
    "sw": (
        "Samahani, siwezi kujibu swali lako kwa sasa. "
        "Tafadhali tumia chaguo la msaada wa mhudumu na timu ya AB Store itakusaidia."
    ),
}


# Removes tags like "[business_profile.md]" if the model writes them anyway.
SOURCE_TAG = re.compile(r"\s*\[[^\[\]\n]*\.md\]")


def clean_answer(text: str) -> str:
    return SOURCE_TAG.sub("", text).strip()


def unique_citations(documents) -> list[str]:
    citations = []
    for document in documents:
        source = document.metadata.get("filename") or document.metadata.get("source") or "unknown source"
        if source not in citations:
            citations.append(source)
    return citations


def _record_turn(session_id: str) -> None:
    try:
        get_chat_store().after_turn(session_id)
    except Exception:
        # Housekeeping only: never fail the customer's reply because of it.
        logger.exception("Chat store housekeeping failed (session=%s)", session_id)


def generate_support_reply(question: str, session_id: str, language: str = DEFAULT_LANGUAGE) -> SupportResponse:
    try:
        # Step 1: Generate a grounded answer; the session ID selects the conversation history.
        answer_text = get_conversation_chain().invoke(
            {"question": question, "language": language},
            config={"configurable": {"session_id": session_id}},
        )
        # Keep the saved conversation small and mark the session as active.
        _record_turn(session_id)
        # Step 2: Cite the sources. Retrieval is deterministic, so this returns the
        # same chunks the model saw (at the cost of one extra embedding call).
        citations = unique_citations(get_retriever().invoke(question))
    except Exception:
        # Step 3: Never show raw errors or raw knowledge-base text to customers.
        logger.exception("Support reply failed (session=%s, language=%s)", session_id, language)
        return SupportResponse(
            answer=FALLBACK_ANSWERS[language],
            citations=[],
            session_id=session_id,
            language=language,
            human_support_required=True,
        )

    return SupportResponse(
        answer=clean_answer(answer_text),
        citations=citations,
        session_id=session_id,
        language=language,
        human_support_required=False,
    )


@app.get("/")
def home():
    return {
        "business": "AB Store China Agency",
        "message": "Welcome to AB Store AI Assistant",
        "status": "running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


@app.post(
    "/api/support/chat",
    response_model=SupportResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def support_chat(request: SupportRequest):
    # Step 1: Validate that a question is present before retrieving context.
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    # Step 2: Build and return the support answer with source citations.
    return generate_support_reply(
        question=request.question,
        # A new conversation gets an unguessable ID so customers never share history.
        session_id=request.session_id or uuid.uuid4().hex,
        # The website can choose the language; otherwise reply in the customer's language.
        language=request.language or detect_language(request.question),
    )


@app.post("/api/shipping/quote", response_model=ShippingQuoteResponse, dependencies=[Depends(require_api_key)])
def shipping_quote(request: ShippingQuoteRequest):
    # Step 1: Reuse the deterministic AB Store business logic for pricing.
    try:
        quote = calculate_product_quote(
            request.unit_price_usd,
            quantity=request.quantity,
            shipping_estimate_usd=request.shipping_estimate_usd,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None

    # Step 2: Convert Decimal totals into JSON-safe strings for clients.
    return ShippingQuoteResponse(
        product_subtotal_usd=str(quote["product_subtotal_usd"]),
        shipping_estimate_usd=str(quote["shipping_estimate_usd"]),
        total_estimate_usd=str(quote["total_estimate_usd"]),
    )


@app.post("/api/shipping/estimate", response_model=ShippingEstimateResponse, dependencies=[Depends(require_api_key)])
def shipping_estimate(request: ShippingEstimateRequest):
    # Step 1: Validate the shipping method and required measurement input.
    try:
        result = validate_shipping_estimate(
            method=request.method,
            estimated_amount_usd=request.estimated_amount_usd,
            actual_weight_kg=request.actual_weight_kg,
            volume_cbm=request.volume_cbm,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from None

    # Step 2: Return the official expected AB Store cost and variance for client review.
    return ShippingEstimateResponse(
        method=str(result["method"]),
        valid=bool(result["valid"]),
        expected_usd=str(result["expected_usd"]),
        estimated_usd=str(result["estimated_usd"]),
        variance_usd=str(result["variance_usd"]),
    )


@app.post(
    "/api/support/handoff",
    response_model=HandoffResponse,
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def support_handoff(request: HandoffRequest, background_tasks: BackgroundTasks):
    # Step 1: Save the request first, so it is never lost even if email fails.
    record = new_handoff(
        issue_type=request.issue_type,
        customer_email=str(request.customer_email),
        summary=request.summary,
        session_id=request.session_id,
    )
    store = get_handoff_store()
    try:
        store.save(record)
    except Exception:
        logger.exception("Could not save handoff")
        raise HTTPException(
            status_code=503,
            detail="Human support is temporarily unavailable. Please try again shortly.",
        ) from None

    # Step 2: Email the AB Store team after the response is sent (if SMTP is configured).
    email_queued = email_configured()
    if email_queued:
        background_tasks.add_task(send_handoff_email, record, store)
    else:
        logger.warning("Handoff %s saved but SMTP is not configured; no email sent", record.handoff_id)

    # Step 3: Provide a clear checklist for support to follow up with the customer.
    follow_up_steps = [
        "Confirm the customer identity and relevant order details securely.",
        "Review the issue summary and verify any supported evidence or documentation.",
        "Respond with the next action and timeline for the customer.",
    ]

    return HandoffResponse(
        handoff_id=record.handoff_id,
        issue_type=record.issue_type,
        status="escalated",
        recommended_channel="priority_human_support" if record.priority else "human_support_team",
        customer_email=record.customer_email,
        summary=record.summary,
        team_notified_by_email=email_queued,
        follow_up_steps=follow_up_steps,
    )
