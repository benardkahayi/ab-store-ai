import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import DEFAULT_LANGUAGE, DEFAULT_SESSION_ID
from app.db.database import get_session
from app.db.identifiers import normalize_phone
from app.services.support_cases import create_support_case, is_priority
from app.rag.hybrid_retriever import create_hybrid_retriever
from app.rag.loader import load_markdown_documents
from app.rag.memory import create_conversation_chain
from app.rag.pipeline import create_rag_chain
from app.rag.splitter import split_documents
from app.rag.vector_store import create_vector_store
from app.tools.escalation import detect_handoff_reason
from app.tools.shipping import calculate_product_quote, validate_shipping_estimate

logger = logging.getLogger("ab_store.api")

app = FastAPI(
    title="AB Store AI Assistant",
    description="AI Customer Support API for AB Store China Agency",
    version="1.0.0"
)

SupportedLanguage = Literal["en", "sw"]
# Must match SUPPORT_CASE_REASONS in app/db/models.py (enforced by the database too).
SupportCaseReason = Literal[
    "payment", "refund", "complaint", "order_status", "human_requested", "ai_unavailable", "other"
]


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000, description="Customer question")
    session_id: str = Field(default=DEFAULT_SESSION_ID, min_length=1, max_length=100, description="Session ID")
    language: SupportedLanguage = Field(default=DEFAULT_LANGUAGE, description="Response language: en or sw")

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
    # Why human support is needed: payment, refund, complaint, order_status,
    # human_requested, or ai_unavailable. None when no handoff is needed.
    handoff_reason: str | None = None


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
    name: str = Field(..., min_length=1, max_length=120, description="Customer name")
    phone: str = Field(..., min_length=1, max_length=30, description="Phone/WhatsApp number, e.g. 0712345678 or +254712345678")
    email: str | None = Field(default=None, max_length=254, description="Optional email")
    reason: SupportCaseReason = Field(default="other", description="Use handoff_reason from the chat response")
    summary: str = Field(..., min_length=1, max_length=2000, description="What the customer needs help with")
    session_id: str | None = Field(default=None, max_length=100, description="Chat session, so staff can see the conversation")
    language: SupportedLanguage = Field(default=DEFAULT_LANGUAGE)

    @field_validator("name", "summary")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value

    @field_validator("phone")
    @classmethod
    def valid_phone(cls, value: str) -> str:
        return normalize_phone(value)

    @field_validator("email")
    @classmethod
    def valid_email(cls, value: str | None) -> str | None:
        value = (value or "").strip().lower()
        if not value:
            return None
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", value):
            raise ValueError("email is not valid")
        return value

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class HandoffResponse(BaseModel):
    # No personal data is echoed back to the client.
    reference: str
    status: str
    reason: str
    priority: bool
    message: str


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
def get_conversation_chain():
    """Build the conversation chain once so session memory survives between requests.

    Memory is held in process RAM (LangGraph MemorySaver): it is lost on restart
    and not shared between multiple API workers. Replace with a database-backed
    checkpointer before production.
    """
    return create_conversation_chain(create_rag_chain(get_retriever(), return_sources=True))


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


def generate_support_reply(question: str, session_id: str = DEFAULT_SESSION_ID, language: str = DEFAULT_LANGUAGE) -> SupportResponse:
    # Payment, refund, complaint and order-status topics always need a person,
    # because the assistant has no verified payment or order data.
    handoff_reason = detect_handoff_reason(question)

    try:
        # Step 1: Generate a grounded answer; the session ID selects the conversation history.
        # Citations are the sources retrieved for this answer (follow-ups are rewritten
        # into standalone questions before retrieval).
        result = get_conversation_chain().invoke(
            {"question": question, "language": language},
            config={"configurable": {"session_id": session_id}},
        )
        answer_text = result["answer"]
        citations = result["sources"]
    except Exception:
        # Step 3: Never show raw errors or raw knowledge-base text to customers.
        logger.exception("Support reply failed (session=%s, language=%s)", session_id, language)
        return SupportResponse(
            answer=FALLBACK_ANSWERS[language],
            citations=[],
            session_id=session_id,
            language=language,
            human_support_required=True,
            handoff_reason=handoff_reason or "ai_unavailable",
        )

    return SupportResponse(
        answer=answer_text,
        citations=citations,
        session_id=session_id,
        language=language,
        human_support_required=handoff_reason is not None,
        handoff_reason=handoff_reason,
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


@app.post("/api/support/chat", response_model=SupportResponse)
def support_chat(request: SupportRequest):
    # Step 1: Validate that a question is present before retrieving context.
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="question must not be empty")

    # Step 2: Build and return the support answer with source citations.
    return generate_support_reply(
        question=request.question,
        session_id=request.session_id,
        language=request.language,
    )


@app.post("/api/shipping/quote", response_model=ShippingQuoteResponse)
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


@app.post("/api/shipping/estimate", response_model=ShippingEstimateResponse)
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


# Confirmation shown to the customer. No reply time is promised.
HANDOFF_CONFIRMATIONS = {
    "en": "Your request has been received. Your reference number is {reference}. "
          "The AB Store team will review it. Please keep this reference for follow-up.",
    "sw": "Ombi lako limepokelewa. Namba yako ya kumbukumbu ni {reference}. "
          "Timu ya AB Store italipitia. Tafadhali ihifadhi namba hii kwa ufuatiliaji.",
}

DATABASE_UNAVAILABLE = {
    "en": "Sorry, we could not save your request right now. Please try again in a few minutes.",
    "sw": "Samahani, hatukuweza kuhifadhi ombi lako kwa sasa. Tafadhali jaribu tena baada ya dakika chache.",
}


@app.post("/api/support/handoff", response_model=HandoffResponse)
def support_handoff(request: HandoffRequest, session: Session = Depends(get_session)):
    # Step 1: Save the case (and the customer, if new) so staff can follow up.
    try:
        case = create_support_case(
            session,
            name=request.name,
            phone=request.phone,
            email=request.email,
            reason=request.reason,
            summary=request.summary,
            session_id=request.session_id,
            language=request.language,
        )
    except SQLAlchemyError:
        session.rollback()
        logger.exception("Could not save support case (reason=%s)", request.reason)
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE[request.language]) from None

    # Step 2: Give the customer a reference, without echoing back their details.
    return HandoffResponse(
        reference=case.reference,
        status=case.status,
        reason=case.reason,
        priority=is_priority(case.reason),
        message=HANDOFF_CONFIRMATIONS[case.language].format(reference=case.reference),
    )