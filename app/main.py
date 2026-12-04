import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import AnyHttpUrl, BaseModel, EmailStr, Field, UrlConstraints, field_validator, model_validator
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app import admin, config
from app.config import ALLOWED_ORIGINS, DEFAULT_LANGUAGE
from app.db.database import get_session, init_database
from app.db.identifiers import normalize_phone
from app.handoff import HandoffStore, email_configured, new_handoff, send_handoff_email
from app.rag.hybrid_retriever import create_hybrid_retriever
from app.rag.chat_store import ChatStore
from app.rag.language import detect_language
from app.rag.loader import load_markdown_documents
from app.rag.local_llm import DEFAULT_LOCAL_LLM_URL, LocalAssistantClient
from app.rag.memory import create_conversation_chain
from app.rag.pipeline import create_local_rag_chain, create_rag_chain
from app.rag.splitter import split_documents
from app.rag.vector_store import create_vector_store
from app.security import enforce_rate_limit, require_api_key
from app.services.feedback import create_feedback
from app.services.notifications import (
    get_notifier,
    notify_staff,
    sourcing_request_notification,
    support_case_notification,
)
from app.services.sourcing_requests import STATUS_LABELS, create_sourcing_request, find_sourcing_request
from app.services.support_cases import create_support_case, is_priority
from app.tools.escalation import detect_handoff_reason
from app.tools.shipping import calculate_product_quote, validate_shipping_estimate

logger = logging.getLogger("ab_store.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Fail at startup (not on the first customer request) if NOTIFIER is misconfigured.
    get_notifier()
    admin.warn_if_misconfigured()
    admin.warn_if_admin_api_misconfigured()
    # Customers, sourcing requests and feedback live in a SQLite file (DATABASE_URL).
    init_database()
    yield


app = FastAPI(
    title="AB Store AI Assistant",
    description="AI Customer Support API for AB Store China Agency",
    version="1.0.0",
    lifespan=lifespan,
)

# Let the AB Store website call the API from the browser.
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# Staff dashboard at /admin (switched off unless ADMIN_PASSWORD is set).
app.middleware("http")(admin.admin_security_headers)
app.include_router(admin.router)
# Staff JSON API for the OrderDesk PHP admin panel (switched off unless ADMIN_API_KEY is set).
app.include_router(admin.api_router)

SupportedLanguage = Literal["en", "sw"]
PROTECTED = [Depends(require_api_key), Depends(enforce_rate_limit)]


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


SupportCaseReason = Literal[
    "payment", "refund", "complaint", "order_status", "human_requested", "ai_unavailable", "other",
]
# GitHub-style issue types that map onto a support-case reason.
ISSUE_TYPE_REASONS = {"order_dispute": "complaint"}


class HandoffRequest(BaseModel):
    """Two accepted forms:

    - name + phone (preferred): saved as a support case linked to the customer
      record that sourcing requests also use; the customer gets a reference.
    - customer_email only: saved to the handoff store and emailed to the team.
    """

    issue_type: str | None = Field(
        default=None, min_length=1, max_length=50, pattern=r"^[A-Za-z0-9_ -]+$",
        description="Category of the customer issue, e.g. payment, refund, order_dispute",
    )
    reason: SupportCaseReason | None = Field(default=None, description="Use handoff_reason from the chat response")
    customer_email: EmailStr | None = Field(default=None, description="Customer email for follow-up")
    name: str | None = Field(default=None, min_length=1, max_length=120, description="Customer name")
    phone: str | None = Field(
        default=None, min_length=1, max_length=30,
        description="Phone/WhatsApp number, e.g. 0712345678 or +254712345678",
    )
    email: EmailStr | None = Field(default=None, description="Optional email when name + phone are given")
    summary: str = Field(..., min_length=1, max_length=2000, description="Issue summary for human support")
    session_id: str | None = Field(
        default=None, min_length=16, max_length=100, pattern=r"^[A-Za-z0-9_-]+$",
        description="Chat session ID, so staff can find the conversation",
    )
    language: SupportedLanguage = Field(default=DEFAULT_LANGUAGE)

    @field_validator("name", "summary")
    @classmethod
    def text_not_blank(cls, value: str | None) -> str | None:
        return None if value is None else _not_blank(value)

    @field_validator("phone")
    @classmethod
    def valid_phone(cls, value: str | None) -> str | None:
        return None if value is None else normalize_phone(value)

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value):
        return value.strip().lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def contact_is_given(self):
        if self.phone or self.name:
            if not (self.phone and self.name):
                raise ValueError("name and phone must be given together")
        elif not self.customer_email:
            raise ValueError("give name and phone, or customer_email")
        return self

    def case_reason(self) -> str:
        if self.reason:
            return self.reason
        issue = (self.issue_type or "").strip().lower()
        issue = ISSUE_TYPE_REASONS.get(issue, issue)
        return issue if issue in SupportCaseReason.__args__ else "other"


class HandoffResponse(BaseModel):
    status: str
    priority: bool
    # name + phone form: a reference for the customer; no personal data echoed back.
    reference: str | None = None
    reason: str | None = None
    message: str | None = None
    # Email form (unchanged).
    handoff_id: str | None = None
    issue_type: str | None = None
    recommended_channel: str | None = None
    customer_email: str | None = None
    summary: str | None = None
    team_notified_by_email: bool | None = None
    follow_up_steps: list[str] | None = None


HANDOFF_CONFIRMATIONS = {
    "en": "Your request has been received. Your reference number is {reference}. "
          "The AB Store team will review it. Please keep this reference for follow-up.",
    "sw": "Ombi lako limepokelewa. Namba yako ya kumbukumbu ni {reference}. "
          "Timu ya AB Store italipitia. Tafadhali ihifadhi namba hii kwa ufuatiliaji.",
}


def _not_blank(value: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError("must not be blank")
    return value


class CustomerContact(BaseModel):
    """Who the customer is (sourcing requests)."""

    name: str = Field(..., min_length=1, max_length=120, description="Customer name")
    phone: str = Field(..., min_length=1, max_length=30, description="Phone/WhatsApp number, e.g. 0712345678 or +254712345678")
    email: str | None = Field(default=None, max_length=254, description="Optional email")
    language: SupportedLanguage = Field(default=DEFAULT_LANGUAGE)

    @field_validator("name")
    @classmethod
    def name_not_blank(cls, value: str) -> str:
        return _not_blank(value)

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


ProductLink = Annotated[AnyHttpUrl, UrlConstraints(max_length=2000, allowed_schemes=["http", "https"])]


class SourcingRequestCreate(CustomerContact):
    product_description: str = Field(
        ..., min_length=1, max_length=4000,
        description="What the customer wants: product name, specifications, colours, sizes",
    )
    product_links: list[ProductLink] = Field(
        default_factory=list, max_length=10, description="Alibaba, 1688 or other supplier links"
    )
    quantity: int | None = Field(default=None, gt=0, le=1_000_000)
    shipping_preference: Literal["air", "sea", "undecided"] = "undecided"
    notes: str | None = Field(default=None, max_length=2000, description="Anything else the team should know")

    @field_validator("product_description")
    @classmethod
    def description_not_blank(cls, value: str) -> str:
        return _not_blank(value)

    @field_validator("notes")
    @classmethod
    def empty_notes_to_none(cls, value: str | None) -> str | None:
        return (value or "").strip() or None


class SourcingRequestCreated(BaseModel):
    reference: str
    status: str
    status_label: str
    message: str


class SourcingLookup(BaseModel):
    reference: str = Field(..., min_length=1, max_length=16)
    phone: str = Field(..., min_length=1, max_length=30)
    language: SupportedLanguage = Field(default=DEFAULT_LANGUAGE)

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class SourcingRequestStatus(BaseModel):
    # Customer-facing view: never includes staff notes.
    reference: str
    status: str
    status_label: str
    product_description: str
    product_links: list[str]
    quantity: int | None
    shipping_preference: str
    created_at: datetime
    updated_at: datetime


class FeedbackCreate(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=100, description="Chat session the answer belongs to")
    helpful: bool = Field(..., description="true = thumbs up, false = thumbs down")
    comment: str | None = Field(default=None, max_length=1000)
    question: str | None = Field(default=None, max_length=2000, description="The customer message that was answered")
    answer: str | None = Field(default=None, max_length=8000, description="The assistant answer being rated")
    language: SupportedLanguage = Field(default=DEFAULT_LANGUAGE)

    @field_validator("comment", "question", "answer")
    @classmethod
    def empty_to_none(cls, value: str | None) -> str | None:
        return (value or "").strip() or None

    @field_validator("language", mode="before")
    @classmethod
    def normalize_language(cls, value):
        return value.strip().lower() if isinstance(value, str) else value


class FeedbackResponse(BaseModel):
    received: bool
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
def get_chat_store() -> ChatStore:
    """SQLite chat memory shared by all requests (survives restarts)."""
    return ChatStore(config.CHAT_DB_PATH, retention_days=config.CHAT_RETENTION_DAYS)


def create_answer_chain():
    """LLM_BACKEND=euri (default; used on Railway): cloud model with the app's prompt
    and the shipping calculators. LLM_BACKEND=local: the fine-tuned model service
    from the ab_store_finetuning repo (self-hosted only).
    Both return {"answer", "sources", "search_query"}."""
    backend = os.getenv("LLM_BACKEND", "euri").strip().lower()
    if backend == "local":
        logger.info("Using the local fine-tuned model at %s", os.getenv("LOCAL_LLM_URL", DEFAULT_LOCAL_LLM_URL))
        return create_local_rag_chain(get_retriever(), LocalAssistantClient())
    if backend != "euri":
        raise ValueError(f"LLM_BACKEND must be 'euri' or 'local', got {backend!r}")
    return create_rag_chain(get_retriever(), return_sources=True)


@lru_cache(maxsize=1)
def get_conversation_chain():
    """Build the conversation chain once; history is saved in SQLite per session.

    With several API servers, each needs to reach the same database file;
    move to a Postgres checkpointer at that point.
    """
    return create_conversation_chain(create_answer_chain(), checkpointer=get_chat_store().saver)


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
    # Payment problems, refunds, complaints and order status need a person, because
    # the assistant has no verified payment or order data (app/tools/escalation.py).
    handoff_reason = detect_handoff_reason(question)

    try:
        # Step 1: Generate a grounded answer; the session ID selects the conversation history.
        # Citations are the sources retrieved for this answer (follow-ups are rewritten
        # into standalone questions before retrieval).
        result = get_conversation_chain().invoke(
            {"question": question, "language": language},
            config={"configurable": {"session_id": session_id}},
        )
        # Keep the saved conversation small and mark the session as active.
        _record_turn(session_id)
        if isinstance(result, dict):
            # Normal path: the sources the model actually saw.
            answer_text, citations = result["answer"], result["sources"]
        else:
            # A chain that returns plain text: cite the retrieval for the question.
            answer_text = result
            citations = unique_citations(get_retriever().invoke(question))
    except Exception:
        # Step 2: Never show raw errors or raw knowledge-base text to customers.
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
        answer=clean_answer(answer_text),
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


@app.post("/api/support/chat", response_model=SupportResponse, dependencies=PROTECTED)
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
    response_model_exclude_none=True,
    dependencies=PROTECTED,
)
def support_handoff(
    request: HandoffRequest,
    background_tasks: BackgroundTasks,
    session: Session = Depends(get_session),
):
    if request.phone:
        return _handoff_with_phone(request, background_tasks, session)
    return _handoff_with_email(request, background_tasks)


def _handoff_with_phone(request: HandoffRequest, background_tasks: BackgroundTasks, session: Session) -> HandoffResponse:
    # Step 1: Save the case (and the customer, if new) so staff can follow up.
    reason = request.case_reason()
    try:
        case = create_support_case(
            session,
            name=request.name,
            phone=request.phone,
            email=str(request.email or request.customer_email or "").lower() or None,
            reason=reason,
            summary=request.summary,
            session_id=request.session_id,
            language=request.language,
        )
    except SQLAlchemyError:
        session.rollback()
        logger.exception("Could not save support case (reason=%s)", reason)
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE[request.language]) from None

    # Step 2: Tell staff after the response is sent; a failure never affects the customer.
    background_tasks.add_task(notify_staff, support_case_notification(
        reference=case.reference,
        reason=case.reason,
        priority=is_priority(case.reason),
        customer_name=case.customer.name,
        customer_phone=case.customer.phone,
        summary=case.summary,
    ))

    # Step 3: Give the customer a reference, without echoing back their details.
    return HandoffResponse(
        reference=case.reference,
        status=case.status,
        reason=case.reason,
        priority=is_priority(case.reason),
        message=HANDOFF_CONFIRMATIONS[case.language].format(reference=case.reference),
    )


def _handoff_with_email(request: HandoffRequest, background_tasks: BackgroundTasks) -> HandoffResponse:
    # Step 1: Save the request first, so it is never lost even if email fails.
    record = new_handoff(
        issue_type=request.issue_type or "other",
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
        priority=record.priority,
        handoff_id=record.handoff_id,
        issue_type=record.issue_type,
        status="escalated",
        recommended_channel="priority_human_support" if record.priority else "human_support_team",
        customer_email=record.customer_email,
        summary=record.summary,
        team_notified_by_email=email_queued,
        follow_up_steps=follow_up_steps,
    )


DATABASE_UNAVAILABLE = {
    "en": "Sorry, we could not save your request right now. Please try again in a few minutes.",
    "sw": "Samahani, hatukuweza kuhifadhi ombi lako kwa sasa. Tafadhali jaribu tena baada ya dakika chache.",
}

SOURCING_CONFIRMATIONS = {
    "en": "Your sourcing request has been received. Your reference number is {reference}. "
          "The AB Store team will review it and confirm product availability and price. "
          "Please keep this reference to check the status.",
    "sw": "Ombi lako la kutafutiwa bidhaa limepokelewa. Namba yako ya kumbukumbu ni {reference}. "
          "Timu ya AB Store italipitia na kuthibitisha upatikanaji na bei ya bidhaa. "
          "Tafadhali ihifadhi namba hii ili kufuatilia hali ya ombi lako.",
}

SOURCING_NOT_FOUND = {
    "en": "No request was found for this reference and phone number. Please check both and try again.",
    "sw": "Hakuna ombi lililopatikana kwa namba hii ya kumbukumbu na namba ya simu. Tafadhali hakiki zote mbili na ujaribu tena.",
}


@app.post("/api/requests/sourcing", response_model=SourcingRequestCreated, dependencies=PROTECTED)
def submit_sourcing_request(
    request: SourcingRequestCreate,
    background_tasks: BackgroundTasks,
    session: Session = Depends(get_session),
):
    # Step 1: Save the request (and the customer, if new) for the team to review.
    try:
        saved = create_sourcing_request(
            session,
            name=request.name,
            phone=request.phone,
            email=request.email,
            product_description=request.product_description,
            product_links=[str(link) for link in request.product_links],
            quantity=request.quantity,
            shipping_preference=request.shipping_preference,
            customer_notes=request.notes,
            language=request.language,
        )
    except SQLAlchemyError:
        session.rollback()
        logger.exception("Could not save sourcing request")
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE[request.language]) from None

    # Step 2: Tell staff after the response is sent; a failure never affects the customer.
    background_tasks.add_task(notify_staff, sourcing_request_notification(
        reference=saved.reference,
        customer_name=saved.customer.name,
        customer_phone=saved.customer.phone,
        product_description=saved.product_description,
        quantity=saved.quantity,
        shipping_preference=saved.shipping_preference,
        link_count=len(saved.product_links),
    ))

    # Step 3: Confirm with a reference; no availability or price is promised.
    return SourcingRequestCreated(
        reference=saved.reference,
        status=saved.status,
        status_label=STATUS_LABELS[saved.language][saved.status],
        message=SOURCING_CONFIRMATIONS[saved.language].format(reference=saved.reference),
    )


@app.post("/api/requests/lookup", response_model=SourcingRequestStatus, dependencies=PROTECTED)
def lookup_sourcing_request(lookup: SourcingLookup, session: Session = Depends(get_session)):
    # POST (not GET) so the phone number never appears in URLs, logs or browser history.
    not_found = HTTPException(status_code=404, detail=SOURCING_NOT_FOUND[lookup.language])
    try:
        phone = normalize_phone(lookup.phone)
    except ValueError:
        raise not_found from None  # Same answer as a wrong reference: reveals nothing.

    try:
        found = find_sourcing_request(session, reference=lookup.reference, phone=phone)
    except SQLAlchemyError:
        logger.exception("Could not look up sourcing request")
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE[lookup.language]) from None
    if found is None:
        raise not_found

    return SourcingRequestStatus(
        reference=found.reference,
        status=found.status,
        status_label=STATUS_LABELS[lookup.language][found.status],
        product_description=found.product_description,
        product_links=found.product_links,
        quantity=found.quantity,
        shipping_preference=found.shipping_preference,
        created_at=found.created_at,
        updated_at=found.updated_at,
    )


FEEDBACK_THANKS = {
    "en": "Thank you for your feedback.",
    "sw": "Asante kwa maoni yako.",
}


@app.post("/api/feedback", response_model=FeedbackResponse, dependencies=PROTECTED)
def submit_feedback(feedback: FeedbackCreate, session: Session = Depends(get_session)):
    # Ratings measure answer quality over time; they never change customer records.
    try:
        create_feedback(
            session,
            session_id=feedback.session_id,
            helpful=feedback.helpful,
            comment=feedback.comment,
            question=feedback.question,
            answer=feedback.answer,
            language=feedback.language,
        )
    except SQLAlchemyError:
        session.rollback()
        logger.exception("Could not save feedback")
        raise HTTPException(status_code=503, detail=DATABASE_UNAVAILABLE[feedback.language]) from None

    return FeedbackResponse(received=True, message=FEEDBACK_THANKS[feedback.language])
