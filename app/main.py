import os
import re
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.config import DEFAULT_LANGUAGE, DEFAULT_SESSION_ID
from app.rag.memory import create_conversation_chain
from app.rag.pipeline import create_rag_chain
from app.rag.loader import load_markdown_documents
from app.rag.splitter import split_documents
from app.rag.hybrid_retriever import create_hybrid_retriever
from app.rag.vector_store import create_vector_store
from app.tools.shipping import calculate_product_quote, validate_shipping_estimate

app = FastAPI(
    title="AB Store AI Assistant",
    description="AI Customer Support API for AB Store China Agency",
    version="1.0.0"
)


class SupportRequest(BaseModel):
    question: str = Field(..., min_length=1, description="Customer question")
    session_id: str = Field(default=DEFAULT_SESSION_ID, description="Session ID")
    language: str = Field(default=DEFAULT_LANGUAGE, description="Preferred customer language")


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
    issue_type: str = Field(..., min_length=1, description="Category of the customer issue")
    customer_email: str = Field(..., min_length=1, description="Customer email for follow-up")
    summary: str = Field(..., min_length=1, description="Issue summary for human support")


class HandoffResponse(BaseModel):
    issue_type: str
    status: str
    recommended_channel: str
    customer_email: str
    summary: str
    follow_up_steps: list[str]


@lru_cache(maxsize=1)
def get_support_retriever():
    # Load and split the knowledge base once.
    knowledge_base_path = Path(__file__).resolve().parent.parent / "knowledge_base"
    documents = load_markdown_documents(knowledge_base_path)
    chunks = split_documents(documents)

    if not chunks:
        raise RuntimeError(
            f"No Markdown knowledge chunks found in {knowledge_base_path}"
        )

    # Connect the indexed vector store with BM25 keyword retrieval.
    vector_store = create_vector_store()

    return create_hybrid_retriever(
        vector_store=vector_store,
        documents=chunks,
        top_k=3,
        candidate_k=4,
        vector_weight=0.3,
        bm25_weight=0.7,
    )



def build_fallback_answer(question: str, documents) -> str:
    """Extract concise factual lines from the highest-ranked document."""

    if not documents:
        return (
            "Samahani, sina taarifa za kutosha kuthibitisha jibu lako. "
            "Tafadhali wasiliana na timu ya AB Store kwa msaada."
        )

    document = documents[0]

    stop_words = {
        "je", "ni", "na", "ya", "za", "kwa", "wa", "la", "cha",
        "mteja", "ana", "gani", "kiasi", "how", "much", "is",
        "the", "a", "an", "does", "do", "customer", "have",
        "to", "of", "for", "what", "are", "can", "i", "my",
    }

    question_words = {
        word for word in re.findall(r"\w+", question.lower())
        if word not in stop_words and len(word) > 1
    }

    candidates = []

    for line in document.page_content.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith("#"):
            continue

        if "Maswali ya Wateja" in line:
            continue

        if line.endswith("?"):
            continue

        line = re.sub(r"^[-*]\s*", "", line)

        line_words = set(re.findall(r"\w+", line.lower()))
        score = len(question_words & line_words)

        if score > 0:
            candidates.append((score, line))

    candidates.sort(key=lambda item: item[0], reverse=True)

    if not candidates:
        return (
            "Samahani, sijapata taarifa inayolingana vya kutosha. "
            "Tafadhali wasiliana na timu ya AB Store kwa uthibitisho."
        )

    selected_lines = [line for _, line in candidates[:2]]

    return " ".join(selected_lines)

def generate_support_reply(question: str, session_id: str = DEFAULT_SESSION_ID, language: str = DEFAULT_LANGUAGE) -> SupportResponse:
    # Step 1: Get the cached hybrid retriever.
    retriever = get_support_retriever()

    # Step 2: Attempt a real generated answer when the API key is configured.
    if os.getenv("OPENAI_API_KEY", "").strip():
        try:
            rag_chain = create_rag_chain(retriever)
            conversation_chain = create_conversation_chain(rag_chain)
            answer_text = conversation_chain.invoke(
                {"question": question},
                config={"configurable": {"session_id": session_id}},
            )
            citations = []
            source_docs = retriever.invoke(question)
            for document in source_docs:
                source_name = document.metadata.get("filename") or document.metadata.get("source") or "unknown source"
                citations.append(source_name)
            return SupportResponse(
                answer=answer_text,
                citations=citations,
                session_id=session_id,
                language=language,
                human_support_required=False,
            )
        except Exception as error:
            # Log the real error instead of silently hiding it.
            print(
                f"LLM generation failed: {type(error).__name__}: {error}"
            )

    # Step 3: Use retrieved evidence directly when the model is unavailable.
    source_docs = retriever.invoke(question)
    citations = []
    reference_text = []

    for document in source_docs:
        source_name = (
            document.metadata.get("filename")
            or document.metadata.get("source")
            or "unknown source"
        )

        if source_name not in citations:
            citations.append(source_name)

        reference_text.append(document.page_content)

    fallback_answer = build_fallback_answer(question, source_docs)

    return SupportResponse(
        answer=fallback_answer,
        citations=citations,
        session_id=session_id,
        language=language,
        human_support_required=True,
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
    quote = calculate_product_quote(
        request.unit_price_usd,
        quantity=request.quantity,
        shipping_estimate_usd=request.shipping_estimate_usd,
    )

    # Step 2: Convert Decimal totals into JSON-safe strings for clients.
    return ShippingQuoteResponse(
        product_subtotal_usd=str(quote["product_subtotal_usd"]),
        shipping_estimate_usd=str(quote["shipping_estimate_usd"]),
        total_estimate_usd=str(quote["total_estimate_usd"]),
    )


@app.post("/api/shipping/estimate", response_model=ShippingEstimateResponse)
def shipping_estimate(request: ShippingEstimateRequest):
    # Step 1: Validate the shipping method and required measurement input.
    result = validate_shipping_estimate(
        method=request.method,
        estimated_amount_usd=request.estimated_amount_usd,
        actual_weight_kg=request.actual_weight_kg,
        volume_cbm=request.volume_cbm,
    )

    # Step 2: Return the official expected AB Store cost and variance for client review.
    return ShippingEstimateResponse(
        method=str(result["method"]),
        valid=bool(result["valid"]),
        expected_usd=str(result["expected_usd"]),
        estimated_usd=str(result["estimated_usd"]),
        variance_usd=str(result["variance_usd"]),
    )


@app.post("/api/support/handoff", response_model=HandoffResponse)
def support_handoff(request: HandoffRequest):
    # Step 1: Route sensitive or unresolved issues to the human support queue.
    issue_type = request.issue_type.strip().lower()
    recommended_channel = "human_support_team"
    if issue_type in {"payment", "refund", "order_dispute", "complaint"}:
        recommended_channel = "priority_human_support"

    # Step 2: Provide a clear checklist for support to follow up with the customer.
    follow_up_steps = [
        "Confirm the customer identity and relevant order details securely.",
        "Review the issue summary and verify any supported evidence or documentation.",
        "Respond with the next action and timeline for the customer.",
    ]

    # Step 3: Return a structured escalation payload for dashboards or agent tooling.
    return HandoffResponse(
        issue_type=request.issue_type.strip(),
        status="escalated",
        recommended_channel=recommended_channel,
        customer_email=request.customer_email.strip(),
        summary=request.summary.strip(),
        follow_up_steps=follow_up_steps,
    )