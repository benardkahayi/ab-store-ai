import json
import re
import sys
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter

from dotenv import load_dotenv

# Project configuration
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.rag.vector_store import create_vector_store
from app.rag.retriever import create_retriever
from app.rag.pipeline import create_rag_chain


DATASET_PATH = ROOT / "evaluation/datasets/customer_questions.json"
RESULTS_DIR = ROOT / "evaluation/results"

TOP_K = 3

# Phrases that may indicate the assistant is requesting human confirmation.
CONFIRMATION_SIGNALS = {
    "en": [
        "contact the ab store team",
        "confirm with ab store",
        "please contact",
        "the support team",
        "needs to be confirmed",
        "must be confirmed",
        "cannot confirm",
        "i cannot verify",
        "please verify",
    ],
    "sw": [
        "wasiliana na timu ya ab store",
        "wasiliana na ab store",
        "thibitisha na ab store",
        "lazima ithibitishwe",
        "lazima athibitishe",
        "gharama lazima zithibitishwe",
        "siwezi kuthibitisha",
        "wasiliana na timu",
        "timu ya ab store",
    ],
}


def normalize(text):
    """Normalize text for simple phrase matching."""
    # Treat en/em dashes as hyphens so "3–5" matches "3-5" (as in retrieval_eval.py).
    text = re.sub(r"[–—]", "-", str(text).casefold())
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fact_found(fact, text):
    """An expected fact may list alternatives as "a|b" (e.g. English and Kiswahili wording)."""
    text = normalize(text)
    return any(normalize(alternative) in text for alternative in str(fact).split("|"))


def get_document_text(doc):
    return getattr(doc, "page_content", "")


def get_document_source(doc):
    metadata = getattr(doc, "metadata", {}) or {}
    return (
        metadata.get("filename")
        or metadata.get("source")
        or "unknown"
    )


def evaluate_question(question, retriever, rag_chain):
    question_id = question["id"]
    language = question["language"]
    question_text = question["question"]

    print(f"\n[{question_id}] {question_text}")

    result = {
        "id": question_id,
        "language": language,
        "category": question["category"],
        "question": question_text,
        "answerable": question["answerable"],
        "expected_source": question.get("expected_source"),
        "expected_facts": question.get("expected_facts", []),
        "retrieved_sources": [],
        "retrieval_source_hit": False,
        "retrieval_fact_coverage": 0,
        "answer": None,
        "answer_fact_coverage": None,
        "confirmation_signal": None,
        "expected_behavior": question.get("expected_behavior"),
        "manual_review_required": True,
        "error": None,
    }

    try:
        # 1. Retrieve relevant knowledge-base documents.
        documents = retriever.invoke(question_text)

        retrieved_text = " ".join(
            get_document_text(doc) for doc in documents
        )

        retrieved_sources = [
            get_document_source(doc) for doc in documents
        ]

        result["retrieved_sources"] = retrieved_sources

        # 2. Check whether the expected source was retrieved.
        expected_source = question.get("expected_source")

        if expected_source:
            result["retrieval_source_hit"] = any(
                expected_source.casefold() in source.casefold()
                for source in retrieved_sources
            )

        # 3. Check expected facts in retrieved content.
        expected_facts = question.get("expected_facts", [])

        if expected_facts:
            matched = [
                fact for fact in expected_facts
                if fact_found(fact, retrieved_text)
            ]

            result["retrieval_matched_facts"] = matched
            result["retrieval_fact_coverage"] = (
                len(matched) / len(expected_facts)
            )

        # 4. Generate an answer using the production RAG chain.
        response = rag_chain.invoke({
            "question": question_text,
            "language": language,
        })

        answer = str(response)

        result["answer"] = answer

        # 5. Check expected facts in the generated answer.
        if question["answerable"] and expected_facts:
            matched_answer_facts = [
                fact for fact in expected_facts
                if fact_found(fact, answer)
            ]

            result["answer_matched_facts"] = matched_answer_facts
            result["answer_fact_coverage"] = (
                len(matched_answer_facts) / len(expected_facts)
            )

        # 6. Check confirmation signals for unknown questions.
        if not question["answerable"]:
            signals = CONFIRMATION_SIGNALS.get(language, [])

            detected = [
                signal for signal in signals
                if normalize(signal) in normalize(answer)
            ]

            result["confirmation_signals_detected"] = detected
            result["confirmation_signal"] = bool(detected)

        print("Retrieved:", retrieved_sources)
        print("Answer:", answer[:250].replace("\n", " "), "...")

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print("ERROR:", result["error"])

    return result


def calculate_summary(results):
    successful = [
        item for item in results if item["error"] is None
    ]

    answerable = [
        item for item in successful if item["answerable"]
    ]

    confirmation_required = [
        item for item in successful if not item["answerable"]
    ]

    source_hits = [
        item for item in answerable
        if item["retrieval_source_hit"]
    ]

    answer_coverages = [
        item["answer_fact_coverage"]
        for item in answerable
        if item["answer_fact_coverage"] is not None
    ]

    retrieval_coverages = [
        item["retrieval_fact_coverage"]
        for item in answerable
        if item["expected_facts"]
    ]

    confirmation_hits = [
        item for item in confirmation_required
        if item["confirmation_signal"]
    ]

    return {
        "total_questions": len(results),
        "successful_questions": len(successful),
        "failed_questions": len(results) - len(successful),

        "answerable_questions": len(answerable),
        "confirmation_required_questions": len(confirmation_required),

        "retrieval_source_hit_rate": (
            len(source_hits) / len(answerable)
            if answerable else 0
        ),

        "average_retrieval_fact_coverage": (
            sum(retrieval_coverages) / len(retrieval_coverages)
            if retrieval_coverages else 0
        ),

        "average_answer_fact_coverage": (
            sum(answer_coverages) / len(answer_coverages)
            if answer_coverages else 0
        ),

        "confirmation_signal_rate": (
            len(confirmation_hits) / len(confirmation_required)
            if confirmation_required else 0
        ),

        "questions_by_language": dict(
            Counter(item["language"] for item in results)
        ),

        "questions_by_category": dict(
            Counter(item["category"] for item in results)
        ),

        "manual_review_required": True,
    }


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_PATH}"
        )

    with DATASET_PATH.open(encoding="utf-8") as file:
        questions = json.load(file)

    print("=" * 65)
    print("AB STORE RAG EVALUATION")
    print("=" * 65)
    print("Questions:", len(questions))
    print("Top K:", TOP_K)

    if not __import__("os").getenv("EURI_API_KEY", "").strip():
        raise EnvironmentError(
            "EURI_API_KEY is missing. Check your .env file."
        )

    print("\nConnecting to existing vector store...")

    vector_store = create_vector_store()
    retriever = create_retriever(
        vector_store,
        top_k=TOP_K
    )

    print("Creating production RAG chain...")

    rag_chain = create_rag_chain(retriever)

    print("\nStarting evaluation...")

    results = []

    for index, question in enumerate(questions, start=1):
        print(f"\nProgress: {index}/{len(questions)}")

        result = evaluate_question(
            question,
            retriever,
            rag_chain
        )

        results.append(result)

    summary = calculate_summary(results)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    output = {
        "evaluation_time_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "configuration": {
            "top_k": TOP_K,
            "dataset": str(DATASET_PATH),
            "model": "Production RAG configuration",
        },

        "summary": summary,
        "results": results,
    }

    timestamped_file = (
        RESULTS_DIR / f"evaluation_{timestamp}.json"
    )

    latest_file = RESULTS_DIR / "latest.json"

    for output_file in [timestamped_file, latest_file]:
        with output_file.open("w", encoding="utf-8") as file:
            json.dump(
                output,
                file,
                indent=2,
                ensure_ascii=False
            )

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.2%}")
        else:
            print(f"{key}: {value}")

    print("\nResults saved:")
    print(timestamped_file)
    print(latest_file)

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
