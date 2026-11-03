from collections.abc import Iterable
from pathlib import Path
from typing import TypedDict

from langchain_core.retrievers import BaseRetriever


class RetrievalCase(TypedDict):
    question: str
    expected_source: str
    expected_terms: list[str]


def evaluate_retrieval(
    retriever: BaseRetriever,
    cases: Iterable[RetrievalCase],
) -> dict[str, object]:
    evaluation_cases = list(cases)
    if not evaluation_cases:
        raise ValueError("At least one evaluation case is required")

    results = []
    source_hits = 0
    content_hits = 0
    passed_cases = 0

    # Step 1: Retrieve documents for each question and inspect their source labels.
    for case in evaluation_cases:
        documents = retriever.invoke(case["question"])
        expected_source = Path(case["expected_source"]).name
        retrieved_sources = [
            str(document.metadata.get("filename") or document.metadata.get("source") or "")
            for document in documents
        ]
        source_found = any(
            Path(source).name == expected_source for source in retrieved_sources
        )

        # Step 2: Check required answer facts against retrieved text, not model output.
        retrieved_text = "\n".join(
            document.page_content.casefold() for document in documents
        )
        missing_terms = [
            term
            for term in case["expected_terms"]
            if term.casefold() not in retrieved_text
        ]
        content_found = not missing_terms
        passed = source_found and content_found

        source_hits += int(source_found)
        content_hits += int(content_found)
        passed_cases += int(passed)
        results.append(
            {
                "question": case["question"],
                "expected_source": case["expected_source"],
                "retrieved_sources": retrieved_sources,
                "source_found": source_found,
                "missing_terms": missing_terms,
                "passed": passed,
            }
        )

    # Step 3: Summarize retrieval and fact coverage as rates from 0 to 1.
    total = len(evaluation_cases)
    return {
        "total": total,
        "passed": passed_cases,
        "pass_rate": passed_cases / total,
        "source_hit_rate": source_hits / total,
        "content_hit_rate": content_hits / total,
        "results": results,
    }