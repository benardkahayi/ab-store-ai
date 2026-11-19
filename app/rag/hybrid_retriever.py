import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda


def tokenize(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", text.lower())


def create_hybrid_retriever(
    vector_store,
    documents,
    top_k: int = 3,
    # Candidates each method contributes before fusion. Measured 2026-11-19 with
    # evaluation/retrieval_eval.py on a 14-chunk KB: 4 scored best; 6-10 let
    # weak BM25 matches outrank correct chunks. Re-measure as the KB grows.
    candidate_k: int = 4,
    vector_weight: float = 0.3,
    bm25_weight: float = 0.7,
):
    if not documents:
        raise ValueError("Documents cannot be empty.")

    if top_k < 1 or candidate_k < 1:
        raise ValueError("top_k and candidate_k must be positive.")

    if vector_weight <= 0 or bm25_weight <= 0:
        raise ValueError("Retrieval weights must be positive.")

    bm25_documents = [
        Document(
            page_content=document["content"],
            metadata=document["metadata"],
        )
        for document in documents
    ]

    tokenized_documents = [
        tokenize(document.page_content)
        for document in bm25_documents
    ]

    bm25 = BM25Okapi(tokenized_documents)

    def retrieve(question: str):
        # Vector retrieval
        vector_results = vector_store.similarity_search(
            question,
            k=candidate_k,
        )

        # BM25 retrieval
        scores = bm25.get_scores(tokenize(question))

        indices = sorted(
            range(len(bm25_documents)),
            key=lambda index: scores[index],
            reverse=True,
        )[:candidate_k]

        bm25_results = [
            bm25_documents[index]
            for index in indices
        ]

        # Weighted Reciprocal Rank Fusion
        fused_scores = {}
        document_map = {}

        rrf_constant = 60

        retrieval_results = [
            (vector_results, vector_weight),
            (bm25_results, bm25_weight),
        ]

        for results, weight in retrieval_results:
            for rank, document in enumerate(results, start=1):
                key = (
                    document.metadata.get("source"),
                    document.metadata.get("section"),
                    document.page_content,
                )

                fused_scores[key] = (
                    fused_scores.get(key, 0)
                    + weight / (rrf_constant + rank)
                )

                document_map[key] = document

        ranked_keys = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True,
        )

        return [
            document_map[key]
            for key in ranked_keys[:top_k]
        ]

    return RunnableLambda(retrieve)
