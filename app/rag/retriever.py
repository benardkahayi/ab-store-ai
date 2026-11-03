from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore


def create_retriever(
    vector_store: VectorStore,
    top_k: int = 4,
) -> BaseRetriever:
    if top_k < 1:
        raise ValueError("top_k must be a positive integer")

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k},
    )