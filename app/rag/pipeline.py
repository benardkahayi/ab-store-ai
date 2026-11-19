from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough

from app.rag.llm import create_chat_model
from app.rag.prompts import (
    RAG_CHAT_PROMPT,
    SEARCH_QUERY_PROMPT,
    format_retrieved_context,
)

# Only the most recent turns are needed to resolve "that", "it", "by sea?" etc.
SEARCH_QUERY_HISTORY_MESSAGES = 6


def unique_sources(documents: list[Document]) -> list[str]:
    sources = []
    for document in documents:
        source = document.metadata.get("filename") or document.metadata.get("source") or "unknown source"
        if source not in sources:
            sources.append(source)
    return sources


def create_search_query_chain(model: Runnable) -> Runnable:
    """Return the text used for retrieval.

    Without history the customer's question is used as-is (no extra LLM call).
    With history, the LLM rewrites a follow-up into a standalone question so
    retrieval knows what "that" or "by sea?" refers to. If the rewrite fails or
    is empty, the original question is used.
    """
    rewrite = (
        RunnableLambda(lambda x: {
            "question": x["question"],
            "chat_history": x["chat_history"][-SEARCH_QUERY_HISTORY_MESSAGES:],
        })
        | SEARCH_QUERY_PROMPT
        | model
        | StrOutputParser()
    ).with_fallbacks([RunnableLambda(itemgetter("question"))])

    def choose(inputs: dict) -> str:
        if not inputs.get("chat_history"):
            return inputs["question"]
        rewritten = str(rewrite.invoke(inputs)).strip()
        return rewritten or inputs["question"]

    return RunnableLambda(choose)


def _retrieve(retriever: Runnable, search_query_chain: Runnable) -> Runnable:
    # Step 1: Decide what to search for, then retrieve once and keep the documents.
    return (
        RunnablePassthrough.assign(search_query=search_query_chain)
        | RunnablePassthrough.assign(documents=itemgetter("search_query") | retriever)
    )


def _build_prompt() -> Runnable:
    # Step 2: Format the retrieved documents as context for the answer prompt.
    return RunnablePassthrough.assign(
        context=lambda x: format_retrieved_context(x["documents"]),
        language=lambda x: x.get("language", "en"),
    ) | RAG_CHAT_PROMPT


def create_rag_prompt_chain(retriever: Runnable) -> Runnable:
    """Build the answer prompt for a single question (no query rewriting)."""
    return _retrieve(retriever, itemgetter("question")) | _build_prompt()


def create_rag_chain(
    retriever: Runnable,
    chat_model: Runnable | None = None,
    return_sources: bool = False,
) -> Runnable:
    """Answer a question from retrieved knowledge.

    Returns plain answer text, or with return_sources=True a dict:
    {"answer": str, "sources": [filenames], "search_query": str}.
    """
    model = chat_model if chat_model is not None else create_chat_model()

    # Step 3: Generate the answer from the same documents used for citations.
    chain = _retrieve(retriever, create_search_query_chain(model)) | RunnablePassthrough.assign(
        answer=_build_prompt() | model | StrOutputParser()
    )

    if return_sources:
        return chain | RunnableLambda(lambda x: {
            "answer": x["answer"],
            "sources": unique_sources(x["documents"]),
            "search_query": x["search_query"],
        })
    return chain | itemgetter("answer")
