from operator import itemgetter

from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from app.rag.llm import create_chat_model
from app.rag.prompts import RAG_CHAT_PROMPT, format_retrieved_context


def create_rag_prompt_chain(retriever: BaseRetriever) -> Runnable:
    # Step 1: Retrieve context using the current customer question.
    context_chain = (
        itemgetter("question")
        | retriever
        | RunnableLambda(format_retrieved_context)
    )

    # Step 2: Add cited context to the question before formatting the prompt.
    return RunnablePassthrough.assign(context=context_chain) | RAG_CHAT_PROMPT


def create_rag_chain(retriever: BaseRetriever, chat_model: Runnable | None = None) -> Runnable:
    model = chat_model if chat_model is not None else create_chat_model()
    # Step 3: Generate an answer and return plain text for the API layer.
    return create_rag_prompt_chain(retriever) | model | StrOutputParser()