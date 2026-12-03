import logging
import re
from operator import itemgetter

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.tools import BaseTool

from app.rag.llm import create_chat_model, create_query_rewrite_model
from app.rag.prompts import (
    RAG_CHAT_PROMPT,
    SEARCH_QUERY_PROMPT,
    format_retrieved_context,
)
from app.tools.chat_tools import SHIPPING_TOOLS

# Stops a confused model from calling tools forever.
MAX_TOOL_ROUNDS = 3
# Only the most recent turns are needed to resolve "that", "it", "by sea?" etc.
SEARCH_QUERY_HISTORY_MESSAGES = 6
# A standalone question is short; anything longer is model rambling, not a query.
MAX_REWRITE_CHARS = 300

logger = logging.getLogger("ab_store.pipeline")


def unique_sources(documents: list[Document]) -> list[str]:
    sources = []
    for document in documents:
        source = document.metadata.get("filename") or document.metadata.get("source") or "unknown source"
        if source not in sources:
            sources.append(source)
    return sources


def format_transcript(messages: list, max_chars_per_message: int = 300) -> str:
    """Earlier turns as plain text ("Customer: ..." / "Assistant: ..."), shortened."""
    lines = []
    for message in messages[-SEARCH_QUERY_HISTORY_MESSAGES:]:
        speaker = "Customer" if getattr(message, "type", "") == "human" else "Assistant"
        text = re.sub(r"\s*\[[^\]\n]+\.md\]", "", str(message.content))  # drop source labels
        text = " ".join(text.split())
        if len(text) > max_chars_per_message:
            text = text[: max_chars_per_message - 1] + "…"
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def usable_rewrite(rewritten: str, original: str) -> str:
    """Accept the rewrite only if it looks like one short question; otherwise use the original."""
    rewritten = rewritten.strip().strip('"').strip()
    if not rewritten or "\n" in rewritten or len(rewritten) > MAX_REWRITE_CHARS:
        if rewritten:
            logger.warning("Discarded unusable query rewrite (%d chars)", len(rewritten))
        return original
    return rewritten


def create_search_query_chain(model: Runnable) -> Runnable:
    """Return the text used for retrieval.

    Without history the customer's question is used as-is (no extra LLM call).
    With history, the LLM rewrites a follow-up into a standalone question so
    retrieval knows what "that" or "by sea?" refers to. If the rewrite fails,
    times out, or is not a single short question, the original is used.
    """
    if not isinstance(model, Runnable):
        # Plain objects with .invoke (e.g. test doubles) still work.
        model = RunnableLambda(model.invoke)
    rewrite = (
        RunnableLambda(lambda x: {
            "question": x["question"],
            "transcript": format_transcript(x["chat_history"]),
        })
        | SEARCH_QUERY_PROMPT
        | model
        | StrOutputParser()
    ).with_fallbacks([RunnableLambda(itemgetter("question"))])

    def choose(inputs: dict) -> str:
        if not inputs.get("chat_history"):
            return inputs["question"]
        return usable_rewrite(str(rewrite.invoke(inputs)), inputs["question"])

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


def _run_tool(tools_by_name: dict[str, BaseTool], tool_call: dict) -> ToolMessage:
    tool = tools_by_name.get(tool_call["name"])
    if tool is None:
        content = f"Unknown tool: {tool_call['name']}"
    else:
        try:
            content = str(tool.invoke(tool_call["args"]))
        except Exception as error:  # bad arguments from the model
            content = f"Tool error: {error}"
    return ToolMessage(content=content, tool_call_id=tool_call["id"])


def create_tool_answer_step(model: Runnable, tools: list[BaseTool]) -> Runnable:
    """Answer with the model, running any shipping calculations it asks for."""
    tools_by_name = {tool.name: tool for tool in tools}
    model_with_tools = model.bind_tools(tools)

    def answer(prompt_value) -> AIMessage:
        # Step 1: Ask the model; it may answer directly or request calculations.
        messages = prompt_value.to_messages()
        for _ in range(MAX_TOOL_ROUNDS):
            response = model_with_tools.invoke(messages)
            if not getattr(response, "tool_calls", None):
                return response

            # Step 2: Run each requested tool and give the results back to the model.
            messages.append(response)
            messages.extend(_run_tool(tools_by_name, call) for call in response.tool_calls)

        # Step 3: Still asking for tools after the limit; answer without them.
        return model.invoke(messages)

    return RunnableLambda(answer)


def create_rag_chain(
    retriever: Runnable,
    chat_model: Runnable | None = None,
    tools: list[BaseTool] | None = None,
    return_sources: bool = False,
    rewrite_model: Runnable | None = None,
) -> Runnable:
    """Answer a question from retrieved knowledge.

    Follow-up questions are rewritten before retrieval; the model may call the
    shipping calculators. Returns plain answer text, or with return_sources=True
    a dict {"answer": str, "sources": [filenames], "search_query": str} whose
    sources are the same documents the model saw.
    """
    model = chat_model if chat_model is not None else create_chat_model()
    tools = SHIPPING_TOOLS if tools is None else tools
    # Tests inject one fake model for both steps; production uses capped rewrite settings.
    if rewrite_model is None:
        rewrite_model = chat_model if chat_model is not None else create_query_rewrite_model()

    # Models that support tool calling (e.g. ChatOpenAI) get the calculators;
    # simple test doubles just answer from the prompt.
    if tools and hasattr(model, "bind_tools"):
        answer_step = create_tool_answer_step(model, tools)
    else:
        answer_step = model

    # Step 3: Generate the answer from the same documents used for citations.
    chain = _retrieve(retriever, create_search_query_chain(rewrite_model)) | RunnablePassthrough.assign(
        answer=_build_prompt() | answer_step | StrOutputParser()
    )

    if return_sources:
        return chain | RunnableLambda(lambda x: {
            "answer": x["answer"],
            "sources": unique_sources(x["documents"]),
            "search_query": x["search_query"],
        })
    return chain | itemgetter("answer")


def create_local_rag_chain(retriever: Runnable, client, rewrite_model: Runnable | None = None) -> Runnable:
    """Same retrieval and follow-up rewriting as create_rag_chain, but the answer
    comes from the local fine-tuned model service (app/rag/local_llm.py).

    The service builds the prompt the model was trained on and applies its own
    output guards, so the app's SYSTEM_PROMPT and the shipping tools are not used
    on this path. Self-hosted only (Railway cannot reach a local GPU).
    Returns {"answer", "sources", "search_query"} like create_rag_chain(return_sources=True).
    """
    if rewrite_model is None:
        rewrite_model = create_query_rewrite_model()

    def answer(x: dict) -> str:
        result = client.reply(
            question=x["question"],
            language=x.get("language", "en"),
            history=x.get("chat_history") or [],
            documents=x["documents"],
        )
        if result.get("guard"):
            logger.warning("Local model reply replaced by guard: %s", result["guard"])
        return result["answer"]

    chain = _retrieve(retriever, create_search_query_chain(rewrite_model)) | RunnablePassthrough.assign(
        answer=RunnableLambda(answer)
    )
    return chain | RunnableLambda(lambda x: {
        "answer": x["answer"],
        "sources": unique_sources(x["documents"]),
        "search_query": x["search_query"],
    })
