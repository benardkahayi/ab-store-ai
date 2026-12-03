from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

MAX_HISTORY_MESSAGES = 20


class ConversationState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    language: str
    # Sources used for the latest answer only (overwritten each turn).
    sources: list[str]


def create_conversation_chain(
    rag_chain: Runnable,
    checkpointer: BaseCheckpointSaver | None = None,
) -> Runnable:
    """Wrap a RAG chain with per-session memory.

    rag_chain may return plain text or {"answer": str, "sources": [...]}.
    The returned runnable always gives {"answer": str, "sources": [...]}.
    """
    # Step 1: Build a graph whose messages are persisted by conversation thread.
    conversation_graph = StateGraph(ConversationState)

    def answer_turn(state: ConversationState) -> dict:
        current_message = state["messages"][-1]
        if not isinstance(current_message, HumanMessage):
            raise ValueError("Each conversation turn must end with a customer message")

        # Step 2: Retrieve using this question and pass earlier turns into the prompt.
        result = rag_chain.invoke(
            {
                "question": current_message.content,
                "language": state["language"],
                "chat_history": state["messages"][-(MAX_HISTORY_MESSAGES + 1):-1],
            }
        )
        if isinstance(result, dict):
            answer, sources = str(result["answer"]), list(result.get("sources", []))
        else:
            answer, sources = str(result), []
        return {"messages": [AIMessage(content=answer)], "sources": sources}

    conversation_graph.add_node("answer_turn", answer_turn)
    conversation_graph.add_edge(START, "answer_turn")
    conversation_graph.add_edge("answer_turn", END)
    compiled_graph = conversation_graph.compile(
        checkpointer=checkpointer if checkpointer is not None else MemorySaver()
    )

    def invoke_conversation(
        inputs: dict[str, str], config: RunnableConfig | None = None
    ) -> dict:
        question = inputs.get("question", "").strip()
        if not question:
            raise ValueError("question must not be empty")

        configurable = dict((config or {}).get("configurable", {}))
        session_id = str(configurable.get("session_id", "")).strip()
        if not session_id:
            raise ValueError("configurable.session_id is required")

        # Step 3: Use the session ID as LangGraph's checkpoint thread ID.
        graph_config = {
            **(config or {}),
            "configurable": {**configurable, "thread_id": session_id},
        }
        language = inputs.get("language", "en").strip().lower()

        if language not in {"en", "sw"}:
            raise ValueError("language must be 'en' or 'sw'")

        result = compiled_graph.invoke(
            {
                "messages": [HumanMessage(content=question)],
                "language": language,
            },
            config=graph_config,
        )
        return {
            "answer": str(result["messages"][-1].content),
            "sources": result.get("sources", []),
        }

    return RunnableLambda(invoke_conversation)