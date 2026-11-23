from operator import itemgetter

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable, RunnableLambda, RunnablePassthrough
from langchain_core.tools import BaseTool

from app.rag.llm import create_chat_model
from app.rag.prompts import RAG_CHAT_PROMPT, format_retrieved_context
from app.tools.chat_tools import SHIPPING_TOOLS

# Stops a confused model from calling tools forever.
MAX_TOOL_ROUNDS = 3


def create_rag_prompt_chain(retriever: Runnable) -> Runnable:
    # Step 1: Retrieve context using the current customer question.
    context_chain = (
        itemgetter("question")
        | retriever
        | RunnableLambda(format_retrieved_context)
    )

    # Step 2: Add retrieved context and language to the question.
    return RunnablePassthrough.assign(
        context=context_chain,
        language=lambda x: x.get("language", "en"),
    ) | RAG_CHAT_PROMPT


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
) -> Runnable:
    model = chat_model if chat_model is not None else create_chat_model()
    tools = SHIPPING_TOOLS if tools is None else tools

    # Models that support tool calling (e.g. ChatOpenAI) get the calculators;
    # simple test doubles just answer from the prompt.
    if tools and hasattr(model, "bind_tools"):
        answer_step = create_tool_answer_step(model, tools)
    else:
        answer_step = model

    # Step 3: Generate an answer and return plain text.
    return create_rag_prompt_chain(retriever) | answer_step | StrOutputParser()
