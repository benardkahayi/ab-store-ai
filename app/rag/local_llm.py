"""Client for the local fine-tuned model service (~/ab-store-finetuning/serving).

The service owns the prompt (the exact layout the model was trained on), the
model and the output guards; the app keeps retrieval, memory, query rewriting
and human handoff. Selected with LLM_BACKEND=local (see app/main.py).
"""

import os

import httpx
from langchain_core.documents import Document
from langchain_core.messages import AnyMessage

DEFAULT_LOCAL_LLM_URL = "http://127.0.0.1:8100"


class LocalLLMError(RuntimeError):
    """The local model service is unreachable or returned an error."""


def to_turns(messages: list[AnyMessage]) -> list[dict]:
    """LangChain chat history -> [{"role": "user"|"assistant", "content": str}]."""
    turns = []
    for message in messages:
        role = {"human": "user", "ai": "assistant"}.get(getattr(message, "type", ""))
        if role and str(message.content).strip():
            turns.append({"role": role, "content": str(message.content)})
    return turns


class LocalAssistantClient:
    def __init__(self, base_url: str | None = None, timeout: float = 120.0, transport: httpx.BaseTransport | None = None):
        self.base_url = (base_url or os.getenv("LOCAL_LLM_URL", DEFAULT_LOCAL_LLM_URL)).rstrip("/")
        # Generation on a 12 GB GPU takes ~5-15 s; requests are processed one at a time.
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def reply(self, question: str, language: str, history: list[AnyMessage], documents: list[Document]) -> dict:
        payload = {
            "question": question,
            "language": language,
            "history": to_turns(history),
            "documents": [
                {"filename": d.metadata.get("filename"), "section": d.metadata.get("section"), "content": d.page_content}
                for d in documents
            ],
        }
        try:
            response = self._client.post("/v1/assistant/reply", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise LocalLLMError(f"local model service failed: {exc}") from exc
        return response.json()
