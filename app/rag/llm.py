import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


# Euri cloud AI model
DEFAULT_CHAT_MODEL = os.getenv(
    "EURI_MODEL",
    "gemini-2.5-flash",
)


def create_chat_model(
    timeout: float = 45,
    max_tokens: int | None = None,
    model: str | None = None,
    max_retries: int = 1,
) -> ChatOpenAI:
    """Create the Euri cloud model using its OpenAI-compatible API."""

    api_key = os.getenv("EURI_API_KEY", "").strip()

    if not api_key:
        raise ValueError("EURI_API_KEY is not configured.")

    return ChatOpenAI(
        model=model or DEFAULT_CHAT_MODEL,
        api_key=api_key,
        base_url="https://api.euron.one/api/v1/euri",
        temperature=0,
        timeout=timeout,
        max_retries=max_retries,
        max_tokens=max_tokens,
    )


# Follow-up rewriting is a small task: a fast, non-"thinking" model is enough.
DEFAULT_REWRITE_MODEL = os.getenv("EURI_REWRITE_MODEL", "gemini-2.0-flash")


def create_query_rewrite_model() -> ChatOpenAI:
    """Fast model for rewriting a follow-up into one standalone question.

    Measured 2026-11-19: gemini-2.5-flash (a "thinking" model) often ran past
    15-70 s on this task, or returned its reasoning instead of a question, even
    with reasoning switched off. gemini-2.0-flash rewrote 7/7 test follow-ups
    correctly in 1-7 s and kept the customer's language. No retry: on a
    timeout the customer's original message is used instead.
    """
    return create_chat_model(timeout=10, max_tokens=100, model=DEFAULT_REWRITE_MODEL, max_retries=0)


# Local AI model (optional)
DEFAULT_LOCAL_MODEL = "qwen3:14b"


def create_local_chat_model():
    """Create the local Qwen3 model through Ollama.

    Optional: needs `pip install langchain-ollama`. Imported here so the API
    still starts on servers where Ollama is not installed.
    """
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=DEFAULT_LOCAL_MODEL,
        temperature=0,
        num_predict=512,
    )
