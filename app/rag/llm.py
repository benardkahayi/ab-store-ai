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


def create_chat_model() -> ChatOpenAI:
    """Create the Euri cloud model using its OpenAI-compatible API."""

    api_key = os.getenv("EURI_API_KEY", "").strip()

    if not api_key:
        raise ValueError("EURI_API_KEY is not configured.")

    return ChatOpenAI(
        model=DEFAULT_CHAT_MODEL,
        api_key=api_key,
        base_url="https://api.euron.one/api/v1/euri",
        temperature=0,
        timeout=45,
        max_retries=1,
    )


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
