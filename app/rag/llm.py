from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")


# Cloud AI model
DEFAULT_CHAT_MODEL = "gemini-3.8-flash"


def create_chat_model() -> ChatGoogleGenerativeAI:
    """Create the Gemini cloud model."""
    return ChatGoogleGenerativeAI(
        model=DEFAULT_CHAT_MODEL,
        temperature=0,
        request_timeout=45,
        retries=1,
    )


# Local AI model
DEFAULT_LOCAL_MODEL = "qwen3:14b"


def create_local_chat_model() -> ChatOllama:
    """Create the local Qwen3 model through Ollama."""
    return ChatOllama(
        model=DEFAULT_LOCAL_MODEL,
        temperature=0,
        num_predict=512,
    )