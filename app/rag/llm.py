import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


DEFAULT_CHAT_MODEL = "gpt-4o-mini"


def create_chat_model() -> ChatOpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY is required. Set it in the environment or local .env file."
        )

    model_options = {
        "api_key": api_key,
        "model": os.getenv("OPENAI_MODEL", DEFAULT_CHAT_MODEL),
        "temperature": 0,
    }
    base_url = os.getenv("OPENAI_BASE_URL", "").strip()
    if base_url:
        model_options["base_url"] = base_url

    return ChatOpenAI(**model_options)