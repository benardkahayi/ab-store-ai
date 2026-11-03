import os

from dotenv import load_dotenv


load_dotenv()

APP_NAME = "AB Store AI Assistant"
DEFAULT_LANGUAGE = "en"
DEFAULT_SESSION_ID = "default-session"

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "").strip()
