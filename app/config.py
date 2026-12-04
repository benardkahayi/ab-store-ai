import os

from dotenv import load_dotenv


load_dotenv()

APP_NAME = "AB Store AI Assistant"
DEFAULT_LANGUAGE = "en"


def _split_csv(value: str) -> list[str]:
    return [item.strip().rstrip("/") for item in value.split(",") if item.strip()]


# Websites allowed to call the API from the browser (CORS), comma-separated.
# Example: ALLOWED_ORIGINS=https://abstore.co.tz,http://localhost:3000
ALLOWED_ORIGINS = _split_csv(
    os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://localhost:5173")
)

# Optional shared secret. When set, every /api/* request must send it in the
# X-API-Key header. Use it when your website's server calls this API; do not
# put it in browser JavaScript, where anyone can read it.
API_KEY = os.getenv("API_KEY", "").strip()

# Maximum chat/handoff requests per client IP per minute (protects EURI credit).
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "20"))

# Requests that carry the correct API_KEY come from your own server (e.g. the
# OrderDesk website), which forwards many customers from one IP address and
# applies its own per-visitor limit. They share this larger limit instead.
TRUSTED_RATE_LIMIT_PER_MINUTE = int(os.getenv("TRUSTED_RATE_LIMIT_PER_MINUTE", "300"))

# Human-support handoffs are saved here (SQLite file).
HANDOFF_DB_PATH = os.getenv("HANDOFF_DB_PATH", "data/handoffs.db")

# Email alerts for new handoffs. Leave SMTP_HOST empty to only save them.
# Gmail: SMTP_HOST=smtp.gmail.com, SMTP_PORT=587, and an App Password.
SMTP_HOST = os.getenv("SMTP_HOST", "").strip()
SMTP_PORT = int(os.getenv("SMTP_PORT", "587"))
SMTP_USERNAME = os.getenv("SMTP_USERNAME", "").strip()
SMTP_PASSWORD = os.getenv("SMTP_PASSWORD", "").strip()
SMTP_FROM = os.getenv("SMTP_FROM", "").strip()
SUPPORT_EMAIL = os.getenv("SUPPORT_EMAIL", "").strip()

# AB Store's USD -> TZS rate, used by the chatbot's currency converter.
# Keep it the same as knowledge_base/02_orders/payments.md.
EXCHANGE_RATE_TZS_PER_USD = float(os.getenv("EXCHANGE_RATE_TZS_PER_USD", "2700"))

# Chat memory: conversations are saved here so they survive restarts, and
# deleted after this many days without a new message.
CHAT_DB_PATH = os.getenv("CHAT_DB_PATH", "data/chat_memory.db")
CHAT_RETENTION_DAYS = int(os.getenv("CHAT_RETENTION_DAYS", "30"))

# Staff dashboard at /admin. One shared password (at least 12 characters).
# Empty (or too short): the dashboard is switched off and /admin returns 404.
# Changing it logs every staff member out.
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "").strip()
ADMIN_PASSWORD_MIN_LENGTH = 12

# Staff JSON API at /api/admin/* for another admin panel (e.g. the OrderDesk PHP
# dashboard), sent in the X-Admin-Key header. Separate from API_KEY so the chat
# key can never read customer records. Empty (or under 32 characters): the API
# is switched off and returns 404. Server-to-server only.
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
ADMIN_API_KEY_MIN_LENGTH = 32
