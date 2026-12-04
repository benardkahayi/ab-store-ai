"""Human-support handoffs: saved to SQLite and emailed to the AB Store team."""

import logging
import smtplib
import sqlite3
import uuid
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from pathlib import Path

from app import config

logger = logging.getLogger("ab_store.handoff")

PRIORITY_ISSUES = {"payment", "refund", "order_dispute", "complaint"}
HANDOFF_STATUSES = ("open", "resolved")


@dataclass
class HandoffRecord:
    handoff_id: str
    created_at: str
    issue_type: str
    customer_email: str
    summary: str
    session_id: str | None
    priority: bool


def new_handoff(issue_type: str, customer_email: str, summary: str, session_id: str | None) -> HandoffRecord:
    normalized_issue = issue_type.strip().lower()
    return HandoffRecord(
        handoff_id=uuid.uuid4().hex[:12],
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        issue_type=normalized_issue,
        customer_email=customer_email.strip(),
        summary=summary.strip(),
        session_id=session_id,
        priority=normalized_issue in PRIORITY_ISSUES,
    )


class HandoffStore:
    """Small SQLite table so no handoff is lost, even if email fails."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS handoffs (
                    handoff_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    issue_type TEXT NOT NULL,
                    customer_email TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    session_id TEXT,
                    priority INTEGER NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open',
                    email_sent INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def save(self, record: HandoffRecord) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute(
                "INSERT INTO handoffs (handoff_id, created_at, issue_type, customer_email,"
                " summary, session_id, priority) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    record.handoff_id,
                    record.created_at,
                    record.issue_type,
                    record.customer_email,
                    record.summary,
                    record.session_id,
                    int(record.priority),
                ),
            )

    def mark_email_sent(self, handoff_id: str) -> None:
        with closing(self._connect()) as connection, connection:
            connection.execute("UPDATE handoffs SET email_sent = 1 WHERE handoff_id = ?", (handoff_id,))

    def list_handoffs(self, status: str | None = None, limit: int = 200) -> list[dict]:
        """Newest first; priority handoffs are not reordered (the dashboard marks them)."""
        query = "SELECT * FROM handoffs"
        params: tuple = ()
        if status:
            query += " WHERE status = ?"
            params = (status,)
        query += " ORDER BY created_at DESC LIMIT ?"
        with closing(self._connect()) as connection, connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query, (*params, limit)).fetchall()
        return [dict(row) for row in rows]

    def count(self, status: str) -> int:
        with closing(self._connect()) as connection, connection:
            return connection.execute("SELECT COUNT(*) FROM handoffs WHERE status = ?", (status,)).fetchone()[0]

    def set_status(self, handoff_id: str, status: str) -> bool:
        """Returns False if no handoff has this ID."""
        if status not in HANDOFF_STATUSES:
            raise ValueError(f"status must be one of {HANDOFF_STATUSES}")
        with closing(self._connect()) as connection, connection:
            cursor = connection.execute("UPDATE handoffs SET status = ? WHERE handoff_id = ?", (status, handoff_id))
        return cursor.rowcount == 1

    def get(self, handoff_id: str) -> dict | None:
        with closing(self._connect()) as connection, connection:
            connection.row_factory = sqlite3.Row
            row = connection.execute("SELECT * FROM handoffs WHERE handoff_id = ?", (handoff_id,)).fetchone()
        return dict(row) if row else None


def email_configured() -> bool:
    return bool(config.SMTP_HOST and config.SUPPORT_EMAIL)


def send_email(message: EmailMessage) -> None:
    """Send one email through the configured SMTP server. Raises on failure."""
    with smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=20) as smtp:
        smtp.starttls()
        if config.SMTP_USERNAME:
            smtp.login(config.SMTP_USERNAME, config.SMTP_PASSWORD)
        smtp.send_message(message)


def build_email(record: HandoffRecord) -> EmailMessage:
    message = EmailMessage()
    tag = "[PRIORITY] " if record.priority else ""
    message["Subject"] = f"{tag}AB Store support request {record.handoff_id}: {record.issue_type}"
    message["From"] = config.SMTP_FROM or config.SMTP_USERNAME or config.SUPPORT_EMAIL
    message["To"] = config.SUPPORT_EMAIL
    message["Reply-To"] = record.customer_email
    lines = [f"{key}: {value}" for key, value in asdict(record).items() if key != "summary"]
    message.set_content("\n".join(lines) + f"\n\nSummary:\n{record.summary}\n")
    return message


def send_handoff_email(record: HandoffRecord, store: HandoffStore) -> None:
    """Runs after the response is sent. Failures are logged; the handoff stays saved."""
    if not email_configured():
        return
    try:
        send_email(build_email(record))
        store.mark_email_sent(record.handoff_id)
    except Exception:
        logger.exception("Handoff email failed (handoff_id=%s)", record.handoff_id)
