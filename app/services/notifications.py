"""Notify AB Store staff about new support cases and sourcing requests.

Configured with NOTIFIER in .env:
  (unset)   email if SMTP_HOST and SUPPORT_EMAIL are set, otherwise log
  email     email each notification to SUPPORT_EMAIL (same SMTP settings as
            the email-form handoffs in app/handoff.py)
  log       write a log line per notification, without personal data
  whatsapp  planned: WhatsApp Business API, once credentials exist

Notifications are sent after the customer's request is saved. A failed
notification never affects the customer; staff can always see every
record in the database (and later the admin dashboard).
"""

import logging
import os
from dataclasses import dataclass
from email.message import EmailMessage
from functools import lru_cache
from typing import Literal, Protocol

logger = logging.getLogger("ab_store.notifications")

STAFF_SUMMARY_LIMIT = 300


@dataclass(frozen=True)
class Notification:
    kind: Literal["support_case", "sourcing_request"]
    reference: str
    priority: bool
    # Text for staff. May contain customer details, so LogNotifier never logs it.
    message: str


class Notifier(Protocol):
    def send(self, notification: Notification) -> None: ...


class LogNotifier:
    """Development notifier: records that a notification happened, nothing personal."""

    def send(self, notification: Notification) -> None:
        logger.info(
            "STAFF NOTIFICATION %s %s%s",
            notification.kind,
            notification.reference,
            " [PRIORITY]" if notification.priority else "",
        )


class EmailNotifier:
    """Emails the AB Store team. Errors are raised; notify_staff logs them."""

    def send(self, notification: Notification) -> None:
        from app import config
        from app.handoff import send_email

        label = "support case" if notification.kind == "support_case" else "sourcing request"
        message = EmailMessage()
        message["Subject"] = (
            f"{'[PRIORITY] ' if notification.priority else ''}AB Store {label} {notification.reference}"
        )
        message["From"] = config.SMTP_FROM or config.SMTP_USERNAME or config.SUPPORT_EMAIL
        message["To"] = config.SUPPORT_EMAIL
        message.set_content(notification.message + "\n")
        send_email(message)
        logger.info("Staff email sent for %s", notification.reference)


@lru_cache(maxsize=1)
def get_notifier() -> Notifier:
    from app.handoff import email_configured

    choice = os.getenv("NOTIFIER", "").strip().lower()
    if not choice:
        choice = "email" if email_configured() else "log"
    if choice == "log":
        return LogNotifier()
    if choice == "email":
        if not email_configured():
            raise RuntimeError("NOTIFIER=email needs SMTP_HOST and SUPPORT_EMAIL in .env.")
        return EmailNotifier()
    if choice == "whatsapp":
        raise RuntimeError(
            "NOTIFIER=whatsapp is not implemented yet. Use NOTIFIER=log until "
            "WhatsApp Business API credentials are set up."
        )
    raise RuntimeError(f"Unknown NOTIFIER={choice!r}. Use 'email' or 'log'.")


def notify_staff(notification: Notification) -> None:
    """Send a notification; log and swallow any failure (runs after the response)."""
    try:
        get_notifier().send(notification)
    except Exception:
        logger.exception("Staff notification failed for %s", notification.reference)


def _shorten(text: str, limit: int = STAFF_SUMMARY_LIMIT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def support_case_notification(*, reference: str, reason: str, priority: bool,
                              customer_name: str, customer_phone: str, summary: str) -> Notification:
    label = "PRIORITY support case" if priority else "Support case"
    return Notification(
        kind="support_case",
        reference=reference,
        priority=priority,
        message=(
            f"{label} {reference} ({reason})\n"
            f"Customer: {customer_name}, {customer_phone}\n"
            f"Summary: {_shorten(summary)}"
        ),
    )


def sourcing_request_notification(*, reference: str, customer_name: str, customer_phone: str,
                                  product_description: str, quantity: int | None,
                                  shipping_preference: str, link_count: int) -> Notification:
    quantity_text = str(quantity) if quantity else "not given"
    return Notification(
        kind="sourcing_request",
        reference=reference,
        priority=False,
        message=(
            f"New sourcing request {reference}\n"
            f"Customer: {customer_name}, {customer_phone}\n"
            f"Product: {_shorten(product_description)}\n"
            f"Quantity: {quantity_text}; shipping: {shipping_preference}; links: {link_count}"
        ),
    )
