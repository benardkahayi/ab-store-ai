"""Apply the chat retention policy: delete conversations inactive for 90 days.

- Deletes whole chat sessions whose last message is older than the limit.
- Removes question/answer text from feedback older than the limit
  (ratings and comments are kept).
- Customers, support cases and sourcing requests are NOT touched.

Usage:
    python scripts/purge_old_chats.py              # delete, 90 days
    python scripts/purge_old_chats.py --dry-run    # only report what would be deleted

Run daily (cron or a scheduled container) once deployed (Phase 13).
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from app.db.database import get_session_factory  # noqa: E402
from app.logging_config import configure_logging  # noqa: E402
from app.rag.chat_store import delete_inactive_sessions, find_inactive_sessions, open_chat_store  # noqa: E402
from app.services.feedback import redact_old_feedback  # noqa: E402

CHAT_RETENTION_DAYS = 90


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", type=int, default=CHAT_RETENTION_DAYS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.days < 1:
        parser.error("--days must be at least 1")

    configure_logging()
    saver, pool = open_chat_store(os.environ["DATABASE_URL"])
    try:
        if args.dry_run:
            sessions = find_inactive_sessions(pool, args.days)
            print(f"[dry run] {len(sessions)} chat sessions inactive for over {args.days} days would be deleted")
            return
        deleted = delete_inactive_sessions(saver, pool, args.days)
    finally:
        pool.close()

    session = get_session_factory()()
    try:
        redacted = redact_old_feedback(session, args.days)
    finally:
        session.close()

    print(f"Deleted {deleted} chat sessions; removed chat text from {redacted} feedback entries "
          f"(older than {args.days} days)")


if __name__ == "__main__":
    main()
