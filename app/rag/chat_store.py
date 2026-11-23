"""Chat memory stored in SQLite, so conversations survive API restarts.

LangGraph's SqliteSaver writes the conversation state. This module adds two
things it does not do itself:
- keep only the latest checkpoint per conversation (LangGraph writes several
  per message; the latest already holds the full history), and
- delete conversations nobody has used for CHAT_RETENTION_DAYS.
"""

import logging
import sqlite3
import time
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

logger = logging.getLogger("ab_store.chat_store")

PURGE_INTERVAL_SECONDS = 60 * 60  # check for expired conversations at most hourly


class ChatStore:
    def __init__(self, db_path: str | Path, retention_days: int = 30):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.retention_seconds = retention_days * 24 * 60 * 60

        # One shared connection; SqliteSaver serialises access with its own lock.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.saver = SqliteSaver(self.conn)
        self.saver.setup()
        with self.saver.lock:
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS session_activity ("
                " thread_id TEXT PRIMARY KEY, last_seen REAL NOT NULL)"
            )
            self.conn.commit()
        self._last_purge = 0.0

    def after_turn(self, thread_id: str) -> None:
        """Call after each answered message: trims old checkpoints, records activity."""
        now = time.time()
        with self.saver.lock:
            latest = self.conn.execute(
                "SELECT checkpoint_id FROM checkpoints WHERE thread_id = ?"
                " ORDER BY checkpoint_id DESC LIMIT 1",
                (thread_id,),
            ).fetchone()
            if latest:
                self.conn.execute(
                    "DELETE FROM writes WHERE thread_id = ? AND checkpoint_id <> ?",
                    (thread_id, latest[0]),
                )
                self.conn.execute(
                    "DELETE FROM checkpoints WHERE thread_id = ? AND checkpoint_id <> ?",
                    (thread_id, latest[0]),
                )
                self.conn.execute(
                    "UPDATE checkpoints SET parent_checkpoint_id = NULL WHERE thread_id = ?",
                    (thread_id,),
                )
            self.conn.execute(
                "INSERT INTO session_activity (thread_id, last_seen) VALUES (?, ?)"
                " ON CONFLICT(thread_id) DO UPDATE SET last_seen = excluded.last_seen",
                (thread_id, now),
            )
            self.conn.commit()

        if now - self._last_purge >= PURGE_INTERVAL_SECONDS:
            self._last_purge = now
            self.purge_expired(now)

    def purge_expired(self, now: float | None = None) -> int:
        """Delete conversations not used within the retention period. Returns how many."""
        cutoff = (now if now is not None else time.time()) - self.retention_seconds
        with self.saver.lock:
            expired = [
                row[0]
                for row in self.conn.execute(
                    "SELECT thread_id FROM session_activity WHERE last_seen < ?", (cutoff,)
                )
            ]
            for thread_id in expired:
                for table in ("writes", "checkpoints", "session_activity"):
                    self.conn.execute(f"DELETE FROM {table} WHERE thread_id = ?", (thread_id,))
            self.conn.commit()
        if expired:
            logger.info("Deleted %d expired chat sessions", len(expired))
        return len(expired)

    def close(self) -> None:
        self.conn.close()
