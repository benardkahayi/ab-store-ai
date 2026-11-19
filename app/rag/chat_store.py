"""Persistent conversation memory in PostgreSQL.

LangGraph's PostgresSaver stores each chat session (thread_id = session_id)
in its own tables. They are created and upgraded by the library's setup(),
not by Alembic, so migrations/env.py must ignore them.
"""

import logging

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

logger = logging.getLogger("ab_store.chat_store")

# Owned by langgraph-checkpoint-postgres. Alembic must never drop or alter these.
CHECKPOINT_TABLES = frozenset({
    "checkpoints", "checkpoint_blobs", "checkpoint_writes", "checkpoint_migrations",
})


def psycopg_conninfo(database_url: str) -> str:
    """Convert SQLAlchemy's "postgresql+psycopg://" URL to plain psycopg form."""
    return database_url.replace("postgresql+psycopg://", "postgresql://", 1)


def open_chat_store(database_url: str) -> tuple[PostgresSaver, ConnectionPool]:
    """Open a connection pool, create the checkpoint tables if needed, return both.

    The caller must close the pool on shutdown.
    """
    pool = ConnectionPool(
        psycopg_conninfo(database_url),
        min_size=1,
        max_size=5,
        # Fail within 5 s instead of hanging a customer request if PostgreSQL is down.
        timeout=5,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    try:
        saver = PostgresSaver(pool)
        saver.setup()
    except Exception:
        pool.close()
        raise
    logger.info("Chat memory stored in PostgreSQL")
    return saver, pool


def find_inactive_sessions(pool: ConnectionPool, days: int) -> list[str]:
    """Session IDs whose most recent message is older than `days` days."""
    with pool.connection() as conn:
        rows = conn.execute(
            """
            SELECT thread_id
            FROM checkpoints
            GROUP BY thread_id
            HAVING max((checkpoint->>'ts')::timestamptz) < now() - make_interval(days => %s)
            """,
            (days,),
        ).fetchall()
    return [row["thread_id"] for row in rows]


def delete_inactive_sessions(saver: PostgresSaver, pool: ConnectionPool, days: int) -> int:
    """Delete whole conversations with no activity for `days` days. Returns the count."""
    sessions = find_inactive_sessions(pool, days)
    for session_id in sessions:
        saver.delete_thread(session_id)
    if sessions:
        logger.info("Deleted %d chat sessions inactive for over %d days", len(sessions), days)
    return len(sessions)
