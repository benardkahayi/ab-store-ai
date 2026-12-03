from unittest.mock import patch

import pytest

from app.db import database
from app.rag.chat_store import ChatStore


@pytest.fixture(autouse=True)
def temporary_chat_store(tmp_path):
    """Every test gets its own chat database instead of data/chat_memory.db."""
    store = ChatStore(tmp_path / "chat_memory.db")
    with patch("app.main.get_chat_store", return_value=store):
        yield store
    store.close()


@pytest.fixture(autouse=True)
def temporary_business_database(tmp_path, monkeypatch):
    """Customers, sourcing requests and feedback go to a throwaway SQLite file,
    never to data/business.db."""
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'business.db'}")
    database.get_engine.cache_clear()
    database.get_session_factory.cache_clear()
    database.init_database()
    yield
    database.get_engine().dispose()
    database.get_engine.cache_clear()
    database.get_session_factory.cache_clear()


@pytest.fixture(autouse=True)
def fresh_rate_limits():
    """Requests from earlier tests must not count against the next test's limit."""
    from app.security import rate_limiter, trusted_rate_limiter

    rate_limiter.reset()
    trusted_rate_limiter.reset()
    yield
