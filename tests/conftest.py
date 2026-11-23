from unittest.mock import patch

import pytest

from app.rag.chat_store import ChatStore


@pytest.fixture(autouse=True)
def temporary_chat_store(tmp_path):
    """Every test gets its own chat database instead of data/chat_memory.db."""
    store = ChatStore(tmp_path / "chat_memory.db")
    with patch("app.main.get_chat_store", return_value=store):
        yield store
    store.close()
