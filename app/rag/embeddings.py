import os
from typing import TYPE_CHECKING
from pathlib import Path
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings as LCEmbeddings

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
class EuriEmbeddings(LCEmbeddings):
    """Embeddings via the EURI API (OpenAI-compatible endpoint), no model download needed.

    Implements LangChain ``Embeddings`` interface. For ChromaDB, wrap with
    ``ChromaEmbeddingWrapper`` (see vector_store.py).
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None):
        api_key = api_key or os.getenv("EURI_API_KEY", "")
        if not api_key:
            raise ValueError("EURI_API_KEY is not configured")
        self._client = _get_openai_client(api_key, base_url)

    # -- LangChain interface ------------------------------------------------

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        results = self._client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [d.embedding for d in results.data]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    # -- ChromaDB interface (for use with `as ChromaEmbeddingWrapper`) --
    # chromadb EmbeddingFunction is a protocol with `__call__`
    # The wrapper handles this; see vector_store.py


def _get_openai_client(api_key: str, base_url: str | None = None):
    from openai import OpenAI
    url = base_url or os.getenv("OPENAI_BASE_URL", "https://api.euron.one/api/v1/euri")
    return OpenAI(api_key=api_key, base_url=url)


DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"


def create_embeddings() -> EuriEmbeddings:
    """Factory: create the default EURI-based embeddings instance."""
    return EuriEmbeddings()
