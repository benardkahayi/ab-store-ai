import os
import shutil

from chromadb import PersistentClient
from chromadb import EmbeddingFunction
from chromadb.config import Settings
from langchain_chroma import Chroma as ChromaVectorStore
from langchain_core.embeddings import Embeddings as LangChainEmbeddings

from app.rag.embeddings import EuriEmbeddings

DEFAULT_COLLECTION_NAME = "ab_store_knowledge"

# Where the ChromaDB index is stored. On Railway set VECTOR_STORE_DIR=/data/vector_store
# (the persistent volume); locally it defaults to the project's vector_store/ folder.
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "vector_store",
)


class ChromaEmbeddingWrapper(EmbeddingFunction[str]):
    """Wrap a LangChain Embeddings instance so ChromaDB can use it directly."""

    def __init__(self, lc_embeddings: LangChainEmbeddings) -> None:
        self._lc = lc_embeddings

    def __call__(self, input_texts: list[str]) -> list[list[float]]:
        vectors = self._lc.embed_documents(input_texts)
        return [self._to_flat(e) for e in vectors]

    # langchain_chroma expects these methods on the embedding function
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._to_flat(e) for e in self._lc.embed_documents(texts)]

    def embed_query(self, text: str) -> list[float]:
        """Query embedding as flat list (called by LCEmbeddingWrapper for ChromaDB queries)."""
        return self._to_flat(self._lc.embed_query(text))

    def _to_flat(self, embedding) -> list[float]:
        """Convert an embedding (list, numpy array, etc.) to a flat list of floats."""
        if hasattr(embedding, "tolist"):
            return [float(v) for v in embedding.tolist()]
        return [float(v) for v in embedding]

    def name(self) -> str:  # type: ignore[override]
        return type(self._lc).__name__


def create_vector_store(
    persist_directory: str = "",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_function: LangChainEmbeddings | None = None,
) -> ChromaVectorStore:
    """Create a vector store backed by ChromaDB.

    *persist_directory* defaults to the project-level ``vector_store/`` dir.
    When *embedding_function* is None the default EURI-based embeddings are used
    (requires EURI_API_KEY). Pass a mock for tests.
    """
    if not persist_directory:
        persist_directory = VECTOR_STORE_DIR
    emb = embedding_function or EuriEmbeddings()
    wrapper = ChromaEmbeddingWrapper(emb)

    client = PersistentClient(
        path=persist_directory,
        settings=Settings(anonymized_telemetry=False),
    )
    client.get_or_create_collection(
        name=collection_name,
        embedding_function=wrapper,
    )
    return ChromaVectorStore(
        collection_name=collection_name,
        embedding_function=wrapper,
        client=client,
    )


def rebuild_vector_store(
    file_path: str,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embed_model: EuriEmbeddings | None = None,
) -> ChromaVectorStore:
    if embed_model is None:
        embed_model = EuriEmbeddings()
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)

    from app.rag.splitter import create_splitter

    wrapper = ChromaEmbeddingWrapper(embed_model)
    client = PersistentClient(
        path=VECTOR_STORE_DIR,
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=wrapper,
    )
    store = ChromaVectorStore(
        collection_name=collection_name,
        embedding_function=wrapper,
        client=client,
    )

    splitter = create_splitter()
    documents = splitter.load_and_split(file_path)
    store.add_documents(documents)
    return store


def index_documents(
    documents: list[dict],
    persist_directory: str = "",
    collection_name: str = DEFAULT_COLLECTION_NAME,
    embedding_function: LangChainEmbeddings | None = None,
) -> ChromaVectorStore:
    """Add documents to a (fresh) vector store.

    Accepts dicts with ``content`` and optional ``metadata`` keys.
    Creates a new collection (deleting any previous one with the same name).
    """
    from langchain_core.documents import Document

    docs = [Document(page_content=d["content"], metadata=d.get("metadata", {})) for d in documents]

    if not persist_directory:
        persist_directory = VECTOR_STORE_DIR
    emb = embedding_function or EuriEmbeddings()
    wrapper = ChromaEmbeddingWrapper(emb)

    client = PersistentClient(
        path=persist_directory,
        settings=Settings(anonymized_telemetry=False),
    )
    if collection_name in [c.name for c in client.list_collections()]:
        client.delete_collection(collection_name)
    client.get_or_create_collection(
        name=collection_name,
        embedding_function=wrapper,
    )
    vector_store = ChromaVectorStore(
        collection_name=collection_name,
        embedding_function=wrapper,
        client=client,
    )
    vector_store.add_documents(docs)
    return vector_store
