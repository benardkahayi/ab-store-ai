from hashlib import sha256
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.rag.embeddings import FastEmbedEmbeddings


DEFAULT_COLLECTION_NAME = "ab_store_knowledge"
DEFAULT_PERSIST_DIRECTORY = Path("vector_store")


def create_vector_store(
    persist_directory=DEFAULT_PERSIST_DIRECTORY,
    collection_name=DEFAULT_COLLECTION_NAME,
    embedding_function: Embeddings | None = None,
) -> Chroma:
    return Chroma(
        collection_name=collection_name,
        embedding_function=(
            embedding_function
            if embedding_function is not None
            else FastEmbedEmbeddings()
        ),
        persist_directory=str(persist_directory),
    )


def index_documents(
    documents,
    persist_directory=DEFAULT_PERSIST_DIRECTORY,
    collection_name=DEFAULT_COLLECTION_NAME,
    embedding_function: Embeddings | None = None,
) -> Chroma:
    vector_store = create_vector_store(
        persist_directory=persist_directory,
        collection_name=collection_name,
        embedding_function=embedding_function,
    )

    if not documents:
        return vector_store

    langchain_documents = []
    document_ids = []
    sources = set()

    for index, document in enumerate(documents):
        content = document["content"]
        metadata = dict(document["metadata"])
        source = metadata.get("source")
        if source is not None:
            sources.add(str(source))

        langchain_documents.append(Document(page_content=content, metadata=metadata))
        identifier = f"{source or ''}\0{index}\0{content}"
        document_ids.append(sha256(identifier.encode("utf-8")).hexdigest())

    for source in sources:
        vector_store.delete(where={"source": source})

    vector_store.add_documents(langchain_documents, ids=document_ids)
    return vector_store