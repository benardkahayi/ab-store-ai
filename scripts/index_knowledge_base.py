import sys
from collections import Counter
from pathlib import Path

# Allow running as `python scripts/index_knowledge_base.py` from any directory.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.rag.loader import load_markdown_documents  # noqa: E402
from app.rag.splitter import split_documents  # noqa: E402
from app.rag.vector_store import index_documents  # noqa: E402


KNOWLEDGE_BASE = ROOT / "knowledge_base"


def main():
    # 1. Load all Markdown documents.
    documents = load_markdown_documents(KNOWLEDGE_BASE)

    print("DOCUMENTS LOADED:", len(documents))

    if not documents:
        print("No Markdown documents found. Indexing stopped.")
        return

    # 2. Split documents into topic-based chunks.
    chunks = split_documents(
        documents,
        chunk_size=1000,
        chunk_overlap=100,
    )

    print("CHUNKS GENERATED:", len(chunks))

    # 3. Show how chunks are distributed.
    sections = Counter(
        chunk["metadata"].get("section", "Unsectioned")
        for chunk in chunks
    )

    print("\nCHUNK DISTRIBUTION:")
    for section, count in sections.items():
        print(f"- {section}: {count}")

    # 4. Index all chunks into the persistent ChromaDB.
    vector_store = index_documents(chunks)

    print("\nINDEXING COMPLETED SUCCESSFULLY")
    print("Collection:", vector_store._collection.name)
    print("Total indexed chunks:", vector_store._collection.count())


if __name__ == "__main__":
    main()
