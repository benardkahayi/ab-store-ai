import re

from langchain_core.documents import Document

def _split_text_simple(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks, keeping short text intact."""
    text = text.strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    chunks = []

    for document in documents:
        content = document["content"]
        base_metadata = document["metadata"]

        # Split the Markdown document at level-two headings.
        sections = re.split(r"(?m)(?=^##\s+)", content)

        for section in sections:
            section = section.strip()
            if not section:
                continue

            metadata = dict(base_metadata)

            if section.startswith("## "):
                heading = section.splitlines()[0].replace("## ", "").strip()
                metadata["section"] = heading
            else:
                # Ignore document titles, but preserve any real preamble content.
                preamble_lines = [
                    line for line in section.splitlines()
                    if line.strip() and not re.match(r"^#\s+", line.strip())
                ]
                preamble = "\n".join(preamble_lines).strip()

                if preamble:
                    for piece in _split_text_simple(
                        preamble, chunk_size, chunk_overlap
                    ):
                        chunks.append({
                            "content": piece,
                            "metadata": metadata,
                        })
                continue

            if len(section) <= chunk_size * 1.5:
                chunks.append({
                    "content": section,
                    "metadata": metadata,
                })
            else:
                for piece in _split_text_simple(section, chunk_size, chunk_overlap):
                    chunks.append({
                        "content": piece,
                        "metadata": metadata,
                    })

    return chunks


class SimpleSplitter:
    """Simple document splitter that loads and splits markdown files."""

    def __init__(self, chunk_size=1000, chunk_overlap=100):
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """Split text into chunks."""
        return _split_text_simple(text, self._chunk_size, self._chunk_overlap)

    def load_and_split(self, file_path: str) -> list[Document]:
        """Load a single file and split it into chunks.

        Args:
            file_path: Path to a markdown file.

        Returns:
            A list of Document objects.
        """
        with open(file_path, encoding="utf-8") as f:
            text = f.read()
        pieces = _split_text_simple(text, self._chunk_size, self._chunk_overlap)
        return [Document(page_content=p) for p in pieces]


def create_splitter() -> SimpleSplitter:
    """Create a splitter instance for loading and splitting knowledge base files."""
    return SimpleSplitter()
