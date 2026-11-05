import re

from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size=1000, chunk_overlap=100):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    chunks = []

    for document in documents:
        content = document["content"]
        base_metadata = document["metadata"]

        # Split the Markdown document at level-two headings.
        sections = re.split(r"(?m)(?=^##\s+)", content)

        for section in sections:
            section = section.strip()

            # Ignore the document title and empty sections.
            if not section.startswith("## "):
                continue

            heading = section.splitlines()[0].replace("## ", "").strip()

            metadata = dict(base_metadata)
            metadata["section"] = heading

            if len(section) <= chunk_size:
                chunks.append({
                    "content": section,
                    "metadata": metadata,
                })
            else:
                smaller_chunks = text_splitter.create_documents(
                    [section],
                    metadatas=[metadata],
                )

                for smaller_chunk in smaller_chunks:
                    chunks.append({
                        "content": smaller_chunk.page_content,
                        "metadata": smaller_chunk.metadata,
                    })

    return chunks
