from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = []

    for document in documents:
        split_documents = splitter.create_documents(
            [document["content"]],
            metadatas=[document["metadata"]],
        )
        chunks.extend(
            {
                "content": chunk.page_content,
                "metadata": chunk.metadata,
            }
            for chunk in split_documents
        )

    return chunks