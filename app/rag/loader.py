from pathlib import Path


def load_markdown_documents(directory):

    documents = []

    folder = Path(directory)

    for file_path in folder.rglob("*.md"):

        content = file_path.read_text(encoding="utf-8")

        if not content.strip():
            continue

        document = {
            "content": content,
            "metadata": {
                "source": str(file_path),
                "filename": file_path.name,
                "category": file_path.parent.name
            }
        }

        documents.append(document)

    return documents