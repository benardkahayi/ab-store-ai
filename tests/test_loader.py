from app.rag.loader import load_markdown_documents


def main():

    documents = load_markdown_documents("knowledge_base")

    print("Total documents:", len(documents))

    for document in documents:

        print("\n--------------------------")

        print("Filename:", document["metadata"]["filename"])

        print("Category:", document["metadata"]["category"])

        print("Content:")
        print(document["content"])


if __name__ == "__main__":
    main()