from tempfile import TemporaryDirectory

from app.rag.loader import load_markdown_documents
from app.rag.splitter import split_documents
from app.rag.vector_store import index_documents
from app.rag.retriever import create_retriever


def main():

    # Step 1: Load business documents
    documents = load_markdown_documents("knowledge_base")

    # Step 2: Split documents into chunks
    chunks = split_documents(
        documents,
        chunk_size=500,
        chunk_overlap=100
    )

    print("Documents loaded:", len(documents))
    print("Chunks generated:", len(chunks))

    # Step 3: Create a temporary vector database
    # This avoids changing your existing vector_store directory.
    with TemporaryDirectory(ignore_cleanup_errors=True) as temp_directory:

        vector_store = index_documents(
            chunks,
            persist_directory=temp_directory
        )

        print("\nVector database created successfully.")

        # Step 4: Create retriever
        retriever = create_retriever(
    vector_store,
    top_k=4
)
























































































        # Step 5: Ask test questions
        questions = [
    # English questions
    "How much does sea shipping cost per CBM?",
    "How much is normal air shipping per kilogram?",
    "How many days do customers have to collect their products?",

    # Kiswahili questions
    "Usafirishaji wa baharini ni dola ngapi kwa CBM?",
    "Usafirishaji wa anga ni dola ngapi kwa kilo?",
    "Mteja ana siku ngapi za kuchukua mzigo wake?"

             ]

        
        for question in questions:

            print("\n================================")
            print("QUESTION:", question)

            results = retriever.invoke(question)

            for result in results:

                print("\nRetrieved information:")
                print(result.page_content)

                print("Source:", result.metadata.get("filename"))


if __name__ == "__main__":
    main()
