import tempfile
import unittest

from langchain_core.embeddings import Embeddings

from app.rag.retriever import create_retriever
from app.rag.vector_store import index_documents


class AirSeaEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        normalized = text.lower()
        return [float("air" in normalized), float("sea" in normalized)]


class RetrieverTests(unittest.TestCase):
    def test_returns_relevant_documents_with_source_metadata(self):
        documents = [
            {
                "content": "Air shipping costs USD 13 per kilogram.",
                "metadata": {"source": "shipping.md", "category": "shipping"},
            },
            {
                "content": "Sea shipping costs USD 490 per CBM.",
                "metadata": {"source": "shipping.md", "category": "shipping"},
            },
        ]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            vector_store = index_documents(
                documents,
                persist_directory=directory,
                collection_name="retriever_test",
                embedding_function=AirSeaEmbeddings(),
            )
            retriever = create_retriever(vector_store, top_k=1)

            results = retriever.invoke("air shipping rate")

            self.assertEqual(len(results), 1)
            self.assertIn("Air shipping", results[0].page_content)
            self.assertEqual(results[0].metadata["source"], "shipping.md")
            with self.assertRaises(ValueError):
                create_retriever(vector_store, top_k=0)


if __name__ == "__main__":
    unittest.main()