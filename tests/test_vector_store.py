import tempfile
import unittest

from langchain_core.embeddings import Embeddings

from app.rag.vector_store import create_vector_store, index_documents


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [float(len(text)), float(text.lower().count("shipping") + 1)]


class VectorStoreTests(unittest.TestCase):
    def test_indexes_retrieves_and_reopens_persistent_collection(self):
        documents = [
            {
                "content": "Air shipping costs USD 13 per kilogram.",
                "metadata": {
                    "source": "knowledge_base/shipping.md",
                    "filename": "shipping.md",
                    "category": "shipping",
                },
            },
            {
                "content": "Sea shipping costs USD 490 per CBM.",
                "metadata": {
                    "source": "knowledge_base/shipping.md",
                    "filename": "shipping.md",
                    "category": "shipping",
                },
            },
        ]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            store = index_documents(
                documents,
                persist_directory=directory,
                collection_name="test_knowledge",
                embedding_function=FakeEmbeddings(),
            )
            results = store.similarity_search("air shipping rate", k=1)

            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].metadata["source"], "knowledge_base/shipping.md")
            self.assertIn("shipping", results[0].page_content.lower())

            reopened_store = create_vector_store(
                persist_directory=directory,
                collection_name="test_knowledge",
                embedding_function=FakeEmbeddings(),
            )
            self.assertEqual(reopened_store.get()["ids"], store.get()["ids"])


if __name__ == "__main__":
    unittest.main()