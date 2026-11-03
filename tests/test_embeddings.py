import unittest
from unittest.mock import patch

from app.rag.embeddings import DEFAULT_EMBEDDING_MODEL, FastEmbedEmbeddings


class FakeEmbeddingModel:
    def embed(self, texts):
        return ([0.1, 0.2, 0.3] for _ in texts)


class FastEmbedEmbeddingsTests(unittest.TestCase):
    @patch("app.rag.embeddings.TextEmbedding")
    def test_embeds_documents_and_queries(self, text_embedding):
        model = FakeEmbeddingModel()
        text_embedding.return_value = model
        embeddings = FastEmbedEmbeddings()

        document_vectors = embeddings.embed_documents(["Air shipping", "Usafirishaji wa anga"])
        query_vector = embeddings.embed_query("Shipping cost")

        text_embedding.assert_called_once_with(model_name=DEFAULT_EMBEDDING_MODEL)
        self.assertEqual(document_vectors, [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]])
        self.assertEqual(query_vector, [0.1, 0.2, 0.3])


if __name__ == "__main__":
    unittest.main()