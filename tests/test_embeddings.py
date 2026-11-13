import os
import unittest
from unittest.mock import MagicMock, patch


class EuriEmbeddingsTests(unittest.TestCase):
    """Tests for EuriEmbeddings (EURI API-backed embeddings)."""

    def setUp(self):
        os.environ["EURI_API_KEY"] = "test-key"

    def tearDown(self):
        os.environ.pop("EURI_API_KEY", None)

    @patch("app.rag.embeddings._get_openai_client")
    def test_embed_documents(self, mock_get_client):
        from app.rag.embeddings import EuriEmbeddings

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        mock_data = [MagicMock(embedding=[0.1, 0.2])]
        mock_result = MagicMock(data=mock_data)
        mock_client.embeddings.create.return_value = mock_result

        embeddings = EuriEmbeddings()
        result = embeddings.embed_documents(["hello"])

        self.assertEqual(result, [[0.1, 0.2]])
        mock_client.embeddings.create.assert_called_once_with(
            model="text-embedding-3-small",
            input=["hello"],
        )

    @patch("app.rag.embeddings._get_openai_client")
    def test_embed_query(self, mock_get_client):
        from app.rag.embeddings import EuriEmbeddings

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        mock_data = [MagicMock(embedding=[0.3, 0.4])]
        mock_result = MagicMock(data=mock_data)
        mock_client.embeddings.create.return_value = mock_result

        embeddings = EuriEmbeddings()
        result = embeddings.embed_query("hello")

        self.assertEqual(result, [0.3, 0.4])

    def test_requires_api_key(self):
        from app.rag.embeddings import EuriEmbeddings

        os.environ.pop("EURI_API_KEY", None)
        with self.assertRaises(ValueError) as ctx:
            EuriEmbeddings()
        self.assertIn("EURI_API_KEY is not configured", str(ctx.exception))

    @patch("app.rag.embeddings._get_openai_client")
    def test_embed_documents_returns_list_of_lists(self, mock_get_client):
        from app.rag.embeddings import EuriEmbeddings

        mock_client = MagicMock()
        mock_get_client.return_value = mock_client

        mock_data = [MagicMock(embedding=[0.5, 0.6])]
        mock_result = MagicMock(data=mock_data)
        mock_client.embeddings.create.return_value = mock_result

        embeddings = EuriEmbeddings()
        result = embeddings.embed_documents(["hello"])

        self.assertEqual(result, [[0.5, 0.6]])


class CreateEmbeddingsTests(unittest.TestCase):
    @patch("app.rag.embeddings.EuriEmbeddings")
    def test_returns_euri_embeddings(self, mock_cls):
        from app.rag.embeddings import create_embeddings

        result = create_embeddings()
        mock_cls.assert_called_once()
        self.assertIsInstance(result, MagicMock)


if __name__ == "__main__":
    unittest.main()
