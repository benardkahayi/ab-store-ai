import os
import unittest
from unittest.mock import patch

from app.rag.llm import create_chat_model


class ChatModelConfigTests(unittest.TestCase):
    @patch("app.rag.llm.load_dotenv")
    def test_requires_api_key(self, _load_dotenv):
        with patch.dict(os.environ, {"EURI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(ValueError, "EURI_API_KEY is not configured"):
                create_chat_model()


if __name__ == "__main__":
    unittest.main()