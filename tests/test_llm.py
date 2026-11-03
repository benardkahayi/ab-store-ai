import os
import unittest
from unittest.mock import patch

from app.rag.llm import create_chat_model


class ChatModelConfigTests(unittest.TestCase):
    @patch("app.rag.llm.load_dotenv")
    def test_requires_api_key(self, load_dotenv):
        with patch.dict(os.environ, {"OPENAI_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY is required"):
                create_chat_model()

        load_dotenv.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()