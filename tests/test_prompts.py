import unittest

from langchain_core.documents import Document

from app.rag.prompts import RAG_CHAT_PROMPT, format_retrieved_context


class RagPromptTests(unittest.TestCase):
    def test_formats_source_and_inserts_context_and_question(self):
        documents = [
            Document(
                page_content="Air shipping costs USD 13 per kilogram.",
                metadata={"filename": "shipping_rates.md"},
            )
        ]

        context = format_retrieved_context(documents)
        messages = RAG_CHAT_PROMPT.format_messages(
            context=context,
            question="How much is air shipping?",
            language="en",
        )

        self.assertIn("[source: shipping_rates.md]", messages[0].content)
        self.assertIn("USD 13", messages[0].content)
        self.assertIn("Kiswahili", messages[0].content)
        # Rates come from the knowledge base and tools, not the prompt itself.
        self.assertNotIn("USD 490", messages[0].content)
        self.assertIn("How much is air shipping?", messages[1].content)


if __name__ == "__main__":
    unittest.main()