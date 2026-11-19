import unittest

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.rag.pipeline import create_search_query_chain, format_transcript, usable_rewrite

HISTORY = [
    HumanMessage(content="Usafirishaji wa baharini unachukua muda gani?"),
    AIMessage(content="Unachukua siku 35 hadi 40 [shipping_rates.md]."),
]


class TranscriptTests(unittest.TestCase):
    def test_history_becomes_plain_labelled_text_without_source_labels(self):
        self.assertEqual(
            format_transcript(HISTORY),
            "Customer: Usafirishaji wa baharini unachukua muda gani?\nAssistant: Unachukua siku 35 hadi 40.",
        )

    def test_long_messages_are_shortened(self):
        line = format_transcript([AIMessage(content="word " * 200)])
        self.assertLessEqual(len(line), len("Assistant: ") + 300)
        self.assertTrue(line.endswith("…"))


class UsableRewriteTests(unittest.TestCase):
    def test_accepts_one_short_question(self):
        self.assertEqual(usable_rewrite(' "Bei ya usafirishaji wa baharini?" ', "Na bei yake je?"),
                         "Bei ya usafirishaji wa baharini?")

    def test_rejects_rambling_multiline_long_or_empty_output(self):
        original = "Na bei yake je?"
        for bad in ["Wait, looking at the prompt...\nActually the user", "x" * 301, "   "]:
            with self.subTest(bad=bad[:20]):
                with self.assertLogs("ab_store.pipeline", level="WARNING") if bad.strip() else _no_logs():
                    self.assertEqual(usable_rewrite(bad, original), original)

    def test_rambling_model_output_falls_back_to_original_question(self):
        rambling = RunnableLambda(lambda prompt: "Let me think about this.\n" + "reasoning " * 100)
        chain = create_search_query_chain(rambling)
        with self.assertLogs("ab_store.pipeline", level="WARNING"):
            self.assertEqual(chain.invoke({"question": "Na bei yake je?", "chat_history": HISTORY}), "Na bei yake je?")


class _no_logs:
    def __enter__(self): return self
    def __exit__(self, *exc): return False


if __name__ == "__main__":
    unittest.main()
