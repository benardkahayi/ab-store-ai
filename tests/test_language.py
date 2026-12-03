import json
import unittest
from pathlib import Path

from langchain_core.runnables import RunnableLambda
from fastapi.testclient import TestClient
from unittest.mock import patch

from app.main import app
from app.rag.language import detect_language
from app.security import rate_limiter


class DetectLanguageTests(unittest.TestCase):
    def test_detects_customer_kiswahili(self):
        for question in [
            "Vipi mzigo wangu ushafika?",
            "Order unafunga lini?",
            "Namba za malipo ni zipi?",
            "Mzigo umekaa muda mrefu sijaupata",
            "Nataka kuagiza viatu kutoka China",
            "Mnatoza kamisheni?",
            "Bei ya shipping ya anga ni kiasi gani?",
            # Short spoken forms (2026-12-03).
            "Nalipaje?",
            "Natuma pesa wapi?",
            "Nifanyeje?",
            "Sijapata mzigo",
            "Hajafika bado",
        ]:
            self.assertEqual(detect_language(question), "sw", question)

    def test_detects_english(self):
        for question in [
            "How much is air shipping?",
            "Where do I collect my goods?",
            "Do you charge a commission?",
            "What is your WhatsApp number?",
            "Can I send an Alibaba link?",
            "What is the name of your company?",
            "Is shipping to Nairobi possible?",
            "Can I navigate the dashboard on my phone?",
            "Do you sell native products?",
        ]:
            self.assertEqual(detect_language(question), "en", question)

    def test_every_benchmark_question_is_detected_correctly(self):
        dataset = Path(__file__).resolve().parents[1] / "evaluation/datasets/customer_questions.json"
        for item in json.loads(dataset.read_text(encoding="utf-8")):
            with self.subTest(id=item["id"]):
                self.assertEqual(detect_language(item["question"]), item["language"], item["question"])

    def test_defaults_to_english_when_unclear(self):
        self.assertEqual(detect_language("Alibaba 1688"), "en")


class ChatLanguageTests(unittest.TestCase):
    def setUp(self):
        rate_limiter.reset()
        self.client = TestClient(app)

    def _ask(self, body):
        fake_chain = RunnableLambda(lambda inputs, config=None: f"lang={inputs['language']}")
        retriever = RunnableLambda(lambda question: [])
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=retriever):
            return self.client.post("/api/support/chat", json=body).json()

    def test_detects_kiswahili_when_language_not_sent(self):
        payload = self._ask({"question": "Namba za malipo ni zipi?"})
        self.assertEqual(payload["language"], "sw")
        self.assertEqual(payload["answer"], "lang=sw")

    def test_explicit_language_wins_over_detection(self):
        payload = self._ask({"question": "Namba za malipo ni zipi?", "language": "en"})
        self.assertEqual(payload["language"], "en")


if __name__ == "__main__":
    unittest.main()
