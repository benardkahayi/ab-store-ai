import json
import unittest
from pathlib import Path

from app.tools.escalation import detect_handoff_reason

DATASET = Path(__file__).resolve().parents[1] / "evaluation/datasets/customer_questions.json"


class EscalationRuleTests(unittest.TestCase):
    def test_detects_escalation_topics_in_english_and_kiswahili(self):
        cases = {
            "I paid yesterday but no reply": "payment",
            "Did you receive my payment?": "payment",
            "My payment hasn't been received yet": "payment",
            "I paid to the wrong number": "payment",
            "Mmepokea malipo yangu?": "payment",
            "Malipo hayajafika": "payment",
            "Nimelipa jana lakini sijapata jibu": "payment",
            "Can I get a refund?": "refund",
            "Nataka kurudishiwa pesa zangu": "refund",
            "My shoes arrived damaged": "complaint",
            "Bidhaa imeharibika": "complaint",
            "Where is my order AB-1122?": "order_status",
            "What is my tracking number?": "order_status",
            "Mzigo wangu uko wapi?": "order_status",
            "Mzigo bado haujafika": "order_status",
            "Please track my order AB-1122": "order_status",
            "Oda yangu imefika?": "order_status",
            "Hali ya oda yangu ikoje?": "order_status",
            "Oda yangu imechelewa sana": "order_status",
            "Oda yangu bado haijatoka China": "order_status",
            "I want to talk to a person": "human_requested",
            "Naomba kuongea na mtu": "human_requested",
        }
        for message, expected in cases.items():
            with self.subTest(message=message):
                self.assertEqual(detect_handoff_reason(message), expected)

    def test_ordinary_questions_are_not_escalated(self):
        for message in [
            "How much is air shipping?",
            "Who pays for customs?",
            "How do I track the price of a product?",
            "Is this a human-made product?",
            "Mnaweza kunitafutia viatu?",
            "Bei ya usafirishaji wa ndege ni kiasi gani?",
            # How to pay is answered from the knowledge base (02_orders/payments.md);
            # only payment problems escalate (narrowed 2026-12-01).
            "How do I make payment?",
            "What payment methods do you accept?",
            "Nilipe kupitia namba gani?",
            "Mnapokea malipo kwa njia gani?",
            # How to track is answered from ordering_process.md (narrowed 2026-12-03).
            "How can I track my order?",
            "How do I track my order?",
            "Nafuatiliaje oda yangu?",
            "Nawezaje kufuatilia oda yangu?",
            "Nalipia vipi oda yangu?",
            "Naweka oda yangu vipi?",
            "Gharama ya usafirishaji wa oda yangu ni kiasi gani?",
        ]:
            with self.subTest(message=message):
                self.assertIsNone(detect_handoff_reason(message))

    def test_only_expected_dataset_questions_are_escalated(self):
        # Guards against rules becoming too broad as phrases are added.
        questions = json.loads(DATASET.read_text(encoding="utf-8"))
        escalated = {q["id"] for q in questions if detect_handoff_reason(q["question"])}
        self.assertEqual(escalated, {"EN018"})  # warranties or refunds: not confirmed in KB


if __name__ == "__main__":
    unittest.main()
