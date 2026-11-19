import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda
from fastapi.testclient import TestClient

from app.main import app
from app.rag.memory import create_conversation_chain


class TestSupportAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_route(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def test_support_chat_route(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: {
            "answer": "Air shipping is USD 13 per kilogram.",
            "sources": ["shipping_rates.md"],
        })
        with patch("app.main.get_conversation_chain", return_value=fake_chain):
            response = self.client.post(
                "/api/support/chat",
                json={"question": "What is the air shipping price?", "session_id": "abc-123", "language": "en"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["answer"], "Air shipping is USD 13 per kilogram.")
        self.assertEqual(payload["session_id"], "abc-123")
        self.assertEqual(payload["language"], "en")
        self.assertEqual(payload["citations"], ["shipping_rates.md"])
        self.assertFalse(payload["human_support_required"])

    def test_support_chat_falls_back_in_customer_language_when_ai_fails(self):
        def failing_chain(inputs, config=None):
            raise RuntimeError("LLM provider unavailable")

        with patch("app.main.get_conversation_chain", return_value=RunnableLambda(failing_chain)), \
                self.assertLogs("ab_store.api", level="ERROR"):
            response = self.client.post(
                "/api/support/chat",
                json={"question": "Mzigo wa anga ni bei gani?", "language": "sw"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertTrue(payload["human_support_required"])
        self.assertEqual(payload["handoff_reason"], "ai_unavailable")
        self.assertEqual(payload["citations"], [])
        self.assertIn("Samahani", payload["answer"])
        self.assertNotIn("LLM provider", payload["answer"])

    def test_support_chat_flags_payment_issue_for_human_support(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: {
            "answer": "I cannot verify payments here; please contact human support.",
            "sources": [],
        })
        with patch("app.main.get_conversation_chain", return_value=fake_chain):
            payload = self.client.post(
                "/api/support/chat", json={"question": "Nimelipa jana, mzigo wangu uko wapi?", "language": "sw"}
            ).json()

        self.assertTrue(payload["human_support_required"])
        self.assertEqual(payload["handoff_reason"], "payment")

    def test_support_chat_normalizes_and_validates_language(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: {"answer": f"lang={inputs['language']}", "sources": []})
        with patch("app.main.get_conversation_chain", return_value=fake_chain):
            normalized = self.client.post("/api/support/chat", json={"question": "Hi", "language": " SW "})
            rejected = self.client.post("/api/support/chat", json={"question": "Hi", "language": "fr"})

        self.assertEqual(normalized.status_code, 200)
        self.assertEqual(normalized.json()["answer"], "lang=sw")
        self.assertEqual(rejected.status_code, 422)

    def test_support_chat_rejects_blank_and_oversized_questions(self):
        self.assertEqual(self.client.post("/api/support/chat", json={"question": "   "}).status_code, 400)
        self.assertEqual(self.client.post("/api/support/chat", json={"question": "x" * 2001}).status_code, 422)

    def test_shipping_quote_route(self):
        response = self.client.post(
            "/api/shipping/quote",
            json={
                "unit_price_usd": 15.25,
                "quantity": 2,
                "shipping_estimate_usd": 5,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["product_subtotal_usd"], "30.50")
        self.assertEqual(payload["shipping_estimate_usd"], "5.00")
        self.assertEqual(payload["total_estimate_usd"], "35.50")

    def test_shipping_quote_route_rejects_invalid_input(self):
        response = self.client.post(
            "/api/shipping/quote",
            json={
                "unit_price_usd": 10,
                "quantity": 0,
                "shipping_estimate_usd": 0,
            },
        )

        self.assertEqual(response.status_code, 422)

    def test_shipping_estimate_route(self):
        response = self.client.post(
            "/api/shipping/estimate",
            json={
                "method": "AIR",
                "estimated_amount_usd": "32.50",
                "actual_weight_kg": "2.5",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["method"], "air")
        self.assertTrue(payload["valid"])
        self.assertEqual(payload["expected_usd"], "32.50")
        self.assertEqual(payload["estimated_usd"], "32.50")
        self.assertEqual(payload["variance_usd"], "0.00")

    def test_human_support_handoff_route(self):
        response = self.client.post(
            "/api/support/handoff",
            json={
                "issue_type": "order_dispute",
                "customer_email": "customer@example.com",
                "summary": "Customer is disputing a delayed shipment and payment clarification.",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["issue_type"], "order_dispute")
        self.assertEqual(payload["status"], "escalated")
        self.assertIn("support", payload["recommended_channel"].lower())
        self.assertTrue(payload["follow_up_steps"])

    def test_support_chat_remembers_history_across_requests(self):
        # Real LangGraph memory; only the RAG chain is fake. It reports how many
        # earlier messages it received, so we can see memory across HTTP calls.
        fake_rag = RunnableLambda(lambda inputs: f"history={len(inputs.get('chat_history', []))}")
        conversation_chain = create_conversation_chain(fake_rag)

        def ask(session_id):
            return self.client.post(
                "/api/support/chat",
                json={"question": "Hello", "session_id": session_id, "language": "en"},
            ).json()["answer"]

        with patch("app.main.get_conversation_chain", return_value=conversation_chain):
            self.assertEqual(ask("customer-a"), "history=0")
            self.assertEqual(ask("customer-a"), "history=2")  # previous question + answer
            self.assertEqual(ask("customer-b"), "history=0")  # sessions are isolated

    def test_shipping_estimate_route_returns_400_for_invalid_input(self):
        bad_method = self.client.post(
            "/api/shipping/estimate", json={"method": "boat", "estimated_amount_usd": 10}
        )
        missing_weight = self.client.post(
            "/api/shipping/estimate", json={"method": "air", "estimated_amount_usd": 10}
        )

        self.assertEqual(bad_method.status_code, 400)
        self.assertIn("air", bad_method.json()["detail"])
        self.assertEqual(missing_weight.status_code, 400)
        self.assertIn("actual_weight_kg", missing_weight.json()["detail"])

    @unittest.skip("Endpoint not implemented; Phase 9 plans POST /api/requests/sourcing instead")
    def test_product_sourcing_route(self):
        response = self.client.post(
            "/api/products/sourcing",
            json={
                "product_name": "USB cable",
                "quantity": 500,
                "target_market": "Tanzania",
                "budget_usd": 1000,
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["status"], "needs_details")
        self.assertIn("USB cable", payload["summary"].lower())
        self.assertTrue(payload["clarifying_questions"])
        self.assertTrue(payload["requires_human_support"])

    @unittest.skip("Endpoint not implemented; order lookup needs verified order data (Phase 9+)")
    def test_order_inquiry_route(self):
        response = self.client.post(
            "/api/orders/inquiry",
            json={
                "order_id": "AB-1122",
                "customer_email": "buyer@example.com",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["order_id"], "AB-1122")
        self.assertEqual(payload["status"], "requires_verification")
        self.assertIn("support", payload["recommended_channel"].lower())
        self.assertIn("order", payload["message"].lower())


if __name__ == "__main__":
    unittest.main()
