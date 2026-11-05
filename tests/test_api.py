import unittest
from unittest.mock import patch

from langchain_core.runnables import RunnableLambda
from fastapi.testclient import TestClient

from app.main import app


class TestSupportAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health_route(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def test_support_chat_route(self):
        response = self.client.post(
            "/api/support/chat",
            json={
                "question": "What is the air shipping price?",
                "session_id": "abc-123",
                "language": "en",
            },
        )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("air", payload["answer"].lower())
        self.assertIn("shipping", payload["answer"].lower())
        self.assertEqual(payload["session_id"], "abc-123")
        self.assertEqual(payload["language"], "en")
        self.assertTrue(payload["citations"])
        self.assertTrue(payload["human_support_required"])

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

    @patch("app.main.create_conversation_chain")
    @patch("app.main.create_rag_chain")
    def test_support_chat_route_uses_session_memory(self, mock_rag_chain, mock_create_conversation_chain):
        mock_rag_chain.return_value = RunnableLambda(lambda inputs: "This is the AI answer.")
        mock_create_conversation_chain.return_value = RunnableLambda(
            lambda inputs, config=None: "The customer is Alice."
        )

        first = self.client.post(
            "/api/support/chat",
            json={"question": "Call me Alice.", "session_id": "memory-session", "language": "en"},
        )
        second = self.client.post(
            "/api/support/chat",
            json={"question": "What name did I give you?", "session_id": "memory-session", "language": "en"},
        )

        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertEqual(first.json()["session_id"], "memory-session")
        self.assertEqual(second.json()["session_id"], "memory-session")
        mock_create_conversation_chain.assert_called()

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
