import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from fastapi.testclient import TestClient

from app import config
from app.handoff import HandoffStore
from app.main import app
from app.rag.memory import create_conversation_chain
from app.security import rate_limiter, trusted_rate_limiter

SESSION_A = "customer-a-0123456789"
SESSION_B = "customer-b-0123456789"


class TestSupportAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        rate_limiter.reset()
        trusted_rate_limiter.reset()
        # Keep handoffs out of the real data/ folder.
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        store_patch = patch(
            "app.main.get_handoff_store",
            return_value=HandoffStore(Path(self._tmp.name) / "handoffs.db"),
        )
        store_patch.start()
        self.addCleanup(store_patch.stop)

    def test_health_route(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "healthy"})

    def _fake_retriever(self):
        documents = [
            Document(page_content="Air shipping costs USD 13 per kilogram.", metadata={"filename": "shipping_rates.md"}),
            Document(page_content="Sea shipping costs USD 490 per CBM.", metadata={"filename": "shipping_rates.md"}),
        ]
        return RunnableLambda(lambda question: documents)

    def test_support_chat_route(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: "Air shipping is USD 13 per kilogram.")
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()):
            response = self.client.post(
                "/api/support/chat",
                json={"question": "What is the air shipping price?", "session_id": SESSION_A, "language": "en"},
            )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["answer"], "Air shipping is USD 13 per kilogram.")
        self.assertEqual(payload["session_id"], SESSION_A)
        self.assertEqual(payload["language"], "en")
        self.assertEqual(payload["citations"], ["shipping_rates.md"])  # duplicates removed
        self.assertFalse(payload["human_support_required"])

    def test_source_tags_are_removed_from_answer(self):
        fake_chain = RunnableLambda(
            lambda inputs, config=None: "Air shipping is USD 13 per kg [shipping_rates.md]. Pay by M-Pesa [payments.md]."
        )
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()):
            payload = self.client.post("/api/support/chat", json={"question": "Price?"}).json()
        self.assertEqual(payload["answer"], "Air shipping is USD 13 per kg. Pay by M-Pesa.")
        self.assertEqual(payload["citations"], ["shipping_rates.md"])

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
        self.assertEqual(payload["citations"], [])
        self.assertIn("Samahani", payload["answer"])
        self.assertNotIn("LLM provider", payload["answer"])

    def test_support_chat_flags_payment_problem_for_human_support(self):
        # The assistant cannot see payments, so a payment problem is flagged for a person
        # (app/tools/escalation.py) while the answer is still returned.
        fake_chain = RunnableLambda(lambda inputs, config=None: {
            "answer": "I cannot verify payments here; please use the human support option.",
            "sources": ["payments.md"],
        })
        with patch("app.main.get_conversation_chain", return_value=fake_chain):
            payload = self.client.post(
                "/api/support/chat", json={"question": "Nimelipa jana, mzigo wangu uko wapi?", "language": "sw"}
            ).json()

        self.assertTrue(payload["human_support_required"])
        self.assertEqual(payload["handoff_reason"], "payment")
        self.assertEqual(payload["citations"], ["payments.md"])

    def test_payment_method_question_is_not_flagged(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: {
            "answer": "Payments go only to the company Lipa Namba 356060683.", "sources": ["payments.md"],
        })
        with patch("app.main.get_conversation_chain", return_value=fake_chain):
            payload = self.client.post("/api/support/chat", json={"question": "How do I pay?", "language": "en"}).json()

        self.assertFalse(payload["human_support_required"])
        self.assertIsNone(payload["handoff_reason"])

    def test_support_chat_normalizes_and_validates_language(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: f"lang={inputs['language']}")
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()):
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

        with patch("app.main.get_conversation_chain", return_value=conversation_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()):
            self.assertEqual(ask(SESSION_A), "history=0")
            self.assertEqual(ask(SESSION_A), "history=2")  # previous question + answer
            self.assertEqual(ask(SESSION_B), "history=0")  # sessions are isolated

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

    def test_new_conversations_get_their_own_random_session(self):
        fake_rag = RunnableLambda(lambda inputs: f"history={len(inputs.get('chat_history', []))}")
        conversation_chain = create_conversation_chain(fake_rag)

        with patch("app.main.get_conversation_chain", return_value=conversation_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()):
            first = self.client.post("/api/support/chat", json={"question": "Hello"}).json()
            second = self.client.post("/api/support/chat", json={"question": "Hello"}).json()

        # Two customers without a session ID must not share history.
        self.assertNotEqual(first["session_id"], second["session_id"])
        self.assertGreaterEqual(len(first["session_id"]), 16)
        self.assertEqual(second["answer"], "history=0")

    def test_support_chat_rejects_short_or_unsafe_session_ids(self):
        short = self.client.post("/api/support/chat", json={"question": "Hi", "session_id": "abc"})
        unsafe = self.client.post(
            "/api/support/chat", json={"question": "Hi", "session_id": "../../etc/passwd-12345"}
        )
        self.assertEqual(short.status_code, 422)
        self.assertEqual(unsafe.status_code, 422)

    def test_support_chat_is_rate_limited_per_client(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: "ok")
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()), \
                patch.object(rate_limiter, "max_requests", 2):
            codes = [
                self.client.post("/api/support/chat", json={"question": "Hi"}).status_code
                for _ in range(3)
            ]
        self.assertEqual(codes, [200, 200, 429])

    def test_trusted_server_with_api_key_uses_its_own_limit(self):
        fake_chain = RunnableLambda(lambda inputs, config=None: "ok")
        key = {"X-API-Key": "test-secret"}
        with patch("app.main.get_conversation_chain", return_value=fake_chain), \
                patch("app.main.get_retriever", return_value=self._fake_retriever()), \
                patch.object(config, "API_KEY", "test-secret"), \
                patch.object(rate_limiter, "max_requests", 1), \
                patch.object(trusted_rate_limiter, "max_requests", 3):
            codes = [
                self.client.post("/api/support/chat", json={"question": "Hi"}, headers=key).status_code
                for _ in range(4)
            ]
        # The per-IP limit of 1 does not apply; the trusted limit of 3 does.
        self.assertEqual(codes, [200, 200, 200, 429])

    def test_api_key_is_required_when_configured(self):
        body = {"unit_price_usd": 10, "quantity": 1}
        with patch.object(config, "API_KEY", "test-secret"):
            missing = self.client.post("/api/shipping/quote", json=body)
            wrong = self.client.post("/api/shipping/quote", json=body, headers={"X-API-Key": "nope"})
            right = self.client.post("/api/shipping/quote", json=body, headers={"X-API-Key": "test-secret"})
        self.assertEqual(missing.status_code, 401)
        self.assertEqual(wrong.status_code, 401)
        self.assertEqual(right.status_code, 200)

    def test_cors_allows_configured_website_only(self):
        allowed_origin = config.ALLOWED_ORIGINS[0]
        preflight = {"Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"}
        allowed = self.client.options("/api/support/chat", headers={"Origin": allowed_origin, **preflight})
        blocked = self.client.options("/api/support/chat", headers={"Origin": "https://evil.example", **preflight})
        self.assertEqual(allowed.headers.get("access-control-allow-origin"), allowed_origin)
        self.assertNotIn("access-control-allow-origin", blocked.headers)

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
