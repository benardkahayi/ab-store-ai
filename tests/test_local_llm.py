"""Local fine-tuned model backend (LLM_BACKEND=local): client, chain and switch.

No network or GPU: the model service is replaced by httpx.MockTransport and
the retriever by a fixed list of documents.
"""

import json
import os
import unittest
from unittest import mock

import httpx
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.rag.local_llm import LocalAssistantClient, LocalLLMError, to_turns
from app.rag.memory import create_conversation_chain
from app.rag.pipeline import create_local_rag_chain

DOCS = [
    Document(page_content="## 1. Air Shipping\nRate: USD 13 per kilogram.",
             metadata={"filename": "shipping_rates.md", "section": "1. Air Shipping"}),
    Document(page_content="## Tanzania Collection\nCustomers collect at the AB Store point.",
             metadata={"filename": "services.md", "section": "Tanzania Collection"}),
]


def fake_service(answer="Air shipping is USD 13 per kilogram.", guard=None, status=200, seen=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        if status != 200:
            return httpx.Response(status, json={"detail": "generation failed"})
        return httpx.Response(200, json={"answer": answer, "guard": guard, "model": "m", "adapter": "a", "seconds": 0.1})
    return httpx.MockTransport(handler)


class LocalClientTests(unittest.TestCase):
    def test_sends_question_language_history_and_documents(self):
        seen = []
        client = LocalAssistantClient(transport=fake_service(seen=seen))
        result = client.reply("How much is air?", "en", [HumanMessage("Hi"), AIMessage("Hello!")], DOCS)
        self.assertEqual(result["answer"], "Air shipping is USD 13 per kilogram.")
        sent = seen[0]
        self.assertEqual(sent["language"], "en")
        self.assertEqual(sent["history"], [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}])
        self.assertEqual(sent["documents"][0], {"filename": "shipping_rates.md", "section": "1. Air Shipping",
                                                "content": DOCS[0].page_content})

    def test_service_error_raises(self):
        client = LocalAssistantClient(transport=fake_service(status=503))
        with self.assertRaises(LocalLLMError):
            client.reply("Hi", "en", [], DOCS)

    def test_to_turns_skips_empty_and_unknown(self):
        self.assertEqual(to_turns([HumanMessage("a"), AIMessage(" "), AIMessage("b")]),
                         [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])


class LocalChainTests(unittest.TestCase):
    def setUp(self):
        self.seen = []
        self.client = LocalAssistantClient(transport=fake_service(seen=self.seen))
        self.retriever = RunnableLambda(lambda query: DOCS)
        # Follow-up rewriting is an LLM call; a fixed rewrite keeps the test offline.
        self.rewrite = RunnableLambda(lambda _: "How much does air shipping cost?")

    def test_returns_answer_sources_and_search_query(self):
        chain = create_local_rag_chain(self.retriever, self.client, rewrite_model=self.rewrite)
        result = chain.invoke({"question": "How much is air?", "language": "en", "chat_history": []})
        self.assertEqual(result["answer"], "Air shipping is USD 13 per kilogram.")
        self.assertEqual(result["sources"], ["shipping_rates.md", "services.md"])
        self.assertEqual(result["search_query"], "How much is air?")  # no history -> no rewrite

    def test_with_memory_sends_history_and_rewrites_follow_up(self):
        chain = create_conversation_chain(create_local_rag_chain(self.retriever, self.client, rewrite_model=self.rewrite))
        config = {"configurable": {"session_id": "s1"}}
        chain.invoke({"question": "Habari, bei ya ndege?", "language": "sw"}, config=config)
        chain.invoke({"question": "Na kwa meli je?", "language": "sw"}, config=config)
        second = self.seen[1]
        self.assertEqual(second["language"], "sw")
        self.assertEqual([t["role"] for t in second["history"]], ["user", "assistant"])
        self.assertEqual(second["question"], "Na kwa meli je?")

    def test_guarded_answer_is_returned(self):
        client = LocalAssistantClient(transport=fake_service(answer="Please ask the AB Store team.",
                                                             guard={"reason": "ungrounded_numbers", "ungrounded": ["6500"]}))
        chain = create_local_rag_chain(self.retriever, client, rewrite_model=self.rewrite)
        with self.assertLogs("ab_store.pipeline", level="WARNING"):
            result = chain.invoke({"question": "Total for 500 kg?", "language": "en", "chat_history": []})
        self.assertEqual(result["answer"], "Please ask the AB Store team.")


class BackendSwitchTests(unittest.TestCase):
    def test_backend_selection(self):
        from app import main

        with mock.patch.object(main, "get_retriever", return_value=RunnableLambda(lambda q: DOCS)), \
             mock.patch.object(main, "create_local_rag_chain", return_value="LOCAL") as local, \
             mock.patch.object(main, "create_rag_chain", return_value="EURI") as euri:
            with mock.patch.dict(os.environ, {"LLM_BACKEND": "local"}):
                self.assertEqual(main.create_answer_chain(), "LOCAL")
            with mock.patch.dict(os.environ, {"LLM_BACKEND": "euri"}):
                self.assertEqual(main.create_answer_chain(), "EURI")
            with mock.patch.dict(os.environ, {"LLM_BACKEND": "gpt"}), self.assertRaises(ValueError):
                main.create_answer_chain()
            local.assert_called_once()
            euri.assert_called_once()


if __name__ == "__main__":
    unittest.main()
