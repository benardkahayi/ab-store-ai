import tempfile
import unittest

from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from app.rag.memory import create_conversation_chain
from app.rag.pipeline import create_rag_chain, create_rag_prompt_chain
from app.rag.retriever import create_retriever
from app.rag.vector_store import index_documents


class AirSeaEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        normalized = text.lower()
        return [float("air" in normalized), float("sea" in normalized)]


class RagPipelineTests(unittest.TestCase):
    def test_retrieves_source_and_builds_prompt_for_question(self):
        documents = [
            {
                "content": "Air shipping costs USD 13 per kilogram.",
                "metadata": {"filename": "shipping_rates.md", "category": "shipping"},
            },
            {
                "content": "Sea shipping costs USD 490 per CBM.",
                "metadata": {"filename": "shipping_rates.md", "category": "shipping"},
            },
        ]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            vector_store = index_documents(
                documents,
                persist_directory=directory,
                collection_name="rag_pipeline_test",
                embedding_function=AirSeaEmbeddings(),
            )
            chain = create_rag_prompt_chain(
                create_retriever(vector_store, top_k=1)
            )

            prompt_value = chain.invoke({"question": "What is the air shipping rate?"})
            messages = prompt_value.to_messages()

            self.assertIn("USD 13 per kilogram", messages[0].content)
            self.assertIn("[source: shipping_rates.md]", messages[0].content)
            reference_material = messages[0].content.split(
                "RETRIEVED REFERENCE MATERIAL:\n", 1
            )[1]
            self.assertNotIn("USD 490 per CBM", reference_material)
            self.assertIn("What is the air shipping rate?", messages[1].content)

    def test_generates_text_answer_from_injected_chat_model(self):
        documents = [
            {
                "content": "Air shipping costs USD 13 per kilogram.",
                "metadata": {"filename": "shipping_rates.md", "category": "shipping"},
            }
        ]
        received_prompts = []

        def fake_chat_model(prompt_value):
            received_prompts.append(prompt_value)
            return AIMessage(content="Air shipping is USD 13 per kilogram [shipping_rates.md].")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            vector_store = index_documents(
                documents,
                persist_directory=directory,
                collection_name="rag_generation_test",
                embedding_function=AirSeaEmbeddings(),
            )
            chain = create_rag_chain(
                create_retriever(vector_store, top_k=1),
                chat_model=RunnableLambda(fake_chat_model),
            )

            answer = chain.invoke({"question": "What is the air shipping rate?"})

        self.assertIn("USD 13", answer)
        self.assertEqual(len(received_prompts), 1)
        self.assertIn("[source: shipping_rates.md]", received_prompts[0].to_string())

    def test_conversation_memory_is_shared_only_within_session(self):
        documents = [
            {
                "content": "Air shipping costs USD 13 per kilogram.",
                "metadata": {"filename": "shipping_rates.md", "category": "shipping"},
            }
        ]
        received_prompts = []
        rewrite_prompts = []

        def fake_chat_model(prompt_value):
            messages = prompt_value.to_messages()
            if "standalone question" in messages[0].content:
                # Search-query rewrite call: echo the latest question unchanged.
                rewrite_prompts.append(messages)
                return AIMessage(content=messages[-1].content.split("\n", 1)[1])
            received_prompts.append(messages)
            return AIMessage(content="The air rate is USD 13 per kilogram.")

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            vector_store = index_documents(
                documents,
                persist_directory=directory,
                collection_name="rag_memory_test",
                embedding_function=AirSeaEmbeddings(),
            )
            rag_chain = create_rag_chain(
                create_retriever(vector_store, top_k=1),
                chat_model=RunnableLambda(fake_chat_model),
            )
            conversation_chain = create_conversation_chain(rag_chain)

            conversation_chain.invoke(
                {"question": "Call me Customer A."},
                config={"configurable": {"session_id": "session-a"}},
            )
            conversation_chain.invoke(
                {"question": "What name did I give you?"},
                config={"configurable": {"session_id": "session-a"}},
            )
            conversation_chain.invoke(
                {"question": "What name did I give you?"},
                config={"configurable": {"session_id": "session-b"}},
            )

        same_session_history = "\n".join(
            message.content for message in received_prompts[1]
        )
        other_session_history = "\n".join(
            message.content for message in received_prompts[2]
        )
        self.assertIn("Call me Customer A.", same_session_history)
        self.assertIn("The air rate is USD 13 per kilogram.", same_session_history)
        self.assertNotIn("Call me Customer A.", other_session_history)
        # The rewrite runs only for the follow-up in session A (the only turn with history).
        self.assertEqual(len(rewrite_prompts), 1)

    def test_follow_up_is_rewritten_for_retrieval_and_sources_are_returned(self):
        searched = []

        def fake_retriever(query):
            searched.append(query)
            return [
                Document(page_content="Sea shipping costs USD 490 per CBM.", metadata={"filename": "shipping_rates.md"}),
                Document(page_content="Sea transit is 35-40 days.", metadata={"filename": "shipping_rates.md"}),
            ]

        def fake_chat_model(prompt_value):
            messages = prompt_value.to_messages()
            if "standalone question" in messages[0].content:
                return AIMessage(content="How much does sea shipping cost?")
            return AIMessage(content="Sea shipping is USD 490 per CBM.")

        chain = create_rag_chain(
            RunnableLambda(fake_retriever),
            chat_model=RunnableLambda(fake_chat_model),
            return_sources=True,
        )
        history = [HumanMessage(content="How much is air shipping?"), AIMessage(content="USD 13 per kg.")]

        first = chain.invoke({"question": "How much is air shipping?", "chat_history": []})
        follow_up = chain.invoke({"question": "And by sea?", "chat_history": history})

        self.assertEqual(searched, ["How much is air shipping?", "How much does sea shipping cost?"])
        self.assertEqual(first["search_query"], "How much is air shipping?")
        self.assertEqual(follow_up["answer"], "Sea shipping is USD 490 per CBM.")
        self.assertEqual(follow_up["sources"], ["shipping_rates.md"])  # de-duplicated

    def test_failed_rewrite_falls_back_to_original_question(self):
        searched = []

        def fake_chat_model(prompt_value):
            if "standalone question" in prompt_value.to_messages()[0].content:
                raise RuntimeError("rewrite failed")
            return AIMessage(content="answer")

        chain = create_rag_chain(
            RunnableLambda(lambda query: searched.append(query) or []),
            chat_model=RunnableLambda(fake_chat_model),
        )
        chain.invoke({"question": "And by sea?", "chat_history": [HumanMessage(content="Hi")]})

        self.assertEqual(searched, ["And by sea?"])


if __name__ == "__main__":
    unittest.main()