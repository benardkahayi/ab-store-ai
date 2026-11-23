import tempfile
import unittest

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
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

        def fake_chat_model(prompt_value):
            received_prompts.append(prompt_value.to_messages())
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


if __name__ == "__main__":
    unittest.main()