import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda

from app import config
from app.rag.pipeline import MAX_TOOL_ROUNDS, create_rag_chain
from app.tools.chat_tools import air_shipping_cost, cargo_volume_cbm, sea_shipping_cost, usd_to_tzs


class ScriptedToolModel:
    """Stands in for ChatOpenAI: returns scripted replies and records each call."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.bound_tools = None

    def bind_tools(self, tools):
        self.bound_tools = [tool.name for tool in tools]
        return self

    def invoke(self, messages):
        self.calls.append(list(messages))
        return self.replies.pop(0)


def fake_retriever():
    documents = [Document(page_content="Air shipping costs USD 13 per kilogram.", metadata={"filename": "shipping_rates.md"})]
    return RunnableLambda(lambda question: documents)


class ShippingToolTests(unittest.TestCase):
    def test_tools_use_confirmed_rates(self):
        self.assertEqual(air_shipping_cost.invoke({"actual_weight_kg": 10})["estimated_cost_usd"], "130.00")
        self.assertEqual(sea_shipping_cost.invoke({"volume_cbm": 0.4})["estimated_cost_usd"], "196.00")
        self.assertEqual(
            cargo_volume_cbm.invoke({"length_cm": 100, "width_cm": 50, "height_cm": 40, "quantity": 2})["volume_cbm"],
            "0.4",
        )

    def test_usd_to_tzs_uses_configured_rate(self):
        with patch.object(config, "EXCHANGE_RATE_TZS_PER_USD", 2700.0):
            result = usd_to_tzs.invoke({"amount_usd": 130})
        self.assertEqual(result["estimated_tzs"], "351,000")
        self.assertEqual(result["rate"], "1 USD = 2,700 TZS")
        self.assertIn("error", usd_to_tzs.invoke({"amount_usd": -5}))

    def test_tools_return_errors_instead_of_raising(self):
        self.assertIn("error", air_shipping_cost.invoke({"actual_weight_kg": 0}))
        self.assertIn("error", cargo_volume_cbm.invoke({"length_cm": -1, "width_cm": 5, "height_cm": 5}))


class ToolCallingPipelineTests(unittest.TestCase):
    def test_model_calls_air_tool_and_answers_with_its_result(self):
        model = ScriptedToolModel([
            AIMessage(content="", tool_calls=[{"name": "air_shipping_cost", "args": {"actual_weight_kg": 10}, "id": "call-1"}]),
            AIMessage(content="Air shipping for 10 kg is about USD 130.00 [shipping_rates.md]."),
        ])
        chain = create_rag_chain(fake_retriever(), chat_model=model)

        answer = chain.invoke({"question": "How much to ship 10 kg by air?", "language": "en"})

        self.assertIn("130.00", answer)
        self.assertEqual(model.bound_tools, ["air_shipping_cost", "sea_shipping_cost", "cargo_volume_cbm", "usd_to_tzs"])
        tool_result = model.calls[1][-1]
        self.assertIsInstance(tool_result, ToolMessage)
        self.assertEqual(tool_result.tool_call_id, "call-1")
        self.assertIn("130.00", tool_result.content)

    def test_unknown_tool_is_reported_back_to_model(self):
        model = ScriptedToolModel([
            AIMessage(content="", tool_calls=[{"name": "make_refund", "args": {}, "id": "call-x"}]),
            AIMessage(content="I cannot do that."),
        ])
        create_rag_chain(fake_retriever(), chat_model=model).invoke({"question": "Refund me", "language": "en"})

        self.assertIn("Unknown tool", model.calls[1][-1].content)

    def test_tool_loop_stops_after_limit(self):
        endless_call = AIMessage(content="", tool_calls=[{"name": "air_shipping_cost", "args": {"actual_weight_kg": 1}, "id": "c"}])
        model = ScriptedToolModel([endless_call] * MAX_TOOL_ROUNDS + [AIMessage(content="Final answer.")])

        answer = create_rag_chain(fake_retriever(), chat_model=model).invoke({"question": "Hi", "language": "en"})

        self.assertEqual(answer, "Final answer.")
        self.assertEqual(len(model.calls), MAX_TOOL_ROUNDS + 1)


if __name__ == "__main__":
    unittest.main()
