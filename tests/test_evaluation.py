import tempfile
import unittest

from langchain_core.embeddings import Embeddings

from app.rag.evaluation import RetrievalCase, evaluate_retrieval
from app.rag.retriever import create_retriever
from app.rag.vector_store import index_documents


class EnglishKiswahiliEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        normalized = text.casefold()
        return [
            float("air" in normalized or "anga" in normalized),
            float("sea" in normalized or "bahari" in normalized),
        ]


class RetrievalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        documents = [
            {
                "content": "Air shipping is USD 13 per kilogram. Usafirishaji wa anga ni dola 13 kwa kilo.",
                "metadata": {"filename": "shipping_rates.md", "category": "shipping"},
            },
            {
                "content": "Sea shipping is USD 490 per CBM. Usafirishaji wa baharini ni dola 490 kwa CBM.",
                "metadata": {"filename": "shipping_rates.md", "category": "shipping"},
            },
        ]
        vector_store = index_documents(
            documents,
            persist_directory=self.temporary_directory.name,
            collection_name="evaluation_test",
            embedding_function=EnglishKiswahiliEmbeddings(),
        )
        self.retriever = create_retriever(vector_store, top_k=1)

    def tearDown(self):
        self.temporary_directory.cleanup()

    def test_evaluates_english_and_kiswahili_retrieval(self):
        cases: list[RetrievalCase] = [
            {
                "question": "What is the air shipping rate?",
                "expected_source": "shipping_rates.md",
                "expected_terms": ["USD 13", "per kilogram"],
            },
            {
                "question": "Bei ya usafirishaji wa baharini ni kiasi gani?",
                "expected_source": "shipping_rates.md",
                "expected_terms": ["USD 490", "per CBM"],
            },
        ]

        report = evaluate_retrieval(self.retriever, cases)

        self.assertEqual(report["total"], 2)
        self.assertEqual(report["passed"], 2)
        self.assertEqual(report["pass_rate"], 1.0)
        self.assertEqual(report["source_hit_rate"], 1.0)
        self.assertTrue(all(result["passed"] for result in report["results"]))

    def test_reports_missing_facts_as_failed_case(self):
        case: RetrievalCase = {
            "question": "What is the air shipping rate?",
            "expected_source": "shipping_rates.md",
            "expected_terms": ["USD 999"],
        }

        report = evaluate_retrieval(self.retriever, [case])

        self.assertEqual(report["source_hit_rate"], 1.0)
        self.assertEqual(report["content_hit_rate"], 0.0)
        self.assertEqual(report["pass_rate"], 0.0)
        self.assertEqual(report["results"][0]["missing_terms"], ["USD 999"])

    def test_rejects_empty_evaluation_set(self):
        with self.assertRaisesRegex(ValueError, "At least one evaluation case"):
            evaluate_retrieval(self.retriever, [])


if __name__ == "__main__":
    unittest.main()