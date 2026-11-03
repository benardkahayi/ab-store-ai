import unittest

from app.rag.splitter import split_documents


class SplitDocumentsTests(unittest.TestCase):
    def test_splits_content_and_preserves_source_metadata(self):
        source = {
            "content": "AB Store offers air and sea shipping. " * 20,
            "metadata": {
                "source": "knowledge_base/shipping.md",
                "filename": "shipping.md",
                "category": "shipping",
            },
        }

        chunks = split_documents([source], chunk_size=64, chunk_overlap=8)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk["content"]) <= 64 for chunk in chunks))
        self.assertTrue(all(chunk["metadata"] == source["metadata"] for chunk in chunks))


if __name__ == "__main__":
    unittest.main()