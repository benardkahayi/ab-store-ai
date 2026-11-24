import tempfile
import unittest
from pathlib import Path

from scripts.prepare_index import FINGERPRINT_FILE, knowledge_base_fingerprint, needs_rebuild


class PrepareIndexTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name)
        self.kb = root / "kb"
        self.store = root / "store"
        (self.kb / "01").mkdir(parents=True)
        (self.kb / "01" / "a.md").write_bytes(b"# A\r\nAir USD 13 per kg\r\n")
        self.store.mkdir()

    def build(self):
        (self.store / "chroma.sqlite3").write_bytes(b"")
        (self.store / FINGERPRINT_FILE).write_text(knowledge_base_fingerprint(self.kb))

    def test_rebuilds_when_no_index(self):
        self.assertTrue(needs_rebuild(self.store, knowledge_base_fingerprint(self.kb)))

    def test_skips_when_unchanged(self):
        self.build()
        self.assertFalse(needs_rebuild(self.store, knowledge_base_fingerprint(self.kb)))

    def test_rebuilds_when_a_file_changes_or_is_added(self):
        self.build()
        (self.kb / "01" / "a.md").write_bytes(b"# A\r\nAir USD 15 per kg\r\n")
        self.assertTrue(needs_rebuild(self.store, knowledge_base_fingerprint(self.kb)))
        self.build()
        (self.kb / "01" / "b.md").write_text("# B\n")
        self.assertTrue(needs_rebuild(self.store, knowledge_base_fingerprint(self.kb)))

    def test_line_endings_do_not_change_fingerprint(self):
        before = knowledge_base_fingerprint(self.kb)
        (self.kb / "01" / "a.md").write_bytes(b"# A\nAir USD 13 per kg\n")
        self.assertEqual(before, knowledge_base_fingerprint(self.kb))


if __name__ == "__main__":
    unittest.main()
