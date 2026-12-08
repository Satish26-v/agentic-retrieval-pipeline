import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_pipeline.chunking import Document, chunk_document, chunk_text


class TestChunking(unittest.TestCase):
    def test_short_text_single_chunk(self):
        self.assertEqual(chunk_text("Hello world."), ["Hello world."])

    def test_long_text_respects_budget(self):
        text = "\n\n".join(f"Paragraph {i} " + "x " * 200 for i in range(6))
        chunks = chunk_text(text, max_chars=500, overlap=50)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), 560)  # budget + paragraph seam slack

    def test_chunk_ids_are_stable(self):
        doc = Document(id="d1", title="T", text="One. Two. Three.")
        chunks = chunk_document(doc)
        self.assertEqual(chunks[0].id, "d1#0")
        self.assertEqual(chunks[0].doc_id, "d1")


if __name__ == "__main__":
    unittest.main()
