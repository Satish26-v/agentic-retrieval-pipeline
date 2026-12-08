import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_pipeline.agent import RetrievalAgent, RuleBasedDecider
from rag_pipeline.embeddings import HashingEmbedder
from rag_pipeline.ingest import ingest, load_documents
from rag_pipeline.store import InMemoryStore

DATA = Path(__file__).parent.parent / "data"


class TestAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.embedder = HashingEmbedder()
        cls.store = InMemoryStore()
        cls.manifest = ingest(load_documents(DATA / "sample_docs.jsonl"), cls.store, cls.embedder)
        cls.agent = RetrievalAgent(cls.store, cls.embedder, RuleBasedDecider())

    def test_ingest_manifest(self):
        self.assertEqual(self.manifest.documents, 8)
        self.assertGreaterEqual(self.manifest.chunks, 8)
        self.assertEqual(len(self.store), self.manifest.chunks)

    def test_agent_searches_before_answering(self):
        result = self.agent.run("How do I restart my modem?")
        self.assertGreaterEqual(result.tool_calls, 1)
        self.assertIn("unplug the power cable", result.answer.lower())
        self.assertIn("doc-modem-restart", result.sources)
        self.assertTrue(any(step.get("tool") == "search_corpus" for step in result.trace))

    def test_agent_answers_firmware_question(self):
        result = self.agent.run("When does the modem install firmware updates?")
        self.assertIn("2 AM and 4 AM", result.answer)

    def test_get_document_tool(self):
        chunks = self.store.get_document_chunks("doc-outage")
        self.assertTrue(chunks)
        self.assertIn("outage map", chunks[0].text)


if __name__ == "__main__":
    unittest.main()
