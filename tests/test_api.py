import json
import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_pipeline.api import build_agent, make_handler

DATA = Path(__file__).parent.parent / "data"


class TestApi(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        agent, store = build_agent(str(DATA / "sample_docs.jsonl"))
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(agent, store))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as resp:
            return resp.status, json.loads(resp.read())

    def _post(self, path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read())

    def test_health(self):
        status, body = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertGreater(body["chunks"], 0)

    def test_query(self):
        status, body = self._post("/query", {"question": "How do I restart my modem?"})
        self.assertEqual(status, 200)
        self.assertIn("unplug the power cable", body["answer"].lower())
        self.assertIn("doc-modem-restart", body["sources"])
        self.assertIn("latency_ms", body)

    def test_bad_query_rejected(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post("/query", {"question": "  "})
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main()
