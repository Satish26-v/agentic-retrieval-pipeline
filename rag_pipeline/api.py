"""Query API: a small JSON HTTP service over the agent.

    POST /query   {"question": "..."}  ->
                  {"answer": ..., "sources": [...], "latency_ms": ...}
    GET  /health  -> {"status": "ok", "chunks": N}

Implemented on the stdlib HTTP server so the repo runs anywhere; the
handler is deliberately thin — all behaviour lives in the agent — so
putting it behind a framework (the production service uses FastAPI) is
a transport change, not a logic change.

Run:  python -m rag_pipeline.api --corpus data/sample_docs.jsonl --port 8000
"""

from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .agent import RetrievalAgent, RuleBasedDecider
from .embeddings import HashingEmbedder
from .ingest import ingest, load_documents
from .store import InMemoryStore, VectorStore


def build_agent(corpus_path: str) -> tuple[RetrievalAgent, VectorStore]:
    embedder = HashingEmbedder()
    store = InMemoryStore()
    manifest = ingest(load_documents(corpus_path), store, embedder)
    agent = RetrievalAgent(store, embedder, RuleBasedDecider())
    print(f"ingested {manifest.documents} documents / {manifest.chunks} chunks")
    return agent, store


def make_handler(agent: RetrievalAgent, store: VectorStore):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "chunks": len(store)})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            if self.path != "/query":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                payload = json.loads(self.rfile.read(length) or b"{}")
                question = str(payload["question"]).strip()
                if not question:
                    raise ValueError("empty question")
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": f"bad request: {exc}"})
                return
            started = time.perf_counter()
            result = agent.run(question)
            latency_ms = (time.perf_counter() - started) * 1000
            self._send_json(
                200,
                {
                    "answer": result.answer,
                    "sources": result.sources,
                    "tool_calls": result.tool_calls,
                    "latency_ms": round(latency_ms, 2),
                },
            )

        def log_message(self, *args) -> None:  # keep test output clean
            pass

    return Handler


def serve(corpus_path: str, port: int = 8000) -> None:  # pragma: no cover - manual run
    agent, store = build_agent(corpus_path)
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(agent, store))
    print(f"listening on http://127.0.0.1:{port}")
    server.serve_forever()


def main() -> None:  # pragma: no cover - manual run
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/sample_docs.jsonl")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    serve(args.corpus, args.port)


if __name__ == "__main__":  # pragma: no cover
    main()
