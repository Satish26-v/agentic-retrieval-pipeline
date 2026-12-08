#!/usr/bin/env python3
"""End-to-end demo: generate the 500-doc corpus, ingest, ask, measure.

    python scripts/generate_sample_corpus.py --out /tmp/corpus.jsonl
    python scripts/run_demo.py --corpus /tmp/corpus.jsonl

With no --corpus it uses the small shipped sample (data/sample_docs.jsonl).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from rag_pipeline.agent import RetrievalAgent, RuleBasedDecider
from rag_pipeline.embeddings import HashingEmbedder
from rag_pipeline.ingest import ingest, load_documents
from rag_pipeline.latency import measure
from rag_pipeline.store import InMemoryStore

QUESTIONS = [
    "How do I restart my modem?",
    "What signal strength causes buffering?",
    "How do I change my Wi-Fi password?",
    "When does the modem install firmware updates?",
    "My device will not power on. What happens next?",
    "How do I do a factory reset?",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus", default=str(Path(__file__).parent.parent / "data" / "sample_docs.jsonl")
    )
    args = parser.parse_args()

    embedder = HashingEmbedder()
    store = InMemoryStore()
    manifest = ingest(load_documents(args.corpus), store, embedder)
    print(f"ingested: {manifest.documents} documents -> {manifest.chunks} chunks\n")

    agent = RetrievalAgent(store, embedder, RuleBasedDecider())
    for question in QUESTIONS:
        result = agent.run(question)
        print(f"Q: {question}")
        print(f"A: {result.answer}")
        print(f"   sources: {', '.join(dict.fromkeys(result.sources)) or 'none'}\n")

    report = measure(agent, QUESTIONS * 5)
    print(f"latency over {report.queries} local runs: {report.to_dict()}")


if __name__ == "__main__":
    main()
