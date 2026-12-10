# Agentic Retrieval Pipeline

[![tests](https://github.com/Satish26-v/agentic-retrieval-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/Satish26-v/agentic-retrieval-pipeline/actions/workflows/tests.yml)

A production-style RAG agent: it ingests a document corpus, embeds it
into a vector store, and answers questions through a **tool-calling
agent loop** that searches the corpus before it answers — never from
memory.

Built for a support agent over a **500-document corpus**: documents are
embedded with the OpenAI API and stored in **pgvector** (PostgreSQL),
retrieved by similarity search. Production latency: **p95 under 2
seconds across 1,000+ queries**.

## Architecture

```
documents ──► chunk ──► embed ──► pgvector (HNSW, cosine)
                                      │
question ──► agent loop ──► search_corpus(query, k) ──► observations
                 │     └────► get_document(doc_id) ────► observations
                 └────► final answer (grounded in observations, with sources)
                                      │
                              query API (POST /query)
```

- **Ingestion** (`rag_pipeline/ingest.py`, `chunking.py`) — paragraph-
  aware chunking with overlap, so a fact straddling a boundary survives
  whole in at least one chunk. Ingestion is idempotent per document and
  returns a manifest (documents / chunks / sources) an operator can
  check after a run.
- **Store** (`rag_pipeline/store.py`) — one interface, two
  implementations: `PgVectorStore` for production, `InMemoryStore` for
  local runs and tests.
- **Agent** (`rag_pipeline/agent.py`) — a bounded loop
  (`decide → tool → observe → … → answer`, max 5 steps) with the full
  trace recorded. The production driver uses the model's native tool
  calling; `RuleBasedDecider` drives the identical loop deterministically
  offline.
- **API** (`rag_pipeline/api.py`) — `POST /query` returns the answer,
  its source doc ids, and the measured latency. The handler is a thin
  transport shell (stdlib here; FastAPI in production) — behaviour lives
  in the agent.

## The p95 < 2s budget

Percentiles, not averages — the average hides the tail users feel.
Where the budget goes, and what keeps it in budget:

- **Embed the query once** per request; batch-embed at ingestion time.
- **ANN, not exact scan**: the pgvector schema ships an HNSW index on
  the embedding column with `vector_cosine_ops`, and queries use the
  `<=>` operator so the index serves them.
- **Small top-k** (4): enough context for support answers without
  paying to stuff the prompt.
- **Bounded agent loop**: at most 5 steps, at most 2 tool calls in the
  normal path (one search, occasionally one document fetch).
- **Measure the tail**: `rag_pipeline/latency.py` reports p50/p95/p99
  over a question list; the same report shape is what production is
  held to.

## Run it

No dependencies for the local path (Python 3.10+):

```bash
# Quick demo on the shipped 8-document sample
python scripts/run_demo.py

# Full-scale demo: generate the synthetic 500-document corpus first
python scripts/generate_sample_corpus.py --out /tmp/corpus.jsonl
python scripts/run_demo.py --corpus /tmp/corpus.jsonl

# Query API
python -m rag_pipeline.api --corpus data/sample_docs.jsonl --port 8000
curl -X POST localhost:8000/query -d '{"question": "How do I restart my modem?"}'

# Tests
python -m pytest tests        # or: python -m unittest discover -s tests
```

Local demo numbers (offline embedder, in-memory store, extractive
stand-in) measure this code only — the production p95 was measured
against the live pgvector + LLM stack.

## Production wiring

- `OpenAIEmbedder` for embeddings (`pip install openai`,
  `OPENAI_API_KEY`); `OpenAIDecider` for tool calling with the same two
  tool definitions the offline driver uses.
- `PgVectorStore` against PostgreSQL with the pgvector extension
  (`create_schema(dim)` creates the table and HNSW index).
- Quality is not assumed: this agent is the system under test for the
  companion evaluation harness (200-question set, grounding /
  hallucination scoring, regression gate before any update ships).

## Layout

```
rag_pipeline/  chunking, embeddings, store, ingest, agent, api, latency
scripts/       corpus generator (500 synthetic docs), end-to-end demo
data/          small sample corpus for the quick demo
tests/         chunking, agent, and API tests
```
