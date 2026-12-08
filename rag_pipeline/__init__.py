"""rag_pipeline — a production-style retrieval agent.

Ingests a document corpus, embeds it into a vector store (pgvector in
production), and answers questions with a tool-calling agent that
searches the corpus before it answers. Ships with dependency-free local
stand-ins so the full loop runs offline.
"""

__all__ = ["chunking", "embeddings", "store", "ingest", "agent", "api"]
__version__ = "1.0.0"
