"""Vector stores.

Production: **pgvector** on PostgreSQL — one table of chunks with an
HNSW index, cosine similarity search. The p95 budget depends on that
index: an exact scan over the corpus is fine at hundreds of documents
and the wrong default as the corpus grows, so the ANN index is part of
the schema, not an afterthought.

``InMemoryStore`` mirrors the same interface for local runs and tests.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from .chunking import Chunk
from .embeddings import Embedder


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float


class VectorStore(ABC):
    @abstractmethod
    def add_chunks(self, chunks: list[Chunk], embedder: Embedder) -> None: ...

    @abstractmethod
    def search(self, query: str, embedder: Embedder, k: int = 4) -> list[SearchResult]: ...

    @abstractmethod
    def get_document_chunks(self, doc_id: str) -> list[Chunk]: ...

    @abstractmethod
    def __len__(self) -> int: ...


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class InMemoryStore(VectorStore):
    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []

    def add_chunks(self, chunks: list[Chunk], embedder: Embedder) -> None:
        vectors = embedder.embed_many([f"{c.title}\n{c.text}" for c in chunks])
        self._chunks.extend(chunks)
        self._vectors.extend(vectors)

    def search(self, query: str, embedder: Embedder, k: int = 4) -> list[SearchResult]:
        if not self._chunks:
            return []
        qv = embedder.embed(query)
        scored = [
            SearchResult(c, _cosine(qv, v)) for c, v in zip(self._chunks, self._vectors)
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:k]

    def get_document_chunks(self, doc_id: str) -> list[Chunk]:
        return [c for c in self._chunks if c.doc_id == doc_id]

    def __len__(self) -> int:
        return len(self._chunks)


class PgVectorStore(VectorStore):
    """pgvector-backed store (production). Requires psycopg.

    Schema (see ``create_schema``): chunks(id, doc_id, title, body,
    embedding) with an HNSW index on the embedding column using
    ``vector_cosine_ops``; queries use the ``<=>`` cosine-distance
    operator so the index serves them.
    """

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "PgVectorStore needs psycopg: pip install 'psycopg[binary]'"
            ) from exc
        import psycopg

        self._conn = psycopg.connect(dsn)

    def create_schema(self, dim: int) -> None:  # pragma: no cover - needs a DB
        with self._conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                "CREATE TABLE IF NOT EXISTS chunks ("
                "id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, title TEXT NOT NULL, "
                f"body TEXT NOT NULL, embedding vector({dim}))"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw "
                "ON chunks USING hnsw (embedding vector_cosine_ops)"
            )
            cur.execute(
                "CREATE INDEX IF NOT EXISTS chunks_doc_id ON chunks (doc_id)"
            )
        self._conn.commit()

    def add_chunks(self, chunks: list[Chunk], embedder: Embedder) -> None:  # pragma: no cover
        vectors = embedder.embed_many([f"{c.title}\n{c.text}" for c in chunks])
        with self._conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO chunks (id, doc_id, title, body, embedding) "
                "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (id) DO UPDATE SET "
                "title = EXCLUDED.title, body = EXCLUDED.body, "
                "embedding = EXCLUDED.embedding",
                [(c.id, c.doc_id, c.title, c.text, v) for c, v in zip(chunks, vectors)],
            )
        self._conn.commit()

    def search(self, query: str, embedder: Embedder, k: int = 4) -> list[SearchResult]:  # pragma: no cover
        qv = embedder.embed(query)
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, doc_id, title, body, 1 - (embedding <=> %s::vector) "
                "FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s",
                (qv, qv, k),
            )
            rows = cur.fetchall()
        return [
            SearchResult(Chunk(r[0], r[1], r[2], r[3]), float(r[4])) for r in rows
        ]

    def get_document_chunks(self, doc_id: str) -> list[Chunk]:  # pragma: no cover
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT id, doc_id, title, body FROM chunks WHERE doc_id = %s ORDER BY id",
                (doc_id,),
            )
            rows = cur.fetchall()
        return [Chunk(r[0], r[1], r[2], r[3]) for r in rows]

    def __len__(self) -> int:  # pragma: no cover
        with self._conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM chunks")
            return int(cur.fetchone()[0])
