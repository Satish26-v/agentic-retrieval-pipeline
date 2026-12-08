"""Corpus ingestion: load -> chunk -> embed -> store.

Ingestion is idempotent at the document level: re-running it over the
same corpus replaces chunks for documents already present (chunk ids are
derived from document ids). The production corpus is 500 documents; the
manifest returned here (documents, chunks, per-source counts) is what an
operator checks after a run.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Document, chunk_document
from .embeddings import Embedder
from .store import VectorStore


@dataclass
class IngestManifest:
    documents: int = 0
    chunks: int = 0
    sources: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "documents": self.documents,
            "chunks": self.chunks,
            "sources": self.sources,
        }


def load_documents(path: str | Path) -> list[Document]:
    """Load documents from a JSONL file or a directory of .txt/.md/.jsonl."""
    path = Path(path)
    docs: list[Document] = []
    if path.is_dir():
        for file in sorted(path.iterdir()):
            if file.suffix == ".jsonl":
                docs.extend(load_documents(file))
            elif file.suffix in {".txt", ".md"}:
                docs.append(
                    Document(
                        id=file.stem,
                        title=file.stem.replace("-", " ").title(),
                        text=file.read_text(encoding="utf-8"),
                        source=str(file),
                    )
                )
        return docs
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            try:
                docs.append(
                    Document(
                        id=raw["id"],
                        title=raw["title"],
                        text=raw["text"],
                        source=raw.get("source", str(path)),
                    )
                )
            except KeyError as exc:
                raise ValueError(f"{path}:{lineno}: document missing {exc}") from exc
    return docs


def ingest(
    documents: list[Document],
    store: VectorStore,
    embedder: Embedder,
    max_chars: int = 900,
    overlap: int = 120,
) -> IngestManifest:
    manifest = IngestManifest()
    all_chunks = []
    for doc in documents:
        chunks = chunk_document(doc, max_chars=max_chars, overlap=overlap)
        all_chunks.extend(chunks)
        manifest.documents += 1
        manifest.chunks += len(chunks)
        key = doc.source or "unknown"
        manifest.sources[key] = manifest.sources.get(key, 0) + 1
    if all_chunks:
        store.add_chunks(all_chunks, embedder)
    return manifest
