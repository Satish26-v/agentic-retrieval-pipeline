"""Embedding providers — one interface, two implementations.

* ``OpenAIEmbedder`` — production. The corpus is embedded with the
  OpenAI API. Requires the ``openai`` package and ``OPENAI_API_KEY``.
* ``HashingEmbedder`` — deterministic offline stand-in for local runs
  and tests. Not a semantic model; it exists so the pipeline runs with
  no keys and no network.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, Sequence

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Embedder(Protocol):
    def embed(self, text: str) -> list[float]: ...

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]: ...


class HashingEmbedder:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for tok in tokenize(text):
            digest = hashlib.md5(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            vec[idx] += 1.0 if digest[4] % 2 == 0 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small") -> None:
        try:
            import openai  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on env
            raise RuntimeError(
                "OpenAIEmbedder needs the 'openai' package: pip install openai"
            ) from exc
        import os

        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is not set")
        self._client = openai.OpenAI()
        self.model = model

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        # The API accepts batches; chunk to stay within request limits.
        out: list[list[float]] = []
        batch = 256
        for i in range(0, len(texts), batch):
            resp = self._client.embeddings.create(
                model=self.model, input=list(texts[i : i + batch])
            )
            out.extend(item.embedding for item in resp.data)
        return out
