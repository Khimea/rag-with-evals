"""Embedding-based retrieval. Vectors are cached on disk so repeated runs cost nothing."""

from __future__ import annotations

import hashlib
import json
import math
import re
import zlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from rag_eval.chunker import Chunk
from rag_eval.retrievers import Hit, tokenize


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class FakeEmbedder:
    """Deterministic bag-of-words hashing into a few dimensions. For tests and offline demos."""

    name = "fake-embedder"

    def __init__(self, dims: int = 64):
        self._dims = dims

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = []
        for text in texts:
            vector = [0.0] * self._dims
            for token in tokenize(text):
                vector[zlib.crc32(token.encode("utf-8")) % self._dims] += 1.0
            vectors.append(vector)
        return vectors


class OpenAIEmbedder:
    """Needs `pip install .[openai]` and OPENAI_API_KEY; pass `client` to inject a fake in tests."""

    def __init__(self, model: str, client=None, batch_size: int = 96):
        self.name = f"openai:{model}"
        self._model = model
        self._batch_size = batch_size
        if client is None:
            from openai import OpenAI  # lazy import

            client = OpenAI()
        self._client = client

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = list(texts[start : start + self._batch_size])
            response = self._client.embeddings.create(model=self._model, input=batch)
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
        return vectors


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class EmbeddingRetriever:
    """Cosine similarity between the query vector and each chunk vector."""

    def __init__(self, chunks: Sequence[Chunk], embedder: Embedder, cache_dir: str | Path | None = None):
        self.name = f"embeddings:{embedder.name}"
        self._embedder = embedder
        self._cache: dict[str, list[float]] = {}
        self._cache_path: Path | None = None
        if cache_dir is not None:
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", embedder.name)
            self._cache_path = Path(cache_dir) / f"{safe_name}.json"
            if self._cache_path.exists():
                self._cache = json.loads(self._cache_path.read_text(encoding="utf-8"))
        self._ids = [c.id for c in chunks]
        self._vectors = self._vectors_for([c.text for c in chunks])

    def _vectors_for(self, texts: Sequence[str]) -> list[list[float]]:
        keys = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
        missing = {k: t for k, t in zip(keys, texts) if k not in self._cache}
        if missing:
            for key, vector in zip(missing, self._embedder.embed(list(missing.values()))):
                self._cache[key] = vector
            if self._cache_path is not None:
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                self._cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        return [self._cache[k] for k in keys]

    def search(self, query: str, k: int) -> list[Hit]:
        if not query.strip() or k <= 0:
            return []
        (vector,) = self._vectors_for([query])
        if not any(vector):
            return []
        hits = [Hit(chunk_id, _cosine(vector, v)) for chunk_id, v in zip(self._ids, self._vectors)]
        hits.sort(key=lambda h: (-h.score, h.chunk_id))
        return hits[:k]
