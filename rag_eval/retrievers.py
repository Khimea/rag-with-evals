"""Retrievers: given a question, rank corpus chunks. BM25 in pure Python is the default."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from rag_eval.chunker import Chunk

# Stopwords are stored accent-folded, because tokenize() folds before filtering.
_STOPWORDS = frozenset(
    """
    a al ante con contra cual cuales cuando cuanto cuantos de del desde donde el ella ellos en entre
    era es esta estan este esto estos fue ha hay la las le les lo los me mi mis muy ni no nos o para
    pero por porque que se ser si sin sobre son su sus te tu tus un una uno unos unas y ya como
    the an of to in and or is are for on with by at as it this that be was were from how what
    which who when where do does
    """.split()
)

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase, fold accents, split on non-alphanumerics and drop stopwords."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return [t for t in _NON_ALNUM.split(folded) if t and t not in _STOPWORDS]


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[Hit]: ...


class BM25Retriever:
    """Okapi BM25 over chunk text. Zero-score chunks are never returned."""

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75):
        self._k1 = k1
        self._b = b
        self._ids = [c.id for c in chunks]
        self._tf = [Counter(tokenize(c.text)) for c in chunks]
        self._len = [sum(tf.values()) for tf in self._tf]
        n = len(chunks)
        self._avg_len = (sum(self._len) / n) if n else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k: int) -> list[Hit]:
        terms = [t for t in dict.fromkeys(tokenize(query)) if t in self._idf]
        if not terms or k <= 0:
            return []
        scored: list[Hit] = []
        for chunk_id, tf, length in zip(self._ids, self._tf, self._len):
            norm = 1 - self._b + self._b * (length / self._avg_len if self._avg_len else 0.0)
            score = 0.0
            for term in terms:
                freq = tf.get(term, 0)
                if freq:
                    score += self._idf[term] * freq * (self._k1 + 1) / (freq + self._k1 * norm)
            if score > 0:
                scored.append(Hit(chunk_id, score))
        scored.sort(key=lambda h: (-h.score, h.chunk_id))
        return scored[:k]
