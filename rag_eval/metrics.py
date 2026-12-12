"""Retrieval metrics: pure functions over ranked chunk ids."""

from __future__ import annotations

from collections.abc import Collection, Sequence

from rag_eval.questions import Question


def hit_at_k(ranked: Sequence[str], relevant: Collection[str], k: int) -> float:
    """1.0 if any relevant id is among the first k results, else 0.0."""
    if not relevant:
        return 0.0
    return 1.0 if any(chunk_id in relevant for chunk_id in ranked[:k]) else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Collection[str]) -> float:
    """1 / rank of the first relevant result; 0.0 if none is retrieved."""
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def _summarize(rows: list[tuple[Question, list[str]]], ks: Sequence[int]) -> dict:
    n = len(rows)
    out: dict = {"n": n}
    for k in ks:
        out[f"hit@{k}"] = sum(hit_at_k(r, q.relevant_chunks, k) for q, r in rows) / n if n else 0.0
    out["mrr"] = sum(reciprocal_rank(r, q.relevant_chunks) for q, r in rows) / n if n else 0.0
    return out


def aggregate(per_question: list[tuple[Question, list[str]]], ks: Sequence[int] = (1, 3, 5)) -> dict:
    """Average hit@k and MRR over answerable questions, overall and per tag."""
    rows = [(q, ranked) for q, ranked in per_question if q.answerable]
    result = _summarize(rows, ks)
    tags = sorted({tag for q, _ in rows for tag in q.tags})
    result["by_tag"] = {
        tag: _summarize([(q, r) for q, r in rows if tag in q.tags], ks) for tag in tags
    }
    return result
