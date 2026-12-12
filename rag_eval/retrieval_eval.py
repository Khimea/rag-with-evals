"""Run a retriever over the labelled questions and report hit@k and MRR."""

from __future__ import annotations

from collections.abc import Sequence

from rag_eval.metrics import aggregate
from rag_eval.questions import Question
from rag_eval.retrievers import Retriever


def evaluate_retrieval(
    retriever: Retriever, questions: Sequence[Question], ks: Sequence[int] = (1, 3, 5)
) -> dict:
    """Retrieve for each answerable question and aggregate; unanswerable ones are skipped."""
    top = max(ks)
    per_question = [
        (q, [hit.chunk_id for hit in retriever.search(q.question, top)])
        for q in questions
        if q.answerable
    ]
    result = aggregate(per_question, ks)
    result["retriever"] = retriever.name
    return result


def to_markdown(result: dict, ks: Sequence[int] = (1, 3, 5)) -> str:
    """A Markdown table with the overall row and one row per tag."""
    columns = [f"hit@{k}" for k in ks] + ["mrr"]
    lines = [
        f"Retriever: {result['retriever']}",
        "",
        "| scope | n | " + " | ".join(columns) + " |",
        "|---|---|" + "---|" * len(columns),
    ]

    def row(label: str, data: dict) -> str:
        return f"| {label} | {data['n']} | " + " | ".join(f"{data[c]:.3f}" for c in columns) + " |"

    lines.append(row("all", result))
    for tag, data in result["by_tag"].items():
        lines.append(row(tag, data))
    return "\n".join(lines)
