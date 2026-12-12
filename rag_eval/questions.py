"""Labelled evaluation questions."""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    relevant_chunks: tuple[str, ...]
    checks: tuple[dict, ...]
    answerable: bool
    tags: tuple[str, ...]


def load_questions(path: str | Path, valid_chunk_ids: Collection[str]) -> list[Question]:
    """Read a JSONL file of questions; reject labels that point to unknown chunks."""
    valid = set(valid_chunk_ids)
    questions: list[Question] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["answerable"] and not row["relevant_chunks"]:
            raise ValueError(f"question {row['id']}: answerable but has no relevant chunk")
        for chunk_id in row["relevant_chunks"]:
            if chunk_id not in valid:
                raise ValueError(f"question {row['id']}: unknown chunk id {chunk_id!r}")
        questions.append(
            Question(
                id=row["id"],
                question=row["question"],
                relevant_chunks=tuple(row["relevant_chunks"]),
                checks=tuple(row["checks"]),
                answerable=bool(row["answerable"]),
                tags=tuple(row["tags"]),
            )
        )
    return questions
