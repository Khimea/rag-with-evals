import json
from pathlib import Path

import pytest

from rag_eval.chunker import load_corpus
from rag_eval.questions import load_questions

ROOT = Path(__file__).resolve().parent.parent


def write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_load_questions_rejects_unknown_chunk_id(tmp_path):
    f = tmp_path / "q.jsonl"
    write_jsonl(
        f,
        [
            {
                "id": "q1",
                "question": "?",
                "relevant_chunks": ["x#y"],
                "checks": [],
                "answerable": True,
                "tags": [],
            }
        ],
    )
    with pytest.raises(ValueError, match="q1"):
        load_questions(f, {"a#b"})


def test_unanswerable_question_may_have_no_relevant_chunks(tmp_path):
    f = tmp_path / "q.jsonl"
    write_jsonl(
        f,
        [
            {
                "id": "u1",
                "question": "?",
                "relevant_chunks": [],
                "checks": [{"type": "regex", "value": "no"}],
                "answerable": False,
                "tags": ["unanswerable"],
            }
        ],
    )
    (q,) = load_questions(f, {"a#b"})
    assert q.answerable is False
    assert q.relevant_chunks == ()
    assert q.checks == ({"type": "regex", "value": "no"},)
    assert q.tags == ("unanswerable",)


def test_load_real_questions():
    ids = {c.id for c in load_corpus(ROOT / "corpus")}
    questions = load_questions(ROOT / "data" / "questions.jsonl", ids)
    assert len(questions) == 31
    assert sum(q.answerable for q in questions) == 23


def test_answerable_question_needs_at_least_one_relevant_chunk(tmp_path):
    row = {
        "id": "qx", "question": "?", "relevant_chunks": [], "checks": [],
        "answerable": True, "tags": [],
    }
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError, match="qx"):
        load_questions(path, {"a#x"})
