import json
from pathlib import Path

from rag_eval.chunker import load_corpus
from rag_eval.cli import main
from rag_eval.questions import load_questions
from rag_eval.retrieval_eval import evaluate_retrieval
from rag_eval.retrievers import Hit

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
QUESTIONS = ROOT / "data" / "questions.jsonl"


class PerfectRetriever:
    name = "perfect"

    def __init__(self, questions):
        self._relevant = {q.question: q.relevant_chunks for q in questions}

    def search(self, query, k):
        return [Hit(chunk_id, 1.0) for chunk_id in self._relevant.get(query, ())][:k]


def real_questions():
    ids = {c.id for c in load_corpus(CORPUS)}
    return load_questions(QUESTIONS, ids)


def test_evaluate_with_perfect_fake_retriever_scores_one():
    questions = real_questions()
    result = evaluate_retrieval(PerfectRetriever(questions), questions)
    assert result["retriever"] == "perfect"
    assert result["n"] == 23
    assert result["hit@1"] == 1.0
    assert result["mrr"] == 1.0


def test_cli_retrieval_writes_json_and_prints_table(tmp_path, capsys):
    out = tmp_path / "bm25.json"
    code = main(
        [
            "retrieval",
            "--retriever",
            "bm25",
            "--corpus",
            str(CORPUS),
            "--questions",
            str(QUESTIONS),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["retriever"] == "bm25"
    for key in ("hit@1", "hit@3", "hit@5", "mrr", "by_tag"):
        assert key in data
    assert "paraphrase" in data["by_tag"]
    assert "hit@3" in capsys.readouterr().out
