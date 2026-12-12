from rag_eval.metrics import aggregate, hit_at_k, reciprocal_rank
from rag_eval.questions import Question


def make_question(qid, relevant, tags, answerable=True):
    return Question(
        id=qid,
        question="?",
        relevant_chunks=tuple(relevant),
        checks=(),
        answerable=answerable,
        tags=tuple(tags),
    )


def test_hit_at_k_boundaries():
    assert hit_at_k(["a", "b", "c"], {"c"}, 2) == 0.0
    assert hit_at_k(["a", "b", "c"], {"c"}, 3) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(["a", "b", "c"], {"b", "c"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0


def test_empty_relevant_scores_zero():
    assert hit_at_k(["a"], set(), 1) == 0.0
    assert reciprocal_rank(["a"], set()) == 0.0


def test_aggregate_by_tag_ignores_unanswerable():
    per_question = [
        (make_question("q1", ["a"], ["lexical"]), ["a", "b"]),
        (make_question("q2", ["c"], ["paraphrase"]), ["x", "c"]),
        (make_question("u1", [], ["unanswerable"], answerable=False), ["a"]),
    ]
    agg = aggregate(per_question, ks=(1, 3))
    assert agg["n"] == 2
    assert agg["hit@1"] == 0.5
    assert agg["hit@3"] == 1.0
    assert agg["mrr"] == 0.75
    assert set(agg["by_tag"]) == {"lexical", "paraphrase"}
    assert agg["by_tag"]["lexical"]["mrr"] == 1.0
    assert agg["by_tag"]["paraphrase"]["hit@1"] == 0.0
    assert agg["by_tag"]["paraphrase"]["n"] == 1


def test_aggregate_with_no_answerable_questions_is_zeroed():
    agg = aggregate([(make_question("u1", [], [], answerable=False), [])], ks=(1,))
    assert agg["n"] == 0
    assert agg["hit@1"] == 0.0
    assert agg["mrr"] == 0.0
