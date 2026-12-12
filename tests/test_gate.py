import json

import pytest

from rag_eval.cli import main
from rag_eval.gate import check_gate


def summary(pass_rate, hit3, failures=(), model="rag:bm25:m", total=31, n=23):
    return {
        "model": model,
        "total": total,
        "pass_rate": pass_rate,
        "failures": [{"id": f} for f in failures],
        "retrieval": {"hit@3": hit3, "n": n},
    }


def test_different_model_or_retriever_is_not_comparable():
    problems = check_gate(summary(1.0, 1.0, model="rag:fake-embeddings:m"), summary(0.8, 0.8))
    assert len(problems) == 1
    assert "not comparable" in problems[0] and "model" in problems[0]


def test_different_question_count_is_not_comparable():
    problems = check_gate(summary(1.0, 1.0, total=3, n=2), summary(0.8, 0.8))
    assert problems and all("not comparable" in p for p in problems)


def test_missing_pass_rate_raises_a_clear_error():
    broken = {"model": "m", "total": 31, "failures": [], "retrieval": {"hit@3": 0.7, "n": 23}}
    with pytest.raises(ValueError, match="pass_rate"):
        check_gate(broken, summary(0.8, 0.8))


def test_no_failures_when_equal():
    assert check_gate(summary(0.8, 0.7), summary(0.8, 0.7)) == []


def test_hit3_drop_fails():
    problems = check_gate(summary(0.8, 0.6), summary(0.8, 0.8))
    assert len(problems) == 1
    assert "hit@3" in problems[0]


def test_pass_rate_drop_fails():
    problems = check_gate(summary(0.7, 0.8), summary(0.9, 0.8))
    assert len(problems) == 1
    assert "pass rate" in problems[0]


def test_small_drop_within_tolerance_passes():
    assert check_gate(summary(0.8, 0.79), summary(0.8, 0.8)) == []


def test_improvement_passes():
    assert check_gate(summary(0.9, 0.9), summary(0.8, 0.8)) == []


def test_missing_retrieval_section_raises():
    without = {"pass_rate": 0.8, "failures": []}
    with pytest.raises(ValueError, match="retrieval"):
        check_gate(without, summary(0.8, 0.8))


def test_cli_gate_exit_codes(tmp_path):
    baseline = tmp_path / "baseline.json"
    good = tmp_path / "good.json"
    bad = tmp_path / "bad.json"
    baseline.write_text(json.dumps(summary(0.8, 0.8)), encoding="utf-8")
    good.write_text(json.dumps(summary(0.8, 0.8)), encoding="utf-8")
    bad.write_text(json.dumps(summary(0.5, 0.4, failures=["q1"])), encoding="utf-8")
    assert main(["gate", "--current", str(good), "--baseline", str(baseline)]) == 0
    assert main(["gate", "--current", str(bad), "--baseline", str(baseline)]) == 1
