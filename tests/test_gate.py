import json

import pytest

from rag_eval.cli import main
from rag_eval.gate import check_gate


def summary(pass_rate, hit3, failures=()):
    return {
        "pass_rate": pass_rate,
        "failures": [{"id": f} for f in failures],
        "retrieval": {"hit@3": hit3},
    }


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
