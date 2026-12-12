"""Regression gate for `rag-eval run` summaries: answer quality and retrieval quality."""

from __future__ import annotations

from llm_eval.gate import compare


def _hit3(summary: dict, label: str) -> float:
    try:
        return float(summary["retrieval"]["hit@3"])
    except KeyError:
        raise ValueError(
            f"{label} summary has no 'retrieval' section; create it with `rag-eval run --out`"
        ) from None


def check_gate(current: dict, baseline: dict, max_drop: float = 0.02) -> list[str]:
    """Return the reasons to fail the build; an empty list means the gate passes.

    Pass rate and new failing cases go through the harness gate (absolute drop). hit@3 uses a
    drop relative to the baseline, so a lower baseline does not make the check meaningless.
    """
    for label, summary in (("baseline", baseline), ("current", current)):
        if "pass_rate" not in summary:
            raise ValueError(f"{label} summary has no 'pass_rate'; create it with `rag-eval run --out`")
    base_hit3 = _hit3(baseline, "baseline")
    cur_hit3 = _hit3(current, "current")
    # A run over other questions, another retriever or another model proves nothing about a regression.
    mismatches = [
        f"{name} {cur!r} vs baseline {base!r}"
        for name, cur, base in (
            ("model", current.get("model"), baseline.get("model")),
            ("total questions", current.get("total"), baseline.get("total")),
            ("answerable questions", current["retrieval"].get("n"), baseline["retrieval"].get("n")),
        )
        if cur != base
    ]
    if mismatches:
        return [
            "FAIL: runs are not comparable (" + "; ".join(mismatches) + "); "
            "create a new baseline with `rag-eval run --out` if the change is intended"
        ]
    problems: list[str] = []
    harness = compare(current, baseline, max_drop)
    if not harness.ok:
        problems.append(harness.message)
    if base_hit3 > 0 and (base_hit3 - cur_hit3) / base_hit3 > max_drop:
        problems.append(
            f"FAIL: hit@3 {base_hit3:.3f} -> {cur_hit3:.3f} "
            f"(relative drop {(base_hit3 - cur_hit3) / base_hit3:.1%} > allowed {max_drop:.1%})"
        )
    return problems
