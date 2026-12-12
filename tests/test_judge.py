import asyncio
import json
from pathlib import Path

from llm_eval.models import ModelResponse

from rag_eval.chunker import Chunk, load_corpus
from rag_eval.cli import main
from rag_eval.judge import Verdict, agreement, build_judge_prompt, judge_faithfulness

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION = ROOT / "data" / "judge_calibration.jsonl"
CHUNKS = [Chunk(id="a#x", doc="a", heading="X", text="# X\nEl timeout por defecto es 15000.")]


class ScriptedJudge:
    name = "scripted-judge"

    def __init__(self, text, input_tokens=0, output_tokens=0):
        self.text = text
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.prompts = []

    async def generate(self, prompt):
        self.prompts.append(prompt)
        return ModelResponse(self.text, self.input_tokens, self.output_tokens)


def judge(text, **kwargs):
    return asyncio.run(judge_faithfulness(ScriptedJudge(text, **kwargs), "p", "r", CHUNKS))


def test_parses_supported_true():
    verdict = judge('{"supported": true, "reason": "esta en el fragmento"}')
    assert verdict.supported is True
    assert verdict.reason == "esta en el fragmento"


def test_parses_fenced_json():
    verdict = judge('```json\n{"supported": false, "reason": "x"}\n```')
    assert verdict.supported is False


def test_non_json_is_unparseable_not_supported():
    verdict = judge("Sí, está bien")
    assert verdict.supported is None


def test_json_after_prose_is_parsed():
    # Seen live: the judge reasons in prose (even a stray <br>) and ends with the JSON.
    text = 'Revisando las afirmaciones: todo esta en el fragmento.\n\n<br>\n\n{"supported": true, "reason": "ok"}'
    assert judge(text).supported is True


def test_braces_without_a_verdict_stay_unparseable():
    assert judge("usa {x} y tambien {y} pero no dice nada").supported is None


def test_non_boolean_supported_is_unparseable():
    assert judge('{"supported": "yes", "reason": "x"}').supported is None


def test_verdict_carries_token_usage():
    verdict = judge('{"supported": true, "reason": "x"}', input_tokens=120, output_tokens=15)
    assert (verdict.input_tokens, verdict.output_tokens) == (120, 15)


def test_prompt_contains_question_answer_and_chunk_text():
    prompt = build_judge_prompt("¿Cuál es el timeout?", "Es 30000 [a#x]", CHUNKS)
    assert "¿Cuál es el timeout?" in prompt
    assert "Es 30000 [a#x]" in prompt
    assert "El timeout por defecto es 15000." in prompt
    assert "[a#x]" in prompt


def test_agreement_counts_unparseable_as_disagreement():
    verdicts = [Verdict(True, ""), Verdict(None, ""), Verdict(False, "")]
    result = agreement(verdicts, [True, True, True])
    assert result == {"n": 3, "agree": 1, "unparseable": 1, "rate": 1 / 3}


def test_calibration_file_is_well_formed_and_balanced():
    ids = {c.id for c in load_corpus(ROOT / "corpus")}
    rows = [
        json.loads(line)
        for line in CALIBRATION.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 10 <= len(rows) <= 14
    for row in rows:
        assert set(row) == {"id", "question", "chunk_ids", "answer", "human_supported"}
        assert isinstance(row["human_supported"], bool)
        assert row["chunk_ids"] and set(row["chunk_ids"]) <= ids
    supported = sum(r["human_supported"] for r in rows)
    assert abs(supported - (len(rows) - supported)) <= 2


def test_cli_judge_with_unparseable_fake_model_reports_all_unparseable(tmp_path):
    out = tmp_path / "judge.json"
    code = main(
        [
            "judge",
            "--model",
            "fake",
            "--corpus",
            str(ROOT / "corpus"),
            "--calibration",
            str(CALIBRATION),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["calibration"]["unparseable"] == data["calibration"]["n"]
    assert data["calibration"]["rate"] == 0.0
