import asyncio
import json
from pathlib import Path

from llm_eval.models import ModelResponse

from rag_eval.chunker import Chunk
from rag_eval.cli import main
from rag_eval.pipeline import REFUSAL, RagModel, extract_citations
from rag_eval.retrievers import Hit

ROOT = Path(__file__).resolve().parent.parent

CHUNKS = [
    Chunk(id="a#x", doc="a", heading="X", text="# X\nEl patron LAT organiza el codigo."),
    Chunk(id="b#y", doc="b", heading="Y", text="# Y\nAllure genera el reporte."),
]


class ScriptedModel:
    """Records every prompt it receives and answers with fixed text."""

    name = "scripted"

    def __init__(self, text="ok", input_tokens=0, output_tokens=0):
        self.text = text
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.prompts = []

    async def generate(self, prompt):
        self.prompts.append(prompt)
        return ModelResponse(self.text, self.input_tokens, self.output_tokens)


class FixedRetriever:
    name = "fixed"

    def __init__(self, ids):
        self._ids = ids

    def search(self, query, k):
        return [Hit(chunk_id, 1.0) for chunk_id in self._ids][:k]


def test_prompt_contains_chunk_text_ids_question_and_refusal_phrase():
    generator = ScriptedModel()
    model = RagModel(FixedRetriever(["a#x", "b#y"]), generator, CHUNKS, k=2)
    asyncio.run(model.generate("¿Que patron usa?"))
    prompt = generator.prompts[0]
    assert "[a#x]" in prompt and "[b#y]" in prompt
    assert "El patron LAT organiza el codigo." in prompt
    assert "¿Que patron usa?" in prompt
    assert REFUSAL in prompt


def test_records_retrieved_and_cited_ids():
    generator = ScriptedModel(text="Es LAT [a#x] y tambien [zzz#q].")
    model = RagModel(FixedRetriever(["a#x", "b#y"]), generator, CHUNKS, k=2)
    asyncio.run(model.generate("pregunta"))
    record = model.records["pregunta"]
    assert record.retrieved_ids == ["a#x", "b#y"]
    assert record.cited_ids == ["a#x"]
    assert record.answer == "Es LAT [a#x] y tambien [zzz#q]."


def test_empty_retrieval_answers_with_refusal_and_does_not_call_the_generator():
    generator = ScriptedModel(text="inventado")
    model = RagModel(FixedRetriever([]), generator, CHUNKS, k=3)
    response = asyncio.run(model.generate("pregunta"))
    assert response.text == REFUSAL
    assert generator.prompts == []
    record = model.records["pregunta"]
    assert record.retrieved_ids == []
    assert record.cited_ids == []


def test_extract_citations_drops_unknown_ids_and_duplicates():
    text = "[a#x] primero, [nope#z] no existe, [b#y] segundo, [a#x] repetido"
    assert extract_citations(text, {"a#x", "b#y"}) == ["a#x", "b#y"]


def test_tokens_are_passed_through_from_generator():
    generator = ScriptedModel(input_tokens=10, output_tokens=5)
    model = RagModel(FixedRetriever(["a#x"]), generator, CHUNKS, k=1)
    response = asyncio.run(model.generate("pregunta"))
    assert (response.input_tokens, response.output_tokens) == (10, 5)
    assert model.name == "rag:fixed:scripted"


def test_cli_run_with_fake_model_writes_summary(tmp_path):
    out = tmp_path / "run.json"
    code = main(
        [
            "run",
            "--retriever",
            "bm25",
            "--model",
            "fake",
            "--corpus",
            str(ROOT / "corpus"),
            "--questions",
            str(ROOT / "data" / "questions.jsonl"),
            "--out",
            str(out),
        ]
    )
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["total"] == 31
    assert data["retrieval"]["n"] == 23
    assert 0.0 <= data["refusal_rate"] <= 1.0
    assert len(data["records"]) == 31
    assert set(data["records"][0]) == {"question", "retrieved_ids", "answer", "cited_ids"}


def test_checks_see_the_answer_without_citation_brackets():
    # A citation id can contain words a check looks for; checks must only judge the prose.
    generator = ScriptedModel(text="No lo sé [b#y]")
    model = RagModel(FixedRetriever(["b#y"]), generator, CHUNKS, k=1)
    response = asyncio.run(model.generate("pregunta"))
    assert response.text == "No lo sé"
    assert model.records["pregunta"].answer == "No lo sé [b#y]"


def _checks_pass(question_id, text):
    from llm_eval.checks import run_checks

    from rag_eval.chunker import load_corpus
    from rag_eval.questions import load_questions

    questions = load_questions(
        ROOT / "data" / "questions.jsonl", {c.id for c in load_corpus(ROOT / "corpus")}
    )
    check = next(q for q in questions if q.id == question_id).checks
    return all(r.passed for r in run_checks(text, list(check)))


def test_lat_check_needs_the_whole_word():
    assert not _checks_pass("q01", "Usa una plataforma moderna")
    assert _checks_pass("q01", "Usa el patrón LAT")


def test_count_check_needs_the_whole_number():
    assert not _checks_pass("q18", "Hay 14 repos")
    assert _checks_pass("q18", "Hay cuatro repos")


def test_refusal_check_requires_the_exact_refusal_phrase():
    assert not _checks_pass("u01", "Tiene licencia MIT; no se indica el año")
    assert _checks_pass("u01", REFUSAL)
