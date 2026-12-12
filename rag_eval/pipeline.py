"""The RAG pipeline, wrapped as a harness Model so the harness runner can evaluate it."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass

from llm_eval.models import Model, ModelResponse
from llm_eval.report import summarize
from llm_eval.runner import Case, run_cases

from rag_eval.chunker import Chunk
from rag_eval.questions import Question
from rag_eval.retrieval_eval import evaluate_retrieval
from rag_eval.retrievers import Retriever

REFUSAL = "No encuentro esa información en los documentos."

_INSTRUCTIONS = (
    "Respondé en español usando solamente los fragmentos de abajo.\n"
    "Citá cada afirmación con el id del fragmento entre corchetes, por ejemplo [repo#seccion].\n"
    f"Si los fragmentos no contienen la respuesta, respondé exactamente: {REFUSAL}"
)

_BRACKETED = re.compile(r"\[([^\[\]\s]+)\]")
_CITATION = re.compile(r"\s*\[[^\[\]\s]+\]")


@dataclass
class Record:
    question: str
    retrieved_ids: list[str]
    answer: str
    cited_ids: list[str]


def build_prompt(question: str, chunks: Sequence[Chunk]) -> str:
    blocks = "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)
    return f"{_INSTRUCTIONS}\n\nFragmentos:\n\n{blocks}\n\n---\nPregunta: {question}"


def extract_citations(answer: str, valid_ids: Collection[str]) -> list[str]:
    """Ids written as [chunk-id], in order of first appearance; unknown ids are dropped."""
    seen: list[str] = []
    for match in _BRACKETED.findall(answer):
        if match in valid_ids and match not in seen:
            seen.append(match)
    return seen


class RagModel:
    """Retrieve, then generate. The prompt it receives is the question itself."""

    def __init__(self, retriever: Retriever, generator: Model, chunks: Sequence[Chunk], k: int = 3):
        self._retriever = retriever
        self._generator = generator
        self._by_id = {c.id: c for c in chunks}
        self._k = k
        self.name = f"rag:{retriever.name}:{generator.name}"
        self.records: dict[str, Record] = {}

    async def generate(self, prompt: str) -> ModelResponse:
        retrieved = [self._by_id[h.chunk_id] for h in self._retriever.search(prompt, self._k)]
        retrieved_ids = [c.id for c in retrieved]
        if not retrieved:
            # Nothing to ground an answer on: refuse without paying for a generation.
            self.records[prompt] = Record(prompt, [], REFUSAL, [])
            return ModelResponse(REFUSAL)
        response = await self._generator.generate(build_prompt(prompt, retrieved))
        self.records[prompt] = Record(
            prompt, retrieved_ids, response.text, extract_citations(response.text, retrieved_ids)
        )
        # The record keeps the raw answer for the judge. The harness checks get the prose only: a
        # citation id such as [Devsu-API#pactumjs] must not satisfy a check for the word "PactumJS".
        prose = _CITATION.sub("", response.text).strip()
        return ModelResponse(prose, response.input_tokens, response.output_tokens)


async def evaluate_pipeline(
    retriever: Retriever,
    generator: Model,
    chunks: Sequence[Chunk],
    questions: Sequence[Question],
    k: int = 3,
    concurrency: int = 5,
    timeout: float = 60.0,
    retries: int = 2,
    price_in: float = 0.0,
    price_out: float = 0.0,
) -> dict:
    """Run every question through the pipeline with the harness and add RAG-specific metrics."""
    model = RagModel(retriever, generator, chunks, k)
    cases = [Case(q.id, q.question, list(q.checks), list(q.tags)) for q in questions]
    results = await run_cases(cases, model, concurrency=concurrency, timeout=timeout, retries=retries)
    summary = summarize(results, model.name, price_in, price_out)
    summary["retrieval"] = evaluate_retrieval(retriever, questions)
    refusals = [r.passed for r in results if r.id in {q.id for q in questions if not q.answerable}]
    summary["refusal_rate"] = round(sum(refusals) / len(refusals), 4) if refusals else 0.0
    summary["records"] = [
        asdict(model.records[q.question]) for q in questions if q.question in model.records
    ]
    return summary
