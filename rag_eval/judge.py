"""Faithfulness judge: is every claim in an answer stated in the retrieved chunks?"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from llm_eval.checks import _json_obj  # tolerates a Markdown code fence around the JSON
from llm_eval.models import Model

from rag_eval.chunker import Chunk

_RUBRIC = """You are checking whether an answer is supported by the provided document fragments.
Rules:
- The answer is "supported" only if every factual claim in it is stated in the fragments.
- A fact that is true in the world but is not in the fragments is NOT supported.
- An answer that only says the information is not in the documents makes no claims: it is supported.
Reply with the JSON object only, with no text before or after it:
{"supported": true or false, "reason": "<one short sentence>"}"""

_FLAT_OBJECT = re.compile(r"\{[^{}]*\}")


@dataclass(frozen=True)
class Verdict:
    supported: bool | None  # None means the judge's output could not be parsed
    reason: str
    input_tokens: int = 0
    output_tokens: int = 0


def build_judge_prompt(question: str, answer: str, chunks: Sequence[Chunk]) -> str:
    blocks = "\n\n".join(f"[{c.id}]\n{c.text}" for c in chunks)
    return f"{_RUBRIC}\n\nFragments:\n\n{blocks}\n\n---\nQuestion: {question}\nAnswer: {answer}"


def _parse(text: str) -> tuple[bool | None, str]:
    """Read the verdict from the whole text, else from the last flat {...} that holds one.

    The judge sometimes reasons in prose and ends with the JSON object.
    """
    for candidate in [text, *reversed(_FLAT_OBJECT.findall(text))]:
        try:
            obj = _json_obj(candidate)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("supported"), bool):
            return obj["supported"], str(obj.get("reason", ""))
    return None, "unparseable judge output"


async def judge_faithfulness(
    judge: Model, question: str, answer: str, chunks: Sequence[Chunk]
) -> Verdict:
    response = await judge.generate(build_judge_prompt(question, answer, chunks))
    supported, reason = _parse(response.text)
    return Verdict(supported, reason, response.input_tokens, response.output_tokens)


def agreement(verdicts: Sequence[Verdict], human: Sequence[bool]) -> dict:
    """Share of verdicts equal to the human label. An unparseable verdict never agrees."""
    n = len(human)
    agree = sum(v.supported is h for v, h in zip(verdicts, human))
    unparseable = sum(v.supported is None for v in verdicts)
    return {"n": n, "agree": agree, "unparseable": unparseable, "rate": agree / n if n else 0.0}
