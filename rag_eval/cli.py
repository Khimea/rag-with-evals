"""Command line entry point: `rag-eval <command>`."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from rag_eval.chunker import Chunk, load_corpus
from rag_eval.questions import load_questions
from rag_eval.retrieval_eval import evaluate_retrieval, to_markdown
from rag_eval.retrievers import BM25Retriever, Retriever


def build_retriever(spec: str, chunks: Sequence[Chunk]) -> Retriever:
    if spec == "bm25":
        return BM25Retriever(chunks)
    raise SystemExit(f"unknown retriever: {spec!r}")


def _cmd_retrieval(args: argparse.Namespace) -> int:
    chunks = load_corpus(args.corpus)
    questions = load_questions(args.questions, {c.id for c in chunks})
    result = evaluate_retrieval(build_retriever(args.retriever, chunks), questions)
    print(to_markdown(result))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-eval")
    sub = parser.add_subparsers(dest="command", required=True)

    retrieval = sub.add_parser("retrieval", help="measure hit@k and MRR for a retriever")
    retrieval.add_argument("--retriever", default="bm25")
    retrieval.add_argument("--corpus", default="corpus")
    retrieval.add_argument("--questions", default="data/questions.jsonl")
    retrieval.add_argument("--out")
    retrieval.set_defaults(func=_cmd_retrieval)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
