"""Command line entry point: `rag-eval <command>`."""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

from llm_eval.models import load_model
from llm_eval.report import to_markdown as harness_markdown

from rag_eval.chunker import Chunk, load_corpus
from rag_eval.pipeline import evaluate_pipeline
from rag_eval.questions import load_questions
from rag_eval.retrieval_eval import evaluate_retrieval, to_markdown
from rag_eval.retrievers import BM25Retriever, Retriever


def build_retriever(spec: str, chunks: Sequence[Chunk]) -> Retriever:
    if spec == "bm25":
        return BM25Retriever(chunks)
    raise SystemExit(f"unknown retriever: {spec!r}")


def _write_json(path: str, data: dict) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _cmd_retrieval(args: argparse.Namespace) -> int:
    chunks = load_corpus(args.corpus)
    questions = load_questions(args.questions, {c.id for c in chunks})
    result = evaluate_retrieval(build_retriever(args.retriever, chunks), questions)
    print(to_markdown(result))
    if args.out:
        _write_json(args.out, result)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    chunks = load_corpus(args.corpus)
    questions = load_questions(args.questions, {c.id for c in chunks})
    summary = asyncio.run(
        evaluate_pipeline(
            build_retriever(args.retriever, chunks),
            load_model(args.model),
            chunks,
            questions,
            k=args.k,
            concurrency=args.concurrency,
            timeout=args.timeout,
            price_in=args.price_in,
            price_out=args.price_out,
        )
    )
    print(harness_markdown(summary))
    print(
        f"\nRetrieval hit@3 {summary['retrieval']['hit@3']:.3f} | "
        f"mrr {summary['retrieval']['mrr']:.3f} | refusal rate {summary['refusal_rate']:.1%}"
    )
    if args.out:
        _write_json(args.out, summary)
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

    run = sub.add_parser("run", help="run the RAG pipeline over the questions with a model")
    run.add_argument("--retriever", default="bm25")
    run.add_argument("--model", required=True, help="fake | anthropic:<id> | openai:<id>")
    run.add_argument("--corpus", default="corpus")
    run.add_argument("--questions", default="data/questions.jsonl")
    run.add_argument("--k", type=int, default=3)
    run.add_argument("--concurrency", type=int, default=5)
    run.add_argument("--timeout", type=float, default=60.0)
    run.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    run.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    run.add_argument("--out")
    run.set_defaults(func=_cmd_run)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
