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
from rag_eval.embeddings import EmbeddingRetriever, FakeEmbedder, OpenAIEmbedder
from rag_eval.gate import check_gate
from rag_eval.judge import agreement, judge_faithfulness
from rag_eval.pipeline import REFUSAL, evaluate_pipeline
from rag_eval.questions import load_questions
from rag_eval.retrieval_eval import evaluate_retrieval, to_markdown
from rag_eval.retrievers import BM25Retriever, Retriever


def build_retriever(spec: str, chunks: Sequence[Chunk]) -> Retriever:
    """'bm25' | 'fake-embeddings' | 'embeddings:<openai embedding model>'."""
    if spec == "bm25":
        return BM25Retriever(chunks)
    if spec == "fake-embeddings":
        return EmbeddingRetriever(chunks, FakeEmbedder())
    kind, _, model = spec.partition(":")
    if kind == "embeddings" and model:
        return EmbeddingRetriever(chunks, OpenAIEmbedder(model), cache_dir=".cache/embeddings")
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


def _cmd_judge(args: argparse.Namespace) -> int:
    by_id = {c.id: c for c in load_corpus(args.corpus)}
    judge = load_model(args.model)
    rows = [
        json.loads(line)
        for line in Path(args.calibration).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    items = [(r["question"], r["answer"], [by_id[i] for i in r["chunk_ids"]]) for r in rows]
    scored: list[dict] = []
    if args.records:
        run = json.loads(Path(args.records).read_text(encoding="utf-8"))
        scored = [r for r in run["records"] if r["retrieved_ids"] and r["answer"] != REFUSAL]
        items += [(r["question"], r["answer"], [by_id[i] for i in r["retrieved_ids"]]) for r in scored]

    async def run_all():
        return await asyncio.gather(*(judge_faithfulness(judge, q, a, c) for q, a, c in items))

    verdicts = asyncio.run(run_all())
    calibration = agreement(verdicts[: len(rows)], [r["human_supported"] for r in rows])
    calibration["disagreements"] = [
        r["id"] for r, v in zip(rows, verdicts) if v.supported is not r["human_supported"]
    ]
    tokens_in = sum(v.input_tokens for v in verdicts)
    tokens_out = sum(v.output_tokens for v in verdicts)
    result: dict = {
        "judge": judge.name,
        "calibration": calibration,
        "input_tokens": tokens_in,
        "output_tokens": tokens_out,
        "cost_usd": round(tokens_in / 1e6 * args.price_in + tokens_out / 1e6 * args.price_out, 6),
    }
    print(
        f"Judge {judge.name}: agreement {calibration['agree']}/{calibration['n']} "
        f"({calibration['rate']:.1%}), unparseable {calibration['unparseable']}, "
        f"disagreements {calibration['disagreements']}"
    )
    if scored:
        faithful = [v.supported for v in verdicts[len(rows) :]]
        result["faithfulness"] = {
            "n": len(faithful),
            "supported": sum(s is True for s in faithful),
            "unsupported": sum(s is False for s in faithful),
            "unparseable": sum(s is None for s in faithful),
            "rate": round(sum(s is True for s in faithful) / len(faithful), 4),
            "unsupported_questions": [
                r["question"] for r, s in zip(scored, faithful) if s is False
            ],
        }
        print(
            f"Faithfulness of {len(faithful)} answers: {result['faithfulness']['rate']:.1%} "
            f"supported, {result['faithfulness']['unparseable']} unparseable"
        )
    print(f"Judge cost: ${result['cost_usd']}")
    if args.out:
        _write_json(args.out, result)
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    current = json.loads(Path(args.current).read_text(encoding="utf-8"))
    baseline = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    problems = check_gate(current, baseline, args.max_drop)
    for problem in problems:
        print(problem)
    if not problems:
        print(
            f"OK: pass rate {current['pass_rate']:.1%} (baseline {baseline['pass_rate']:.1%}), "
            f"hit@3 {current['retrieval']['hit@3']:.3f} (baseline {baseline['retrieval']['hit@3']:.3f})"
        )
    return 1 if problems else 0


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

    judge = sub.add_parser("judge", help="calibrate the faithfulness judge, optionally score a run")
    judge.add_argument("--model", required=True, help="the judge: fake | anthropic:<id> | openai:<id>")
    judge.add_argument("--corpus", default="corpus")
    judge.add_argument("--calibration", default="data/judge_calibration.jsonl")
    judge.add_argument("--records", help="a `run --out` JSON whose answers should be scored too")
    judge.add_argument("--price-in", type=float, default=0.0, help="USD per 1M input tokens")
    judge.add_argument("--price-out", type=float, default=0.0, help="USD per 1M output tokens")
    judge.add_argument("--out")
    judge.set_defaults(func=_cmd_judge)

    gate = sub.add_parser("gate", help="fail (exit 1) if a run is worse than a stored baseline")
    gate.add_argument("--current", required=True, help="`run --out` JSON of the new run")
    gate.add_argument("--baseline", required=True, help="`run --out` JSON to compare against")
    gate.add_argument("--max-drop", type=float, default=0.02)
    gate.set_defaults(func=_cmd_gate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
