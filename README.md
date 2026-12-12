# rag-with-evals

[![ci](https://github.com/Khimea/rag-with-evals/actions/workflows/ci.yml/badge.svg)](https://github.com/Khimea/rag-with-evals/actions/workflows/ci.yml)

A small RAG that answers questions about six QA repositories, **built to be measured**: retrieval metrics,
answer checks, a faithfulness judge and a CI regression gate. Part 2 of a series that starts with
[llm-eval-harness](https://github.com/Khimea/llm-eval-harness), which this repo uses as its runner.

The point is not the chatbot. It is knowing, with numbers, whether a change made the system better or worse,
and knowing which half broke: the retrieval or the generation.

## What it measures

| Layer | How | Where |
|---|---|---|
| Retrieval | hit@1/3/5 and MRR over labelled questions, overall and per tag | `rag-eval retrieval` |
| Answer | deterministic checks (`contains`, `regex`) run by the harness; pass rate, latency, tokens, cost | `rag-eval run` |
| Refusal | on questions the corpus cannot answer, the system must say it does not know | `rag-eval run` |
| Faithfulness | an LLM judge checks every claim against the retrieved chunks; the judge itself is checked against a labelled set | `rag-eval judge` |
| Regression | fails the build if pass rate or hit@3 drops against a stored baseline | `rag-eval gate` |

Corpus: the READMEs of six public repos (`Framework-Playwright`, `Devsu-API`, `Devsu-E2E`, `POC-PactumJS`,
`POC-Cypress`, `POC-Selenium`), about 22 KB, cut by heading into 41 chunks (`<repo>#<section>`).
Questions: 31, in Spanish. 23 have an answer in the corpus (12 worded like the documents, 11 paraphrased)
and 8 do not.

## Quickstart

```bash
pip install -e ".[dev]"            # also installs llm-eval-harness, pinned by commit
pytest                             # 55 tests, all offline

rag-eval retrieval --retriever bm25                  # free, no API
rag-eval run --model fake                            # whole pipeline, no API
```

Live runs need a key in the environment (never in a file that is committed):

```bash
pip install -e ".[anthropic]"
rag-eval run --retriever bm25 --model anthropic:claude-haiku-5-5 --price-in 0.10 --price-out 0.50 --out reports/run.json
rag-eval judge --model anthropic:claude-sonnet-5-5 --price-in 2 --price-out 10 --records reports/run.json
rag-eval gate --current reports/run.json --baseline baselines/bm25_haiku-5-5_run.json
```

CI runs offline (fake model, fake embeddings). Live runs are manual.

## Results

### Retrieval: BM25 (pure Python, no dependencies)

23 answerable questions.

| scope | n | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|---|
| all | 23 | 0.522 | 0.696 | 0.783 | 0.614 |
| lexical (worded like the docs) | 12 | 0.583 | 0.667 | 0.833 | 0.649 |
| paraphrase | 11 | 0.455 | 0.727 | 0.727 | 0.576 |

Paraphrased questions are not clearly worse here. With six short documents even a paraphrase shares enough
words with the right chunk, so this corpus is too small to expose BM25's weakness.

### End to end: BM25 + Claude Haiku 5.5, three runs

| | Result |
|---|---|
| Pass rate | 25/31 (80.7%) in all three runs, the same six failures each time |
| Refusal on unanswerable questions | 8/8 in all three runs |
| Latency p50 / p95 | 1.07-1.19 s / 2.61-2.82 s |
| Tokens per run | 24,224 in / 6,298-6,566 out |
| Cost per run | $0.0056-0.0057 |

Prices used: $0.10 / $0.50 per million tokens (input / output), taken from Anthropic's price table cached
2026-11-03. Check current prices before relying on the cost column.

### Faithfulness judge

Judge: Claude Sonnet 5.5, scoring the 18 answers of one run that cite retrieved chunks (refusals and answers
with nothing retrieved are not scored).

| | Result |
|---|---|
| Agreement with the 12 labelled calibration answers | 12/12 |
| Answers fully supported by the retrieved chunks | 16/18 (88.9%) |
| Judge cost | $0.082 (28,913 in / 2,424 out) |

## What the numbers say

- **Retrieval bounds the answer.** All six failures are retrieval misses: the right chunk was not in the top 3.
  In those cases the generator refused instead of inventing, and in the rest it cited only chunks it was shown.
  Improving the model would not have fixed any of the six.
- **Small chunks lose their context.** The "Ejecucion simple" sections of two repos say nothing about Selenium,
  and chunks do not carry their repo name, so a question that names a repo cannot match on it. Prefixing each
  chunk with its repo and heading is the obvious next experiment.
- **The judge caught a real extrapolation.** One answer invented the PowerShell syntax for `VIEWPORT` from the one
  the docs give for `DEVICE`. A regex check would have passed it.
- **The judge needed hardening.** It sometimes reasons in prose and ends with the JSON. The first parser counted
  those as failures and understated faithfulness; it now reads the last JSON object in the text (test included).

## Regression gate

`rag-eval gate` fails (exit 1) when pass rate drops more than 2 points, a new question starts failing, or hit@3
drops more than 2% relative to the baseline. The committed baseline is a real Haiku run. A second real run
passes it, and a deliberately broken run (fake model) fails it:

```
OK: pass rate 80.7% (baseline 80.7%), hit@3 0.696 (baseline 0.696)
FAIL: pass rate 80.7% -> 0.0% (drop 80.7% > allowed 2.0%)
```

## Limits, stated plainly

- 31 questions over six documents. Treat every number as illustrative, not as a benchmark.
- The questions, their relevant-chunk labels and the 12 judge-calibration answers were drafted with an AI
  assistant. Chunk ids are validated against the corpus, but the labels were not independently audited, so
  "12/12 agreement" means agreement with those drafted labels.
- The judge is from the same model family as the generator, which can favour its own style. A judge from another
  family is the planned fix.
- **Not measured yet:** the BM25 vs OpenAI embeddings comparison. The embeddings retriever is implemented and
  tested offline (fake embedder, injected client, disk cache), but it has not run against the real API.
- Generation is not fully deterministic; three identical runs here do not prove it never varies.
- The OpenAI adapter of the harness has not been exercised live.

## Layout

```
rag_eval/   chunker  retrievers (BM25)  embeddings  questions  metrics  retrieval_eval
            pipeline (RagModel)  judge  gate  cli
corpus/     snapshot of the six READMEs + manifest.json
data/       questions.jsonl  judge_calibration.jsonl
baselines/  committed baselines for the gate
tests/      55 offline tests
docs/       design and implementation plan
```
