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
pytest                             # 63 tests, all offline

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
| Pass rate | 24, 25 and 25 of 31 (77-81%). The same six questions fail every time; a seventh (q20) failed in run 1 only |
| Refusal on unanswerable questions | 8/8 in all three runs (the exact refusal phrase is required) |
| Latency p50 / p95 | 1.05-1.24 s / 2.63-3.37 s |
| Tokens per run | 24,224 in / 6,214-6,401 out |
| Cost per run | $0.0055-0.0056 |

Prices used: $0.10 / $0.50 per million tokens (input / output), taken from Anthropic's price table cached
2026-11-03. Check current prices before relying on the cost column. The per-run summaries are committed in
`baselines/evidence/`.

How the checks work, because they decide every number above: the harness checks see the answer **without** its
`[chunk-id]` citations (an id such as `Devsu-API#...pactumjs...` would otherwise satisfy a check for the word
"PactumJS"), the short-token checks match whole words, and a refusal only counts if the answer contains the exact
refusal phrase. An earlier version of this repo used looser checks and reported 25/31 in every run; the review
that found this is why q20 now fails when the answer only cites a chunk.

### Faithfulness judge

Judge: Claude Sonnet 5.5, scoring every answer of one run that is not a refusal and had something retrieved
(18 of the 31 answers; cited or not).

| | Run 1 of the table above | An earlier run |
|---|---|---|
| Agreement with the 12 labelled calibration answers | 12/12 | 12/12 |
| Answers fully supported by the retrieved chunks | 18/18 | 16/18 (88.9%) |
| Judge cost | $0.077 (28,821 in / 1,942 out) | $0.082 (28,913 in / 2,424 out) |

Both judge outputs are committed in `baselines/evidence/`. The same generator and the same questions gave 16/18 in
one run and 18/18 in the other: faithfulness varies between runs, so a single number is not a property of the
system.

## What the numbers say

- **Retrieval bounds the answer.** The six questions that fail in every run are retrieval misses: the right chunk
  was not in the top 3. In those cases the generator refused instead of inventing, and in the rest it cited only
  chunks it was shown. Improving the model would not have fixed any of the six.
- **Small chunks lose their context.** The "Ejecucion simple" sections of two repos say nothing about Selenium,
  and chunks do not carry their repo name, so a question that names a repo cannot match on it. Prefixing each
  chunk with its repo and heading is the obvious next experiment.
- **The judge caught a real extrapolation, once.** In the earlier run one answer invented the PowerShell syntax
  for `VIEWPORT` from the one the docs give for `DEVICE`. A regex check would have passed it. The later run did
  not repeat it.
- **The judge needed hardening.** It sometimes reasons in prose and ends with the JSON. The first parser counted
  those as failures and understated faithfulness; it now reads the last JSON object in the text (test included).

## Regression gate

`rag-eval gate` fails (exit 1) when pass rate drops more than 2 points, a new question starts failing, or hit@3
drops more than 2% relative to the baseline. It also refuses to compare runs that are not comparable: a different
model or retriever, or a different number of questions, fails with a message instead of passing silently.

The committed baseline is a real Haiku run, deliberately the weakest of the three (24/31, with q20 failing),
because generation is not deterministic and a stronger baseline would fail the gate on noise alone. Run 2
passes it; a fake-model run is rejected as not comparable:

```
OK: pass rate 80.7% (baseline 77.4%), hit@3 0.696 (baseline 0.696)
FAIL: runs are not comparable (model 'rag:bm25:fake' vs baseline 'rag:bm25:anthropic:claude-haiku-5-5'); create a new baseline with `rag-eval run --out` if the change is intended
```

The pass-rate and hit@3 drops themselves are covered by unit tests, not by a live demo.

## Limits, stated plainly

- 31 questions over six documents. Treat every number as illustrative, not as a benchmark.
- The questions, their relevant-chunk labels and the 12 judge-calibration answers were drafted with an AI
  assistant. Chunk ids are validated against the corpus, but the labels were not independently audited, so
  "12/12 agreement" means agreement with those drafted labels.
- The judge is from the same model family as the generator, which can favour its own style. A judge from another
  family is the planned fix.
- **Not measured yet:** the BM25 vs OpenAI embeddings comparison. The embeddings retriever is implemented and
  tested offline (fake embedder, injected client, disk cache), but it has not run against the real API.
- Generation is not deterministic: pass rate moved between runs here (24 vs 25 of 31) and so did faithfulness.
  Three runs are not enough to put an error bar on anything.
- The corpus is a snapshot (`corpus/manifest.json` records each source and blob sha). There is no script yet that
  re-fetches it, so refreshing it is a manual step.
- With the embeddings retriever, the query embedding is a blocking network call inside the async pipeline, so the
  harness timeout cannot interrupt it. Irrelevant for BM25; relevant before running embeddings in volume.
- The OpenAI adapter of the harness has not been exercised live.

## Layout

```
rag_eval/   chunker  retrievers (BM25)  embeddings  questions  metrics  retrieval_eval
            pipeline (RagModel)  judge  gate  cli
corpus/     snapshot of the six READMEs + manifest.json
data/       questions.jsonl  judge_calibration.jsonl
baselines/  committed baselines for the gate; evidence/ holds the run and judge summaries behind this README
tests/      63 offline tests
docs/       design and implementation plan
```
