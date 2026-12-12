<h1 align="center"><img src="assets/banner.svg" alt="rag-with-evals. Part 2 of 3: a RAG over six QA repositories, built to be measured." width="100%"></h1>

<p align="center">
  <a href="https://github.com/Khimea/rag-with-evals/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/Khimea/rag-with-evals/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-0b6e66?style=flat-square&labelColor=0e1a24">
  <img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-0b6e66?style=flat-square&labelColor=0e1a24">
</p>

| Part 1 · a model | Part 2 · a RAG | Part 3 · an agent |
|:--|:--|:--|
| [llm-eval-harness](https://github.com/Khimea/llm-eval-harness) | **rag-with-evals** (this repo) | [agent-with-tests](https://github.com/Khimea/agent-with-tests) |

<p align="center"><img src="assets/at-a-glance.svg" alt="31 questions, 41 chunks, hit at 3 from 0.696 with BM25 to 0.826 with embeddings, 63 tests" width="100%"></p>

A small RAG that answers questions about six QA repositories, **built to be measured**: retrieval metrics,
answer checks, a faithfulness judge and a CI regression gate. Part 2 of a series that starts with
[llm-eval-harness](https://github.com/Khimea/llm-eval-harness), which this repo uses as its runner.

The point is not the chatbot. It is knowing, with numbers, whether a change made the system better or worse,
and knowing which half broke: the retrieval or the generation.

## What it measures

<p align="center"><img src="assets/how-it-works.svg" alt="A question goes through a retriever and a generator; retrieval metrics, answer checks and a faithfulness judge measure the result" width="100%"></p>
<p align="center"><sub>The pipeline, and what is measured at each stage.</sub></p>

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
rag-eval retrieval --retriever embeddings:text-embedding-3-large   # needs OPENAI_API_KEY and `.[openai]`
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

### Retrieval: BM25 against OpenAI embeddings

23 answerable questions. BM25 is pure Python with no dependencies. The embeddings are OpenAI's
`text-embedding-3-small` and `text-embedding-3-large` (cosine similarity, vectors cached on disk); embedding the
whole corpus and all questions costs fractions of a cent.

| retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 | 0.522 | 0.696 | 0.783 | 0.614 |
| embeddings 3-small | 0.609 | 0.783 | 0.870 | 0.696 |
| embeddings 3-large | 0.565 | 0.826 | 1.000 | 0.706 |

By question type (hit@3):

| retriever | lexical (12, worded like the docs) | paraphrase (11) |
|---|---|---|
| BM25 | 0.667 | 0.727 |
| embeddings 3-small | 0.750 | 0.818 |
| embeddings 3-large | 0.917 | 0.727 |

Embeddings beat BM25 on every cut except `3-large` on paraphrases, where it ties. The expected pattern, with
embeddings helping paraphrases most, does not show up: `3-large` gains on the questions worded like the docs and
only ties on the paraphrased ones. BM25 was not clearly worse on paraphrases either: with six short documents even
a paraphrase shares enough words with the right chunk, so this corpus is too small to expose BM25's weakness. The
gain is real but modest, and 23 questions cannot separate `3-small` from `3-large` (one question is 4.3 points).
The per-run summaries are in `baselines/evidence/`.

### End to end

Embeddings 3-large + Claude Haiku 5.5, three runs, against BM25 + Haiku:

| | BM25 + Haiku | embeddings 3-large + Haiku |
|---|---|---|
| Pass rate | 24, 25, 25 of 31 | 27, 27, 27 of 31 (87.1%) |
| Failing questions | 6 every run + q20 once | q01, q13, q18, q22 every run |
| Refusal on unanswerable questions | 8/8 | 8/8 |
| Latency p50 / p95 | 1.05-1.24 s / 2.63-3.37 s | 1.23-1.61 s / 2.53-3.24 s |
| Tokens per run (in / out) | 24,224 / 6,214-6,401 | 27,124 / 6,277-6,812 |
| Cost per run | $0.0055-0.0056 | $0.0059-0.0061 |

All four failures with embeddings are retrieval misses: the relevant chunk is not in the top 3 and the model
refuses (q13, q18, q22) or answers correctly without the exact word the check wants (q01 describes the layers of
the LAT pattern without writing "LAT"). Better retrieval moved the pass rate by two or three questions, and a few
questions differ between retrievers in both directions.

Generator swap, one run each, same retriever (3-large):

| generator | Pass rate | Refusal | Latency p50 / p95 | Tokens (in / out) |
|---|---|---|---|---|
| Claude Haiku 5.5 | 27/31 | 8/8 | 1.23 s / 2.53 s (run 3) | 27,124 / 6,534 |
| OpenAI gpt-5.4-mini | 26/31 | 8/8 | 0.89 s / 1.34 s | 15,967 / 978 |

One run of the OpenAI generator proves the adapter works and nothing about which model is better. Its cost is
not computed because I did not confirm OpenAI's current prices. It needs the harness fix `85bf4c6`
(see Limits).

<details>
<summary><strong>Run details and how the checks work</strong> · BM25 + Haiku three runs, prices, why the checks are strict</summary>

BM25 + Haiku, three runs, in detail:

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

</details>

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

Two judges from two families on the same 20 answers (embeddings 3-large + Haiku, run 1):

| | Claude Sonnet 5.5 | OpenAI gpt-5.4 |
|---|---|---|
| Agreement with the 12 labelled calibration answers | 12/12 | 12/12 |
| Answers fully supported by the retrieved chunks | 18/20 (90%) | 18/20 (90%) |
| Flagged as unsupported | `VIEWPORT` / mobile-size question; Demoblaze signup and login question | `VIEWPORT` / mobile-size question; Devsu-E2E "Compra" scenario count |
| Cost | $0.091 (32,043 in / 2,733 out) | not computed (no confirmed prices); 19,694 in / 1,081 out |

Same score, but not the same answers: the judges agree on 18 of 20 verdicts, and they both flag only the
`VIEWPORT` answer (the one Sonnet also flagged in the earlier run). Each flags one answer the other accepts. A
matching headline number hides that, and it is the reason to read the flagged answers instead of trusting a single
judge's percentage. Neither judge is shown to be right on those two disputed answers: I did not adjudicate them by
hand. Both outputs are in `baselines/evidence/`.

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
- The Sonnet judge is from the same family as the Haiku generator, which can favour its own style. The OpenAI judge
  above removes that overlap for one run, and the two agreed on 18 of 20 verdicts. The two disputed answers were
  not adjudicated by hand.
- Embeddings were measured with two OpenAI models on one corpus of six documents. Nothing here says how they
  compare with BM25 on a larger corpus.
- Generation is not deterministic: pass rate moved between runs here (24 vs 25 of 31) and so did faithfulness.
  Three runs are not enough to put an error bar on anything.
- The corpus is a snapshot (`corpus/manifest.json` records each source and blob sha). There is no script yet that
  re-fetches it, so refreshing it is a manual step.
- With the embeddings retriever, the query embedding is a blocking network call inside the async pipeline, so the
  harness timeout cannot interrupt it. Irrelevant for BM25; relevant before running embeddings in volume.
- The harness's OpenAI adapter sent a parameter newer OpenAI models reject (`max_tokens`); running it live here
  found that, and the fix is commit `85bf4c6` of llm-eval-harness, which this repo now pins. The OpenAI generator
  and judge numbers above were produced with that fix installed from a local checkout of the same code. The
  adapter has been tried on two OpenAI chat models (`gpt-5.4-mini` as generator, `gpt-5.4` as judge).

## Layout

```
rag_eval/   chunker  retrievers (BM25)  embeddings  questions  metrics  retrieval_eval
            pipeline (RagModel)  judge  gate  cli
corpus/     snapshot of the six READMEs + manifest.json
data/       questions.jsonl  judge_calibration.jsonl
baselines/  committed baselines for the gate; evidence/ holds the run and judge summaries behind this README
tests/      63 offline tests
assets/     banner and diagrams used by this README
```

## License

MIT, see [LICENSE](LICENSE).
