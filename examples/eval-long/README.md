# Long-document evaluation set

A harder benchmark for comparing EasyRAG chunking and retrieval settings: 8 long documents about
**Harrowmere Valley Railways (HVR)**, a made-up regional rail operator in the fictional county of
Carrow Vale, and 58 questions in [`questions.jsonl`](questions.jsonl).

| Document | Type | Words |
| -------- | ---- | ----- |
| `operations/operations-manual.md` | Operations manual (control, crew, depots, weather) | ~2,800 |
| `company/annual-report-2025.md` | Annual report and accounts | ~2,600 |
| `safety/track-safety-standard.md` | Track safety standard HVR-SS-014 | ~2,700 |
| `people/staff-handbook.md` | HR policy handbook | ~2,600 |
| `safety/incident-reviews.md` | Collection of seven incident investigations | ~2,700 |
| `projects/eastern-line-electrification.md` | Project history | ~2,700 |
| `procurement/supplier-overview.md` | Supplier and contract overview | ~2,600 |
| `engineering/kestrel-specification.md` | Train technical specification | ~2,600 |

## Why this set exists

The [basic set](../eval/README.md) has 20 short documents, each about one topic, and mostly
single-hop questions, so every reasonable retriever scores close to the ceiling. This set is
built to separate settings that only matter on long, dense documents: heading-aware Markdown
splitting, semantic splitting, chunk sizes, parent chunks, graph retrieval, MMR and rerankers.

- **Long documents with many sections.** Each document is 2,500–2,800 words with nested `##`/`###`
  headings and tables, so the right chunk has to be found inside a document, not just the right
  file.
- **Multi-hop questions.** 28 questions need facts from two documents (for example, "Which
  company built the train that derailed at Gorse Cutting?" needs the incident review for the unit
  number and the supplier overview for the builder), and three more need two distant sections of
  the same document. Every document needed for the answer is listed in `sources`.
- **Near-duplicate facts.** The documents repeat numbers in different contexts on purpose: there
  are several "48 hours" rules (preliminary incident reports, rest after night shifts, diesel
  deliveries, flood restriction reviews, pantograph inspections, spares supply), several "12
  months" rules (warnings, probation, traction knowledge, defects liability, medicals, data
  retention), and many "30 mph", "eight roads" and "24 months" facts. A retriever that matches
  numbers or surface words picks the wrong passage.
- **Paraphrased questions.** Many questions use different words from the documents ("How heavy,
  empty, is…" for "tare weight"; "changing from nights to days" for "switching from night shifts
  to day shifts"), which favours real embeddings and rerankers over pure keyword matching.

The organisation, people, places and suppliers are all invented, so no model knows the answers
from its training data.

## Running it

```bash
# Retrieval only: no LLM needed
uv run easyrag eval examples/eval-long/questions.jsonl --docs examples/eval-long/docs --retrieval-only

# Full answers (set generator.provider first), optionally graded by an LLM judge
uv run easyrag eval examples/eval-long/questions.jsonl --docs examples/eval-long/docs --judge --output results.json
```

Change one setting at a time with environment variables, e.g. `EASYRAG_RETRIEVER_METHOD=bm25` or
`EASYRAG_RETRIEVER_TOP_K=1`. For multi-hop questions, `eval` reports `recall`: the share of the
listed sources that were retrieved (averaged over the 28 questions with two source files), where
`hit_rate` is satisfied by either one. Answers are short strings and each question lists several
phrasings ("12 months", "twelve months"); at least one of them appears verbatim (ignoring case,
punctuation and articles) in the listed source documents.

`tests/unit/test_eval_set.py` checks every source names one file and an accepted answer appears
in the sources. Run it after editing the set.

## Baseline

Retrieval only, 2026-12-05, one change at a time from the default config (hybrid search, chunk
size 500, overlap 50). `hit@1` is a separate run with `top_k: 1`; the rest are at `top_k: 4`.
`hash` = hashing embeddings, `st` = `sentence_transformer` (`BAAI/bge-small-en-v1.5`), `rerank`
= `cross_encoder` (`BAAI/bge-reranker-base`, `fetch_k: 20`).

| Setting | hash hit@1 | hash MRR@4 | hash recall@4 | st hit@1 | st MRR@4 | st recall@4 |
| ------- | ---------- | ---------- | ------------- | -------- | -------- | ----------- |
| default | 0.879 | 0.914 | 0.821 | 0.879 | 0.898 | 0.786 |
| `splitter.method: markdown` | **0.931** | 0.899 | 0.696 | **0.948** | 0.937 | 0.768 |
| `splitter.method: semantic` | 0.879 | 0.905 | 0.786 | 0.897 | 0.917 | 0.750 |
| tokens, 120 / 12 | 0.879 | 0.895 | 0.821 | 0.879 | 0.905 | 0.821 |
| parent chunks 200 → 1000 | 0.741 | 0.836 | 0.696 | 0.793 | 0.885 | 0.750 |
| `retriever.graph: true` | 0.879 | 0.842 | 0.750 | 0.862 | 0.826 | 0.768 |
| MMR (`reranker.diversity: 0.3`) | 0.862 | 0.909 | 0.768 | 0.828 | 0.895 | 0.804 |
| `rerank` | 0.897 | 0.927 | **0.839** | 0.914 | 0.944 | 0.804 |
| `rerank` + MMR 0.3 | 0.897 | **0.928** | **0.839** | 0.914 | **0.945** | **0.839** |

`hit_rate@4` was 0.948–1.000 everywhere. Hybrid search fetches `top_k` from each retriever before
fusing, so a `top_k: 1` run is not the first row of a `top_k: 4` run: hit@1 can exceed MRR@4.

What this shows:

- **Unlike the basic set, settings now differ.** hit@1 ranges from 0.74 to 0.95; on the basic set
  the same changes all scored a hit rate of 0.98–1.00.
- **Heading-aware Markdown splitting finds the single right passage best** (hit@1 0.879 → 0.948
  with `st`): a chunk that starts with its section path matches questions about that section.
  But its smaller chunks hurt multi-hop recall with hashing embeddings (0.821 → 0.696).
- **The reranker improves hit@1, MRR and recall** with both embeddings, and MMR on top of it lifts multi-hop recall with real
  embeddings (0.804 → 0.839) by not filling all four slots from one file. MMR without a reranker
  costs hit@1.
- **Parent chunks hurt here** (hit@1 0.741 / 0.793): returning 1,000-character parents of
  200-character children trades precision for context, and these questions want one fact.
- **Graph retrieval lowers MRR.** The heuristic entities (capitalised names) are shared by most
  chunks of a single-company corpus, so the graph adds noise. LLM entities
  (`retriever.graph_entities: llm`) do not fix it (see Answers below).
- Real embeddings help most once combined with Markdown splitting or reranking; alone they are
  level with hashing (the questions still share many words with the documents).

### Answers

Default config (hashing embeddings, hybrid, chunk size 500), `naive` pipeline, one LLM-powered
option at a time. Generator, judge and every indexing / reranking LLM call:
`anthropic:claude-haiku-5-5`, 2026-12-09, from `scripts/answer_baselines.py --judge`. Retrieval
columns are measured on the passages the generator receives (after reranking or compression).

| Setting | hit@4 | MRR@4 | recall@4 | contains_answer | judge correct | faithfulness | citation_support |
| ------- | ----- | ----- | -------- | --------------- | ------------- | ------------ | ---------------- |
| default | 0.983 | 0.914 | 0.821 | 0.638 | 0.621 | 0.948 | 0.854 |
| `splitter.contextual: true` | 0.966 | 0.897 | 0.732 | 0.724 | 0.672 | **1.000** | 0.904 |
| `reranker.provider: llm` | **1.000** | **0.963** | **0.893** | **0.845** | **0.845** | 0.879 | 0.830 |
| `compressor.provider: llm` | 0.621 | 0.621 | 0.196 | 0.534 | 0.466 | 0.914 | 0.878 |
| `retriever.graph_entities: llm` | 0.983 | 0.838 | 0.750 | 0.603 | 0.603 | 0.983 | **0.912** |

What this shows:

- **The LLM reranker is the best single option** (the `iterative` pipeline below beats it):
  judged correctness 0.621 → 0.845, and the best
  retrieval of any setting on this set, also ahead of the cross-encoder (MRR 0.963 vs 0.927 with
  hashing embeddings). It is also the most expensive: one listwise call over `fetch_k` passages
  per question, roughly five times the input tokens of the default run.
- **Contextual retrieval helps answers a little** (0.621 → 0.672) though retrieval scores drop
  slightly: the situating sentence makes chunks easier to answer from, not easier to rank. It
  costs one LLM call per chunk at indexing time.
- **LLM compression hurts badly on multi-hop questions.** Each passage is judged alone against
  the whole question, so a passage holding only half of a two-document answer is dropped as
  irrelevant: 21 of 58 questions reached the generator with no passages at all. Use it only for
  single-hop questions, or not at all.
- **LLM graph entities do not rescue graph retrieval** (MRR 0.838, below the default 0.914), so
  the graph's problem here is the single-company corpus, not the entity extractor.
- With the default config, 17 of the 22 wrong answers are multi-hop questions. In 7 of them a
  source file was not retrieved; in the other 10 both files were, but not the passages that link
  the two hops (`recall` counts files). Faithfulness stays near 0.95: the model says it cannot
  answer rather than inventing one.

Single runs with a small set: differences of a few hundredths (one or two questions) are noise.
`--cache` replays identical prompts without counting them, so the script's token column is not
comparable across runs (the reranker comparison above is a lower bound).

### Multi-step pipelines

Same config and model, `pipeline.type` changed, 2026-12-09, run without `--cache` so tokens are
comparable. Judged correctness overall, then on the 28 multi-hop and 30 single-hop questions;
tokens are the answering side (search planning, rewrites and the answer, not the judge).

| `pipeline.type` | judge correct | multi-hop | single-hop | recall@4 | faithfulness | LLM calls | input tokens |
| --------------- | ------------- | --------- | ---------- | -------- | ------------ | --------- | ------------ |
| `naive` | 0.621 | 0.393 | 0.833 | 0.821 | 0.948 | 58 | 44k |
| `multi_query` | 0.586 | 0.321 | 0.833 | 0.714 | 0.931 | 116 | 49k |
| `self_rag` | 0.707 | 0.464 | 0.933 | 0.625 | **0.966** | 268 | 118k |
| `ircot` | 0.741 | 0.643 | 0.833 | 0.870 | 0.684 | 81 | 73k |
| `self_ask` | 0.759 | 0.643 | 0.867 | 0.893 | 0.724 | 270 | 206k |
| `agent` | 0.828 | 0.679 | **0.967** | 0.875 | 0.897 | 174 | 150k |
| **`iterative`** | **0.897** | **0.821** | **0.967** | **0.911** | 0.948 | 174 | 136k |

What this shows:

- **`iterative` (ITER-RETGEN) is the best setting measured on this set**: judged correctness
  0.621 → 0.897, and multi-hop 0.393 → 0.821, ahead of the LLM reranker (0.845) for less
  (about three times the default's input tokens, against five). It searches again with the
  draft answer, which names the entity the second hop needs.
- **`agent` is second** (0.828) and best with `iterative` on single-hop questions, at similar
  cost. **`self_ask` and `ircot`** help multi-hop questions (0.643) but their answers draw on their
  own intermediate steps, so the judge finds more claims the final passages don't support
  (faithfulness ~0.7; 12 of 16 and 13 of 18 such answers were still correct). `ircot` is the
  cheapest multi-step pipeline, but an answer taken from its "So the answer is:" step has no
  citations (4 of 57 answers cite).
- **`self_rag` helps single-hop questions only**: it filters passages it judges irrelevant, which
  drops half-relevant multi-hop evidence (recall 0.625), like the LLM compressor.
- **`multi_query` does not help**: rewrites of the whole question still look for one fact.
- `ircot` and `agent` were scored question by question (the same `evaluate` and judge): Claude
  occasionally declines a request with `stop_reason: "refusal"`, which raised and stopped a whole
  `evaluate` run at the time (it now scores the question as wrong and goes on). `ircot` had one such question (scored as wrong); `agent` had none in the
  scored run.
