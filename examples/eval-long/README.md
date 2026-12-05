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
  (`retriever.graph_entities: llm`) are not measured; they need a generator.
- Real embeddings help most once combined with Markdown splitting or reranking; alone they are
  level with hashing (the questions still share many words with the documents).

Answer quality, and LLM-dependent features (contextual retrieval, LLM rerankers, LLM
compression, LLM graph entities), have no baseline yet: they need a real generator.
