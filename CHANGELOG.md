# Changelog

All notable changes to EasyRAG. The format follows [Keep a Changelog](https://keepachangelog.com/),
and versions follow [Semantic Versioning](https://semver.org/) (before 1.0, minor versions may
change the API).

## [Unreleased]

### Added

- `retriever.stemming`: BM25 with the Porter stemmer, so "returns" matches "returned". Off by
  default: it helps the small example set and hurts the long one (see the roadmap).
- The index manifest records the settings that made its chunks. Loading an index built with other
  settings warns (`IndexSettingsWarning`, `pipeline.settings_changes()`), and
  `easyrag index --update` rebuilds instead of mixing old and new chunks.
- Async API: `pipeline.arun`, `abatch` and `astream`.
- `BasePipeline.clear()` removes every chunk.
- `scripts/answer_baselines.py`: answer-quality baselines on the three example sets with a real
  generator, in one table.

- Answer-quality baselines with `claude-haiku-5-5` and the LLM judge in the three example sets'
  READMEs: the LLM reranker is the best option on the long set, `multimodal.describe` makes
  images and equations answerable, and LLM compression hurts multi-hop questions.
- `scripts/answer_baselines.py` runs the multi-step pipelines on the long set
  (`long/multi_query`, `iterative`, `self_ask`, `ircot`, `self_rag`, `agent`). `iterative` is
  the best setting measured there: judged correctness 0.621 → 0.897.

### Changed

- The `iterative` pipeline stops before `max_iterations` when a round finds the same passages as
  the one before, which saves LLM calls. The recorded baselines always ran every round.
- One failed question (a declined request, a timeout) no longer stops an evaluation: its answer
  scores 0 and the report says why (`EvalReport.failed`). A failed judge call only leaves out that
  metric (`EvalReport.ungraded`). `evaluate` raises `RuntimeError` if every question fails.
- The `all` extra now includes `images` (Pillow, for pictures inside PDFs).

### Fixed

- `scripts/answer_baselines.py` showed no judged-correctness column (it looked for
  `correctness`; the metric is `judge_correct`) and now also shows `citation_support`.
- `ircot` with Claude: the model declined 56 of 58 questions in the evaluation set
  (`stop_reason: "refusal"`) because the prompt asked for its "thoughts" and "reasoning". The
  prompt now asks for steps toward the answer, and declines are rare (1 in 58).
- `easyrag index` and `remove` deleted every unused file in `multimodal.media_dir`, including
  files EasyRAG had not written. Now only its own images are pruned.
- HTML tables read as elements lost cells when `</td>` or `</tr>` was left out (valid HTML), lost
  the whole table when the file ended inside it, and took in the text of scripts and styles.
- JPEGs with more than 64 KB of metadata were skipped, tables inside indented, nested or unclosed
  code blocks were extracted, and one undecodable image made a whole PDF fail to load.
- `easyrag index <file>` reports a corrupt file instead of crashing, and refuses images, Office
  files and other binaries it cannot read instead of indexing them as garbage text.
- `easyrag chat` keeps the session when an answer fails (a declined request, a network error).
- `multi_query` cut a leading decimal from a query ("3.5 inch" became "5 inch"), and `self_rag`
  read "none of the 4 passages" as "passage 4 is relevant".
- The LLM cache replayed Ollama answers made with another `max_tokens`. Cached Ollama answers are
  made again once.
- `contains_answer` matches whole words: "30" no longer counts as found in "300 days". The
  recorded baselines were measured with the old, more lenient rule.
- Hybrid search no longer pads its results with those of a retriever whose weight is 0
  (`retriever.keyword_weight` 0 or 1).

### Security

- Lockfile: `filelock` 4.2.4 → 4.4.1 and the OpenTelemetry packages 1.45.1 → 1.46.1 (pulled in
  by `chromadb` and `anthropic`), for published vulnerabilities fixed in those versions.

### Removed

- Python 3.10 support: EasyRAG now needs Python 3.11 or later. `filelock`'s vulnerability fixes
  need 3.11, so a 3.10 install could not get them.

## [0.1.0]

The first version, unreleased on PyPI. Highlights:

- Swappable components for every stage: loaders (text, Markdown, PDF, HTML, Word, CSV, JSON,
  code, images, Docling), splitters (recursive, Markdown, semantic, token-based, parent chunks),
  embeddings (hashing, Sentence Transformers, OpenAI, Ollama), vector stores (memory, FAISS,
  Qdrant, Chroma, pgvector), retrievers (BM25, vector, hybrid, entity graph), rerankers
  (cross-encoder, LLM, Cohere, Voyage, Jina, MMR), compressors and generators (Anthropic,
  OpenAI-compatible, Ollama).
- Pipelines: naive, HyDE, multi-query, step-back, iterative, self-ask, IRCoT, Self-RAG and agent.
- Indexing extras: contextual retrieval, LLM keywords and questions, RAPTOR summaries, tables,
  equations and images as chunks of their own with LLM descriptions.
- Persistence with incremental updates, metadata filters, citations and citation checks, retries,
  on-disk embedding and LLM caches.
- Evaluation: hit rate, MRR, recall, element hit, exact match, contains-answer, F1, an LLM judge,
  and three example sets (`examples/eval`, `eval-long`, `eval-multimodal`).
- CLI: `easyrag index`, `ask`, `chat`, `eval`, `remove`.
