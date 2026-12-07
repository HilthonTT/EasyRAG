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

### Changed

- The `all` extra now includes `images` (Pillow, for pictures inside PDFs).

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
