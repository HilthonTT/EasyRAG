# Roadmap

Steps for turning EasyRAG from a scaffold into a working RAG system, in order.
Measure after each change: an improvement only counts if the evaluation numbers go up.

## 0. Baseline

- [x] Project scaffold (components, config, CLI, tests, CI)
- [x] Commit the scaffold

## 1. Real models

### Embeddings

- [x] `SentenceTransformerEmbeddings` in `src/easyrag/embeddings/sentence_transformer.py`
      (`uv sync --extra huggingface`): normalized vectors, plain lists, BGE/E5 query prefixes
- [x] `OpenAIEmbeddings`; `HashingEmbeddings` as the no-download default
- [x] Integration test in `tests/integration/test_sentence_transformer.py`

References:
- LangChain `HuggingFaceEmbeddings`: [`libs/partners/huggingface/langchain_huggingface/embeddings/huggingface.py`](https://github.com/langchain-ai/langchain/blob/master/libs/partners/huggingface/langchain_huggingface/embeddings/huggingface.py)
- FlashRAG `STEncoder`: [`flashrag/retriever/encoder.py`](https://github.com/RUC-NLPIR/FlashRAG/blob/main/flashrag/retriever/encoder.py)
- [sbert.net quickstart](https://sbert.net/docs/quickstart.html) and [pretrained models](https://sbert.net/docs/sentence_transformer/pretrained_models.html)

### Generator

- [x] Anthropic, OpenAI (and OpenAI-compatible) and Ollama generators, with streaming
- [x] `embedding.provider` and `generator.provider` wired through `factory.py`

## 2. Evaluation set

- [x] Example set: 56 questions over a fictional 20-document corpus in `examples/eval/`
- [x] Retrieval baseline recorded in [`examples/eval/README.md`](../examples/eval/README.md)
- [x] Retrieval with real embeddings (`sentence_transformer`) and the cross-encoder reranker
      recorded: the reranker lifts hit@1 from 0.929 to 0.982
- [x] Answer baseline with a real generator (`contains_answer`, `f1`, `--judge`), recorded in
      [`examples/eval/README.md`](../examples/eval/README.md): with `claude-haiku-5-5`, default
      config, contains_answer 0.875, judged correct 0.875, faithfulness 0.946. Re-run with
      `uv run python scripts/answer_baselines.py --provider <name> --model <model> --judge`
- [x] Write 20–50 questions about your own documents, with the correct answer and source file,
      as JSONL in `data/` (`scripts/make_eval_set.py` drafts them): 32 questions over
      `data/docs/` in `data/eval.jsonl` (not committed). Retrieval only: hash hybrid hit@1 0.688,
      MRR@4 0.799; `sentence_transformer` + `cross_encoder` hit@1 0.812, MRR@4 0.891
- [x] Retrieval and generation are measured separately:
  - Retrieval: did the right chunk come back? (`hit_rate`, `mrr`; `--retrieval-only` skips the LLM)
  - Generation: was the answer correct? (`exact_match`, `contains_answer`, `f1`)
- [x] LLM judge for answer correctness and faithfulness to the retrieved passages

Most RAG failures are retrieval failures.

## 3. Better retrieval (one change at a time)

- [x] **Chunking:** `RecursiveCharacterSplitter` splits on paragraphs, lines, then sentences
- [x] **Hybrid search:** `BM25Retriever` merged with vector results by reciprocal rank fusion
- [x] **Reranking:** retrieve `fetch_k`, rescore with `CrossEncoderReranker`, keep `top_k`
- [x] **Query rewriting:** HyDE (`pipeline.type: hyde`)
- [x] **Multi-query:** `pipeline.type: multi_query` searches with LLM rewrites, fused by RRF
- [x] **Step-back questions:** `pipeline.type: step_back` also searches a more generic question

## 4. Practical features

- [x] **Persistence:** `easyrag index` saves chunks and vectors; `ask` / `chat` load them
- [x] **Vector database:** `FaissVectorStore` (`vectorstore.provider: faiss`, `--extra faiss`),
      exact `flat` or approximate `hnsw` index for indexes beyond ~100k chunks
- [x] **Index settings:** the manifest records the chunking settings; loading an index built
      with others warns, and `index --update` rebuilds instead of mixing chunks
- [x] **Async API:** `arun`, `abatch`, `astream` (worker threads; native async clients later)
- [x] **Incremental indexing:** `easyrag index --update` re-indexes changed files, adds new ones and
      drops deleted ones; `easyrag remove` drops files (`BasePipeline.update` / `remove`)
- [x] **More loaders:** PDF (`--extra pdf`), HTML
- [x] **Metadata filtering:** `--filter source='*handbook/*'` / `pipeline.filter` restricts every
      search to matching chunks (`easyrag.filters`; exact within the filter for memory and FAISS)
- [x] **Citations:** the model cites `[1]`, `[2]` passages and the CLI lists the sources
- [x] Check citations: `citation_valid` (numbers point at real passages; `ask` warns otherwise)
      and, with `--judge`, `citation_support` (the cited passages support the sentence)
- [x] **Robustness:** retries with backoff for every generator (`generator.max_retries`), on-disk
      embedding and LLM caches (`cache.embeddings`, `cache.llm`; `easyrag.cache`), and parallel
      evaluation (`easyrag eval --workers N`, `pipeline.batch(..., workers=N)`)

## 5. Advanced pipelines

- [x] Multi-step / iterative retrieval (`iterative`, ITER-RETGEN)
- [x] Question decomposition (`self_ask`) and interleaved chain-of-thought retrieval (`ircot`)
- [x] Self-RAG (`self_rag`): the model decides when to retrieve, filters irrelevant passages,
      checks the answer is supported and retries with a rewritten query
- [x] Agent-style RAG (`agent`): a ReAct loop where the model picks its own searches and when to stop

- [x] Measure them with a generator on the long set
      ([`examples/eval-long/README.md`](../examples/eval-long/README.md), `claude-haiku-5-5`,
      judged correct): **`iterative` 0.897** (multi-hop 0.393 → 0.821, ~3× the tokens),
      `agent` 0.828, `self_ask` 0.759, `ircot` 0.741, `self_rag` 0.707, `multi_query` 0.586,
      `naive` 0.621. `self_ask` and `ircot` answers are less faithful to the final passages

Each is a new class in `src/easyrag/pipelines/`, registered in `PIPELINES`. FlashRAG's
[`pipeline/`](https://github.com/RUC-NLPIR/FlashRAG/tree/main/flashrag/pipeline) folder is a good reference.

## 6. More loading, chunking and retrieval

- [x] **Loaders:** Word (`.docx`, no extra package), CSV / TSV and JSON / JSON Lines (one
      document per row or record), source code with its language
- [x] **Chunking:** sizes in tokens (`splitter.length: tokens`), heading-aware Markdown splitting
      with the section in metadata (`markdown`), semantic splitting (`semantic`), code split at
      definitions, small-to-big parent chunks (`splitter.parent_chunk_size`)
- [x] **Contextual retrieval:** an LLM situates each chunk in its document before embedding
      (`splitter.contextual`)
- [x] **Vector databases:** Qdrant, Chroma and pgvector (`vectorstore.provider`)
- [x] **Rerankers:** LLM listwise, hosted Cohere / Voyage / Jina, MMR diversity
      (`reranker.diversity`), chained after any reranker
- [x] **Context compression:** embedding or LLM sentence extraction (`compressor.provider`)
- [x] **Graph retrieval:** an entity co-occurrence graph fused into hybrid search
      (`retriever.graph`), heuristic or LLM entities
- [x] Measure them with real embeddings. Retrieval-only with hashing embeddings
      on the example set (default: hit_rate 1.000, MRR 0.952): `markdown` 0.982 / 0.938, `graph`
      0.982 / 0.914, parent 200 → 1000 0.982 / 0.911, `semantic` 1.000 / 0.932, tokens (120)
      1.000 / 0.915, MMR 0.3 and Qdrant unchanged. That set is near its ceiling, so
      [`examples/eval-long/`](../examples/eval-long/README.md) adds 8 long documents and 58
      questions (31 multi-hop, scored with `recall`). There, with `sentence_transformer`:
      `markdown` lifts hit@1 0.879 → 0.948, the reranker + MMR gives the best MRR (0.945) and
      multi-hop recall (0.839), parent chunks (0.793) and heuristic graph entities hurt
- [x] Measure them with a generator, recorded in
      [`examples/eval-long/README.md`](../examples/eval-long/README.md) (`claude-haiku-5-5`,
      judged correct): default 0.621; the **LLM reranker** 0.845, the best retrieval on the set
      (MRR 0.963, multi-hop recall 0.893) at about five times the tokens; contextual retrieval
      0.672; LLM graph entities 0.603; **LLM compression 0.466**: it judges each passage alone,
      so multi-hop questions lose half their evidence (21 of 58 got no passages)
- [x] **Stemming:** `retriever.stemming` (Porter) for BM25. Retrieval-only, hashing embeddings:
      small set MRR 0.952 → 0.970; long set MRR 0.914 → 0.886 and multi-hop recall
      0.821 → 0.750; multimodal unchanged. Off by default

## 7. Tables, equations and images (after RAG-Anything)

- [x] **Elements:** tables, display equations and images become chunks of their own
      (`multimodal.tables` / `equations` / `images`), never split mid-way; the text keeps a marker.
      Markdown, HTML, Word (equations converted from OMML to LaTeX), image files, and pictures in
      PDFs
- [x] **Docling parser:** PDF tables, equations and figures, plus `.pptx` and `.xlsx`
      (`multimodal.parser: docling`)
- [x] **Descriptions:** an LLM describes each table and equation and a vision model each image
      while indexing (`multimodal.describe`, `vision.*`)
- [x] Show retrieved images to a vision-capable generator when answering, not only their
      descriptions (`multimodal.answer_images`; every pipeline's final answer, streamed too)
- [x] An evaluation set with questions answered by tables and figures, to measure all of this:
      [`examples/eval-multimodal/`](../examples/eval-multimodal/README.md), 36 questions with a
      `modality` field, scored per kind with `element_hit`. Retrieval baseline recorded: tables
      are found (0.938 at top 2), equations are not (0.000; bare LaTeX shares no words with the
      question), images by their captions
- [x] Answer baseline on the multimodal set with a vision model, recorded in
      [`examples/eval-multimodal/README.md`](../examples/eval-multimodal/README.md)
      (`claude-haiku-5-5`, judged correct): 0.611 without descriptions (images 0 of 8,
      equations 1 of 6), 0.972 with `multimodal.describe` (every image and equation question
      right). `answer_images` adds nothing on top of descriptions on this set

