# Architecture

EasyRAG is split into small components, each defined by an abstract base class in its
own subpackage. A pipeline wires them together.

```
Documents ─► Loader ─► Splitter ─► Enrichers ─► Embeddings ─► VectorStore
                                   (optional)                     │
Question ──────────────────────► Retriever ◄──────────────────────┘
                                     │
                          Reranker ─► Compressor (both optional)
                                     │
                                     ▼
                            Prompt ─► Generator ─► Answer
```

| Package        | Base class        | Built-in implementations |
| -------------- | ----------------- | ------------------------ |
| `loaders`      | `BaseLoader`      | `TextLoader`, `CodeLoader`, `PDFLoader`, `HTMLLoader`, `DocxLoader`, `CSVLoader`, `JSONLoader`, `DirectoryLoader` |
| `splitters`    | `BaseSplitter`    | `RecursiveCharacterSplitter` (language-aware for code), `CharacterSplitter`, `MarkdownSplitter`, `SemanticSplitter`, `ParentChildSplitter` |
| `enrichers`    | `BaseEnricher`    | `ContextualEnricher`, `EntityEnricher` |
| `embeddings`   | `BaseEmbeddings`  | `HashingEmbeddings`, `SentenceTransformerEmbeddings`, `OpenAIEmbeddings`, `FakeEmbeddings` (tests) |
| `vectorstores` | `BaseVectorStore` | `InMemoryVectorStore` (saved as NumPy `.npz`), `FaissVectorStore` (`flat` or `hnsw`), `QdrantVectorStore`, `ChromaVectorStore`, `PgVectorStore` |
| `retrievers`   | `BaseRetriever`   | `VectorRetriever`, `BM25Retriever`, `GraphRetriever`, `HybridRetriever` (reciprocal rank fusion), `ParentDocumentRetriever` |
| `rerankers`    | `BaseReranker`    | `CrossEncoderReranker`, `LLMReranker`, `APIReranker` (Cohere, Voyage, Jina), `MMRReranker`, `RerankerChain` |
| `compressors`  | `BaseCompressor`  | `EmbeddingCompressor`, `LLMCompressor` |
| `generators`   | `BaseGenerator`   | `EchoGenerator`, `AnthropicGenerator`, `OpenAIGenerator`, `OllamaGenerator` |
| `pipelines`    | `BasePipeline`    | `NaiveRAGPipeline`, `HyDEPipeline`, `MultiQueryPipeline`, `StepBackPipeline`, `IterativeRAGPipeline`, `SelfAskPipeline`, `IRCOTPipeline`, `SelfRAGPipeline`, `AgentPipeline` |
| `evaluation`   | —                 | `evaluate`; metrics `exact_match`, `contains_answer`, `token_f1`, `hit_rate`, `recall_at_k`, `reciprocal_rank`, `citation_validity`; `LLMJudge` |

`factory.py` builds every component from the config (`configs/default.yaml`), and
`build_pipeline` picks the pipeline class by `pipeline.type`. If a reranker is configured,
`BasePipeline.retrieve` fetches `reranker.fetch_k` candidates and reranks them down to `top_k`.
`BasePipeline.save` / `load` write the chunks and vectors to `pipeline.index_dir`, and re-embed
when the saved embedding model differs from the configured one. Vector files load into either
store, so switching `vectorstore.provider` does not re-embed.

`BasePipeline.update(documents)` refreshes an index in place: chunks of a source file that are
not in its new version are removed from every retriever, new chunks are added, and an unchanged
file is not re-embedded. `remove(sources)` and `remove_missing(root)` drop files. The CLI exposes
these as `easyrag index --update` and `easyrag remove`. Changing any part of a file re-embeds the
whole file, because chunk ids derive from the document id, which derives from its content.

## Indexing and retrieval extras

- **Enrichers** run once, on chunks new to the index, before they are embedded, and their output
  is saved with the index: loading an index or `index --update` on unchanged files calls no LLM.
  An enriched chunk keeps the id of the chunk it came from, so updates still recognise it.
  `splitter.contextual` adds `ContextualEnricher`, `splitter.keywords` / `splitter.questions`
  add `KeywordEnricher` / `QuestionEnricher` (in that order, after the context), and
  `retriever.graph_entities: llm` adds `EntityEnricher`.
- **RAPTOR** (`splitter.raptor`, `easyrag/raptor.py`): unlike enrichers, it adds chunks.
  `BasePipeline._resummarize` rebuilds a source's summary chunks whenever that source gains or
  loses chunks (`index`, `update`, `remove`), from all of its current chunks; summaries carry
  `metadata["raptor_level"]` and `["raptor_children"]` and the source's `source`, so `remove`
  drops them with the file, and `update` never counts them as stale. Clustering is seeded
  k-means, so unchanged chunks give the same prompts and `cache.llm` replays them.
- **Parent-child** (`splitter.parent_chunk_size`): children carry their parent's id and text in
  their metadata, so `chunks.jsonl` needs nothing extra; `ParentDocumentRetriever` wraps the
  configured retriever and swaps children for parents, so every pipeline, filter and fusion step
  works on parents.
- **Graph** (`retriever.graph`): `GraphRetriever` is one more leaf in the hybrid fusion. It
  rebuilds from chunk text and metadata on load, like BM25.
- **Fusion** (`retriever.fusion`): `HybridRetriever` merges its leaves by RRF or by
  `weighted_score_fusion`; BM25 weighs `2 * keyword_weight`, vector search
  `2 * (1 - keyword_weight)` and the graph 1, so the defaults reproduce plain RRF.
- **Reranking**: `reranker.provider` is one stage; `reranker.diversity > 0` appends MMR, chained
  by `RerankerChain`. **Compression** runs last, after reranking, in `BasePipeline.retrieve` (and
  in multi-query's fused retrieval).
- **Database stores** (`vectorstores/external.py`): Qdrant, Chroma and pgvector hold the vectors;
  `chunks.jsonl` still holds the chunks, and `vectors_<i>.npz` only the chunk ids. `load` checks
  those ids against the database and the pipeline re-embeds if they disagree; a fresh index
  empties the collection first. A `.npz` written by the in-memory or FAISS store is copied into
  the database on load, so switching to one needs no re-embedding.

`BaseRetriever.leaves()` lists the retrievers that hold an index (looking through hybrid and parent
wrappers); `save` / `load` persist each leaf vector retriever's store and rebuild the others.

## Pipelines

| `pipeline.type` | Class                  | How it combines retrieval and generation |
| --------------- | ---------------------- | ---------------------------------------- |
| `naive`         | `NaiveRAGPipeline`     | Retrieve once, then generate (streams) |
| `hyde`          | `HyDEPipeline`         | Search with an LLM-written hypothetical answer |
| `multi_query`   | `MultiQueryPipeline`   | Search with the question and `num_queries` LLM rewrites, fused by rank |
| `step_back`     | `StepBackPipeline`     | Also search an LLM-written, more generic "step-back" question, fused by rank |
| `iterative`     | `IterativeRAGPipeline` | Re-retrieve with the question plus the previous answer, up to `max_iterations` rounds; stops once the passages stay the same |
| `self_ask`      | `SelfAskPipeline`      | The model asks follow-up questions, each answered from retrieval |
| `ircot`         | `IRCOTPipeline`        | One reasoning sentence per step, each used as the next search query |
| `self_rag`      | `SelfRAGPipeline`      | Decide whether to retrieve, drop irrelevant passages, check support, retry with a rewritten query |
| `agent`         | `AgentPipeline`        | ReAct loop: the model chooses `search[query]` or `finish[answer]` each step |

The multi-step pipelines (`iterative` and below) retrieve based on generated text, so
`easyrag eval --retrieval-only` refuses them. `self_rag` and `agent` use plain-text protocols
(`Retrieve: yes`, `Action: search[...]`), so they work with every generator; a reply they cannot
parse falls back to plain retrieve-then-generate.

## Chat

`Conversation` wraps any pipeline for multi-turn chat (`easyrag chat`). Before each follow-up,
the LLM rewrites it as a standalone question using the last `pipeline.chat_history` turns
("Who leads it?" becomes "Who leads Nimbus?"), and the pipeline searches for and answers that
question. Follow-ups about the conversation itself ("make that shorter", "thanks!") need no
search: the LLM writes `NO_SEARCH` instead of a question, and the reply is written from the
transcript alone, with no passages. The CLI prints the rewritten question when it differs, or
that it answered without a search; `/new` clears the history.

## Citations

The system prompt asks the model to cite passages as `[1]`, `[2][3]`. `easyrag ask` warns when a
cited number points at no passage. In `easyrag eval`, `citation_valid` is the share of cited
numbers that exist, and with `--judge`, `citation_support` is the share of cited sentences whose
cited passages support them (ALCE citation recall, one judge call per cited sentence).

## Adding a component

1. Create a module in the matching subpackage, e.g. `src/easyrag/embeddings/openai.py`.
2. Subclass the base class and implement its abstract methods.
3. Import optional third-party packages *inside* the class, so the core install stays light,
   and add the dependency to an extra in `pyproject.toml`.
4. Export it from the subpackage `__init__.py` and add tests under `tests/unit/`.
