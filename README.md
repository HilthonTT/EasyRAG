<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.svg">
    <img alt="EasyRAG: modular retrieval-augmented generation in Python" src="assets/banner-light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/HilthonTT/EasyRAG/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/HilthonTT/EasyRAG/actions/workflows/ci.yml/badge.svg"></a>
  <img alt="Python 3.11+" src="https://img.shields.io/badge/python-3.11%2B-BB5015?logo=python&logoColor=white">
  <a href="https://docs.astral.sh/uv/"><img alt="uv" src="https://img.shields.io/badge/managed%20with-uv-201C19"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-74675B"></a>
  <a href="https://github.com/HilthonTT/EasyRAG/stargazers"><img alt="GitHub stars" src="https://img.shields.io/github/stars/HilthonTT/EasyRAG?style=flat&color=BB5015"></a>
</p>

<p align="center">
  A simple, modular toolkit for Retrieval-Augmented Generation (RAG) research in Python.
</p>

Every stage of the pipeline (loading, splitting, embedding, storing, retrieving and generating)
is a small swappable component behind an abstract base class, so you can try new methods
without rewriting everything else.

## Installation

```bash
git clone https://github.com/HilthonTT/EasyRAG.git
cd EasyRAG
uv sync
```

Optional extras: `uv sync --extra openai`, `--extra anthropic`, `--extra huggingface`,
`--extra pdf`, `--extra faiss`, `--extra qdrant`, `--extra chroma`, `--extra pgvector`,
`--extra tokens`, `--extra images` (pictures inside PDFs), or `--extra all`. Docling, for tables,
equations and figures in PDFs, is separate because it is large: `--extra docling`.

## Quickstart

```python
from easyrag import Document, NaiveRAGPipeline

pipeline = NaiveRAGPipeline.from_config()
pipeline.index([Document(content="Paris is the capital of France.")])

response = pipeline.run("What is the capital of France?")
print(response.answer)
```

From the command line:

```bash
uv run easyrag index examples/data      # build and save the index
uv run easyrag index --update examples/data  # later: re-index changed files, drop deleted ones
uv run easyrag remove examples/data/sample.txt  # drop one file from the index
uv run easyrag ask "What is RAG?"       # or: easyrag ask --docs examples/data "What is RAG?"
uv run easyrag chat                     # interactive; remembers earlier turns (/new resets)
uv run easyrag eval data/eval.jsonl     # score retrieval and answers on a question set
```

To try evaluation without your own data, use the example benchmark in
[examples/eval/](examples/eval/README.md):
`uv run easyrag eval examples/eval/questions.jsonl --docs examples/eval/docs --retrieval-only`.
It is small and easy; [examples/eval-long/](examples/eval-long/README.md) has long documents and
multi-hop questions (scored with `recall`: were all the needed files found?), which separate
chunking and retrieval settings that the small set cannot.
`scripts/answer_baselines.py --provider <name> --model <model> --judge` scores answers on all three
sets, including the LLM-powered options and the multimodal settings, and prints one table.

Pipelines (`pipeline.type`): `naive`, `hyde`, `multi_query`, `step_back`, `iterative`, `self_ask`,
`ircot`, `self_rag` and `agent`. For example,
`EASYRAG_PIPELINE_TYPE=self_ask uv run easyrag ask "..."`.

To search only part of the index, filter on chunk metadata (`source`, `page`, or anything your
loader sets). Globs are allowed, a repeated key accepts any of its values, and different keys must
all match:

```bash
uv run easyrag ask --filter "source=*handbook/*" "How many vacation days do I get?"
uv run easyrag ask --filter "source=*manual.pdf" --filter page=3 --filter page=4 "..."
```

In Python, set `pipeline.filter = {"source": "*handbook/*"}` (or pass `filter=` to
`from_config`); every search the pipeline makes, including rewrites and follow-ups, is restricted.
A callable `chunk -> bool` works too, and retrievers accept `retrieve(query, top_k, filter=...)`.

From async code (a web server, a notebook), `await pipeline.arun(question)`,
`await pipeline.abatch(questions, concurrency=4)` and `contexts, pieces = await
pipeline.astream(question)` (then `async for piece in pieces`) keep the event loop free; each
runs the model and search calls in worker threads.

## Loading

`easyrag index <folder>` reads `.txt`, `.md`, `.rst`, `.pdf` (`--extra pdf`), `.html`, `.docx`,
`.csv` / `.tsv`, `.json` / `.jsonl` and source code (`.py`, `.js`, `.ts`, `.go`, `.rs`, `.java`,
`.cs`, `.cpp` and more). Each CSV row and JSON record becomes its own document, written as
`field: value` lines (`metadata["row"]` / `["record"]`); Word headings become Markdown headings;
code records its `language`. Hidden folders (`.git`, `.venv`, `.rag_index`), `node_modules` and
`__pycache__` are skipped.

## Chunking

| Setting | What it does |
| ------- | ------------ |
| `splitter.method: recursive` (default) | Paragraphs, then lines, sentences, words; code splits between functions and classes |
| `splitter.method: markdown` | Never crosses a heading; each chunk starts with, and records, its section (`metadata["section"]`, e.g. `Leave > Parental leave`, so `--filter "section=*Parental*"` works) |
| `splitter.method: semantic` | Breaks where the topic shifts, judged by the embedding model (`breakpoint_percentile`) |
| `splitter.length: tokens` | Measures `chunk_size` in tokens (`--extra tokens`), or with your embedding model's tokenizer (`splitter.tokenizer: BAAI/bge-small-en-v1.5`) |
| `splitter.parent_chunk_size: 2000` | Small-to-big: searches small chunks, gives the generator the larger section around each |
| `splitter.contextual: true` | Contextual retrieval: an LLM writes a sentence placing each chunk in its document, which is embedded and searched with it (one LLM call per new chunk; turn on `cache.llm`) |
| `splitter.keywords: 5` | An LLM adds search keywords, synonyms included, to each chunk ("Keywords: PTO; vacation; ..."), so a question can match words the text never uses (one LLM call per new chunk) |
| `splitter.questions: 3` | An LLM adds questions each chunk answers; a user's question matches a written question better than the statement answering it (one LLM call per new chunk) |
| `splitter.raptor: true` | RAPTOR: clusters each file's chunks by embedding and indexes an LLM summary of each cluster, then summaries of summaries (`raptor_levels`, `raptor_cluster_size`), so questions about a whole document can match. Rebuilt for a file when its chunks change |

## Tables, equations and images

Turn these on to index each table, display equation and image as a chunk of its own, as
[RAG-Anything](https://github.com/HKUDS/RAG-Anything) does. The text keeps a marker in its place
(`[Table 2: Office locations]`), and the element chunk is never cut mid-way: a table keeps its
header row (a long one is split between rows, repeating the header), an equation stays whole.

```yaml
multimodal:
  tables: true     # Markdown tables, HTML <table>, Word tables, Docling's PDF tables
  equations: true  # $$...$$ and \[...\], display MathML, Word equations (converted to LaTeX)
  images: true     # .png/.jpg/.gif/.webp files, local images linked from Markdown and HTML,
                   # pictures in Word files and PDFs (saved to <index_dir>/media)
  describe: true   # an LLM describes each element while indexing; a vision model each image
```

| Setting | What it does |
| ------- | ------------ |
| `multimodal.describe: true` | One LLM call per element: a table gets a summary of what its rows and columns say, an equation an explanation, an image a description of what it shows (diagram, chart, text in it). The description is put under the element's label, so "which office is the largest" finds a table of names and numbers, and a chart is found by what it shows rather than its file name. Turn on `cache.llm` so re-indexing does not pay again |
| `vision.provider` | The model that looks at images; empty uses `generator`. Anthropic and OpenAI models read images; with Ollama, pick a vision model (`vision.provider: ollama`, `vision.model: llava`) |
| `multimodal.parser: docling` | Reads `.pdf`, `.docx`, `.pptx` and `.xlsx` with [Docling](https://github.com/docling-project/docling) (`uv sync --extra docling`; it downloads its models on first use): PDF tables with their structure, equations as LaTeX and figures with captions, which pypdf cannot find. The built-in PDF loader only extracts the pictures (`--extra images`) |
| `multimodal.min_image_size: 32` | Skips images smaller than this many pixels on either side (icons, bullets, rules) |
| `multimodal.answer_images: 2` | When answering, also shows the generator the pictures of up to this many retrieved image chunks, not only their captions and descriptions, so it can read a value off a chart. The prompt says which passage each image belongs to. Needs a vision-capable `generator`; ignored when the generator cannot read images. Every pipeline uses it for its final answer |

To measure all of this, use the example set in
[examples/eval-multimodal/](examples/eval-multimodal/README.md): questions answered by tables,
equations and figures, scored per kind with `element_hit` (did the table itself come back, not
just its file?). Add `"modality": "table"` (or `equation`, `image`, `text`) to the questions of
your own set to get the same breakdown.

Sources list element chunks with their kind, e.g. `report.pdf p.3 (table)`, and the prompt labels
them too. In Python, pass the options to the loader:
`DirectoryLoader("docs", elements=ElementOptions(tables=True, equations=True))`, or build it from
config with `easyrag.factory.build_loader(config, "docs")`.

## Retrieval

| Setting | What it does |
| ------- | ------------ |
| `vectorstore.provider: qdrant` / `chroma` / `pgvector` | Vectors in a database. Qdrant and Chroma run locally in `<index_dir>/<provider>` or on a server (`vectorstore.url`); pgvector needs `vectorstore.url: postgresql://...`. `vectorstore.collection` names the collection or table, which a fresh `easyrag index` empties |
| `retriever.fusion: weighted` | Hybrid search adds min-max scaled BM25 and vector scores instead of fusing ranks (RRF), so a near-exact keyword hit can outweigh several weak vector hits. `retriever.keyword_weight` (0 to 1, default 0.5) sets BM25's share in either mode |
| `retriever.stemming: true` | BM25 matches word forms (Porter stemmer, English): "returns" finds "returned". Helps the small example set (MRR 0.952 → 0.970) but hurts the long one (multi-hop recall 0.821 → 0.750), so it is off by default |
| `retriever.min_score: 0.2` | Drops vector results less similar than this (cosine), so an unanswerable question gets fewer passages instead of the least bad ones |
| `retriever.graph: true` | Also search an entity graph, fused with the other retrievers: chunks are linked by the names they share, so "who leads the team that builds Nimbus" can reach the chunk about the team's lead. Entities come from a heuristic, or an LLM with `graph_entities: llm` |
| `reranker.provider: llm` | The generator ranks the `fetch_k` candidates in one call |
| `reranker.provider: cohere` / `voyage` / `jina` | Hosted rerankers (`COHERE_API_KEY`, `VOYAGE_API_KEY`, `JINA_API_KEY`), or a compatible self-hosted server (`reranker.base_url`) |
| `reranker.diversity: 0.3` | Maximal marginal relevance after any reranker: skips near-duplicate passages |
| `compressor.provider: embedding` / `llm` | Trims each passage to the sentences relevant to the question before generation (`min_similarity` for `embedding`) |

As always, measure each change with `easyrag eval`: on the example benchmark with the offline
hashing embeddings, none of these beat the default (see the roadmap), but they target problems
that small benchmark does not have, such as long documents, near-duplicates and multi-hop
questions.

See [docs/architecture.md](docs/architecture.md) for how the pieces fit together.

## Configuration

Settings live in [configs/default.yaml](configs/default.yaml). Any value can be overridden with
an environment variable `EASYRAG_<SECTION>_<KEY>`, for example `EASYRAG_RETRIEVER_TOP_K=8`.
The defaults run fully offline (hashing embeddings, hybrid search, and an `echo` generator that
returns the prompt). Set `embedding.provider` and `generator.provider` for real models.
API keys go in `.env` (copy `.env.example`).
For large indexes, `uv sync --extra faiss` and set `vectorstore.provider: faiss` (with
`vectorstore.index: hnsw` for approximate search at millions of chunks).

To run fully local with Ollama, `ollama pull nomic-embed-text` and set `embedding.provider: ollama`
alongside `generator.provider: ollama` (both take `base_url`, default `http://localhost:11434`).
`embedding.base_url` also points `openai` embeddings at any OpenAI-compatible server (vLLM,
LM Studio, llama.cpp). Changing the embedding model means re-running `easyrag index`.

A saved index records the settings that made its chunks (`splitter.*`, the `multimodal` element
options, and the model that wrote chunk text, if any). Chunks on disk do not change when the
config does, so `ask`, `chat` and `eval` warn when they differ, and `easyrag index --update`
rebuilds the index from scratch instead of mixing old and new chunks. In Python, `load` raises an
`IndexSettingsWarning` and `pipeline.settings_changes()` lists the differences.

Failed LLM requests (connection errors, timeouts, rate limits, 5xx) are retried with backoff,
`generator.max_retries` times (default 2). To stop paying twice for the same work, turn on the
on-disk caches in `cache.dir`: `cache.embeddings: true` embeds each distinct text once, and
`cache.llm: true` replays the answer to a prompt it has seen (handy for re-scoring an eval set;
turn it off to measure how much answers vary). `easyrag eval --workers 8` answers questions in
parallel, which mostly helps with API models.

## Docker

Put your documents in `data/`, then from the repo root:

```bash
docker compose -f docker/docker-compose.yaml run --rm easyrag index /app/data
docker compose -f docker/docker-compose.yaml run --rm easyrag ask "What is RAG?"
docker compose -f docker/docker-compose.yaml run --rm easyrag chat
```

The index is saved to `data/.rag_index`, so it survives the container. `configs/` and `.env`
are picked up as usual. Optional extras are installed at build time, e.g.
`EASYRAG_EXTRAS="anthropic pdf" docker compose -f docker/docker-compose.yaml build`.
For a local model, see the Ollama notes at the top of
[docker/docker-compose.yaml](docker/docker-compose.yaml).

The container runs as uid 1000. On Linux, if your user has a different uid, make `data/`
writable for it (or add `user: "${UID}:${GID}"` to the service).

## Development

```bash
uv run pytest           # tests
uv run ruff check .     # lint
uv run mypy src         # type-check
```

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
