from __future__ import annotations

from pathlib import Path
from typing import Any

from easyrag.config import (
    CacheConfig,
    Config,
    EmbeddingConfig,
    GeneratorConfig,
    RerankerConfig,
    RetrieverConfig,
    SplitterConfig,
    VectorStoreConfig,
)
from easyrag.embeddings import BaseEmbeddings, HashingEmbeddings
from easyrag.evaluation.judge import LLMJudge
from easyrag.generators import BaseGenerator, EchoGenerator
from easyrag.rerankers import BaseReranker
from easyrag.retrievers import (
    BaseRetriever,
    BM25Retriever,
    HybridRetriever,
    ParentDocumentRetriever,
    VectorRetriever,
)
from easyrag.splitters import (
    BaseSplitter,
    CharacterSplitter,
    MarkdownSplitter,
    ParentChildSplitter,
    RecursiveCharacterSplitter,
    SemanticSplitter,
    build_length_function,
)
from easyrag.vectorstores import BaseVectorStore, InMemoryVectorStore

SPLITTER_METHODS = ("recursive", "character", "markdown", "semantic")


def build_splitter(cfg: SplitterConfig, embeddings: BaseEmbeddings | None = None) -> BaseSplitter:
    """The configured splitter; `embeddings` is needed for `method: semantic`. With
    `parent_chunk_size`, a `ParentChildSplitter` whose children use `method`."""
    if cfg.method not in SPLITTER_METHODS:
        raise ValueError(f"Unknown splitter.method: {cfg.method!r}")
    length = build_length_function(cfg.length, cfg.tokenizer)

    def make(method: str, size: int, overlap: int) -> BaseSplitter:
        if method == "recursive":
            return RecursiveCharacterSplitter(size, overlap, length_function=length)
        if method == "character":
            return CharacterSplitter(size, overlap, length_function=length)
        if method == "markdown":
            return MarkdownSplitter(size, overlap, length_function=length)
        if embeddings is None:
            raise ValueError("splitter.method semantic needs the embedding model")
        return SemanticSplitter(
            embeddings, size, overlap, cfg.breakpoint_percentile, length_function=length
        )

    splitter = make(cfg.method, cfg.chunk_size, cfg.chunk_overlap)
    if not cfg.parent_chunk_size:
        return splitter
    # Parents are plain sections (markdown keeps its headings); children follow `method`.
    parent_method = "markdown" if cfg.method == "markdown" else "recursive"
    return ParentChildSplitter(make(parent_method, cfg.parent_chunk_size, 0), splitter)


def build_embeddings(cfg: EmbeddingConfig) -> BaseEmbeddings:
    if cfg.provider in ("hash", "fake"):
        return HashingEmbeddings()
    if cfg.provider in ("sentence_transformer", "huggingface"):
        from easyrag.embeddings.sentence_transformer import (
            DEFAULT_MODEL,
            SentenceTransformerEmbeddings,
        )

        return SentenceTransformerEmbeddings(cfg.model or DEFAULT_MODEL, batch_size=cfg.batch_size)
    if cfg.provider == "openai":
        from easyrag.embeddings.openai import DEFAULT_MODEL as OPENAI_MODEL
        from easyrag.embeddings.openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            cfg.model or OPENAI_MODEL, base_url=cfg.base_url or None, max_retries=cfg.max_retries
        )
    if cfg.provider == "ollama":
        from easyrag.embeddings.ollama import DEFAULT_MODEL as OLLAMA_MODEL
        from easyrag.embeddings.ollama import OllamaEmbeddings
        from easyrag.generators.ollama import DEFAULT_BASE_URL

        return OllamaEmbeddings(
            cfg.model or OLLAMA_MODEL,
            cfg.base_url or DEFAULT_BASE_URL,
            batch_size=cfg.batch_size,
            max_retries=cfg.max_retries,
        )

    raise ValueError(f"Unknown embedding.provider: {cfg.provider!r}")


def build_vectorstore(cfg: VectorStoreConfig, index_dir: str = ".rag_index") -> BaseVectorStore:
    """The configured store. Qdrant and Chroma without `url` or `path` keep their database in
    `<index_dir>/qdrant` or `<index_dir>/chroma`, next to the rest of the index."""
    if cfg.provider in ("memory", "in_memory"):
        return InMemoryVectorStore()
    if cfg.provider == "faiss":
        from easyrag.vectorstores.faiss import FaissVectorStore

        return FaissVectorStore(cfg.index)
    if cfg.provider == "qdrant":
        from easyrag.vectorstores.qdrant import QdrantVectorStore

        path = cfg.path or str(Path(index_dir) / "qdrant")
        return QdrantVectorStore(cfg.collection, url=cfg.url, path=path)
    if cfg.provider == "chroma":
        from easyrag.vectorstores.chroma import ChromaVectorStore

        path = cfg.path or str(Path(index_dir) / "chroma")
        return ChromaVectorStore(cfg.collection, url=cfg.url, path=path)
    if cfg.provider == "pgvector":
        from easyrag.vectorstores.pgvector import PgVectorStore

        return PgVectorStore(cfg.url, cfg.collection)
    raise ValueError(f"Unknown vectorstore.provider: {cfg.provider!r}")


def build_retriever(
    cfg: RetrieverConfig,
    embeddings: BaseEmbeddings,
    vectorstore: VectorStoreConfig | None = None,
    index_dir: str = ".rag_index",
) -> BaseRetriever:
    store_cfg = vectorstore or VectorStoreConfig()
    if cfg.method == "vector":
        store = build_vectorstore(store_cfg, index_dir)
        return VectorRetriever(embeddings, store, top_k=cfg.top_k)
    if cfg.method == "bm25":
        return BM25Retriever(top_k=cfg.top_k)
    if cfg.method == "hybrid":
        dense = VectorRetriever(embeddings, build_vectorstore(store_cfg, index_dir))
        return HybridRetriever([BM25Retriever(), dense], top_k=cfg.top_k, rrf_k=cfg.rrf_k)
    raise ValueError(f"Unknown retriever.method: {cfg.method!r}")


def build_reranker(cfg: RerankerConfig) -> BaseReranker | None:
    if cfg.provider in ("", "none"):
        return None
    if cfg.provider == "cross_encoder":
        from easyrag.rerankers.cross_encoder import DEFAULT_MODEL, CrossEncoderReranker

        return CrossEncoderReranker(cfg.model or DEFAULT_MODEL)
    raise ValueError(f"Unknown reranker.provider: {cfg.provider!r}")


def build_generator(cfg: GeneratorConfig, section: str = "generator") -> BaseGenerator:
    if cfg.provider == "echo":
        return EchoGenerator()
    if cfg.provider == "anthropic":
        from easyrag.generators.anthropic import DEFAULT_MODEL, AnthropicGenerator

        return AnthropicGenerator(
            cfg.model or DEFAULT_MODEL, cfg.effort, cfg.max_tokens, cfg.max_retries
        )
    if cfg.provider == "openai":
        from easyrag.generators.openai import DEFAULT_MODEL as OPENAI_MODEL
        from easyrag.generators.openai import OpenAIGenerator

        return OpenAIGenerator(
            cfg.model or OPENAI_MODEL, cfg.max_tokens, cfg.base_url or None, cfg.max_retries
        )
    if cfg.provider == "ollama":
        from easyrag.generators.ollama import DEFAULT_BASE_URL, OllamaGenerator
        from easyrag.generators.ollama import DEFAULT_MODEL as OLLAMA_MODEL

        return OllamaGenerator(
            cfg.model or OLLAMA_MODEL, cfg.base_url or DEFAULT_BASE_URL, max_retries=cfg.max_retries
        )
    raise ValueError(f"Unknown {section}.provider: {cfg.provider!r}")


def cached_embeddings(embeddings: BaseEmbeddings, cfg: CacheConfig) -> BaseEmbeddings:
    """`embeddings`, behind the on-disk cache if `cache.embeddings` is on."""
    if not cfg.embeddings:
        return embeddings
    from easyrag.cache import CachedEmbeddings

    return CachedEmbeddings(embeddings, Path(cfg.dir) / "embeddings.sqlite")


def cached_generator(generator: BaseGenerator, cfg: CacheConfig) -> BaseGenerator:
    """`generator`, behind the on-disk cache if `cache.llm` is on."""
    if not cfg.llm:
        return generator
    from easyrag.cache import CachedGenerator

    return CachedGenerator(generator, Path(cfg.dir) / "llm.sqlite")


def build_components(config: Config) -> dict[str, Any]:
    """Keyword arguments for any `BasePipeline` subclass constructor."""
    config.validate()
    embeddings = cached_embeddings(build_embeddings(config.embedding), config.cache)
    retriever = build_retriever(
        config.retriever, embeddings, config.vectorstore, config.pipeline.index_dir
    )
    if config.splitter.parent_chunk_size:
        retriever = ParentDocumentRetriever(retriever, top_k=config.retriever.top_k)
    return {
        "retriever": retriever,
        "generator": cached_generator(build_generator(config.generator), config.cache),
        "splitter": build_splitter(config.splitter, embeddings),
        "reranker": build_reranker(config.reranker),
        "top_k": config.retriever.top_k,
        "fetch_k": config.reranker.fetch_k,
    }


def build_pipeline(config: Config | None = None) -> Any:
    from easyrag.pipelines import PIPELINES

    config = config or Config.load()
    try:
        pipeline_cls = PIPELINES[config.pipeline.type]
    except KeyError:
        raise ValueError(f"Unknown pipeline.type: {config.pipeline.type!r}") from None
    return pipeline_cls.from_config(config)


def build_judge(config: Config) -> LLMJudge:
    """LLM grader for `easyrag eval --judge`; uses `generator` when `judge.provider` is empty."""
    cfg, section = (
        (config.judge, "judge") if config.judge.provider else (config.generator, "generator")
    )
    return LLMJudge(cached_generator(build_generator(cfg, section), config.cache))
