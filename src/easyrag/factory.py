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
from easyrag.retrievers import BaseRetriever, BM25Retriever, HybridRetriever, VectorRetriever
from easyrag.splitters import BaseSplitter, CharacterSplitter, RecursiveCharacterSplitter
from easyrag.vectorstores import BaseVectorStore, InMemoryVectorStore


def build_splitter(cfg: SplitterConfig) -> BaseSplitter:
    if cfg.method == "recursive":
        return RecursiveCharacterSplitter(cfg.chunk_size, cfg.chunk_overlap)
    if cfg.method == "character":
        return CharacterSplitter(cfg.chunk_size, cfg.chunk_overlap)
    raise ValueError(f"Unknown splitter.method: {cfg.method!r}")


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


def build_vectorstore(cfg: VectorStoreConfig) -> BaseVectorStore:
    if cfg.provider in ("memory", "in_memory"):
        return InMemoryVectorStore()
    if cfg.provider == "faiss":
        from easyrag.vectorstores.faiss import FaissVectorStore

        return FaissVectorStore(cfg.index)
    raise ValueError(f"Unknown vectorstore.provider: {cfg.provider!r}")


def build_retriever(
    cfg: RetrieverConfig,
    embeddings: BaseEmbeddings,
    vectorstore: VectorStoreConfig | None = None,
) -> BaseRetriever:
    store_cfg = vectorstore or VectorStoreConfig()
    if cfg.method == "vector":
        return VectorRetriever(embeddings, build_vectorstore(store_cfg), top_k=cfg.top_k)
    if cfg.method == "bm25":
        return BM25Retriever(top_k=cfg.top_k)
    if cfg.method == "hybrid":
        dense = VectorRetriever(embeddings, build_vectorstore(store_cfg))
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
    return {
        "retriever": build_retriever(config.retriever, embeddings, config.vectorstore),
        "generator": cached_generator(build_generator(config.generator), config.cache),
        "splitter": build_splitter(config.splitter),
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
