from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

from easyrag.compressors import BaseCompressor
from easyrag.config import (
    CacheConfig,
    CompressorConfig,
    Config,
    EmbeddingConfig,
    GeneratorConfig,
    RerankerConfig,
    RetrieverConfig,
    SplitterConfig,
    VectorStoreConfig,
)
from easyrag.embeddings import BaseEmbeddings, HashingEmbeddings
from easyrag.enrichers import (
    BaseEnricher,
    ContextualEnricher,
    ElementDescriber,
    EntityEnricher,
    KeywordEnricher,
    QuestionEnricher,
)
from easyrag.evaluation.judge import LLMJudge
from easyrag.generators import BaseGenerator, EchoGenerator
from easyrag.loaders.directory import DirectoryLoader
from easyrag.multimodal import ElementOptions
from easyrag.raptor import RaptorSummarizer
from easyrag.rerankers import BaseReranker, RerankerChain
from easyrag.retrievers import (
    BaseRetriever,
    BM25Retriever,
    GraphRetriever,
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
API_RERANKERS = ("cohere", "voyage", "jina")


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
            cfg.model or OPENAI_MODEL,
            base_url=cfg.base_url or None,
            max_retries=cfg.max_retries,
            batch_size=cfg.batch_size,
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
    """`method`'s retriever; with `graph`, fused with a `GraphRetriever` (by `fusion`).

    In hybrid search BM25 weighs `2 * keyword_weight` and vector search
    `2 * (1 - keyword_weight)`, so the default 0.5 gives both, and the graph, a weight of 1.
    """
    store_cfg = vectorstore or VectorStoreConfig()
    if cfg.graph_entities not in ("heuristic", "llm"):
        raise ValueError(f"Unknown retriever.graph_entities: {cfg.graph_entities!r}")

    def dense() -> VectorRetriever:
        store = build_vectorstore(store_cfg, index_dir)
        return VectorRetriever(embeddings, store, min_score=cfg.min_score)

    leaves: list[BaseRetriever]
    weights: list[float]
    if cfg.method == "vector":
        leaves, weights = [dense()], [1.0]
    elif cfg.method == "bm25":
        leaves, weights = [BM25Retriever(stemming=cfg.stemming)], [1.0]
    elif cfg.method == "hybrid":
        leaves = [BM25Retriever(stemming=cfg.stemming), dense()]
        weights = [2 * cfg.keyword_weight, 2 * (1 - cfg.keyword_weight)]
    else:
        raise ValueError(f"Unknown retriever.method: {cfg.method!r}")
    if cfg.graph:
        leaves.append(GraphRetriever(hops=cfg.graph_hops))
        weights.append(1.0)
    if len(leaves) == 1:
        leaves[0].top_k = cfg.top_k
        return leaves[0]
    return HybridRetriever(
        leaves, weights=weights, top_k=cfg.top_k, rrf_k=cfg.rrf_k, fusion=cfg.fusion
    )


def build_reranker(
    cfg: RerankerConfig,
    embeddings: BaseEmbeddings | None = None,
    generator: BaseGenerator | None = None,
) -> BaseReranker | None:
    """The configured reranker, followed by MMR when `diversity > 0`. `generator` is needed for
    `provider: llm`, `embeddings` for `diversity`."""
    stages: list[BaseReranker] = []
    if cfg.provider == "cross_encoder":
        from easyrag.rerankers.cross_encoder import DEFAULT_MODEL, CrossEncoderReranker

        stages.append(CrossEncoderReranker(cfg.model or DEFAULT_MODEL))
    elif cfg.provider == "llm":
        from easyrag.rerankers.llm import LLMReranker

        if generator is None:
            raise ValueError("reranker.provider llm needs a generator")
        stages.append(LLMReranker(generator))
    elif cfg.provider in API_RERANKERS:
        from easyrag.rerankers.api import APIReranker

        stages.append(
            APIReranker(cfg.provider, cfg.model, base_url=cfg.base_url, max_retries=cfg.max_retries)
        )
    elif cfg.provider not in ("", "none"):
        raise ValueError(f"Unknown reranker.provider: {cfg.provider!r}")
    if cfg.diversity > 0:
        from easyrag.rerankers.mmr import MMRReranker

        if embeddings is None:
            raise ValueError("reranker.diversity needs the embedding model")
        stages.append(MMRReranker(embeddings, cfg.diversity))
    if not stages:
        return None
    return stages[0] if len(stages) == 1 else RerankerChain(stages)


def build_compressor(
    cfg: CompressorConfig, embeddings: BaseEmbeddings, generator: BaseGenerator
) -> BaseCompressor | None:
    if cfg.provider in ("", "none"):
        return None
    if cfg.provider == "embedding":
        from easyrag.compressors import EmbeddingCompressor

        return EmbeddingCompressor(embeddings, cfg.min_similarity)
    if cfg.provider == "llm":
        from easyrag.compressors import LLMCompressor

        return LLMCompressor(generator)
    raise ValueError(f"Unknown compressor.provider: {cfg.provider!r}")


def build_enrichers(
    config: Config, generator: BaseGenerator, vision: BaseGenerator | None = None
) -> list[BaseEnricher]:
    """Index-time LLM steps: element descriptions, contextual retrieval, keywords and questions
    per chunk, and LLM entity extraction for the graph. Descriptions come first, so the later
    steps read them; context comes before keywords and questions, from the chunk's own text."""
    enrichers: list[BaseEnricher] = []
    if config.multimodal.describe:
        enrichers.append(ElementDescriber(generator, vision))
    if config.splitter.contextual:
        enrichers.append(ContextualEnricher(generator))
    if config.splitter.keywords:
        enrichers.append(KeywordEnricher(generator, config.splitter.keywords))
    if config.splitter.questions:
        enrichers.append(QuestionEnricher(generator, config.splitter.questions))
    if config.retriever.graph and config.retriever.graph_entities == "llm":
        enrichers.append(EntityEnricher(generator))
    return enrichers


def check_llm_features(config: Config) -> None:
    """Refuse LLM-powered retrieval features with the echo generator: it returns its prompt,
    which as a chunk's context, its entities, a ranking or an extract would quietly corrupt the
    index or the passages."""
    if config.generator.provider != "echo":
        return
    features = {
        "splitter.contextual: true": config.splitter.contextual,
        "splitter.keywords": config.splitter.keywords > 0,
        "splitter.questions": config.splitter.questions > 0,
        "splitter.raptor: true": config.splitter.raptor,
        "retriever.graph_entities: llm": (
            config.retriever.graph and config.retriever.graph_entities == "llm"
        ),
        "reranker.provider: llm": config.reranker.provider == "llm",
        "compressor.provider: llm": config.compressor.provider == "llm",
        "multimodal.describe: true": config.multimodal.describe,
    }
    used = [name for name, on in features.items() if on]
    if used:
        raise ValueError(
            f"{', '.join(used)} needs an LLM, but generator.provider is echo; "
            "set generator.provider (anthropic, openai or ollama)"
        )


def index_settings(config: Config) -> dict[str, Any]:
    """The settings that decide what the chunks are, flat ("splitter.chunk_size": 500).

    Saved in the index manifest, so loading an index built with other settings can say so:
    the chunks on disk do not change when the config does. Embedding and retrieval settings are
    left out, as `load` re-embeds and rebuilds lexical indexes itself.
    """
    sp, mm, rt = config.splitter, config.multimodal, config.retriever
    settings: dict[str, Any] = {f"splitter.{k}": v for k, v in asdict(sp).items()}
    for key in ("tables", "equations", "images", "describe", "parser", "min_image_size"):
        settings[f"multimodal.{key}"] = getattr(mm, key)
    llm_entities = rt.graph and rt.graph_entities == "llm"
    settings["retriever.llm_entities"] = llm_entities
    # The model that wrote chunk text (contexts, keywords, questions, summaries, descriptions).
    if sp.contextual or sp.keywords or sp.questions or sp.raptor or mm.describe or llm_entities:
        gen = config.generator
        settings["generator.model"] = f"{gen.provider}:{gen.model}"
        if mm.describe and mm.images:
            vision = config.vision if config.vision.provider else gen
            settings["vision.model"] = f"{vision.provider}:{vision.model}"
    return settings


def build_vision(config: Config, generator: BaseGenerator) -> BaseGenerator | None:
    """The model that describes images (`multimodal.describe` with `multimodal.images`): the
    `vision` section, or `generator` when `vision.provider` is empty. None when not needed."""
    mm = config.multimodal
    if not (mm.describe and mm.images):
        return None
    if config.vision.provider:
        vision = cached_generator(build_generator(config.vision, "vision"), config.cache)
    else:
        vision = generator
    if config.vision.provider == "echo" or not vision.supports_images:
        raise ValueError(
            "multimodal.describe with multimodal.images needs a vision model: set "
            "vision.provider (anthropic, openai or ollama) or a generator that reads images"
        )
    return vision


def build_loader(config: Config, path: str | Path, glob: str = "**/*") -> DirectoryLoader:
    """A `DirectoryLoader` for `path` with the `multimodal` options (images found inside
    documents go to `multimodal.media_dir`, by default `<pipeline.index_dir>/media`)."""
    elements = ElementOptions.from_config(config.multimodal, config.pipeline.index_dir)
    return DirectoryLoader(path, glob=glob, elements=elements)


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
            cfg.model or OLLAMA_MODEL,
            cfg.base_url or DEFAULT_BASE_URL,
            max_retries=cfg.max_retries,
            max_tokens=cfg.max_tokens,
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
    check_llm_features(config)
    embeddings = cached_embeddings(build_embeddings(config.embedding), config.cache)
    generator = cached_generator(build_generator(config.generator), config.cache)
    retriever = build_retriever(
        config.retriever, embeddings, config.vectorstore, config.pipeline.index_dir
    )
    if config.splitter.parent_chunk_size:
        retriever = ParentDocumentRetriever(retriever, top_k=config.retriever.top_k)
    return {
        "retriever": retriever,
        "generator": generator,
        "splitter": build_splitter(config.splitter, embeddings),
        "reranker": build_reranker(config.reranker, embeddings, generator),
        "top_k": config.retriever.top_k,
        "fetch_k": config.reranker.fetch_k,
        "enrichers": build_enrichers(config, generator, build_vision(config, generator)),
        "compressor": build_compressor(config.compressor, embeddings, generator),
        "summarizer": build_summarizer(config, embeddings, generator),
        "answer_images": config.multimodal.answer_images,
        "index_settings": index_settings(config),
    }


def build_summarizer(
    config: Config, embeddings: BaseEmbeddings, generator: BaseGenerator
) -> RaptorSummarizer | None:
    """The RAPTOR summarizer when `splitter.raptor` is on."""
    if not config.splitter.raptor:
        return None
    return RaptorSummarizer(
        generator,
        embeddings,
        cluster_size=config.splitter.raptor_cluster_size,
        max_levels=config.splitter.raptor_levels,
    )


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
