from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# Optional, relative to the working directory. The dataclass defaults below are the real defaults
# (configs/default.yaml mirrors them, checked by a test), so running from elsewhere is the same.
DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
ENV_PREFIX = "EASYRAG"


@dataclass
class SplitterConfig:
    method: str = "recursive"  # recursive | character | markdown | semantic
    chunk_size: int = 500
    chunk_overlap: int = 50
    length: str = "chars"  # chars | tokens: the unit of chunk_size and chunk_overlap
    tokenizer: str = "o200k_base"  # tokens: tiktoken encoding, or a Hugging Face model id
    parent_chunk_size: int = 0  # > 0: search chunks this small, return parents this large
    breakpoint_percentile: float = 95.0  # semantic: break at the largest topic shifts
    contextual: bool = False  # an LLM writes context in front of each chunk while indexing
    keywords: int = 0  # > 0: an LLM adds this many search keywords to each chunk while indexing
    questions: int = 0  # > 0: an LLM adds this many questions each chunk answers
    raptor: bool = False  # also index a tree of LLM summaries of each source's chunks (RAPTOR)
    raptor_cluster_size: int = 8  # raptor: chunks (or summaries) summarized together
    raptor_levels: int = 3  # raptor: summary levels at most (summaries of summaries, ...)


@dataclass
class EmbeddingConfig:
    provider: str = "hash"  # hash | sentence_transformer | openai | ollama
    model: str = ""
    batch_size: int = 32
    base_url: str = ""  # ollama / OpenAI-compatible servers
    max_retries: int = 2  # openai / ollama: retries of a failed request


@dataclass
class VectorStoreConfig:
    provider: str = "memory"  # memory | faiss | qdrant | chroma | pgvector
    index: str = "flat"  # faiss only: flat (exact) | hnsw (approximate, for large indexes)
    url: str = ""  # qdrant / chroma server, or the postgresql:// URL for pgvector
    path: str = ""  # qdrant / chroma local folder; empty = <index_dir>/<provider>
    collection: str = "easyrag"  # qdrant / chroma collection, pgvector table


@dataclass
class RetrieverConfig:
    method: str = "hybrid"  # vector | bm25 | hybrid
    top_k: int = 4
    rrf_k: int = 60  # reciprocal rank fusion constant for hybrid search
    graph: bool = False  # also search an entity graph, fused with the method above
    graph_entities: str = "heuristic"  # heuristic | llm (one LLM call per chunk while indexing)
    graph_hops: int = 1  # also follow entities that appear next to the query's entities
    fusion: str = "rrf"  # hybrid: rrf (ranks) | weighted (scaled scores, as RAGFlow)
    keyword_weight: float = 0.5  # hybrid: BM25's share against vector search (0 to 1)
    min_score: float = 0.0  # > 0: drop vector results less similar (cosine) than this
    stemming: bool = False  # BM25 matches word forms ("returns" finds "returned"); English


@dataclass
class RerankerConfig:
    provider: str = "none"  # none | cross_encoder | llm | cohere | voyage | jina
    model: str = ""
    fetch_k: int = 20  # candidates retrieved before reranking down to top_k
    diversity: float = 0.0  # > 0: then pick diverse passages by MMR (0 = off, below 1)
    base_url: str = ""  # cohere / voyage / jina: a self-hosted server with the same API
    max_retries: int = 2  # cohere / voyage / jina: retries of a failed request


@dataclass
class GeneratorConfig:
    provider: str = "echo"  # echo | anthropic | openai | ollama
    model: str = ""
    max_tokens: int = 16000
    effort: str = "low"  # Anthropic only: low | medium | high | xhigh | max
    base_url: str = ""  # Ollama / OpenAI-compatible servers
    max_retries: int = 2  # retries of a failed request (connection error, timeout, 429, 5xx)


@dataclass
class PipelineConfig:
    # naive | hyde | multi_query | step_back | iterative | self_ask | ircot | self_rag | agent
    type: str = "naive"
    max_iterations: int = 3  # rounds or searches: iterative, self_ask, ircot, self_rag, agent
    num_queries: int = 3  # multi_query: LLM rewrites searched alongside the question
    chat_history: int = 5  # chat: earlier turns used to rewrite follow-ups (0 = no memory)
    index_dir: str = ".rag_index"


@dataclass
class CompressorConfig:
    provider: str = "none"  # none | embedding | llm: trim passages before generation
    min_similarity: float = 0.5  # embedding: keep sentences at least this similar to the question


@dataclass
class MultimodalConfig:
    tables: bool = False  # index each table as a chunk of its own (Markdown), never split mid-row
    equations: bool = False  # index display equations as chunks of their own (LaTeX)
    images: bool = False  # index image files and the images in .md, .html, .docx and .pdf files
    describe: bool = False  # an LLM describes each element while indexing (vision for images)
    parser: str = "builtin"  # builtin | docling (PDF tables, equations, figures; .pptx, .xlsx)
    media_dir: str = ""  # images found inside documents; empty = <pipeline.index_dir>/media
    min_image_size: int = 32  # skip images smaller than this (pixels) on either side
    answer_images: int = 0  # show up to this many retrieved images to the generator; 0 = off


@dataclass
class CacheConfig:
    dir: str = ".rag_cache"
    embeddings: bool = False  # store embeddings, so re-indexing unchanged text is free
    llm: bool = False  # replay answers to identical prompts (generator and judge)


@dataclass
class Config:
    splitter: SplitterConfig = field(default_factory=SplitterConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    vectorstore: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retriever: RetrieverConfig = field(default_factory=RetrieverConfig)
    reranker: RerankerConfig = field(default_factory=RerankerConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    judge: GeneratorConfig = field(
        default_factory=lambda: GeneratorConfig(provider="")
    )  # "" = same as generator
    compressor: CompressorConfig = field(default_factory=CompressorConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)
    vision: GeneratorConfig = field(
        default_factory=lambda: GeneratorConfig(provider="")
    )  # describes images for multimodal.describe; "" = same as generator
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)
    cache: CacheConfig = field(default_factory=CacheConfig)

    @classmethod
    def load(cls, path: str | Path | None = None) -> Config:
        """Load `path`, else `configs/default.yaml` if present, then apply .env and env vars."""
        load_dotenv()
        if path is None and DEFAULT_CONFIG_PATH.exists():
            path = DEFAULT_CONFIG_PATH
        config = cls.from_yaml(path) if path else cls()
        config.apply_env_overrides()
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> Config:
        with open(path, encoding="utf-8") as f:
            try:
                raw: dict[str, Any] = yaml.safe_load(f) or {}
            except yaml.YAMLError as e:
                raise ValueError(f"{path}: invalid YAML: {e}") from e
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Config:
        if not isinstance(raw, dict):
            raise ValueError("Config must be a mapping of sections")
        config = cls()
        for section_name, values in raw.items():
            if not hasattr(config, section_name):
                raise ValueError(f"Unknown config section: {section_name}")
            section = getattr(config, section_name)
            if values is not None and not isinstance(values, dict):
                raise ValueError(f"Config section {section_name} must be a mapping of keys")
            for key, value in (values or {}).items():
                if not hasattr(section, key):
                    raise ValueError(f"Unknown config key: {section_name}.{key}")
                try:
                    setattr(section, key, _coerce(value, type(getattr(section, key))))
                except ValueError as e:
                    raise ValueError(f"Invalid config value for {section_name}.{key}: {e}") from e
        return config

    def apply_env_overrides(self) -> None:
        """Override values from env vars named EASYRAG_<SECTION>_<KEY>."""
        for section in fields(self):
            current = getattr(self, section.name)
            for f in fields(current):
                name = f"{ENV_PREFIX}_{section.name}_{f.name}".upper()
                env_value = os.environ.get(name)
                if env_value is not None:
                    try:
                        value = _coerce(env_value, type(getattr(current, f.name)))
                    except ValueError as e:
                        raise ValueError(f"Invalid value for {name}: {e}") from e
                    setattr(current, f.name, value)

    def validate(self) -> None:
        """Raise ValueError for numbers out of range (e.g. `top_k: 0`), which would otherwise
        fail late or be silently replaced by a default."""
        for (section, key), minimum in _MINIMUMS.items():
            value = getattr(getattr(self, section), key)
            if value < minimum:
                raise ValueError(f"{section}.{key} must be at least {minimum}, got {value}")
        if self.splitter.chunk_overlap >= self.splitter.chunk_size:
            raise ValueError(
                f"splitter.chunk_overlap ({self.splitter.chunk_overlap}) must be smaller than "
                f"splitter.chunk_size ({self.splitter.chunk_size})"
            )
        parent = self.splitter.parent_chunk_size
        if parent and parent <= self.splitter.chunk_size:
            raise ValueError(
                f"splitter.parent_chunk_size ({parent}) must be larger than splitter.chunk_size "
                f"({self.splitter.chunk_size}), or 0 to turn it off"
            )
        if not 0 < self.splitter.breakpoint_percentile <= 100:
            raise ValueError(
                "splitter.breakpoint_percentile must be above 0 and at most 100, got "
                f"{self.splitter.breakpoint_percentile}"
            )
        if self.multimodal.parser not in ("builtin", "docling"):
            raise ValueError(f"Unknown multimodal.parser: {self.multimodal.parser!r}")
        if self.retriever.fusion not in ("rrf", "weighted"):
            raise ValueError(f"Unknown retriever.fusion: {self.retriever.fusion!r}")
        if not 0 <= self.retriever.keyword_weight <= 1:
            raise ValueError(
                "retriever.keyword_weight must be between 0 and 1, got "
                f"{self.retriever.keyword_weight}"
            )
        if not 0 <= self.retriever.min_score < 1:
            raise ValueError(
                "retriever.min_score must be at least 0 and below 1, got "
                f"{self.retriever.min_score}"
            )
        if not 0 <= self.reranker.diversity < 1:
            raise ValueError(
                f"reranker.diversity must be at least 0 and below 1, got {self.reranker.diversity}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _coerce(value: Any, target: type) -> Any:
    if target is bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in _TRUE or text in _FALSE:
            return text in _TRUE
        raise ValueError(f"expected true/false, got {value!r}")  # a typo must not mean False
    if isinstance(value, bool):  # bool is an int subclass: `top_k: true` must not pass as 1
        raise ValueError(f"expected {target.__name__}, got {value!r}")
    if isinstance(value, target):
        return value
    if value is None:
        return target()
    if isinstance(value, dict | list):  # str(["a"]) would silently become "['a']"
        raise ValueError(f"expected {target.__name__}, got {value!r}")
    if target is int and isinstance(value, float) and not value.is_integer():
        raise ValueError(f"expected an integer, got {value!r}")  # int(2.7) would silently be 2
    try:
        return target(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"expected {target.__name__}, got {value!r}") from e


_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off", ""}

# (section, key) -> smallest allowed value, checked by `Config.validate`.
_MINIMUMS: dict[tuple[str, str], int] = {
    ("splitter", "chunk_size"): 1,
    ("splitter", "chunk_overlap"): 0,
    ("splitter", "parent_chunk_size"): 0,
    ("splitter", "keywords"): 0,
    ("splitter", "questions"): 0,
    ("splitter", "raptor_cluster_size"): 2,
    ("splitter", "raptor_levels"): 1,
    ("retriever", "graph_hops"): 0,
    ("reranker", "max_retries"): 0,
    ("embedding", "batch_size"): 1,
    ("embedding", "max_retries"): 0,
    ("retriever", "top_k"): 1,
    ("retriever", "rrf_k"): 0,
    ("reranker", "fetch_k"): 1,
    ("generator", "max_tokens"): 1,
    ("generator", "max_retries"): 0,
    ("judge", "max_tokens"): 1,
    ("judge", "max_retries"): 0,
    ("vision", "max_tokens"): 1,
    ("vision", "max_retries"): 0,
    ("multimodal", "min_image_size"): 1,
    ("multimodal", "answer_images"): 0,
    ("pipeline", "max_iterations"): 1,
    ("pipeline", "num_queries"): 0,
    ("pipeline", "chat_history"): 0,
}


_INLINE_COMMENT = re.compile(r"\s+#")


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines; existing environment variables win."""
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):  # shell-style files: `export KEY=value`
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]  # only a matching pair: a value may itself end in a quote
        elif "#" in value:  # an unquoted value ends at an inline ` # comment`
            value = _INLINE_COMMENT.split(value, maxsplit=1)[0].strip()
        if key and value:
            os.environ.setdefault(key, value)
