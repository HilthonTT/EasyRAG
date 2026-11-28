"""Context compression: embedding and LLM sentence extraction before generation."""

from __future__ import annotations

import threading
from collections.abc import Callable

import pytest

from easyrag.compressors import GAP, EmbeddingCompressor, LLMCompressor
from easyrag.config import Config
from easyrag.embeddings.fake import FakeEmbeddings
from easyrag.factory import build_components
from easyrag.generators.base import BaseGenerator
from easyrag.pipelines import MultiQueryPipeline, NaiveRAGPipeline
from easyrag.retrievers import BM25Retriever
from easyrag.schema import Chunk, Document, RetrievedChunk


class FnGenerator(BaseGenerator):
    """Answers each prompt with `fn(prompt)` and records the prompts."""

    def __init__(self, fn: Callable[[str], str]) -> None:
        self.fn = fn
        self.prompts: list[str] = []
        self._lock = threading.Lock()

    def generate(self, prompt: str, system: str | None = None) -> str:
        with self._lock:
            self.prompts.append(prompt)
        return self.fn(prompt)


def _results(*texts: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(Chunk(t, "d", {"source": f"{i}.md"}), 1.0 - i / 10)
        for i, t in enumerate(texts)
    ]


# --- compression ---------------------------------------------------------------------------


def test_embedding_compressor_keeps_relevant_sentences() -> None:
    text = "Parental leave lasts sixteen weeks. The cafeteria opens at noon. Ask HR about leave."
    [result] = _results(text)
    # With these bag-of-words embeddings, a sentence sharing one of the question's words scores
    # about 0.2, and the cafeteria sentence 0.
    [compressed] = EmbeddingCompressor(FakeEmbeddings(), 0.2).compress(
        "how long is parental leave", [result]
    )
    assert (
        compressed.chunk.content == f"Parental leave lasts sixteen weeks.{GAP}Ask HR about leave."
    )
    assert compressed.chunk.id == result.chunk.id
    assert compressed.chunk.metadata["compressed"] is True
    assert compressed.score == result.score


def test_embedding_compressor_never_empties_a_passage() -> None:
    [result] = _results("Alpha. Beta.")
    [compressed] = EmbeddingCompressor(FakeEmbeddings(), 0.99).compress("gamma", [result])
    assert compressed.chunk.content in ("Alpha.", "Beta.")


def test_llm_compressor_extracts_drops_and_guards() -> None:
    def reply(prompt: str) -> str:
        if "Passage:\nrelevant" in prompt:
            return "relevant part"
        if "Passage:\nuseless" in prompt:
            return "NONE."
        return "a much longer rewrite than the passage"

    results = _results("relevant part. other part.", "useless text", "short")
    compressed = LLMCompressor(FnGenerator(reply)).compress("q", results)
    assert [r.chunk.content for r in compressed] == ["relevant part", "short"]


def test_pipelines_compress_after_reranking() -> None:
    for pipeline_cls in (NaiveRAGPipeline, MultiQueryPipeline):
        pipeline = pipeline_cls(
            BM25Retriever(),
            FnGenerator(lambda p: ""),
            compressor=EmbeddingCompressor(FakeEmbeddings(), 0.4),
        )
        pipeline.index([Document("Nimbus costs forty euros. The sky is blue today.")])
        [context] = pipeline.retrieve_for("what does nimbus cost")
        assert context.chunk.content == "Nimbus costs forty euros."


def test_compressor_from_config() -> None:
    config = Config()
    config.compressor.provider = "embedding"
    assert isinstance(build_components(config)["compressor"], EmbeddingCompressor)
    config.compressor.provider = "zip"
    with pytest.raises(ValueError, match="compressor.provider"):
        build_components(config)
