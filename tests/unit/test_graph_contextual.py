"""Index-time enrichment (contextual retrieval, LLM entities) and entity-graph retrieval."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import pytest

from easyrag.config import Config
from easyrag.enrichers import ContextualEnricher, EntityEnricher, parse_entities
from easyrag.factory import build_components, build_pipeline
from easyrag.generators.base import BaseGenerator
from easyrag.pipelines import NaiveRAGPipeline
from easyrag.retrievers import BM25Retriever, GraphRetriever, HybridRetriever, heuristic_entities
from easyrag.schema import Chunk, Document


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


# --- graph ---------------------------------------------------------------------------------


def test_heuristic_entities() -> None:
    text = (
        "The Platform team builds Nimbus Pro. Employees get 25 days. In 2024 the Berlin Office "
        "opened. SKU-42 ships with v2.3 firmware. HR approves."
    )
    assert heuristic_entities(text) == [
        "Platform", "Nimbus Pro", "2024", "Berlin Office", "SKU-42", "v2.3", "HR",
    ]  # fmt: skip


def test_graph_reaches_chunks_through_a_shared_entity() -> None:
    graph = GraphRetriever(top_k=3)
    chunks = [
        Chunk("The Platform team builds Nimbus.", "a"),
        Chunk("The Platform team is led by Dana Reyes.", "b"),
        Chunk("Skua is a seabird product.", "c"),
    ]
    graph.add_chunks(chunks)
    results = graph.retrieve("Who leads the team that builds Nimbus?")
    assert [r.chunk.document_id for r in results] == ["a", "b"]  # b via Platform, one hop
    assert results[0].score > results[1].score

    no_hops = GraphRetriever(top_k=3, hops=0)
    no_hops.add_chunks(chunks)
    assert [r.chunk.document_id for r in no_hops.retrieve("Nimbus?")] == ["a"]


def test_sentence_initial_words_count_once_confirmed() -> None:
    from easyrag.retrievers.graph import entity_candidates

    assert entity_candidates("Platform builds Nimbus.") == (["Nimbus"], ["Platform"])
    graph = GraphRetriever()
    only_maybe = Chunk("Platform builds Nimbus.", "a")
    graph.add_chunks([only_maybe])
    assert graph.query_entities("platform") == set()  # nothing confirms it yet
    confirming = Chunk("Dana Reyes leads Platform.", "b")
    graph.add_chunks([confirming])
    assert {r.chunk.id for r in graph.retrieve("platform")} == {only_maybe.id, confirming.id}


def test_graph_uses_stored_entities_filters_and_removal() -> None:
    graph = GraphRetriever()
    first = Chunk("lowercase text", "a", {"entities": ["parental leave"], "source": "a.md"})
    second = Chunk("more text", "b", {"entities": ["parental leave"], "source": "b.md"})
    graph.add_chunks([first, second])
    assert {r.chunk.id for r in graph.retrieve("how long is parental leave")} == {
        first.id,
        second.id,
    }
    assert [r.chunk.id for r in graph.retrieve("parental leave", filter={"source": "b.md"})] == [
        second.id
    ]
    graph.remove_chunks([first.id])
    assert [r.chunk.id for r in graph.retrieve("parental leave")] == [second.id]
    assert graph.retrieve("nothing known") == []


def test_graph_in_hybrid_from_config_survives_save_and_load(tmp_path: Path) -> None:
    config = Config()
    config.retriever.graph = True
    pipeline = build_pipeline(config)
    assert isinstance(pipeline.retriever, HybridRetriever)
    assert any(isinstance(r, GraphRetriever) for r in pipeline.retriever.leaves())
    pipeline.index([Document("Dana Reyes leads Platform."), Document("Platform builds Nimbus.")])
    pipeline.save(tmp_path)
    loaded = build_pipeline(config)
    loaded.load(tmp_path)
    graph = next(r for r in loaded.retriever.leaves() if isinstance(r, GraphRetriever))
    assert len(graph.retrieve("Who works on Nimbus?")) == 2


def test_graph_alone_with_vector_method() -> None:
    config = Config()
    config.retriever.method, config.retriever.graph = "vector", True
    retriever = build_components(config)["retriever"]
    assert [type(r).__name__ for r in retriever.leaves()] == ["VectorRetriever", "GraphRetriever"]


def test_llm_entities_are_extracted_once_while_indexing(tmp_path: Path) -> None:
    generator = FnGenerator(lambda prompt: "- parental leave\n2. HR\nNONE")
    pipeline = NaiveRAGPipeline(
        HybridRetriever([BM25Retriever(), GraphRetriever()]),
        generator,
        enrichers=[EntityEnricher(generator, workers=1)],
    )
    pipeline.index([Document("You get sixteen weeks of parental leave.")])
    assert pipeline.chunks[0].metadata["entities"] == ["parental leave", "HR"]
    pipeline.save(tmp_path)
    calls = len(generator.prompts)
    fresh = NaiveRAGPipeline(HybridRetriever([BM25Retriever(), GraphRetriever()]), generator)
    fresh.load(tmp_path)
    assert len(generator.prompts) == calls  # loading rebuilds the graph from metadata


def test_parse_entities() -> None:
    assert parse_entities('* Nimbus\n  1) nimbus\n"Skua"\nNONE\n') == ["Nimbus", "Skua"]


# --- contextual retrieval ------------------------------------------------------------------


def test_contextual_enricher_prefixes_context_and_keeps_ids(tmp_path: Path) -> None:
    generator = FnGenerator(lambda prompt: "  From the ACME leave policy.\n")
    pipeline = NaiveRAGPipeline(
        BM25Retriever(), generator, enrichers=[ContextualEnricher(generator, workers=2)]
    )
    docs = [Document("It lasts sixteen weeks.", {"source": "leave.md"})]
    pipeline.index(docs)
    [chunk] = pipeline.chunks
    plain = pipeline.splitter.split_documents(docs)[0]
    assert chunk.content == "From the ACME leave policy.\n\nIt lasts sixteen weeks."
    assert chunk.metadata["context"] == "From the ACME leave policy."
    assert chunk.id == plain.id
    assert "<document>\nIt lasts sixteen weeks.\n</document>" in generator.prompts[0]
    # BM25 now finds it by words only the context has.
    assert pipeline.retrieve_for("ACME policy")[0].chunk.id == chunk.id

    # Unchanged files: nothing new to enrich, so no LLM calls.
    calls = len(generator.prompts)
    assert pipeline.update(docs) == (0, 0)
    assert len(generator.prompts) == calls

    pipeline.save(tmp_path)
    fresh = NaiveRAGPipeline(BM25Retriever(), generator, enrichers=pipeline.enrichers)
    fresh.load(tmp_path)
    assert fresh.chunks[0].content == chunk.content
    assert len(generator.prompts) == calls


def test_contextual_window_for_long_documents() -> None:
    generator = FnGenerator(lambda prompt: "ctx")
    enricher = ContextualEnricher(generator, max_document_chars=50)
    document = Document("a" * 100 + "NEEDLE" + "b" * 100)
    chunk = Chunk("NEEDLE", document.id)
    enricher.enrich([chunk], {document.id: document})
    [prompt] = generator.prompts
    window = prompt.split("<document>\n")[1].split("\n</document>")[0]
    assert len(window) == 50 and "NEEDLE" in window


def test_llm_features_refuse_the_echo_generator() -> None:
    config = Config()
    config.splitter.contextual = True
    config.compressor.provider = "llm"
    with pytest.raises(ValueError, match="splitter.contextual.*compressor.provider: llm"):
        build_components(config)
