"""Features adapted from RAGFlow: auto-keywords and auto-questions, weighted hybrid fusion, a
similarity threshold, and RAPTOR summary trees."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from easyrag import Document, NaiveRAGPipeline
from easyrag.config import Config
from easyrag.embeddings import HashingEmbeddings
from easyrag.enrichers import KEYWORDS_KEY, QUESTIONS_KEY, KeywordEnricher, QuestionEnricher
from easyrag.factory import build_components, build_retriever
from easyrag.generators.base import BaseGenerator
from easyrag.raptor import RAPTOR_CHILDREN, RAPTOR_LEVEL, RaptorSummarizer, is_summary, kmeans
from easyrag.retrievers import BM25Retriever, HybridRetriever, VectorRetriever
from easyrag.retrievers.hybrid import weighted_score_fusion
from easyrag.schema import Chunk, RetrievedChunk
from easyrag.splitters import RecursiveCharacterSplitter


class _Scripted(BaseGenerator):
    """Replies with `reply(prompt)` and counts calls."""

    def __init__(self, reply: object) -> None:
        self.reply = reply

    def generate(self, prompt: str, system: str | None = None) -> str:
        self._record()
        return self.reply(prompt) if callable(self.reply) else str(self.reply)


def _chunk(text: str, chunk_id: str = "") -> Chunk:
    return Chunk(content=text, document_id="d", id=chunk_id)


# --- auto-keywords / auto-questions -----------------------------------------------------------


def test_keyword_enricher_appends_keywords_and_stores_them() -> None:
    enricher = KeywordEnricher(_Scripted("1. PTO\n- vacation\n* annual leave\nextra"), count=3)
    [chunk] = enricher.enrich([_chunk("Employees get 25 days of paid time off.")], {})
    assert chunk.metadata[KEYWORDS_KEY] == ["PTO", "vacation", "annual leave"]
    assert chunk.content.endswith("Keywords: PTO; vacation; annual leave")
    assert chunk.id == _chunk("Employees get 25 days of paid time off.").id  # id is kept


def test_question_enricher_appends_questions() -> None:
    reply = "How many days off do I get?\nIs time off paid?"
    [chunk] = QuestionEnricher(_Scripted(reply), count=5).enrich([_chunk("25 days, paid.")], {})
    assert chunk.metadata[QUESTIONS_KEY] == ["How many days off do I get?", "Is time off paid?"]
    assert "Questions: How many days off do I get? Is time off paid?" in chunk.content


def test_empty_reply_leaves_the_chunk_unchanged() -> None:
    original = _chunk("Some text.")
    assert KeywordEnricher(_Scripted("NONE")).enrich([original], {}) == [original]


def test_keywords_let_bm25_find_a_chunk_by_a_synonym() -> None:
    generator = _Scripted(lambda p: "vacation\nholiday" if "paid time off" in p else "NONE")
    pipeline = NaiveRAGPipeline(
        retriever=BM25Retriever(),
        generator=generator,
        enrichers=[KeywordEnricher(generator, 2)],
        top_k=1,
    )
    pipeline.index(
        [Document("Employees get 25 days of paid time off."), Document("Offices open at 9.")]
    )
    [hit] = pipeline.search("how much vacation", 1)
    assert "paid time off" in hit.chunk.content


# --- weighted fusion and similarity threshold -------------------------------------------------


def _results(*pairs: tuple[str, float]) -> list[RetrievedChunk]:
    return [RetrievedChunk(_chunk(cid, cid), score) for cid, score in pairs]


def test_weighted_fusion_scales_each_list_and_weighs_them() -> None:
    keyword = _results(("a", 12.0), ("b", 4.0), ("c", 2.0))  # unbounded BM25 scores
    vector = _results(("b", 0.9), ("c", 0.8), ("d", 0.1))  # cosines
    fused = {r.chunk.id: r.score for r in weighted_score_fusion([keyword, vector], [0.7, 0.3])}
    assert fused["a"] == pytest.approx(0.7)  # top keyword hit, absent from vector
    assert fused["b"] == pytest.approx(0.7 * 0.2 + 0.3 * 1.0)
    assert fused["d"] == pytest.approx(0.0)
    assert max(fused, key=fused.__getitem__) == "a"


def test_weighted_fusion_missing_list_counts_as_zero() -> None:
    # a lone hit scales to 1 in its list; the empty list contributes 0 of its half
    assert weighted_score_fusion([_results(("a", 3.0)), []])[0].score == pytest.approx(0.5)


def test_hybrid_rejects_unknown_fusion() -> None:
    with pytest.raises(ValueError, match="fusion"):
        HybridRetriever([BM25Retriever()], fusion="sum")


def test_keyword_weight_one_ranks_by_bm25_alone() -> None:
    config = Config.from_dict(
        {"retriever": {"method": "hybrid", "fusion": "weighted", "keyword_weight": 1.0}}
    ).retriever
    retriever = build_retriever(config, HashingEmbeddings())
    assert isinstance(retriever, HybridRetriever)
    assert retriever.weights == [2.0, 0.0]
    chunks = [_chunk("the zebra eats grass", "z"), _chunk("lions eat meat", "l")]
    retriever.add_chunks(chunks)
    assert retriever.retrieve("zebra", 1)[0].chunk.id == "z"


def test_default_hybrid_weights_are_unchanged() -> None:
    retriever = build_retriever(Config().retriever, HashingEmbeddings())
    assert isinstance(retriever, HybridRetriever)
    assert retriever.weights == [1.0, 1.0] and retriever.fusion == "rrf"


def test_min_score_drops_dissimilar_vector_results() -> None:
    retriever = VectorRetriever(HashingEmbeddings(), min_score=0.5)
    retriever.add_chunks([_chunk("parental leave lasts sixteen weeks", "p")])
    assert retriever.retrieve("parental leave lasts sixteen weeks", 4)[0].chunk.id == "p"
    assert retriever.retrieve("quarterly revenue of the zinc mine", 4) == []


@pytest.mark.parametrize(
    "values",
    [
        {"retriever": {"fusion": "sum"}},
        {"retriever": {"keyword_weight": 1.5}},
        {"retriever": {"min_score": 1.0}},
        {"splitter": {"raptor_cluster_size": 1}},
        {"splitter": {"keywords": -1}},
    ],
)
def test_invalid_new_settings_are_rejected(values: dict[str, dict[str, object]]) -> None:
    with pytest.raises(ValueError):
        Config.from_dict(values).validate()


@pytest.mark.parametrize(
    "values",
    [{"keywords": 3}, {"questions": 2}, {"raptor": True}],
)
def test_llm_index_features_refuse_the_echo_generator(values: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="needs an LLM"):
        build_components(Config.from_dict({"splitter": values}))


# --- RAPTOR -----------------------------------------------------------------------------------


def test_kmeans_separates_clear_groups_deterministically() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal([5, 0, 0], 0.1, size=(6, 3))
    b = rng.normal([0, 5, 0], 0.1, size=(6, 3))
    vectors = np.vstack([a, b])
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    labels = kmeans(vectors, 2, seed=0)
    assert len(set(labels[:6])) == 1 and len(set(labels[6:])) == 1
    assert labels[0] != labels[6]
    assert (kmeans(vectors, 2, seed=0) == labels).all()


def _summary_reply(prompt: str) -> str:
    passages = re.findall(r"^\[(\d+)\]", prompt, flags=re.MULTILINE)
    return f"Summary of {len(passages)} passages: " + " ".join(re.findall(r"topic\w+", prompt)[:3])


def _raptor_pipeline(generator: BaseGenerator, cluster_size: int = 2) -> NaiveRAGPipeline:
    embeddings = HashingEmbeddings()
    return NaiveRAGPipeline(
        retriever=VectorRetriever(embeddings),
        generator=generator,
        splitter=RecursiveCharacterSplitter(60, 0),
        summarizer=RaptorSummarizer(generator, embeddings, cluster_size=cluster_size, workers=1),
    )


_TEXT = "\n\n".join(f"Paragraph about topic{i} with some detail number {i}." for i in range(6))


def test_raptor_builds_a_summary_tree_over_a_source() -> None:
    generator = _Scripted(_summary_reply)
    pipeline = _raptor_pipeline(generator)
    added = pipeline.index([Document(_TEXT, {"source": "notes.md"})])
    summaries = [c for c in pipeline.chunks if is_summary(c)]
    assert added == 6  # summaries are not counted as added chunks
    assert summaries and max(c.metadata[RAPTOR_LEVEL] for c in summaries) >= 2
    leaf_ids = {c.id for c in pipeline.chunks if not is_summary(c)}
    level_one = [c for c in summaries if c.metadata[RAPTOR_LEVEL] == 1]
    assert all(set(c.metadata[RAPTOR_CHILDREN]) <= leaf_ids for c in level_one)
    assert all(c.source == "notes.md" for c in summaries)
    assert generator.usage.calls == len(summaries)


def test_raptor_unchanged_update_costs_nothing_and_keeps_summaries() -> None:
    generator = _Scripted(_summary_reply)
    pipeline = _raptor_pipeline(generator)
    doc = Document(_TEXT, {"source": "notes.md"})
    pipeline.index([doc])
    before = sorted(c.id for c in pipeline.chunks)
    calls = generator.usage.calls
    assert pipeline.update([doc]) == (0, 0)
    assert sorted(c.id for c in pipeline.chunks) == before
    assert generator.usage.calls == calls


def test_raptor_rebuilds_a_changed_source_and_drops_a_removed_one() -> None:
    pipeline = _raptor_pipeline(_Scripted(_summary_reply))
    pipeline.index(
        [Document(_TEXT, {"source": "notes.md"}), Document(_TEXT + " x", {"source": "other.md"})]
    )
    old = {c.id for c in pipeline.chunks if is_summary(c) and c.source == "notes.md"}

    changed = _TEXT.replace("topic5", "topicNEW")
    added, removed = pipeline.update([Document(changed, {"source": "notes.md"})])
    assert (added, removed) == (6, 6)  # chunk ids include the document id: all change
    new = [c for c in pipeline.chunks if is_summary(c) and c.source == "notes.md"]
    assert new and old.isdisjoint(c.id for c in new)
    leaf_ids = {c.id for c in pipeline.chunks if not is_summary(c)}
    assert all(
        set(c.metadata[RAPTOR_CHILDREN]) <= leaf_ids for c in new if c.metadata[RAPTOR_LEVEL] == 1
    )

    assert pipeline.remove(["notes.md"]) == 6
    assert all(c.source == "other.md" for c in pipeline.chunks)
    assert any(is_summary(c) for c in pipeline.chunks)


def test_raptor_summaries_survive_save_and_load(tmp_path: Path) -> None:
    pipeline = _raptor_pipeline(_Scripted(_summary_reply))
    pipeline.index([Document(_TEXT, {"source": "notes.md"})])
    pipeline.save(tmp_path)

    loaded = _raptor_pipeline(_Scripted("must not be called"))
    loaded.load(tmp_path)
    assert sorted(c.id for c in loaded.chunks) == sorted(c.id for c in pipeline.chunks)
    assert loaded.generator.usage.calls == 0


def test_raptor_skips_a_single_chunk_source() -> None:
    generator = _Scripted(_summary_reply)
    pipeline = _raptor_pipeline(generator)
    pipeline.index([Document("Just one short line.", {"source": "tiny.md"})])
    assert not any(is_summary(c) for c in pipeline.chunks)
    assert generator.usage.calls == 0
