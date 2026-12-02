"""Features adapted from RAGFlow: auto-keywords and auto-questions."""

from __future__ import annotations

import pytest

from easyrag import Document, NaiveRAGPipeline
from easyrag.config import Config
from easyrag.enrichers import KEYWORDS_KEY, QUESTIONS_KEY, KeywordEnricher, QuestionEnricher
from easyrag.factory import build_components
from easyrag.generators.base import BaseGenerator
from easyrag.retrievers import BM25Retriever
from easyrag.schema import Chunk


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


@pytest.mark.parametrize(
    "values",
    [
        {"splitter": {"keywords": -1}},
        {"splitter": {"questions": -1}},
    ],
)
def test_invalid_new_settings_are_rejected(values: dict[str, dict[str, object]]) -> None:
    with pytest.raises(ValueError):
        Config.from_dict(values).validate()


@pytest.mark.parametrize(
    "values",
    [{"keywords": 3}, {"questions": 2}],
)
def test_llm_index_features_refuse_the_echo_generator(values: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="needs an LLM"):
        build_components(Config.from_dict({"splitter": values}))
