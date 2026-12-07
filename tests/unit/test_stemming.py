"""The Porter stemmer and stemmed BM25 (`retriever.stemming`)."""

import pytest

from easyrag.config import Config
from easyrag.embeddings.fake import FakeEmbeddings
from easyrag.factory import build_retriever
from easyrag.retrievers import BM25Retriever, HybridRetriever
from easyrag.schema import Chunk
from easyrag.stemmer import stem
from easyrag.text import tokenize

# From Porter (1980), the paper's own examples, one or two per step.
PORTER_EXAMPLES = {
    "caresses": "caress", "ponies": "poni", "cats": "cat", "feed": "feed", "agreed": "agre",
    "plastered": "plaster", "motoring": "motor", "sing": "sing", "conflated": "conflat",
    "hopping": "hop", "falling": "fall", "filing": "file", "happy": "happi", "sky": "sky",
    "relational": "relat", "conditional": "condit", "digitizer": "digit",
    "vietnamization": "vietnam", "operator": "oper", "hopefulness": "hope",
    "sensibiliti": "sensibl", "triplicate": "triplic", "formative": "form", "goodness": "good",
    "revival": "reviv", "allowance": "allow", "adjustment": "adjust", "adoption": "adopt",
    "effective": "effect", "probate": "probat", "rate": "rate", "cease": "ceas",
    "controll": "control", "roll": "roll",
}  # fmt: skip


@pytest.mark.parametrize(("word", "expected"), PORTER_EXAMPLES.items())
def test_porter_examples(word: str, expected: str) -> None:
    assert stem(word) == expected


def test_short_and_non_alphabetic_tokens_are_kept() -> None:
    assert stem("is") == "is"
    assert stem("sku42s") == "sku42s"


def test_tokenize_stems_only_when_asked() -> None:
    assert tokenize("Returned returns") == ["returned", "returns"]
    assert tokenize("Returned returns", stem=True) == ["return", "return"]


def test_stemmed_bm25_matches_other_word_forms() -> None:
    chunks = [Chunk("Customers returned 40 units.", "d1"), Chunk("Shipping is free.", "d2")]
    plain, stemmed = BM25Retriever(), BM25Retriever(stemming=True)
    for retriever in (plain, stemmed):
        retriever.add_chunks(chunks)

    assert plain.retrieve("returns") == []
    assert [r.chunk.content for r in stemmed.retrieve("returns")] == [chunks[0].content]


def test_config_turns_stemming_on() -> None:
    config = Config()
    config.retriever.stemming = True
    retriever = build_retriever(config.retriever, embeddings=FakeEmbeddings())
    assert isinstance(retriever, HybridRetriever)
    assert any(isinstance(r, BM25Retriever) and r.stemming for r in retriever.leaves())
