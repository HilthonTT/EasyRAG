"""Rerankers: LLM listwise, hosted APIs (Cohere, Voyage, Jina), MMR diversity and chains."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
from collections.abc import Callable
from typing import Any

import pytest

from easyrag.config import Config
from easyrag.embeddings.fake import FakeEmbeddings
from easyrag.factory import build_reranker
from easyrag.generators.base import BaseGenerator
from easyrag.rerankers import APIReranker, LLMReranker, MMRReranker, RerankerChain
from easyrag.rerankers.llm import parse_ranking
from easyrag.schema import Chunk, RetrievedChunk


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


# --- rerankers -----------------------------------------------------------------------------


def test_llm_reranker_orders_by_reply_and_keeps_omitted() -> None:
    generator = FnGenerator(lambda prompt: "Ranking: [3], 1")
    results = _results("a", "b", "c")
    reranked = LLMReranker(generator).rerank("q", results, top_k=3)
    assert [r.chunk.content for r in reranked] == ["c", "a", "b"]
    assert "[2] b" in generator.prompts[0]


def test_parse_ranking_ignores_out_of_range_and_repeats() -> None:
    assert parse_ranking("2, 9, 2, 0, 1", 3) == [1, 0]


def _fake_urlopen(reply: dict[str, Any], seen: list[dict[str, Any]]) -> Callable[..., Any]:
    def urlopen(request: Any, timeout: float = 0) -> Any:
        seen.append(
            {
                "url": request.full_url,
                "body": json.loads(request.data),
                "auth": request.get_header("Authorization"),
            }
        )
        return io.BytesIO(json.dumps(reply).encode())

    return urlopen


@pytest.mark.parametrize(
    ("provider", "results_key", "top_key", "url"),
    [
        ("cohere", "results", "top_n", "https://api.cohere.com/v2/rerank"),
        ("voyage", "data", "top_k", "https://api.voyageai.com/v1/rerank"),
        ("jina", "results", "top_n", "https://api.jina.ai/v1/rerank"),
    ],
)
def test_api_rerankers(
    monkeypatch: pytest.MonkeyPatch, provider: str, results_key: str, top_key: str, url: str
) -> None:
    seen: list[dict[str, Any]] = []
    reply = {
        results_key: [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}]
    }
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen(reply, seen))
    reranker = APIReranker(provider, api_key="secret")
    reranked = reranker.rerank("q", _results("a", "b", "c"), top_k=2)
    assert [(r.chunk.content, r.score) for r in reranked] == [("c", 0.9), ("a", 0.2)]
    assert seen[0]["url"] == url
    assert seen[0]["auth"] == "Bearer secret"
    assert seen[0]["body"]["documents"] == ["a", "b", "c"]
    assert seen[0]["body"][top_key] == 2


def test_api_reranker_needs_a_key_unless_self_hosted(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("COHERE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="COHERE_API_KEY"):
        APIReranker("cohere")
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr("urllib.request.urlopen", _fake_urlopen({"results": []}, seen))
    APIReranker("cohere", base_url="http://localhost:7997/").rerank("q", _results("a"), 1)
    assert seen[0]["url"] == "http://localhost:7997/v2/rerank"
    assert seen[0]["auth"] is None


def test_api_reranker_reports_http_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(request: Any, timeout: float = 0) -> Any:
        raise urllib.error.HTTPError(
            request.full_url, 401, "Unauthorized", {}, io.BytesIO(b'{"message": "bad key"}')
        )

    monkeypatch.setattr("urllib.request.urlopen", fail)
    with pytest.raises(RuntimeError, match="HTTP 401.*bad key"):
        APIReranker("voyage", api_key="x", max_retries=0).rerank("q", _results("a"), 1)


def test_mmr_skips_near_duplicates() -> None:
    results = _results(
        "parental leave lasts sixteen weeks",
        "parental leave lasts sixteen weeks!",
        "fathers also get parental leave",
    )
    picked = MMRReranker(FakeEmbeddings(), diversity=0.6).rerank("q", results, top_k=2)
    assert [r.chunk.content for r in picked] == [results[0].chunk.content, results[2].chunk.content]
    plain = MMRReranker(FakeEmbeddings(), diversity=0.0).rerank("q", results, top_k=2)
    assert [r.chunk.content for r in plain] == [r.chunk.content for r in results[:2]]


def test_mmr_rejects_bad_diversity() -> None:
    with pytest.raises(ValueError):
        MMRReranker(FakeEmbeddings(), diversity=1.0)


def test_chain_rescores_all_then_cuts() -> None:
    generator = FnGenerator(lambda prompt: "3, 2, 1")
    chain = RerankerChain([LLMReranker(generator), MMRReranker(FakeEmbeddings(), 0.0)])
    assert [r.chunk.content for r in chain.rerank("q", _results("a", "b", "c"), 2)] == ["c", "b"]


def test_build_reranker_chains_mmr_after_the_provider() -> None:
    config = Config()
    config.reranker.provider, config.reranker.diversity = "llm", 0.3
    reranker = build_reranker(config.reranker, FakeEmbeddings(), FnGenerator(str))
    assert isinstance(reranker, RerankerChain)
    assert [type(r) for r in reranker.rerankers] == [LLMReranker, MMRReranker]
    config.reranker.provider = "none"
    assert isinstance(build_reranker(config.reranker, FakeEmbeddings()), MMRReranker)


def test_reranker_diversity_is_validated() -> None:
    config = Config()
    config.reranker.diversity = 1.0
    with pytest.raises(ValueError, match="diversity"):
        config.validate()
