from __future__ import annotations

from abc import ABC, abstractmethod

from easyrag.schema import RetrievedChunk


class BaseReranker(ABC):
    """Interface for rescoring retrieved chunks against the query (second retrieval stage)."""

    @abstractmethod
    def rerank(self, query: str, results: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        """Return the `top_k` best of `results`, rescored, best first."""


class RerankerChain(BaseReranker):
    """Run rerankers in turn: each rescores all candidates, the last one keeps `top_k`.

    For example a cross-encoder for relevance followed by `MMRReranker` for diversity.
    """

    def __init__(self, rerankers: list[BaseReranker]) -> None:
        if not rerankers:
            raise ValueError("RerankerChain needs at least one reranker")
        self.rerankers = rerankers

    def rerank(self, query: str, results: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        for reranker in self.rerankers[:-1]:
            results = reranker.rerank(query, results, len(results))
        return self.rerankers[-1].rerank(query, results, top_k)
