from collections import defaultdict
from collections.abc import Collection, Sequence

from easyrag.filters import MetadataFilter, compile_filter
from easyrag.retrievers.base import BaseRetriever
from easyrag.schema import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    result_lists: Sequence[list[RetrievedChunk]],
    weights: Sequence[float] | None = None,
    rrf_k: int = 60,
) -> list[RetrievedChunk]:
    """Merge ranked lists: score(chunk) = sum_i weight_i / (rrf_k + rank_i(chunk)), best first.

    Only ranks are used, so the raw scores of different retrievers or queries never need
    calibrating against each other.
    """
    weights = weights if weights is not None else [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must be one entry per result list")
    scores: defaultdict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}

    for results, weight in zip(result_lists, weights, strict=True):
        counted: set[str] = set()
        for rank, result in enumerate(results, start=1):
            if result.chunk.id in counted:  # a duplicate in one list must not add score twice
                continue
            counted.add(result.chunk.id)
            scores[result.chunk.id] += weight / (rrf_k + rank)
            chunks[result.chunk.id] = result.chunk

    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [RetrievedChunk(chunks[cid], score) for cid, score in ranked]


def weighted_score_fusion(
    result_lists: Sequence[list[RetrievedChunk]],
    weights: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Merge ranked lists by their scores, as RAGFlow does: each list's scores are min-max
    scaled to [0, 1] (BM25 scores are unbounded, cosines are not), and a chunk's score is the
    weighted sum of its scaled scores, missing from a list counting as 0. Best first.

    Unlike RRF it keeps how much better the top hit is than the next, so a near-exact keyword
    match can outweigh several middling vector hits.
    """
    weights = weights if weights is not None else [1.0] * len(result_lists)
    if len(weights) != len(result_lists):
        raise ValueError("weights must be one entry per result list")
    total = sum(weights) or 1.0
    scores: defaultdict[str, float] = defaultdict(float)
    chunks: dict[str, Chunk] = {}
    for results, weight in zip(result_lists, weights, strict=True):
        if not results:
            continue
        best: dict[str, float] = {}
        for result in results:  # a duplicate in one list counts once, with its best score
            best[result.chunk.id] = max(best.get(result.chunk.id, result.score), result.score)
            chunks[result.chunk.id] = result.chunk
        low, high = min(best.values()), max(best.values())
        for chunk_id, score in best.items():
            scaled = (score - low) / (high - low) if high > low else 1.0
            scores[chunk_id] += weight / total * scaled
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    return [RetrievedChunk(chunks[cid], score) for cid, score in ranked]


FUSION_METHODS = ("rrf", "weighted")


class HybridRetriever(BaseRetriever):
    """Combine e.g. BM25 (exact terms) with vector search (meaning): by reciprocal rank fusion
    (`fusion="rrf"`, ranks only), or by `weighted_score_fusion` (`fusion="weighted"`)."""

    def __init__(
        self,
        retrievers: list[BaseRetriever],
        weights: list[float] | None = None,
        top_k: int = 4,
        rrf_k: int = 60,
        fetch_k: int | None = None,
        fusion: str = "rrf",
    ) -> None:
        super().__init__(top_k)

        if weights is not None and len(weights) != len(retrievers):
            raise ValueError("weights must be one entry per retriever")
        if fusion not in FUSION_METHODS:
            raise ValueError(f"fusion must be one of {', '.join(FUSION_METHODS)}, got {fusion!r}")

        self.retrievers = retrievers
        self.weights = weights or [1.0] * len(retrievers)
        self.rrf_k = rrf_k
        self.fetch_k = fetch_k
        self.fusion = fusion

    def leaves(self) -> list[BaseRetriever]:
        return [leaf for retriever in self.retrievers for leaf in retriever.leaves()]

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for retriever in self.retrievers:
            retriever.add_chunks(chunks)

    def remove_chunks(self, chunk_ids: Collection[str]) -> None:
        for retriever in self.retrievers:
            retriever.remove_chunks(chunk_ids)

    def retrieve(
        self, query: str, top_k: int | None = None, filter: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or self.top_k
        fetch_k = max(self.fetch_k or 0, top_k * 2)
        predicate = compile_filter(filter)  # compile once for every sub-retriever
        # Weight 0 turns a retriever off: its results would only pad the list with score 0
        used = [(r, w) for r, w in zip(self.retrievers, self.weights, strict=True) if w > 0]
        weights = [w for _, w in used]
        result_lists = [r.retrieve(query, fetch_k, filter=predicate) for r, _ in used]
        if self.fusion == "weighted":
            return weighted_score_fusion(result_lists, weights)[:top_k]
        return reciprocal_rank_fusion(result_lists, weights, self.rrf_k)[:top_k]
