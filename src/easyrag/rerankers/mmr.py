from __future__ import annotations

import numpy as np

from easyrag.embeddings.base import BaseEmbeddings
from easyrag.rerankers.base import BaseReranker
from easyrag.schema import RetrievedChunk
from easyrag.vectorstores.base import normalize_rows


class MMRReranker(BaseReranker):
    """Maximal marginal relevance (Carbonell & Goldstein, 1998): pick passages that are relevant
    and unlike the ones already picked, so `top_k` slots are not spent on near-copies (the same
    paragraph in three versions of a document, say).

    Each step picks the candidate maximising
    `(1 - diversity) * relevance - diversity * max similarity to the picked ones`.
    Relevance is the incoming score scaled to [0, 1], so it follows whatever ranked the candidates
    (fusion, a cross-encoder); similarity is the cosine of the candidates' embeddings. `diversity`
    0 keeps the incoming order. Candidates are embedded on every query; `cache.embeddings`
    makes that a lookup.
    """

    def __init__(self, embeddings: BaseEmbeddings, diversity: float = 0.3) -> None:
        if not 0 <= diversity < 1:
            raise ValueError(f"diversity must be in [0, 1), got {diversity}")
        self.embeddings = embeddings
        self.diversity = diversity

    def rerank(self, query: str, results: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if len(results) < 2 or self.diversity == 0:
            return results[:top_k]
        scores = np.array([r.score for r in results], dtype=float)
        spread = scores.max() - scores.min()
        relevance = (scores - scores.min()) / spread if spread > 0 else np.ones_like(scores)
        vectors = normalize_rows(
            np.asarray(self.embeddings.embed_documents([r.chunk.content for r in results]), float)
        )
        similarity = vectors @ vectors.T

        picked: list[int] = []
        picked_scores: list[float] = []
        remaining = list(range(len(results)))
        while remaining and len(picked) < top_k:
            if picked:
                redundancy = similarity[np.ix_(remaining, picked)].max(axis=1)
            else:
                redundancy = np.zeros(len(remaining))
            mmr = (1 - self.diversity) * relevance[remaining] - self.diversity * redundancy
            best = int(np.argmax(mmr))
            picked.append(remaining.pop(best))
            picked_scores.append(float(mmr[best]))
        return [
            RetrievedChunk(results[i].chunk, s) for i, s in zip(picked, picked_scores, strict=True)
        ]
