from __future__ import annotations

import heapq
import math
from collections import Counter, defaultdict
from collections.abc import Collection

from easyrag.filters import MetadataFilter, compile_filter
from easyrag.retrievers.base import BaseRetriever
from easyrag.schema import Chunk, RetrievedChunk
from easyrag.text import tokenize


class BM25Retriever(BaseRetriever):
    """Sparse retrieval with an inverted index. Strong on exact terms: names, codes, rare words."""

    def __init__(
        self, top_k: int = 4, k1: float = 1.5, b: float = 0.75, stemming: bool = False
    ) -> None:
        super().__init__(top_k)
        self.k1 = k1
        self.b = b
        self.stemming = stemming  # match word forms: "returns" finds "returned" (English)
        self.chunks: list[Chunk] = []
        self._term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._total_length = 0
        self._postings: defaultdict[str, list[int]] = defaultdict(list)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            index = len(self.chunks)
            freqs = Counter(tokenize(chunk.content, stem=self.stemming))
            self.chunks.append(chunk)
            self._term_freqs.append(freqs)
            self._doc_lengths.append(sum(freqs.values()))
            self._total_length += self._doc_lengths[-1]
            for term in freqs:
                self._postings[term].append(index)

    def remove_chunks(self, chunk_ids: Collection[str]) -> None:
        ids = set(chunk_ids)
        kept = [c for c in self.chunks if c.id not in ids]
        if len(kept) == len(self.chunks):
            return
        # Postings hold positions, so rebuild; tokenizing is cheap next to embedding.
        self.chunks, self._term_freqs, self._doc_lengths = [], [], []
        self._total_length = 0
        self._postings = defaultdict(list)
        self.add_chunks(kept)

    def retrieve(
        self, query: str, top_k: int | None = None, filter: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        n = len(self.chunks)
        if n == 0:
            return []

        avg_len = self._total_length / n or 1.0
        k1, b = self.k1, self.b
        scores: defaultdict[int, float] = defaultdict(float)
        for term in set(tokenize(query, stem=self.stemming)):
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = math.log(1 + (n - len(postings) + 0.5) / (len(postings) + 0.5))
            term_freqs, lengths = self._term_freqs, self._doc_lengths
            for i in postings:
                tf = term_freqs[i][term]
                norm = k1 * (1 - b + b * lengths[i] / avg_len)
                scores[i] += idf * tf * (k1 + 1) / (tf + norm)
        predicate = compile_filter(filter)
        if predicate is not None:  # only chunks that matched a term need checking
            scores = defaultdict(
                float, {i: s for i, s in scores.items() if predicate(self.chunks[i])}
            )
        best = heapq.nlargest(top_k or self.top_k, scores.items(), key=lambda kv: kv[1])
        return [RetrievedChunk(self.chunks[i], score) for i, score in best]
