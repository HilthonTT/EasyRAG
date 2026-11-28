from __future__ import annotations

import numpy as np

from easyrag.embeddings.base import BaseEmbeddings
from easyrag.splitters.base import BaseSplitter
from easyrag.splitters.length import LengthFunction
from easyrag.splitters.recursive import RecursiveCharacterSplitter
from easyrag.text import sentence_spans
from easyrag.vectorstores.base import normalize_rows


class SemanticSplitter(BaseSplitter):
    """Start a new chunk where the topic changes, judged by embeddings (Kamradt's
    "semantic chunking").

    Each sentence is embedded together with `window` sentences on either side, and the cosine
    distance between neighbours is measured. Breaks go where that distance is in the top
    `100 - breakpoint_percentile` percent for the document, and wherever a chunk would grow past
    `chunk_size`. A single sentence longer than `chunk_size` is split like the recursive splitter
    does. Chunks follow topic boundaries, so `chunk_overlap` is not used.

    It embeds every sentence of the corpus while indexing, so it costs about `2 * window + 1`
    times the embedding of the text itself; turn on `cache.embeddings` to pay that once.
    """

    def __init__(
        self,
        embeddings: BaseEmbeddings,
        chunk_size: int = 800,
        chunk_overlap: int = 0,
        breakpoint_percentile: float = 95,
        window: int = 1,
        length_function: LengthFunction | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap, length_function)
        if not 0 < breakpoint_percentile <= 100:
            raise ValueError("breakpoint_percentile must be in (0, 100]")
        self.embeddings = embeddings
        self.breakpoint_percentile = breakpoint_percentile
        self.window = max(0, window)
        self._fallback = RecursiveCharacterSplitter(chunk_size, 0, length_function=length_function)

    def split_text(self, text: str) -> list[str]:
        spans = sentence_spans(text)
        if len(spans) < 2:
            return self._fallback.split_text(text)
        sentences = [text[a:b] for a, b in spans]
        breaks = self._breakpoints(sentences)

        chunks: list[str] = []
        first = 0  # index of the first sentence of the chunk being built
        for i in range(1, len(spans) + 1):
            at_end = i == len(spans)
            candidate = text[spans[first][0] : spans[i][1]] if not at_end else ""
            if at_end or i - 1 in breaks or self.length(candidate) > self.chunk_size:
                piece = text[spans[first][0] : spans[i - 1][1]]
                if self.length(piece) > self.chunk_size:  # one very long sentence
                    chunks.extend(self._fallback.split_text(piece))
                else:
                    chunks.append(piece)
                first = i
        return [c for c in (c.strip() for c in chunks) if c]

    def _breakpoints(self, sentences: list[str]) -> set[int]:
        """Indices `i` such that a chunk should end after sentence `i`."""
        if self.breakpoint_percentile >= 100:  # only chunk_size decides
            return set()
        w = self.window
        groups = [" ".join(sentences[max(0, i - w) : i + w + 1]) for i in range(len(sentences))]
        vectors = normalize_rows(np.asarray(self.embeddings.embed_documents(groups), dtype=float))
        distances = 1.0 - np.sum(vectors[:-1] * vectors[1:], axis=1)
        threshold = float(np.percentile(distances, self.breakpoint_percentile))
        return {i for i, d in enumerate(distances.tolist()) if d > threshold}
