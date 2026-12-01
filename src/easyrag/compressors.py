"""Context compression: trim retrieved passages to what is relevant before generation.

Shorter contexts cost fewer tokens and give the generator less to be distracted by. A compressed
passage keeps its chunk id, source and score, so citations and evaluation still point at it; its
metadata gets `compressed: True`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from easyrag.embeddings.base import BaseEmbeddings
from easyrag.generators.base import BaseGenerator, map_in_context
from easyrag.schema import RetrievedChunk
from easyrag.text import sentence_spans
from easyrag.vectorstores.base import normalize_rows

GAP = " [...] "

EXTRACT_PROMPT = """Copy, word for word, only the sentences of the passage that help answer the \
question. Do not add, explain or rephrase anything. If nothing in the passage helps, reply \
exactly NONE.

Question: {question}

Passage:
{passage}"""


class BaseCompressor(ABC):
    @abstractmethod
    def compress(self, question: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Return the passages to generate from: trimmed, and possibly fewer."""


def _compressed(result: RetrievedChunk, content: str) -> RetrievedChunk:
    if content == result.chunk.content:
        return result
    chunk = replace(
        result.chunk, content=content, metadata={**result.chunk.metadata, "compressed": True}
    )
    return RetrievedChunk(chunk, result.score)


class EmbeddingCompressor(BaseCompressor):
    """Keep the sentences whose embedding has cosine similarity of at least `min_similarity` with
    the question (and always each passage's best sentence, so no passage is emptied). No LLM;
    the sentences are embedded on every question.

    The right threshold depends on the embedding model: about 0.5 suits normalized sentence
    transformers; hashing embeddings score lower. Gaps between kept sentences are marked
    `[...]`.
    """

    def __init__(self, embeddings: BaseEmbeddings, min_similarity: float = 0.5) -> None:
        self.embeddings = embeddings
        self.min_similarity = min_similarity

    def compress(self, question: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        spans = [sentence_spans(r.chunk.content) for r in results]
        sentences = [
            r.chunk.content[a:b] for r, s in zip(results, spans, strict=True) for a, b in s
        ]
        if not sentences:
            return results
        query = normalize_rows(np.asarray([self.embeddings.embed_query(question)], dtype=float))[0]
        vectors = normalize_rows(np.asarray(self.embeddings.embed_documents(sentences), float))
        similarity = (vectors @ query).tolist()

        compressed, position = [], 0
        for result, chunk_spans in zip(results, spans, strict=True):
            scores = similarity[position : position + len(chunk_spans)]
            position += len(chunk_spans)
            if len(chunk_spans) <= 1:
                compressed.append(result)
                continue
            best = max(range(len(scores)), key=scores.__getitem__)
            keep = [i for i, s in enumerate(scores) if s >= self.min_similarity or i == best]
            compressed.append(_compressed(result, _join(result.chunk.content, chunk_spans, keep)))
        return compressed


class LLMCompressor(BaseCompressor):
    """The generator copies out the sentences of each passage that help answer the question
    (LangChain's `LLMChainExtractor`); passages it finds useless are dropped. One LLM call per
    passage, run `workers` at a time. A reply longer than the passage is ignored (the model
    rewrote instead of extracting) and the passage kept whole.
    """

    def __init__(self, generator: BaseGenerator, workers: int = 4) -> None:
        self.generator = generator
        self.workers = max(1, workers)

    def compress(self, question: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        def one(result: RetrievedChunk) -> RetrievedChunk | None:
            passage = result.chunk.content
            reply = self.generator.generate(
                EXTRACT_PROMPT.format(question=question, passage=passage)
            ).strip()
            if reply.strip(" .\"'").upper() == "NONE":
                return None
            if not reply or len(reply) > len(passage):
                return result
            return _compressed(result, reply)

        if self.workers == 1 or len(results) < 2:
            kept = [one(r) for r in results]
        else:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                kept = map_in_context(pool, one, results)
        return [r for r in kept if r is not None]


def _join(text: str, spans: list[tuple[int, int]], keep: list[int]) -> str:
    """The kept sentences, adjacent ones as in `text`, separated runs joined with `GAP`."""
    runs: list[tuple[int, int]] = []
    for i in keep:
        if runs and i == runs[-1][1] + 1:
            runs[-1] = (runs[-1][0], i)
        else:
            runs.append((i, i))
    return GAP.join(text[spans[a][0] : spans[b][1]] for a, b in runs)
