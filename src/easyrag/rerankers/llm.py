from __future__ import annotations

import re

from easyrag.generators.base import BaseGenerator
from easyrag.rerankers.base import BaseReranker
from easyrag.schema import RetrievedChunk

RERANK_PROMPT = """Rank the passages by how useful they are for answering the question, most \
useful first.

Question: {question}

{passages}

Reply with only the passage numbers, most useful first, separated by commas (for example: 3, 1, \
2). Leave out passages that do not help at all."""


class LLMReranker(BaseReranker):
    """Listwise reranking with the generator (RankGPT-style): one LLM call sees all candidates
    and orders them. Needs no extra model download, and the LLM can judge relevance that needs
    reasoning; slower and costlier than a cross-encoder.

    Passages the model leaves out or cannot be parsed keep their retrieval order after the ranked
    ones, so a sloppy reply never loses a candidate. Each passage is cut to `max_chars` in the
    prompt.
    """

    def __init__(self, generator: BaseGenerator, max_chars: int = 1500) -> None:
        self.generator = generator
        self.max_chars = max_chars

    def rerank(self, query: str, results: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if len(results) < 2:
            return results[:top_k]
        passages = "\n\n".join(
            f"[{i}] {r.chunk.content[: self.max_chars]}" for i, r in enumerate(results, start=1)
        )
        reply = self.generator.generate(RERANK_PROMPT.format(question=query, passages=passages))
        order = parse_ranking(reply, len(results))
        order += [i for i in range(len(results)) if i not in order]
        n = len(order)
        return [RetrievedChunk(results[i].chunk, float(n - rank)) for rank, i in enumerate(order)][
            :top_k
        ]


def parse_ranking(reply: str, n: int) -> list[int]:
    """0-based passage indices in the order the reply lists them (`"[3] > [1], 2"` -> 2, 0, 1)."""
    order: list[int] = []
    for number in re.findall(r"\d+", reply):
        i = int(number) - 1
        if 0 <= i < n and i not in order:
            order.append(i)
    return order
