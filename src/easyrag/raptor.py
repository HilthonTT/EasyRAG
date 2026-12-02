"""RAPTOR: a tree of LLM summaries over each source's chunks (Sarthi et al., 2024), as RAGFlow
offers it per document.

Chunks are clustered by embedding, an LLM summarizes each cluster, and the summaries are
clustered and summarized again, up to `max_levels` times. Every summary is indexed next to the
chunks, so a question about a whole document or section ("what are the main risks in this
report?") can match a summary, while a detailed question still matches the original chunks.

Summaries are built per source file (or per document, for text indexed without a source). The
pipeline rebuilds a source's summaries whenever its chunks change, and drops them with it, so
incremental `update` / `remove` keep the tree consistent. Each rebuild costs one LLM call per
cluster; turn on `cache.llm` so unchanged clusters are replayed for free.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from easyrag.embeddings.base import BaseEmbeddings
from easyrag.generators.base import BaseGenerator, map_in_context
from easyrag.schema import Chunk
from easyrag.vectorstores.base import normalize_rows

# Metadata of a summary chunk: its level in the tree (1 = summarizes chunks) and the ids of the
# chunks or summaries it summarizes.
RAPTOR_LEVEL = "raptor_level"
RAPTOR_CHILDREN = "raptor_children"

SUMMARY_PROMPT = """Here are related passages from {source}:

{passages}

Write a concise summary of these passages that keeps their key facts, names, numbers and \
conclusions, so the summary can answer questions about them as a whole. Answer with only the \
summary."""


def is_summary(chunk: Chunk) -> bool:
    return RAPTOR_LEVEL in chunk.metadata


class RaptorSummarizer:
    """Builds the summary chunks for one source's chunks; see the module docstring.

    `cluster_size` is the target number of chunks (or summaries) per cluster: each level has
    about `len(nodes) / cluster_size` clusters, so the tree narrows by that factor per level.
    The prompt holds at most `max_input_chars` of a cluster's text.
    """

    def __init__(
        self,
        generator: BaseGenerator,
        embeddings: BaseEmbeddings,
        cluster_size: int = 8,
        max_levels: int = 3,
        max_input_chars: int = 12000,
        workers: int = 4,
        seed: int = 0,
    ) -> None:
        if cluster_size < 2:
            raise ValueError("cluster_size must be at least 2")
        self.generator = generator
        self.embeddings = embeddings
        self.cluster_size = cluster_size
        self.max_levels = max(1, max_levels)
        self.max_input_chars = max_input_chars
        self.workers = max(1, workers)
        self.seed = seed

    def build(self, chunks: Sequence[Chunk]) -> list[Chunk]:
        """Summary chunks for `chunks` (all from one source), lowest level first. Fewer than two
        chunks need no summary."""
        nodes = list(chunks)
        if len(nodes) < 2:
            return []
        source = str(nodes[0].metadata.get("source", ""))
        document_id = nodes[0].document_id
        summaries: list[Chunk] = []
        for level in range(1, self.max_levels + 1):
            if len(nodes) < 2:
                break
            clusters = self._cluster(nodes)
            groups = [[nodes[i] for i in members] for members in clusters if len(members) > 1]
            singles = [nodes[members[0]] for members in clusters if len(members) == 1]
            if not groups:
                break
            texts = self._summarize_all(groups, source)
            made = [
                Chunk(
                    content=text,
                    document_id=document_id,
                    metadata={
                        **({"source": source} if source else {}),
                        RAPTOR_LEVEL: level,
                        RAPTOR_CHILDREN: [c.id for c in group],
                    },
                )
                for group, text in zip(groups, texts, strict=True)
                if text
            ]
            summaries.extend(made)
            next_nodes = made + singles  # a lone chunk moves up and joins the next level
            if len(next_nodes) >= len(nodes):  # no progress: stop instead of looping
                break
            nodes = next_nodes
        return summaries

    def _summarize_all(self, groups: list[list[Chunk]], source: str) -> list[str]:
        def one(group: list[Chunk]) -> str:
            return self._summarize(group, source)

        if self.workers == 1 or len(groups) < 2:
            return [one(g) for g in groups]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return map_in_context(pool, one, groups)

    def _summarize(self, group: list[Chunk], source: str) -> str:
        budget = max(1, self.max_input_chars // len(group))
        passages = "\n\n".join(f"[{i}] {c.content[:budget]}" for i, c in enumerate(group, 1))
        prompt = SUMMARY_PROMPT.format(source=source or "one document", passages=passages)
        return " ".join(self.generator.generate(prompt).split())

    def _cluster(self, nodes: list[Chunk]) -> list[list[int]]:
        """Positions of `nodes` grouped by k-means on their normalized embeddings (cosine),
        with `ceil(n / cluster_size)` clusters. Seeded, so the same chunks give the same
        clusters, prompts and summary ids (and `cache.llm` hits) every time."""
        k = math.ceil(len(nodes) / self.cluster_size)
        if k <= 1:
            return [list(range(len(nodes)))]
        vectors = normalize_rows(
            np.asarray(self.embeddings.embed_documents([c.content for c in nodes]), dtype=float)
        )
        labels = kmeans(vectors, k, seed=self.seed)
        clusters: dict[int, list[int]] = {}
        for i, label in enumerate(labels):
            clusters.setdefault(int(label), []).append(i)
        return [clusters[label] for label in sorted(clusters)]


def kmeans(vectors: np.ndarray, k: int, seed: int = 0, iterations: int = 50) -> np.ndarray:
    """Cluster labels for the rows of `vectors` (unit length): k-means++ seeding, then Lloyd
    iterations on cosine similarity. Deterministic for a given `seed`."""
    n = len(vectors)
    k = min(k, n)
    rng = np.random.default_rng(seed)
    centers = [vectors[rng.integers(n)]]
    for _ in range(1, k):
        # k-means++: next center far from the chosen ones (squared distance = 2 - 2 cos)
        similarity = np.max(vectors @ np.asarray(centers).T, axis=1)
        distance = np.clip(2 - 2 * similarity, 0, None)
        total = distance.sum()
        if total <= 0:  # every row equals a center already
            break
        centers.append(vectors[rng.choice(n, p=distance / total)])
    center_matrix = np.asarray(centers)
    labels = np.full(n, -1)
    for _ in range(iterations):
        new_labels = np.argmax(vectors @ center_matrix.T, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(len(center_matrix)):
            members = vectors[labels == j]
            if len(members):
                center_matrix[j] = members.mean(axis=0)
        center_matrix = normalize_rows(center_matrix)
    return labels
