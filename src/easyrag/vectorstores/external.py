"""Base class for vector stores whose vectors live in a database (Qdrant, Chroma, pgvector).

The database holds the vectors; the chunks themselves stay in `chunks.jsonl` in the index
folder like always, so filters, BM25 and incremental updates work unchanged. In the index folder,
`vectors_<i>.npz` then holds only the chunk ids, which `load` checks against the database: if
they disagree (the collection was changed or emptied elsewhere), the pipeline re-embeds.

The collection belongs to EasyRAG: building a new index (`easyrag index` without `--update`)
empties it first, just as a new in-memory store starts empty.
"""

from __future__ import annotations

import uuid
from abc import abstractmethod
from collections.abc import Collection, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from easyrag.filters import ChunkPredicate
from easyrag.schema import Chunk, RetrievedChunk
from easyrag.vectorstores.base import (
    BaseVectorStore,
    VectorsUnavailable,
    normalize_rows,
    read_vector_ids,
    read_vectors,
)

_NAMESPACE = uuid.UUID("5d1e7a3c-58a3-4c8e-9f0e-2f1c4b7d9e61")


def point_id(chunk_id: str) -> str:
    """A UUID for a chunk id, for databases that only accept UUID or integer ids."""
    return str(uuid.uuid5(_NAMESPACE, chunk_id))


class ExternalVectorStore(BaseVectorStore):
    """Subclasses implement the `_` methods against their database; vectors arrive normalized."""

    batch_size = 256

    def __init__(self) -> None:
        self.chunks: dict[str, Chunk] = {}
        self._synced = False  # True once the database is known to hold exactly `self.chunks`

    @property
    @abstractmethod
    def location(self) -> str:
        """Where the vectors are, for messages and the saved marker ("qdrant:easyrag")."""

    @abstractmethod
    def _upsert(self, ids: list[str], vectors: Any) -> None: ...

    @abstractmethod
    def _query(self, vector: Any, limit: int) -> list[tuple[str, float]]:
        """`(chunk id, cosine similarity)` of the `limit` nearest vectors, best first."""

    @abstractmethod
    def _delete(self, ids: list[str]) -> None: ...

    @abstractmethod
    def _ids(self) -> set[str]:
        """Every chunk id stored in the database."""

    @abstractmethod
    def _clear(self) -> None:
        """Remove every vector (and the collection, so the next upsert may change dimension)."""

    def __len__(self) -> int:
        return len(self.chunks)

    def _sync(self) -> None:
        if not self._synced:  # a fresh index: drop what an earlier one left in the database
            self._clear()
            self._synced = True

    def clear(self) -> None:
        self._clear()
        self.chunks = {}
        self._synced = True

    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        self._sync()
        raw = np.asarray(embeddings, dtype=np.float32)
        if raw.ndim != 2:
            raise ValueError(f"embedding shape {raw.shape} is not a list of vectors")
        matrix = normalize_rows(raw)
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            self._upsert([c.id for c in batch], matrix[start : start + len(batch)])
        self.chunks.update((c.id, c) for c in chunks)

    def search(
        self, query_embedding: list[float], top_k: int, filter: ChunkPredicate | None = None
    ) -> list[RetrievedChunk]:
        if not self.chunks or top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(query))
        query = query / norm if norm else query
        # The filter runs here, on our chunks: fetch more neighbours until enough match.
        limit = top_k if filter is None else top_k * 4
        while True:
            limit = min(limit, len(self.chunks))
            hits = self._results(self._query(query, limit), filter)
            if len(hits) >= top_k or limit >= len(self.chunks):
                return hits[:top_k]
            limit *= 4

    def _results(
        self, rows: Sequence[tuple[str, float]], filter: ChunkPredicate | None
    ) -> list[RetrievedChunk]:
        results = []
        for chunk_id, score in rows:
            chunk = self.chunks.get(chunk_id)
            if chunk is not None and (filter is None or filter(chunk)):
                results.append(RetrievedChunk(chunk, float(score)))
        return results

    def delete(self, chunk_ids: Collection[str]) -> int:
        ids = [i for i in set(chunk_ids) if i in self.chunks]
        for start in range(0, len(ids), self.batch_size):
            self._delete(ids[start : start + self.batch_size])
        for i in ids:
            del self.chunks[i]
        return len(ids)

    def save(self, path: str | Path) -> None:
        """Write the chunk ids (the vectors are in the database) to `path`, an `.npz` file."""
        ids = np.array(list(self.chunks), dtype=str)
        with open(path, "wb") as f:
            np.savez(f, ids=ids, external=np.array(self.location))

    def load(self, path: str | Path, chunks: dict[str, Chunk]) -> None:
        """Use the vectors already in the database for the chunk ids saved at `path`.

        Raises `VectorsUnavailable` (and the pipeline re-embeds) if the database does not hold
        exactly those ids, e.g. after the collection was emptied or used by another index.
        A file written by the in-memory or FAISS store holds the vectors themselves: they are
        copied into the database, so switching to a database needs no re-embedding.
        """
        try:
            ids, vectors = read_vectors(path)
        except VectorsUnavailable:
            ids = read_vector_ids(path)
        else:
            self.clear()
            self.add([chunks[i] for i in ids], vectors.tolist())
            return
        stored = self._ids()
        if stored != set(ids):
            raise VectorsUnavailable(
                f"{self.location} holds {len(stored)} vectors, but the index has {len(ids)} chunks"
            )
        self.chunks = {i: chunks[i] for i in ids}
        self._synced = True
