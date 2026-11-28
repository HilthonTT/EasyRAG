from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Collection
from pathlib import Path
from typing import Any

import numpy as np

from easyrag.filters import ChunkPredicate
from easyrag.schema import Chunk, RetrievedChunk


class VectorsUnavailable(ValueError):
    """The saved vectors cannot be used (e.g. they live in a database that no longer holds them);
    the pipeline re-embeds the chunks instead."""


class BaseVectorStore(ABC):
    """Interface for storing chunk embeddings and searching them by similarity."""

    @abstractmethod
    def add(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Store chunks with their embeddings (same order, same length)."""

    @abstractmethod
    def search(
        self, query_embedding: list[float], top_k: int, filter: ChunkPredicate | None = None
    ) -> list[RetrievedChunk]:
        """Return the `top_k` most similar chunks, best first, among those `filter` accepts."""

    @abstractmethod
    def __len__(self) -> int: ...

    def delete(self, chunk_ids: Collection[str]) -> int:
        """Remove the chunks with these ids. Returns how many were removed."""
        raise NotImplementedError(f"{type(self).__name__} does not support deleting")

    def clear(self) -> None:  # noqa: B027 - optional hook, a no-op for stores that start empty
        """Remove everything. The pipeline calls it before re-embedding into a store that may
        already hold vectors (a database); in-memory stores start empty and need not override."""

    def save(self, path: str | Path) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support saving")

    def load(self, path: str | Path, chunks: dict[str, Chunk]) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support loading")


def read_vectors(path: str | Path) -> tuple[list[str], Any]:
    """Chunk ids and a float32 matrix from any saved vector file.

    Reads the `.npz` written by `InMemoryVectorStore` (`vectors`) or `FaissVectorStore`
    (`faiss_index`), and the JSON of index format version 1, so an index saved with one store
    loads into another without re-embedding.
    """
    path = Path(path)
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return list(data["ids"]), np.asarray(data["vectors"], dtype=np.float32)
    with np.load(path, allow_pickle=False) as data:
        ids = data["ids"].tolist()
        if "vectors" in data:
            return ids, data["vectors"]
        if "external" in data:
            raise VectorsUnavailable(f"The vectors are stored in {data['external']}, not in {path}")
        from easyrag.vectorstores.faiss import deserialize_vectors

        return ids, deserialize_vectors(data["faiss_index"])


def read_vector_ids(path: str | Path) -> list[str]:
    """Only the chunk ids of a saved vector file (any format `read_vectors` reads)."""
    path = Path(path)
    if path.suffix == ".json":
        return list(json.loads(path.read_text(encoding="utf-8"))["ids"])
    with np.load(path, allow_pickle=False) as data:  # loads arrays lazily, per key
        ids: list[str] = data["ids"].tolist()
        return ids


def normalize_rows(matrix: Any) -> Any:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)  # zero vectors stay zero
