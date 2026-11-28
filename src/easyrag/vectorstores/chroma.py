from __future__ import annotations

import contextlib
import urllib.parse
from typing import Any

from easyrag.vectorstores.external import ExternalVectorStore


class ChromaVectorStore(ExternalVectorStore):
    """Vectors in Chroma (`uv sync --extra chroma`, `vectorstore.provider: chroma`).

    With `url` (e.g. `http://localhost:8000`), a Chroma server; otherwise a persistent local
    database in the folder `path`, or an in-memory one if `path` is empty or `":memory:"`
    (in-memory collections are shared by every client in the process). Cosine distance.
    Chroma's own embedding function is never used: EasyRAG passes the vectors.
    """

    def __init__(self, collection: str = "easyrag", url: str = "", path: str = "") -> None:
        super().__init__()
        try:
            import chromadb
        except ImportError as e:
            raise ImportError(
                "vectorstore.provider chroma needs the chroma extra: uv sync --extra chroma"
            ) from e
        self.collection_name = collection
        if url:
            parts = urllib.parse.urlsplit(url)
            self.client: Any = chromadb.HttpClient(
                host=parts.hostname or "localhost",
                port=parts.port or (443 if parts.scheme == "https" else 8000),
                ssl=parts.scheme == "https",
            )
            self._where = url
        elif path and path != ":memory:":
            self.client = chromadb.PersistentClient(path=path)
            self._where = path
        else:
            self.client = chromadb.EphemeralClient()
            self._where = ":memory:"
        self.batch_size = min(self.batch_size, int(self.client.get_max_batch_size()))
        self._collection: Any = None

    @property
    def location(self) -> str:
        return f"chroma collection {self.collection_name!r} at {self._where}"

    def _get(self) -> Any:
        if self._collection is None:
            self._collection = self.client.get_or_create_collection(
                self.collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
        return self._collection

    def _upsert(self, ids: list[str], vectors: Any) -> None:
        self._get().upsert(ids=ids, embeddings=vectors)

    def _query(self, vector: Any, limit: int) -> list[tuple[str, float]]:
        collection = self._get()
        limit = min(limit, collection.count())
        if limit <= 0:
            return []
        result = collection.query(query_embeddings=[vector], n_results=limit, include=["distances"])
        distances = result["distances"][0] if result["distances"] else []
        # Chroma's cosine distance is 1 - cosine similarity.
        return [(i, 1.0 - float(d)) for i, d in zip(result["ids"][0], distances, strict=True)]

    def _delete(self, ids: list[str]) -> None:
        self._get().delete(ids=ids)

    def _ids(self) -> set[str]:
        return set(self._get().get(include=[])["ids"])

    def _clear(self) -> None:
        # Chroma raises different errors for a missing collection across versions.
        with contextlib.suppress(Exception):
            self.client.delete_collection(self.collection_name)
        self._collection = None
