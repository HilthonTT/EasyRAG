from __future__ import annotations

import os
from typing import Any

from easyrag.vectorstores.external import ExternalVectorStore, point_id


class QdrantVectorStore(ExternalVectorStore):
    """Vectors in Qdrant (`uv sync --extra qdrant`, `vectorstore.provider: qdrant`).

    With `url` (e.g. `http://localhost:6333`, API key from `QDRANT_API_KEY`), a Qdrant server;
    otherwise Qdrant's embedded local mode in the folder `path` (`":memory:"` for a throwaway
    store). Or pass a ready `client`. Cosine distance; the HNSW index is approximate.
    """

    def __init__(
        self,
        collection: str = "easyrag",
        url: str = "",
        path: str = "",
        api_key: str | None = None,
        client: Any = None,
    ) -> None:
        super().__init__()
        try:
            from qdrant_client import QdrantClient, models
        except ImportError as e:
            raise ImportError(
                "vectorstore.provider qdrant needs the qdrant extra: uv sync --extra qdrant"
            ) from e
        self._models = models
        self.collection = collection
        if client is not None:
            self.client = client
            self._where = "the given client"
        elif url:
            key = api_key if api_key is not None else os.environ.get("QDRANT_API_KEY") or None
            self.client = QdrantClient(url=url, api_key=key)
            self._where = url
        elif path and path != ":memory:":
            self.client = QdrantClient(path=path)
            self._where = path
        else:
            self.client = QdrantClient(location=":memory:")
            self._where = ":memory:"

    @property
    def location(self) -> str:
        return f"qdrant collection {self.collection!r} at {self._where}"

    def _exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection))

    def _upsert(self, ids: list[str], vectors: Any) -> None:
        models = self._models
        if not self._exists():
            self.client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(
                    size=int(vectors.shape[1]), distance=models.Distance.COSINE
                ),
            )
        points = [
            models.PointStruct(id=point_id(i), vector=v.tolist(), payload={"chunk_id": i})
            for i, v in zip(ids, vectors, strict=True)
        ]
        self.client.upsert(self.collection, points=points, wait=True)

    def _query(self, vector: Any, limit: int) -> list[tuple[str, float]]:
        if not self._exists():
            return []
        response = self.client.query_points(
            self.collection, query=vector.tolist(), limit=limit, with_payload=["chunk_id"]
        )
        return [(str((p.payload or {}).get("chunk_id")), float(p.score)) for p in response.points]

    def _delete(self, ids: list[str]) -> None:
        if self._exists():
            selector = self._models.PointIdsList(points=[point_id(i) for i in ids])
            self.client.delete(self.collection, points_selector=selector, wait=True)

    def _ids(self) -> set[str]:
        if not self._exists():
            return set()
        ids: set[str] = set()
        offset = None
        while True:
            points, offset = self.client.scroll(
                self.collection, limit=1000, offset=offset, with_payload=["chunk_id"]
            )
            ids.update(str((p.payload or {}).get("chunk_id")) for p in points)
            if offset is None:
                return ids

    def _clear(self) -> None:
        if self._exists():
            self.client.delete_collection(self.collection)
