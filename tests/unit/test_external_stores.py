"""Vector stores backed by a database: Qdrant, Chroma and pgvector.

Local and in-memory modes run when the client package is installed. Server modes run against
real servers given by environment variables, and are skipped otherwise:

    EASYRAG_TEST_QDRANT_URL=http://localhost:6333
    EASYRAG_TEST_CHROMA_URL=http://localhost:8000
    EASYRAG_TEST_PGVECTOR_URL=postgresql://postgres:password@localhost:5432/postgres
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from easyrag.config import Config
from easyrag.embeddings.fake import FakeEmbeddings
from easyrag.factory import build_pipeline
from easyrag.generators import EchoGenerator
from easyrag.pipelines import NaiveRAGPipeline
from easyrag.retrievers import VectorRetriever
from easyrag.schema import Chunk, Document
from easyrag.vectorstores import InMemoryVectorStore
from easyrag.vectorstores.base import VectorsUnavailable, read_vectors
from easyrag.vectorstores.external import ExternalVectorStore

StoreFactory = Callable[[str], ExternalVectorStore]


_QDRANT_CLIENTS: dict[str, object] = {}


def _qdrant_memory(name: str) -> ExternalVectorStore:
    pytest.importorskip("qdrant_client")
    from qdrant_client import QdrantClient

    from easyrag.vectorstores.qdrant import QdrantVectorStore

    # Each in-memory client is its own database: share one per collection, so a second store
    # "reopens" what the first wrote.
    client = _QDRANT_CLIENTS.setdefault(name, QdrantClient(location=":memory:"))
    return QdrantVectorStore(name, client=client)


def _qdrant_server(name: str) -> ExternalVectorStore:
    url = os.environ.get("EASYRAG_TEST_QDRANT_URL")
    if not url:
        pytest.skip("EASYRAG_TEST_QDRANT_URL not set")
    pytest.importorskip("qdrant_client")
    from easyrag.vectorstores.qdrant import QdrantVectorStore

    return QdrantVectorStore(name, url=url)


def _chroma_memory(name: str) -> ExternalVectorStore:
    pytest.importorskip("chromadb")
    from easyrag.vectorstores.chroma import ChromaVectorStore

    return ChromaVectorStore(name)


def _chroma_server(name: str) -> ExternalVectorStore:
    url = os.environ.get("EASYRAG_TEST_CHROMA_URL")
    if not url:
        pytest.skip("EASYRAG_TEST_CHROMA_URL not set")
    pytest.importorskip("chromadb")
    from easyrag.vectorstores.chroma import ChromaVectorStore

    return ChromaVectorStore(name, url=url)


def _pgvector(name: str) -> ExternalVectorStore:
    url = os.environ.get("EASYRAG_TEST_PGVECTOR_URL")
    if not url:
        pytest.skip("EASYRAG_TEST_PGVECTOR_URL not set")
    pytest.importorskip("psycopg")
    pytest.importorskip("pgvector")
    from easyrag.vectorstores.pgvector import PgVectorStore

    return PgVectorStore(url, name)


STORES = {
    "qdrant-memory": _qdrant_memory,
    "qdrant-server": _qdrant_server,
    "chroma-memory": _chroma_memory,
    "chroma-server": _chroma_server,
    "pgvector": _pgvector,
}


@pytest.fixture(params=list(STORES))
def make_store(request: pytest.FixtureRequest) -> StoreFactory:
    """A factory for stores of one kind, all on the same fresh collection (like two processes
    opening one database); the collection is dropped afterwards."""
    name = f"easyrag_test_{uuid.uuid4().hex[:12]}"
    made: list[ExternalVectorStore] = []

    def make(collection: str = name) -> ExternalVectorStore:
        store = STORES[request.param](collection)
        made.append(store)
        return store

    yield make
    if made:
        made[0].clear()


def _chunks(n: int = 4) -> tuple[list[Chunk], list[list[float]]]:
    chunks = [Chunk(f"text {i}", "d", {"source": f"{i % 2}.md"}) for i in range(n)]
    vectors = [[1.0 if j == i else 0.1 for j in range(n)] for i in range(n)]
    return chunks, vectors


def test_add_search_filter_delete(make_store: StoreFactory) -> None:
    store = make_store()
    chunks, vectors = _chunks()
    store.add(chunks, vectors)
    assert len(store) == 4
    hits = store.search([0.0, 0.0, 1.0, 0.0], 2)
    assert [h.chunk.id for h in hits][0] == chunks[2].id
    assert hits[0].score == pytest.approx(
        float(np.dot(vectors[2], [0, 0, 1, 0]) / np.linalg.norm(vectors[2])), abs=1e-3
    )

    filtered = store.search([0.0, 0.0, 1.0, 0.0], 2, filter=lambda c: c.source == "1.md")
    assert {h.chunk.id for h in filtered} == {chunks[1].id, chunks[3].id}

    assert store.delete([chunks[2].id, "unknown"]) == 1
    assert chunks[2].id not in {h.chunk.id for h in store.search([0.0, 0.0, 1.0, 0.0], 4)}


def test_save_then_load_uses_the_database(make_store: StoreFactory, tmp_path: Path) -> None:
    store = make_store()
    chunks, vectors = _chunks()
    store.add(chunks, vectors)
    store.save(tmp_path / "v.npz")
    with pytest.raises(VectorsUnavailable):  # the file holds ids only
        read_vectors(tmp_path / "v.npz")

    reopened = make_store()
    reopened.load(tmp_path / "v.npz", {c.id: c for c in chunks})
    assert reopened.search([1.0, 0.0, 0.0, 0.0], 1)[0].chunk.id == chunks[0].id


def test_load_refuses_a_database_out_of_step(make_store: StoreFactory, tmp_path: Path) -> None:
    store = make_store()
    chunks, vectors = _chunks()
    store.add(chunks, vectors)
    store.save(tmp_path / "v.npz")
    store.delete([chunks[0].id])  # changed behind the index's back
    with pytest.raises(VectorsUnavailable, match="3 vectors"):
        make_store().load(tmp_path / "v.npz", {c.id: c for c in chunks})


def test_a_fresh_index_empties_the_collection(make_store: StoreFactory) -> None:
    old = make_store()
    chunks, vectors = _chunks()
    old.add(chunks, vectors)
    new = make_store()  # not loaded: a new index
    new.add(chunks[:1], vectors[:1])
    assert [h.chunk.id for h in new.search([0.0, 1.0, 0.0, 0.0], 4)] == [chunks[0].id]


def test_vectors_saved_by_memory_store_are_copied_in(
    make_store: StoreFactory, tmp_path: Path
) -> None:
    memory = InMemoryVectorStore()
    chunks, vectors = _chunks()
    memory.add(chunks, vectors)
    memory.save(tmp_path / "v.npz")
    store = make_store()
    store.load(tmp_path / "v.npz", {c.id: c for c in chunks})
    assert len(store) == 4
    assert store.search([0.0, 0.0, 0.0, 1.0], 1)[0].chunk.id == chunks[3].id


def test_pipeline_round_trip_and_reembed_on_mismatch(
    make_store: StoreFactory, tmp_path: Path
) -> None:
    class Counting(FakeEmbeddings):
        calls = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            Counting.calls += len(texts)
            return super().embed_documents(texts)

    def pipeline() -> NaiveRAGPipeline:
        return NaiveRAGPipeline(VectorRetriever(Counting(), make_store()), EchoGenerator())

    docs = [Document("Nimbus costs forty euros."), Document("Skua is a seabird.")]
    first = pipeline()
    first.index(docs)
    first.save(tmp_path)
    embedded = Counting.calls

    second = pipeline()
    second.load(tmp_path)
    assert Counting.calls == embedded  # vectors came from the database
    assert "Nimbus" in second.retrieve_for("nimbus euros")[0].chunk.content
    embedded = Counting.calls  # the query was embedded too

    second.retriever.vectorstore._clear()  # type: ignore[attr-defined]  # emptied elsewhere
    third = pipeline()
    third.load(tmp_path)
    assert Counting.calls == embedded + 2  # re-embedded
    assert len(third.retriever.vectorstore) == 2  # type: ignore[attr-defined]


def test_local_qdrant_and_chroma_live_in_the_index_dir(tmp_path: Path) -> None:
    for provider, module in (("qdrant", "qdrant_client"), ("chroma", "chromadb")):
        pytest.importorskip(module)
        config = Config()
        config.vectorstore.provider = provider
        config.retriever.method = "vector"
        config.pipeline.index_dir = str(tmp_path / provider / ".rag_index")
        pipeline = build_pipeline(config)
        pipeline.index([Document("Paris is the capital of France.")])
        pipeline.save(config.pipeline.index_dir)
        assert (Path(config.pipeline.index_dir) / provider).is_dir()
        store = pipeline.retriever.vectorstore
        if provider == "qdrant":
            store.client.close()  # local Qdrant locks its folder while open


def test_pgvector_needs_a_url_and_a_plain_table_name() -> None:
    pytest.importorskip("psycopg")
    from easyrag.vectorstores.pgvector import PgVectorStore

    with pytest.raises(ValueError, match="vectorstore.url"):
        PgVectorStore("")
    with pytest.raises(ValueError, match="plain SQL name"):
        PgVectorStore("postgresql://localhost/db", "drop table; --")
