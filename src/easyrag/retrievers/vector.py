from __future__ import annotations

from collections.abc import Collection

from easyrag.embeddings.base import BaseEmbeddings
from easyrag.filters import MetadataFilter, compile_filter
from easyrag.retrievers.base import BaseRetriever
from easyrag.schema import Chunk, RetrievedChunk
from easyrag.vectorstores.base import BaseVectorStore
from easyrag.vectorstores.in_memory import InMemoryVectorStore


class VectorRetriever(BaseRetriever):
    """Dense retrieval: embed the query and search a vector store."""

    def __init__(
        self,
        embeddings: BaseEmbeddings,
        vectorstore: BaseVectorStore | None = None,
        top_k: int = 4,
        min_score: float = 0.0,
    ) -> None:
        super().__init__(top_k)
        self.embeddings = embeddings
        self.vectorstore = vectorstore if vectorstore is not None else InMemoryVectorStore()
        # > 0: drop results less similar (cosine) than this, as RAGFlow's similarity threshold.
        # Then a question the index cannot answer gets fewer, or no, passages instead of the
        # least bad ones. 0 keeps everything.
        self.min_score = min_score

    def add_chunks(self, chunks: list[Chunk]) -> None:
        if chunks:
            vectors = self.embeddings.embed_documents([c.content for c in chunks])
            self.vectorstore.add(chunks, vectors)

    def remove_chunks(self, chunk_ids: Collection[str]) -> None:
        self.vectorstore.delete(chunk_ids)

    def retrieve(
        self, query: str, top_k: int | None = None, filter: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        embedding = self.embeddings.embed_query(query)
        predicate = compile_filter(filter)
        if predicate is None:  # stores written before filtering existed take no filter argument
            results = self.vectorstore.search(embedding, top_k or self.top_k)
        else:
            results = self.vectorstore.search(embedding, top_k or self.top_k, filter=predicate)
        if self.min_score > 0:
            results = [r for r in results if r.score >= self.min_score]
        return results
