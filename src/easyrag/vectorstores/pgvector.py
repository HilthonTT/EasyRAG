from __future__ import annotations

import re
import threading
from typing import Any

from easyrag.vectorstores.external import ExternalVectorStore

_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,62}$")
HNSW_MAX_DIMENSIONS = 2000  # pgvector's limit for an HNSW index on `vector`


class PgVectorStore(ExternalVectorStore):
    """Vectors in PostgreSQL with the pgvector extension (`uv sync --extra pgvector`,
    `vectorstore.provider: pgvector`, `vectorstore.url: postgresql://user:pass@host/db`).

    One table, named by `collection`, of `(id text, embedding vector(n))`, with an HNSW cosine
    index (approximate; skipped above 2000 dimensions, where searches are exact scans). The
    extension is created if the database user may (`CREATE EXTENSION vector`).
    """

    def __init__(self, url: str, collection: str = "easyrag") -> None:
        super().__init__()
        if not url:
            raise ValueError(
                "vectorstore.provider pgvector needs vectorstore.url, e.g. "
                "postgresql://user:password@localhost:5432/dbname"
            )
        if not _IDENTIFIER_RE.match(collection):
            raise ValueError(
                f"vectorstore.collection must be a plain SQL name for pgvector, got {collection!r}"
            )
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as e:
            raise ImportError(
                "vectorstore.provider pgvector needs the pgvector extra: uv sync --extra pgvector"
            ) from e
        self.table = collection
        self.conn: Any = psycopg.connect(url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self._lock = threading.Lock()  # parallel evaluation shares the connection
        self._where = re.sub(r"//[^@/]*@", "//", url)  # never print the password

    @property
    def location(self) -> str:
        return f"pgvector table {self.table!r} at {self._where}"

    def _exists(self) -> bool:
        row = self.conn.execute("SELECT to_regclass(%s)", (self.table,)).fetchone()
        return row is not None and row[0] is not None

    def _upsert(self, ids: list[str], vectors: Any) -> None:
        with self._lock:
            if not self._exists():
                dim = int(vectors.shape[1])
                self.conn.execute(
                    f"CREATE TABLE {self.table} (id text PRIMARY KEY, embedding vector({dim}))"
                )
                if dim <= HNSW_MAX_DIMENSIONS:
                    self.conn.execute(
                        f"CREATE INDEX ON {self.table} USING hnsw (embedding vector_cosine_ops)"
                    )
            with self.conn.cursor() as cursor:
                cursor.executemany(
                    f"INSERT INTO {self.table} (id, embedding) VALUES (%s, %s) "
                    "ON CONFLICT (id) DO UPDATE SET embedding = EXCLUDED.embedding",
                    list(zip(ids, vectors, strict=True)),
                )

    def _query(self, vector: Any, limit: int) -> list[tuple[str, float]]:
        with self._lock:
            if not self._exists():
                return []
            # An HNSW scan returns at most hnsw.ef_search rows (default 40), whatever the
            # LIMIT: widen it so top_k / fetch_k and filtered searches are not cut short.
            ef_search = min(max(limit, 40), 1000)  # pgvector's allowed range ends at 1000
            self.conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(ef_search),))
            # Past that, the index can't return `limit` rows: scan the table exactly instead.
            exact = limit > ef_search
            with self.conn.transaction():
                if exact:
                    self.conn.execute("SET LOCAL enable_indexscan = off")
                rows = self.conn.execute(
                    f"SELECT id, 1 - (embedding <=> %s) FROM {self.table} "
                    "ORDER BY embedding <=> %s LIMIT %s",
                    (vector, vector, limit),
                ).fetchall()
        return [(str(i), float(score)) for i, score in rows]

    def _delete(self, ids: list[str]) -> None:
        with self._lock:
            if self._exists():
                self.conn.execute(f"DELETE FROM {self.table} WHERE id = ANY(%s)", (ids,))

    def _ids(self) -> set[str]:
        with self._lock:
            if not self._exists():
                return set()
            return {str(row[0]) for row in self.conn.execute(f"SELECT id FROM {self.table}")}

    def _clear(self) -> None:
        with self._lock:
            self.conn.execute(f"DROP TABLE IF EXISTS {self.table}")
