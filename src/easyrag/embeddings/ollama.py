from __future__ import annotations

import json
import urllib.request
from functools import partial
from typing import Any

from easyrag.embeddings.base import BaseEmbeddings
from easyrag.embeddings.sentence_transformer import default_prefixes
from easyrag.generators.ollama import (
    DEFAULT_BASE_URL,
    check_base_url,
    ollama_with_retries,
)

DEFAULT_MODEL = "nomic-embed-text"


class OllamaEmbeddings(BaseEmbeddings):
    """Embeddings from a model served by Ollama (`ollama pull nomic-embed-text`), so indexing
    and answering can both run locally. Needs no extra packages: it calls Ollama's HTTP API.

    Models trained with task prefixes (nomic-embed-text, E5, English BGE) get them added
    automatically; pass `query_prefix` / `passage_prefix` to override. Failed requests are
    retried like `OllamaGenerator`'s.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        batch_size: int = 32,
        timeout: float = 300,
        max_retries: int = 2,
        query_prefix: str | None = None,
        passage_prefix: str | None = None,
    ) -> None:
        self.model = model
        self.base_url = check_base_url(base_url)
        self.batch_size = max(1, batch_size)
        self.timeout = timeout
        self.max_retries = max(0, max_retries)
        default_query, default_passage = default_prefixes(model)
        self.query_prefix = default_query if query_prefix is None else query_prefix
        self.passage_prefix = default_passage if passage_prefix is None else passage_prefix

    @property
    def name(self) -> str:
        # An Ollama model tag means the same weights on any server, so the URL is left out:
        # moving the server (e.g. into Docker) keeps a saved index usable.
        return f"ollama:{self.model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed([self.passage_prefix + t for t in texts])

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]

    def _embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t or " " for t in texts[start : start + self.batch_size]]
            data = ollama_with_retries(partial(self._request, batch), self.max_retries)
            if "error" in data:
                raise RuntimeError(f"Ollama error: {data['error']}")
            embeddings = data.get("embeddings")
            if not isinstance(embeddings, list) or len(embeddings) != len(batch):
                got = len(embeddings) if isinstance(embeddings, list) else "no"
                raise RuntimeError(
                    f"Ollama returned {got} embeddings for {len(batch)} texts "
                    f"(is {self.model!r} an embedding model?)"
                )
            vectors.extend([float(x) for x in vector] for vector in embeddings)
        return vectors

    def _request(self, batch: list[str]) -> dict[str, Any]:
        request = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=json.dumps({"model": self.model, "input": batch}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data: dict[str, Any] = json.loads(response.read())
            return data
