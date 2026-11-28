"""Hosted rerankers (Cohere, Voyage AI, Jina AI), called over HTTP with no extra packages.

`base_url` also points them at a self-hosted server speaking the same API (vLLM and Infinity
serve a Cohere/Jina-compatible `/v1/rerank`); the API key is then optional.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from functools import partial
from typing import Any

from easyrag.generators.ollama import check_base_url, with_retries
from easyrag.rerankers.base import BaseReranker
from easyrag.schema import RetrievedChunk


@dataclass(frozen=True)
class RerankAPI:
    name: str
    url: str  # full endpoint
    path: str  # endpoint path appended to a custom base_url
    key_env: str
    default_model: str
    top_key: str  # request field for the number of results
    results_key: str  # response field holding [{index, relevance_score}]


PROVIDERS = {
    "cohere": RerankAPI(
        "Cohere", "https://api.cohere.com/v2/rerank", "/v2/rerank", "COHERE_API_KEY",
        "rerank-v3.5", "top_n", "results",
    ),
    "voyage": RerankAPI(
        "Voyage AI", "https://api.voyageai.com/v1/rerank", "/v1/rerank", "VOYAGE_API_KEY",
        "rerank-2.5", "top_k", "data",
    ),
    "jina": RerankAPI(
        "Jina AI", "https://api.jina.ai/v1/rerank", "/v1/rerank", "JINA_API_KEY",
        "jina-reranker-v2-base-multilingual", "top_n", "results",
    ),
}  # fmt: skip


class APIReranker(BaseReranker):
    """Rerank with a hosted model (`reranker.provider: cohere | voyage | jina`).

    The key comes from `COHERE_API_KEY`, `VOYAGE_API_KEY` or `JINA_API_KEY` (or `.env`).
    Failed requests (connection errors, timeouts, 429, 5xx) are retried `max_retries` times.
    """

    def __init__(
        self,
        provider: str,
        model: str = "",
        api_key: str | None = None,
        base_url: str = "",
        max_retries: int = 2,
        timeout: float = 60,
    ) -> None:
        try:
            self.api = PROVIDERS[provider]
        except KeyError:
            raise ValueError(
                f"Unknown rerank API {provider!r}; one of {sorted(PROVIDERS)}"
            ) from None
        self.model = model or self.api.default_model
        self.url = check_base_url(base_url) + self.api.path if base_url else self.api.url
        self.api_key = api_key if api_key is not None else os.environ.get(self.api.key_env, "")
        if not self.api_key and not base_url:
            raise ValueError(
                f"reranker.provider {provider} needs an API key: set {self.api.key_env} "
                "(in the environment or .env)"
            )
        self.max_retries = max(0, max_retries)
        self.timeout = timeout

    def rerank(self, query: str, results: list[RetrievedChunk], top_k: int) -> list[RetrievedChunk]:
        if not results:
            return []
        body = {
            "model": self.model,
            "query": query,
            "documents": [r.chunk.content for r in results],
            self.api.top_key: min(top_k, len(results)),
        }
        try:
            data = with_retries(partial(self._request, body), self.max_retries)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"{self.api.name} rerank failed: HTTP {e.code}: {detail}") from e
        items = data.get(self.api.results_key)
        if not isinstance(items, list):
            raise RuntimeError(f"{self.api.name} rerank returned no {self.api.results_key!r}")
        rescored = [
            RetrievedChunk(results[int(item["index"])].chunk, float(item["relevance_score"]))
            for item in items
            if 0 <= int(item["index"]) < len(results)
        ]
        return sorted(rescored, key=lambda r: r.score, reverse=True)[:top_k]

    def _request(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"), headers=headers
        )
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            data: dict[str, Any] = json.loads(response.read())
            return data
