from __future__ import annotations

from easyrag.embeddings.base import BaseEmbeddings

DEFAULT_MODEL = "text-embedding-3-small"


class OpenAIEmbeddings(BaseEmbeddings):
    """Embeddings from OpenAI, or from any OpenAI-compatible server via `base_url`
    (vLLM, LM Studio, llama.cpp server, Ollama's /v1, ...)."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        batch_size: int = 256,
        base_url: str | None = None,
        max_retries: int = 2,
    ) -> None:
        try:
            import openai
        except ImportError as e:
            raise ImportError("openai is not installed. Run: uv sync --extra openai") from e

        self.client = openai.OpenAI(base_url=base_url or None, max_retries=max_retries)
        self.model = model
        self.batch_size = max(1, batch_size)
        self.base_url = (base_url or "").rstrip("/")

    @property
    def name(self) -> str:
        # Another server may serve a different model under the same name, so its vectors must
        # never be mixed with OpenAI's. Without base_url the name is unchanged: old indexes load.
        if self.base_url:
            return f"openai:{self.base_url}:{self.model}"
        return f"openai:{self.model}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [t.replace("\n", " ") or " " for t in texts[start : start + self.batch_size]]
            response = self.client.embeddings.create(model=self.model, input=batch)
            # Compatible servers may not keep input order; `index` says which text it is.
            data = sorted(response.data, key=lambda item: item.index)
            if len(data) != len(batch):
                raise RuntimeError(f"Expected {len(batch)} embeddings, got {len(data)}")
            vectors.extend(item.embedding for item in data)
        return vectors
