from __future__ import annotations

import base64
import http.client
import json
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from typing import Any, TypeVar

from easyrag.generators.base import BaseGenerator, ImageInput

DEFAULT_MODEL = "llama3.2"
DEFAULT_BASE_URL = "http://localhost:11434"

# Worth another try: the server is busy, restarting or still loading the model.
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_TRANSIENT_ERRORS = (urllib.error.URLError, http.client.HTTPException, OSError)
MAX_BACKOFF = 30.0  # seconds, also the cap on a server's Retry-After

T = TypeVar("T")


class OllamaGenerator(BaseGenerator):
    """Chat with a model served by Ollama.

    Failed requests (connection errors, timeouts, HTTP 408/429/5xx) are retried up to
    `max_retries` times with exponential backoff, like the OpenAI and Anthropic SDKs do. A
    streamed answer is only retried before its first piece arrives.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 300,
        max_retries: int = 2,
        max_tokens: int | None = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.base_url = check_base_url(base_url)
        self.timeout = timeout
        self.max_retries = max(0, max_retries)

    @property
    def name(self) -> str:
        limit = f":max_tokens={self.max_tokens}" if self.max_tokens else ""
        return f"ollama:{self.base_url}:{self.model}{limit}"

    def _request(
        self, prompt: str, system: str | None, stream: bool, images: Sequence[ImageInput] = ()
    ) -> Any:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}] if system else []
        user: dict[str, Any] = {"role": "user", "content": prompt}
        if images:  # a vision model such as llava or llama3.2-vision
            user["images"] = [base64.b64encode(data).decode("ascii") for _, data in images]
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [*messages, user],
            "stream": stream,
        }
        if self.max_tokens:
            body["options"] = {"num_predict": self.max_tokens}
        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=self.timeout)

    def _with_retries(self, attempt: Callable[[], T]) -> T:
        return ollama_with_retries(attempt, self.max_retries)

    @property
    def supports_images(self) -> bool:
        return True

    def generate(self, prompt: str, system: str | None = None) -> str:
        return self.generate_with_images(prompt, (), system)

    def generate_with_images(
        self, prompt: str, images: Sequence[ImageInput], system: str | None = None
    ) -> str:
        def attempt() -> dict[str, Any]:
            with self._request(prompt, system, stream=False, images=images) as response:
                data: dict[str, Any] = json.loads(response.read())
                return data

        data = self._with_retries(attempt)
        if "error" in data:
            raise RuntimeError(f"Ollama error: {data['error']}")
        self._record_usage(data)
        return str(data["message"]["content"])

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        return self.stream_with_images(prompt, (), system)

    def stream_with_images(
        self, prompt: str, images: Sequence[ImageInput], system: str | None = None
    ) -> Iterator[str]:
        response = self._with_retries(
            lambda: self._request(prompt, system, stream=True, images=images)
        )
        with response:
            final: dict[str, Any] = {}
            for line in response:
                if line.strip():
                    data = json.loads(line)
                    if "error" in data:  # e.g. the model crashed or ran out of memory mid-answer
                        raise RuntimeError(f"Ollama error: {data['error']}")
                    if data.get("done"):  # the last line carries the token counts
                        final = data
                    yield data.get("message", {}).get("content", "")
        self._record_usage(final)

    def _record_usage(self, data: dict[str, Any]) -> None:
        self._record(data.get("prompt_eval_count"), data.get("eval_count"))


def check_base_url(base_url: str) -> str:
    """`base_url` without a trailing slash; ValueError unless it is an http(s) URL."""
    # urlopen also follows file:// and ftp:// URLs; only ever talk HTTP to a server.
    if urllib.parse.urlsplit(base_url).scheme.lower() not in ("http", "https"):
        raise ValueError(f"Ollama base_url must be an http(s) URL, got {base_url!r}")
    return base_url.rstrip("/")


def with_retries(attempt: Callable[[], T], max_retries: int) -> T:
    """Call `attempt`, retrying connection errors, timeouts and HTTP 408/429/5xx up to
    `max_retries` times with backoff. Other HTTP errors (e.g. 404, model not pulled) raise."""
    for retry in range(max_retries + 1):
        try:
            return attempt()
        except _TRANSIENT_ERRORS as e:
            status = e.code if isinstance(e, urllib.error.HTTPError) else None
            permanent = status is not None and status not in RETRY_STATUSES
            if permanent or retry == max_retries:
                raise
            time.sleep(_backoff(retry, e))
    raise AssertionError("unreachable")  # the last attempt returns or raises


def ollama_with_retries(attempt: Callable[[], T], max_retries: int) -> T:
    """`with_retries`, but an HTTP error that carries Ollama's JSON `{"error": ...}` body (e.g.
    "model not found, try pulling it first") is raised as a RuntimeError with that message."""
    try:
        return with_retries(attempt, max_retries)
    except urllib.error.HTTPError as e:
        try:
            data = json.loads(e.read() or b"{}")
        except (ValueError, OSError):
            raise e from None
        if not isinstance(data, dict) or not data.get("error"):
            raise
        raise RuntimeError(f"Ollama error (HTTP {e.code}): {data['error']}") from e


def _backoff(retry: int, error: Exception) -> float:
    """Seconds to wait before retry number `retry + 1`: the server's Retry-After if it sent one,
    else 0.5s, 1s, 2s, ... with jitter so parallel clients don't retry in lockstep."""
    if isinstance(error, urllib.error.HTTPError) and error.headers is not None:
        try:
            retry_after = float(str(error.headers.get("Retry-After", "")))
            return min(MAX_BACKOFF, max(0.0, retry_after))
        except ValueError:
            pass  # absent, or an HTTP date: use the backoff below
    return min(MAX_BACKOFF, 0.5 * 2.0**retry) * random.uniform(0.75, 1.25)
