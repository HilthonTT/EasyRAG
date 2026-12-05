from __future__ import annotations

import base64
from collections.abc import Iterator, Sequence
from typing import Any

from easyrag.generators.base import BaseGenerator, ImageInput

DEFAULT_MODEL = "gpt-4o-mini"


class OpenAIGenerator(BaseGenerator):
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 4096,
        base_url: str | None = None,
        max_retries: int = 2,
    ) -> None:
        try:
            import openai
        except ImportError as e:
            raise ImportError("openai is not installed. Run: uv sync --extra openai") from e

        self.client = openai.OpenAI(base_url=base_url or None, max_retries=max_retries)
        self.base_url = base_url or ""
        self.model = model
        self.max_tokens = max_tokens

    @property
    def name(self) -> str:
        return f"openai:{self.base_url}:{self.model}:max_tokens={self.max_tokens}"

    def _messages(
        self, prompt: str, system: str | None, images: Sequence[ImageInput] = ()
    ) -> list[Any]:
        # list[Any] satisfies the SDK's TypedDict message params without importing them,
        # so this still type-checks when the openai extra isn't installed
        messages: list[Any] = [{"role": "system", "content": system}] if system else []
        content: Any = prompt
        if images:
            content = [{"type": "text", "text": prompt}] + [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{media_type};base64,{base64.b64encode(data).decode('ascii')}"
                    },
                }
                for media_type, data in images
            ]
        return [*messages, {"role": "user", "content": content}]

    def _limit(self) -> dict[str, Any]:
        # OpenAI's reasoning models (o-series, gpt-5) reject the old max_tokens; it accepts
        # max_completion_tokens for every model. Compatible servers often know only max_tokens.
        key = "max_tokens" if self.base_url else "max_completion_tokens"
        return {key: self.max_tokens}

    @property
    def supports_images(self) -> bool:
        return True

    def generate(self, prompt: str, system: str | None = None) -> str:
        return self.generate_with_images(prompt, (), system)

    def generate_with_images(
        self, prompt: str, images: Sequence[ImageInput], system: str | None = None
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model, messages=self._messages(prompt, system, images), **self._limit()
        )
        self._record_usage(response.usage)
        return response.choices[0].message.content or ""

    def stream(self, prompt: str, system: str | None = None) -> Iterator[str]:
        return self.stream_with_images(prompt, (), system)

    def stream_with_images(
        self, prompt: str, images: Sequence[ImageInput], system: str | None = None
    ) -> Iterator[str]:
        stream = self.client.chat.completions.create(
            model=self.model,
            messages=self._messages(prompt, system, images),
            **self._limit(),
            stream=True,
            stream_options={"include_usage": True},
        )
        usage = None
        for event in stream:
            if event.choices and event.choices[0].delta.content:
                yield event.choices[0].delta.content
            if getattr(event, "usage", None) is not None:  # sent in the last chunk
                usage = event.usage
        self._record_usage(usage)

    def _record_usage(self, usage: Any) -> None:
        # Some OpenAI-compatible servers omit usage; still count the call
        if usage is None:
            self._record()
        else:
            self._record(usage.prompt_tokens, usage.completion_tokens)
