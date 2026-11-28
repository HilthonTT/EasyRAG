"""How a splitter measures `chunk_size`: in characters (the default) or in tokens."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

LengthFunction = Callable[[str], int]

LENGTH_UNITS = ("chars", "tokens")
DEFAULT_TOKENIZER = "o200k_base"


def build_length_function(
    unit: str = "chars", tokenizer: str = DEFAULT_TOKENIZER
) -> LengthFunction:
    """`len` for `"chars"`; for `"tokens"`, a token counter (see `token_counter`)."""
    if unit in ("chars", "characters"):
        return len
    if unit == "tokens":
        return token_counter(tokenizer or DEFAULT_TOKENIZER)
    raise ValueError(f"splitter.length must be one of {LENGTH_UNITS}, got {unit!r}")


def token_counter(tokenizer: str = DEFAULT_TOKENIZER) -> LengthFunction:
    """Count tokens with `tokenizer`.

    A name with a slash (`BAAI/bge-small-en-v1.5`) is a Hugging Face tokenizer (comes with
    `uv sync --extra huggingface`): use your embedding model's own, so chunks are never longer
    than the model reads (often 512 tokens). Anything else is a tiktoken encoding such as
    `o200k_base` or `cl100k_base` (`uv sync --extra tokens`), right for OpenAI models and a fair
    estimate for others.
    """
    if "/" in tokenizer:
        try:
            from transformers import AutoTokenizer
        except ImportError as e:
            raise ImportError(
                f"Counting tokens with {tokenizer!r} needs transformers: "
                "uv sync --extra huggingface"
            ) from e
        hf = AutoTokenizer.from_pretrained(tokenizer)

        def count(text: str) -> int:
            return len(hf.encode(text, add_special_tokens=False))

    else:
        try:
            import tiktoken
        except ImportError as e:
            raise ImportError(
                "splitter.length: tokens needs tiktoken: uv sync --extra tokens "
                "(or set splitter.tokenizer to a Hugging Face model id)"
            ) from e
        encoding = tiktoken.get_encoding(tokenizer)

        def count(text: str) -> int:
            return len(encoding.encode(text, disallowed_special=()))

    # The recursive splitter measures the same small pieces many times while merging them.
    return lru_cache(maxsize=65536)(count)
