from __future__ import annotations

from easyrag.splitters.base import BaseSplitter
from easyrag.splitters.length import LengthFunction


class CharacterSplitter(BaseSplitter):
    """Fixed-size character windows with overlap. Simple, but cuts through words and sentences.

    Always counts characters: for chunk sizes in tokens, use another splitter.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        length_function: LengthFunction | None = None,
    ) -> None:
        if length_function not in (None, len):
            raise ValueError(
                "The character splitter counts characters; for token sizes use "
                "splitter.method recursive, markdown or semantic"
            )
        super().__init__(chunk_size, chunk_overlap)

    def split_text(self, text: str) -> list[str]:
        text = text.strip()
        if not text:
            return []
        step = self.chunk_size - self.chunk_overlap
        pieces = []
        for i in range(0, len(text), step):
            pieces.append(text[i : i + self.chunk_size].strip())
            if i + self.chunk_size >= len(text):
                break  # this window reached the end; another would only repeat its tail
        return [p for p in pieces if p]
