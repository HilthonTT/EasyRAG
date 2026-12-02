from __future__ import annotations

import re
from typing import Any

from easyrag.schema import Document
from easyrag.splitters.base import BaseSplitter
from easyrag.splitters.length import LengthFunction
from easyrag.splitters.recursive import RecursiveCharacterSplitter

_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)(?:[ \t]+#+)?[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")

SECTION_SEPARATOR = " > "


class MarkdownSplitter(BaseSplitter):
    """Split Markdown by its headings first, then each section like `RecursiveCharacterSplitter`.

    A chunk never spans two sections, and each chunk records its heading path in
    `metadata["section"]` ("Leave > Parental leave"), so you can filter on it
    (`--filter "section=*Parental*"`). With `include_headings` (the default), that path is also the
    first line of the chunk's text: a chunk deep in a section then still says what it is about,
    for embeddings, BM25 and the generator alike.

    Headings inside fenced code blocks are ignored. Text without headings, and source code
    (`metadata["language"]`), is split exactly like the recursive splitter does. The `.docx`
    loader writes headings as Markdown, so Word files are split by section too.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        include_headings: bool = True,
        length_function: LengthFunction | None = None,
    ) -> None:
        super().__init__(chunk_size, chunk_overlap, length_function)
        self.include_headings = include_headings
        self._recursive = RecursiveCharacterSplitter(
            chunk_size, chunk_overlap, length_function=length_function
        )

    def split_text(self, text: str) -> list[str]:
        return [piece for piece, _ in self._split_markdown(text)]

    def split_document(self, document: Document) -> list[tuple[str, dict[str, Any]]]:
        if document.metadata.get("language"):  # `# comment` lines are not headings
            return self._recursive.split_document(document)
        return self._split_markdown(document.content)

    def _split_markdown(self, text: str) -> list[tuple[str, dict[str, Any]]]:
        pieces: list[tuple[str, dict[str, Any]]] = []
        for path, body in sections(text):
            section = SECTION_SEPARATOR.join(path)
            prefix = f"{section}\n\n" if self.include_headings and section else ""
            # Leave room for the heading line, but never squeeze the text below a quarter.
            room = max(self.chunk_size - self.length(prefix), self.chunk_size // 4, 1)
            splitter = self._recursive
            if room != self.chunk_size:
                splitter = RecursiveCharacterSplitter(
                    room, min(self.chunk_overlap, room - 1), length_function=self.length
                )
            extra = {"section": section} if section else {}
            pieces.extend((prefix + piece, extra) for piece in splitter.split_text(body))
        return pieces


def sections(text: str) -> list[tuple[list[str], str]]:
    """`(heading path, body)` for each part of `text`, in order; text before the first heading
    has an empty path. Sections with only whitespace are left out."""
    result: list[tuple[list[str], str]] = []
    path: list[tuple[int, str]] = []
    body: list[str] = []
    fence = ""

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            result.append(([title for _, title in path], content))
        body.clear()

    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line)
        if fence_match:
            marker = fence_match.group(1)
            if not fence:
                fence = marker[0] * len(marker)
            elif marker.startswith(fence):
                fence = ""
        heading = None if fence or fence_match else _HEADING_RE.match(line)
        if heading is None:
            body.append(line)
            continue
        flush()
        level = len(heading.group(1))
        while path and path[-1][0] >= level:
            path.pop()
        path.append((level, heading.group(2).strip()))
    flush()
    return result
