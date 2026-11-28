from __future__ import annotations

from typing import Any

from easyrag.schema import Document
from easyrag.splitters.base import BaseSplitter
from easyrag.splitters.length import LengthFunction

DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""]

_LINES = ["\n\n", "\n", " ", ""]
_C_LIKE = ["\nstruct ", "\nenum ", "\nunion ", "\ntypedef ", "\nstatic ", "\nvoid ", "\nint "]

# Separators for source code (`metadata["language"]`, set by `CodeLoader`): split between
# top-level definitions first, then between methods, then like plain text. These separators start
# with a newline and a keyword, and stay at the start of the piece that follows, so a chunk begins
# with `def`, not ends with it.
LANGUAGE_SEPARATORS: dict[str, list[str]] = {
    "python": ["\nclass ", "\ndef ", "\nasync def ", "\n    def ", "\n    async def ", *_LINES],
    "javascript": [
        "\nexport ", "\nclass ", "\nfunction ", "\nasync function ", "\nconst ", "\nlet ",
        *_LINES,
    ],
    "typescript": [
        "\nexport ", "\ninterface ", "\ntype ", "\nenum ", "\nclass ", "\nfunction ",
        "\nasync function ", "\nconst ", "\nlet ", *_LINES,
    ],
    "go": ["\nfunc ", "\ntype ", "\nvar ", "\nconst ", *_LINES],
    "rust": [
        "\nfn ", "\npub fn ", "\nimpl ", "\npub struct ", "\nstruct ", "\npub enum ", "\nenum ",
        "\ntrait ", "\npub trait ", "\nmod ", "\n    fn ", "\n    pub fn ", *_LINES,
    ],
    "java": [
        "\npublic class ", "\nclass ", "\ninterface ", "\nenum ", "\n    public ", "\n    private ",
        "\n    protected ", "\n    static ", *_LINES,
    ],
    "kotlin": ["\nclass ", "\nobject ", "\ninterface ", "\nfun ", "\n    fun ", *_LINES],
    "csharp": [
        "\nnamespace ", "\npublic class ", "\nclass ", "\ninterface ", "\n    public ",
        "\n    private ", "\n    protected ", "\n    internal ", "\n        public ",
        "\n        private ", *_LINES,
    ],
    "c": [*_C_LIKE, *_LINES],
    "cpp": ["\nnamespace ", "\nclass ", "\ntemplate", *_C_LIKE, *_LINES],
    "ruby": ["\nclass ", "\nmodule ", "\ndef ", "\n  def ", *_LINES],
    "php": [
        "\nclass ", "\nfunction ", "\n    public function ", "\n    private function ", *_LINES,
    ],
}  # fmt: skip


def _leading(separator: str) -> bool:
    """A separator that opens a block (newline + keyword) stays with the text after it."""
    return separator.startswith("\n") and bool(separator.strip())


class RecursiveCharacterSplitter(BaseSplitter):
    """Split on the coarsest separator that keeps pieces under `chunk_size` (paragraphs, then
    lines, sentences, words, characters), then merge neighbouring pieces back up to `chunk_size`.

    Overlap is made of whole pieces: a chunk starts with the trailing pieces of the previous one
    that fit in `chunk_overlap`. A single piece longer than `chunk_overlap` (a long sentence, say)
    is never cut to make overlap, so such chunks can have none.

    Source code (documents with `metadata["language"]`) is split with that language's
    `LANGUAGE_SEPARATORS`, unless you pass your own `separators`.
    """

    def __init__(
        self,
        chunk_size: int = 800,
        chunk_overlap: int = 100,
        separators: list[str] | None = None,
        length_function: LengthFunction | None = None,
    ):
        super().__init__(chunk_size, chunk_overlap, length_function)
        self.custom_separators = separators is not None
        self.separators = separators or DEFAULT_SEPARATORS

    def _merge(self, splits: list[str]) -> list[str]:
        chunks: list[str] = []
        current: list[str] = []
        length = 0

        for piece in splits:
            size = self.length(piece)
            if current and length + size > self.chunk_size:
                chunks.append("".join(current))
                # Keep a tail of the previous chunk as overlap while the next piece still fits.
                while current and (length > self.chunk_overlap or length + size > self.chunk_size):
                    length -= self.length(current.pop(0))
            current.append(piece)
            length += size

        if current:
            chunks.append("".join(current))
        return chunks

    def _split(self, text: str, separators: list[str]) -> list[str]:
        separator, remaining = separators[-1], []
        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                separator, remaining = sep, separators[i + 1 :]
                break

        if not separator:
            splits = list(text)
        elif _leading(separator):
            parts = text.split(separator)
            splits = [parts[0]] + [separator + p for p in parts[1:]]
        else:
            parts = text.split(separator)
            splits = [p + separator for p in parts[:-1]] + [parts[-1]]

        chunks: list[str] = []
        pending: list[str] = []

        for piece in splits:
            if self.length(piece) <= self.chunk_size:
                pending.append(piece)
                continue
            if pending:
                chunks.extend(self._merge(pending))
                pending = []
            if remaining:
                chunks.extend(self._split(piece, remaining))
            else:
                chunks.append(piece)
        if pending:
            chunks.extend(self._merge(pending))
        return chunks

    def split_text(self, text: str, separators: list[str] | None = None) -> list[str]:
        separators = separators or self.separators
        pieces = self._split(text, separators)
        if any(_leading(s) for s in separators):  # code: keep the first line's indentation
            pieces = [p.lstrip("\n").rstrip() if p.strip() else "" for p in pieces]
        else:
            pieces = [p.strip() for p in pieces]
        return [p for p in pieces if p]

    def separators_for(self, document: Document) -> list[str]:
        language = document.metadata.get("language")
        if not self.custom_separators and isinstance(language, str):
            return LANGUAGE_SEPARATORS.get(language, self.separators)
        return self.separators

    def split_document(self, document: Document) -> list[tuple[str, dict[str, Any]]]:
        return [(p, {}) for p in self.split_text(document.content, self.separators_for(document))]
