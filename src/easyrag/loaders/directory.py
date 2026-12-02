from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from pathlib import Path

from easyrag.loaders.base import BaseLoader
from easyrag.loaders.docx import DocxLoader
from easyrag.loaders.html import HTMLLoader
from easyrag.loaders.pdf import PDFLoader
from easyrag.loaders.structured import CSVLoader, JSONLoader
from easyrag.loaders.text import CODE_LANGUAGES, CodeLoader, TextLoader
from easyrag.schema import Document

LOADERS_BY_SUFFIX: dict[str, Callable[[Path], BaseLoader]] = {
    ".txt": TextLoader,
    ".md": TextLoader,
    ".markdown": TextLoader,
    ".rst": TextLoader,
    ".pdf": PDFLoader,
    ".html": HTMLLoader,
    ".htm": HTMLLoader,
    ".docx": DocxLoader,
    ".csv": CSVLoader,
    ".tsv": CSVLoader,
    ".json": JSONLoader,
    ".jsonl": JSONLoader,
    ".ndjson": JSONLoader,
    **dict.fromkeys(CODE_LANGUAGES, CodeLoader),
}

# Folders never searched inside a directory: tool caches, virtual environments and dependencies
# (thousands of files nobody means to index), and hidden folders such as .git and the index
# itself (.rag_index holds a chunks.jsonl that would otherwise be indexed as data).
SKIPPED_DIRS = frozenset({"node_modules", "__pycache__", "venv", "site-packages", "dist-packages"})


def _load_file(path: Path) -> list[Document]:
    loader_cls = LOADERS_BY_SUFFIX.get(path.suffix.lower(), TextLoader)
    return loader_cls(path).load()


class DirectoryLoader(BaseLoader):
    """Load every supported file under a directory, picking a loader by file extension.

    With `skip_errors` (the default), a file that cannot be read or parsed (a corrupt PDF, a
    permission error) is skipped and recorded in `errors` instead of aborting the whole folder.
    A missing optional dependency (ImportError) always raises: it would fail every such file.

    Files inside hidden folders (`.git`, `.venv`, `.rag_index`) and `SKIPPED_DIRS` are left out,
    unless `path` itself points inside one.
    """

    def __init__(self, path: str | Path, glob: str = "**/*", skip_errors: bool = True) -> None:
        self.path = Path(path)
        self.glob = glob
        self.skip_errors = skip_errors
        self.errors: list[tuple[Path, Exception]] = []

    def load(self) -> list[Document]:
        self.errors = []
        if self.path.is_file():
            return _load_file(self.path)
        if not self.path.is_dir():
            raise FileNotFoundError(f"No such file or directory: {self.path}")
        documents: list[Document] = []

        for file in sorted(self._candidates()):
            if (
                file.is_file()
                and file.suffix.lower() in LOADERS_BY_SUFFIX
                and not _skipped(file.relative_to(self.path))
            ):
                try:
                    documents.extend(_load_file(file))
                except ImportError:
                    raise
                except Exception as e:
                    if not self.skip_errors:
                        raise
                    self.errors.append((file, e))

        return documents

    def _candidates(self) -> Iterator[Path]:
        """Files the glob matches. For the default "**/*", walk the tree without descending
        into skipped folders at all: globbing would stat every file under node_modules or .git
        only for `_skipped` to throw them away."""
        if self.glob != "**/*":
            yield from self.path.glob(self.glob)
            return
        for root, dirs, files in os.walk(self.path):
            dirs[:] = [d for d in dirs if not (d.startswith(".") or d in SKIPPED_DIRS)]
            for name in files:
                yield Path(root) / name


def _skipped(relative: Path) -> bool:
    folders = relative.parts[:-1]
    return any(part.startswith(".") or part in SKIPPED_DIRS for part in folders)
