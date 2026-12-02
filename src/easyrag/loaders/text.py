from __future__ import annotations

from pathlib import Path
from typing import Any

from easyrag.loaders.base import BaseLoader
from easyrag.schema import Document


class TextLoader(BaseLoader):
    """Load a single plain-text or Markdown file."""

    def __init__(self, path: str | Path, encoding: str = "utf-8-sig") -> None:
        self.path = Path(path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        # One badly encoded file should not abort indexing a whole folder.
        content = self.path.read_text(encoding=self.encoding, errors="replace")
        return [Document(content=content, metadata=self.metadata())]

    def metadata(self) -> dict[str, Any]:
        return {"source": str(self.path)}


# File extension -> language, recorded as `metadata["language"]`. The recursive and markdown
# splitters use it to cut code at function and class boundaries (see `easyrag.splitters`).
CODE_LANGUAGES = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".kt": "kotlin",
    ".cs": "csharp",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".rb": "ruby",
    ".php": "php",
    ".swift": "swift",
    ".scala": "scala",
    ".sh": "shell", ".bash": "shell",
    ".ps1": "powershell",
    ".sql": "sql",
    ".r": "r",
    ".lua": "lua",
}  # fmt: skip


class CodeLoader(TextLoader):
    """Load a source file, recording its language (from the extension) in the metadata."""

    def metadata(self) -> dict[str, Any]:
        language = CODE_LANGUAGES.get(self.path.suffix.lower())
        return {**super().metadata(), **({"language": language} if language else {})}
