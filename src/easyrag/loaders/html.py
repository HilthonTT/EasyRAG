from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from easyrag.loaders.base import BaseLoader
from easyrag.schema import Document

_SKIP_TAGS = {"script", "style", "noscript", "head", "nav", "footer"}
_BLOCK_TAGS = {
    "p", "div", "br", "hr", "tr", "td", "th", "li", "ul", "ol", "dt", "dd", "table", "pre",
    "blockquote", "section", "article", "main", "aside", "header",
    "h1", "h2", "h3", "h4", "h5", "h6",
}  # fmt: skip


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip_depth = 0
        self._svg_depth = 0
        self._in_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "svg":
            self._svg_depth += 1
        if tag == "title":  # inside <svg> it is an icon label, not text or the page title
            self._in_title = not self._svg_depth
            self._skip_depth += bool(self._svg_depth)
        if tag == "body":  # </head> is optional in HTML; never let it hide the body
            self._skip_depth = 0
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "svg" and self._svg_depth:
            self._svg_depth -= 1
        if tag == "title":
            self._in_title = False
            if self._svg_depth and self._skip_depth:
                self._skip_depth -= 1
        if tag in _SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
        elif tag in _BLOCK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)


class HTMLLoader(BaseLoader):
    def __init__(self, path: str | Path, encoding: str = "utf-8-sig") -> None:
        self.path = Path(path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        parser = _TextExtractor()
        parser.feed(self.path.read_text(encoding=self.encoding, errors="replace"))
        parser.close()  # flushes trailing text held back, e.g. after a bare "&"
        lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
        content = "\n".join(line for line in lines if line)
        metadata = {"source": str(self.path), "title": parser.title.strip()}
        return [Document(content=content, metadata=metadata)]
