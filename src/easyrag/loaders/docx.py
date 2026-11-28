from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree as ET

from easyrag.loaders.base import BaseLoader
from easyrag.schema import Document

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DC = "{http://purl.org/dc/elements/1.1/}"


class DocxLoader(BaseLoader):
    """Load a Word `.docx` file. Needs no extra packages: a .docx is a zip of XML files.

    Headings become Markdown headings (`## Benefits`), so `splitter.method: markdown` can split on
    them and record the section; list items become `- item` and table rows `cell | cell`.
    The document title (File > Properties) goes into `metadata["title"]`.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def load(self) -> list[Document]:
        with zipfile.ZipFile(self.path) as archive:
            names = set(archive.namelist())
            body = ET.fromstring(archive.read("word/document.xml")).find(f"{_W}body")
            styles = (
                _heading_styles(archive.read("word/styles.xml"))
                if "word/styles.xml" in names
                else {}
            )
            title = (
                _title(archive.read("docProps/core.xml")) if "docProps/core.xml" in names else ""
            )
        lines = [] if body is None else [line for line in _lines(body, styles) if line.strip()]
        metadata = {"source": str(self.path), "title": title}
        return [Document(content="\n\n".join(lines), metadata=metadata)]


def _lines(parent: ET.Element, styles: dict[str, int]) -> Iterator[str]:
    for element in parent:
        if element.tag == f"{_W}p":
            yield _paragraph(element, styles)
        elif element.tag == f"{_W}tbl":
            rows = []
            for row in element.iter(f"{_W}tr"):
                cells = [
                    " ".join(_text(p) for p in cell.iter(f"{_W}p")).strip()
                    for cell in row.iter(f"{_W}tc")
                ]
                if any(cells):
                    rows.append(" | ".join(cells))
            yield "\n".join(rows)
        elif element.tag == f"{_W}sdt":  # content control: its blocks are in sdtContent
            content = element.find(f"{_W}sdtContent")
            if content is not None:
                yield from _lines(content, styles)


def _paragraph(p: ET.Element, styles: dict[str, int]) -> str:
    text = _text(p).strip()
    properties = p.find(f"{_W}pPr")
    if not text or properties is None:
        return text
    style = properties.find(f"{_W}pStyle")
    level = styles.get(style.get(f"{_W}val", "")) if style is not None else None
    if level is None and style is not None:
        level = _level_from_name(style.get(f"{_W}val", ""))  # no styles.xml: use the style id
    outline = properties.find(f"{_W}outlineLvl")
    if level is None and outline is not None:
        level = int(outline.get(f"{_W}val", "9")) + 1
    if level is not None and 1 <= level <= 6:
        return f"{'#' * level} {text}"
    if properties.find(f"{_W}numPr") is not None:
        return f"- {text}"
    return text


def _text(p: ET.Element) -> str:
    parts = []
    for node in p.iter():
        if node.tag == f"{_W}t":
            parts.append(node.text or "")
        elif node.tag == f"{_W}tab":
            parts.append("\t")
        elif node.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
    return "".join(parts)


def _heading_styles(xml: bytes) -> dict[str, int]:
    """Style id -> heading level, from the style names ("heading 2", "Title")."""
    levels = {}
    for style in ET.fromstring(xml).iter(f"{_W}style"):
        name = style.find(f"{_W}name")
        level = _level_from_name(name.get(f"{_W}val", "") if name is not None else "")
        if level is not None:
            levels[style.get(f"{_W}styleId", "")] = level
    return levels


def _level_from_name(name: str) -> int | None:
    key = name.replace(" ", "").lower()
    if key == "title":
        return 1
    if key.startswith("heading") and key[len("heading") :].isdigit():
        return int(key[len("heading") :])
    return None


def _title(xml: bytes) -> str:
    title = ET.fromstring(xml).find(f"{_DC}title")
    return (title.text or "").strip() if title is not None else ""
