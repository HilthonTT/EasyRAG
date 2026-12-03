from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path
from xml.etree import ElementTree as ET

from easyrag.loaders.base import BaseLoader
from easyrag.schema import Document

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DC = "{http://purl.org/dc/elements/1.1/}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"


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
            yield _table(element)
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


def _table(table: ET.Element) -> str:
    """One line per row, cells joined by " | ". Only direct children are read: `iter()` would
    also find the rows and cells of a nested table and repeat its text."""
    rows = []
    for row in _children(table, "tr"):
        cells = [_cell_text(cell).strip() for cell in _children(row, "tc")]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _children(parent: ET.Element, name: str) -> list[ET.Element]:
    """Direct `w:<name>` children, including those wrapped in content controls (`w:sdt`)."""
    found = []
    for element in parent:
        if element.tag == f"{_W}{name}":
            found.append(element)
        elif element.tag == f"{_W}sdt":
            content = element.find(f"{_W}sdtContent")
            if content is not None:
                found.extend(_children(content, name))
    return found


def _cell_text(container: ET.Element) -> str:
    parts = []
    for element in container:
        if element.tag == f"{_W}p":
            parts.append(_text(element))
        elif element.tag == f"{_W}tbl":  # a nested table, read once
            parts.append(_table(element).replace("\n", " "))
        elif element.tag == f"{_W}sdt":
            content = element.find(f"{_W}sdtContent")
            if content is not None:
                parts.append(_cell_text(content))
    return " ".join(part for part in parts if part.strip())


def _text(p: ET.Element) -> str:
    parts: list[str] = []
    _collect_text(p, parts)
    return "".join(parts)


def _collect_text(node: ET.Element, parts: list[str]) -> None:
    for child in node:
        if child.tag == f"{_W}t":
            parts.append(child.text or "")
        elif child.tag == f"{_W}tab":
            parts.append("\t")
        elif child.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
        elif child.tag != f"{_MC}Fallback":
            # Word stores a text box twice, as a drawing (mc:Choice) and as VML
            # (mc:Fallback); reading both would repeat its text.
            _collect_text(child, parts)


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
