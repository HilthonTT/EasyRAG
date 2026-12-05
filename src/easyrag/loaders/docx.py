from __future__ import annotations

import posixpath
import re
import zipfile
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

from easyrag.loaders.base import BaseLoader
from easyrag.loaders.omml import omml_to_latex
from easyrag.multimodal import ElementCollector, ElementOptions, markdown_table, save_media
from easyrag.schema import Document

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_DC = "{http://purl.org/dc/elements/1.1/}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_A = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
_R = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
_WP = "{http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing}"
_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"
_FIGURE_CAPTION = re.compile(r"^\W{0,3}(?:figure|fig\.|image|picture|chart)\s*\d", re.I)
_TABLE_CAPTION = re.compile(r"^\W{0,3}(?:table|tab\.)\s*\d", re.I)


class DocxLoader(BaseLoader):
    """Load a Word `.docx` file. Needs no extra packages: a .docx is a zip of XML files.

    Headings become Markdown headings (`## Benefits`), so `splitter.method: markdown` can split on
    them and record the section; list items become `- item` and table rows `cell | cell`.
    The document title (File > Properties) goes into `metadata["title"]`.

    With `elements` (see `easyrag.multimodal`): tables become table documents (Markdown),
    equations (Word's OMML, converted to LaTeX) equation documents, and pictures image
    documents, written to `elements.media_dir` and captioned by their alt text or a following
    "Figure 2: ..." / Caption-style paragraph. Inline equations stay in the text as `$...$`.
    """

    def __init__(self, path: str | Path, elements: ElementOptions | None = None) -> None:
        self.path = Path(path)
        self.elements = elements

    def load(self) -> list[Document]:
        collector = ElementCollector({"source": str(self.path)})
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
            elements = None
            if self.elements and self.elements.any:
                rels = (
                    _relationships(archive.read("word/_rels/document.xml.rels"))
                    if "word/_rels/document.xml.rels" in names
                    else {}
                )
                elements = _Elements(self.elements, collector, archive, rels)
            lines = (
                []
                if body is None
                else [line for line in _lines(body, styles, elements) if line.strip()]
            )
        metadata = {"source": str(self.path), "title": title}
        return [Document(content="\n\n".join(lines), metadata=metadata), *collector.documents]


class _Elements:
    """Turns Word tables, equations and pictures into element documents."""

    def __init__(
        self,
        options: ElementOptions,
        collector: ElementCollector,
        archive: zipfile.ZipFile,
        rels: dict[str, str],
    ) -> None:
        self.options = options
        self.collector = collector
        self.archive = archive
        self.rels = rels
        self.recent: list[str] = []  # the last lines of text, for the describing LLM

    def surrounding(self) -> str:
        return "\n".join(self.recent[-5:])

    def table(self, table: ET.Element, caption: str) -> str:
        rows = [
            [_cell_text(cell).strip() for cell in _children(row, "tc")]
            for row in _children(table, "tr")
        ]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:  # a layout table: keep it as text
            return _table(table)
        return self.collector.table(markdown_table(rows), caption, self.surrounding())

    def pictures(self, p: ET.Element, caption: str) -> Iterator[str]:
        for drawing in p.iter(f"{_W}drawing"):
            blip = drawing.find(f".//{_A}blip")
            target = self.rels.get(blip.get(f"{_R}embed", "")) if blip is not None else None
            if not target:
                continue
            try:
                data = self.archive.read(target)
            except KeyError:
                continue
            path = save_media(data, PurePosixPath(target).suffix, self.options)
            if path is None:
                continue
            properties = drawing.find(f".//{_WP}docPr")
            alt = ""
            if properties is not None:
                alt = properties.get("descr") or properties.get("title") or ""
            yield self.collector.image(path, caption or alt, self.surrounding(), name_caption=False)

    def equations(self, p: ET.Element) -> Iterator[str]:
        for block in p.iter(f"{_M}oMathPara"):
            for math in block.iter(f"{_M}oMath"):
                latex = omml_to_latex(math)
                if latex:
                    yield self.collector.equation(latex, surrounding=self.surrounding())


def _lines(
    parent: ET.Element, styles: dict[str, int], elements: _Elements | None = None
) -> Iterator[str]:
    children = list(parent)
    for i, element in enumerate(children):
        if element.tag == f"{_W}p":
            text = _paragraph(element, styles, math=bool(elements and elements.options.equations))
            if elements is not None:
                yield from _paragraph_elements(element, children, i, elements)
                elements.recent.append(text)
            yield text
        elif element.tag == f"{_W}tbl":
            if elements is not None and elements.options.tables:
                caption = _nearby_caption(children, i, _TABLE_CAPTION)
                yield elements.table(element, caption)
            else:
                yield _table(element)
        elif element.tag == f"{_W}sdt":  # content control: its blocks are in sdtContent
            content = element.find(f"{_W}sdtContent")
            if content is not None:
                yield from _lines(content, styles, elements)


def _paragraph_elements(
    p: ET.Element, siblings: list[ET.Element], i: int, elements: _Elements
) -> Iterator[str]:
    if elements.options.equations:
        yield from elements.equations(p)
    if elements.options.images and p.find(f".//{_W}drawing") is not None:
        caption = _nearby_caption(siblings, i, _FIGURE_CAPTION, before=False)
        yield from elements.pictures(p, caption)


def _nearby_caption(
    siblings: list[ET.Element], i: int, pattern: re.Pattern[str], before: bool = True
) -> str:
    """The text of a caption paragraph right after (or, for tables, before) sibling `i`: one
    in the Caption style, or starting like "Table 3" / "Figure 3"."""
    candidates = [i + 1, i - 1] if before else [i + 1]
    for j in candidates:
        if 0 <= j < len(siblings) and siblings[j].tag == f"{_W}p":
            text = _text(siblings[j]).strip()
            style = siblings[j].find(f"{_W}pPr/{_W}pStyle")
            is_caption = style is not None and style.get(f"{_W}val", "").lower() == "caption"
            if text and (pattern.match(text) or (is_caption and j == i + 1)):
                return text
    return ""


def _relationships(xml: bytes) -> dict[str, str]:
    """Relationship id -> path inside the archive (internal targets only)."""
    rels = {}
    for rel in ET.fromstring(xml).iter(f"{_REL}Relationship"):
        target = rel.get("Target", "")
        if rel.get("TargetMode") == "External" or not target:
            continue
        path = target.lstrip("/") if target.startswith("/") else f"word/{target}"
        rels[rel.get("Id", "")] = posixpath.normpath(path)
    return rels


def _paragraph(p: ET.Element, styles: dict[str, int], math: bool = False) -> str:
    text = _text(p, math).strip()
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


def _text(p: ET.Element, math: bool = False) -> str:
    parts: list[str] = []
    _collect_text(p, parts, math)
    return "".join(parts)


def _collect_text(node: ET.Element, parts: list[str], math: bool = False) -> None:
    for child in node:
        if math and child.tag == f"{_M}oMath":  # inline: display ones are equation elements
            latex = omml_to_latex(child)
            if latex:
                parts.append(f"${latex}$")
        elif math and child.tag == f"{_M}oMathPara":
            continue
        elif child.tag == f"{_W}t":
            parts.append(child.text or "")
        elif child.tag == f"{_W}tab":
            parts.append("\t")
        elif child.tag in (f"{_W}br", f"{_W}cr"):
            parts.append("\n")
        elif child.tag != f"{_MC}Fallback":
            # Word stores a text box twice, as a drawing (mc:Choice) and as VML
            # (mc:Fallback); reading both would repeat its text.
            _collect_text(child, parts, math)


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
