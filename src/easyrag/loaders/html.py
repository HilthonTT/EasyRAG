from __future__ import annotations

from html.parser import HTMLParser
from pathlib import Path

from easyrag.loaders.base import BaseLoader
from easyrag.multimodal import (
    ElementCollector,
    ElementOptions,
    extract_equations,
    markdown_table,
    resolve_local_image,
    usable_image,
)
from easyrag.schema import Document

_SKIP_TAGS = {"script", "style", "noscript", "head", "nav", "footer"}
_BLOCK_TAGS = {
    "p", "div", "br", "hr", "tr", "td", "th", "li", "ul", "ol", "dt", "dd", "table", "pre",
    "blockquote", "section", "article", "main", "aside", "header",
    "h1", "h2", "h3", "h4", "h5", "h6",
}  # fmt: skip
# Handled the same way inside a table being read as an element as anywhere else.
_NEVER_CELL_TEXT = _SKIP_TAGS | {"svg", "title"}
_TEX_ENCODINGS = {"application/x-tex", "tex", "latex", "application/x-latex"}


class _TextExtractor(HTMLParser):
    def __init__(
        self,
        options: ElementOptions | None = None,
        collector: ElementCollector | None = None,
        base_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.parts: list[str] = []
        self.title = ""
        self._skip_depth = 0
        self._svg_depth = 0
        self._in_title = False
        # Elements (see easyrag.multimodal); all off without options.
        self.options = options or ElementOptions()
        self.collector = collector or ElementCollector({})
        self.base_dir = base_dir
        self._table_depth = 0  # >1 inside a nested table, whose text joins the outer cell
        self._rows: list[list[str]] = []
        self._cell: list[str] | None = None
        self._caption: list[str] | None = None
        self._table_caption = ""
        self._math: list[str] | None = None  # text of a display <math> element being read
        self._math_alt = ""
        self._tex: list[str] | None = None  # inside its TeX <annotation>
        self._tex_text = ""
        self._figure_depth = 0
        self._figure_images: list[tuple[Path, str, str]] = []
        self._figcaption: list[str] | None = None

    def _recent(self) -> str:
        return "".join(self.parts[-200:])

    def _element_start(self, tag: str, attrs: list[tuple[str, str | None]]) -> bool:
        """Handle a tag that starts or continues an element; True if it was consumed."""
        a = dict(attrs)
        if self._math is not None:
            if tag == "annotation" and (a.get("encoding") or "").lower() in _TEX_ENCODINGS:
                self._tex = []
            return True
        if (
            tag == "math"
            and self.options.equations
            and (a.get("display") or "").lower() == "block"  # inline math stays in the text
        ):
            self._math, self._tex, self._tex_text = [], None, ""
            self._math_alt = a.get("alttext") or ""
            return True
        if tag == "table" and self.options.tables:
            self._table_depth += 1
            if self._table_depth == 1:
                self._rows, self._cell, self._caption, self._table_caption = [], None, None, ""
            elif self._cell is not None:
                self._cell.append(" ")
            return True
        if self._table_depth:
            if tag in _NEVER_CELL_TEXT:
                return False
            if self._table_depth == 1 and tag == "tr":
                self._close_cell()
                self._rows.append([])
            elif self._table_depth == 1 and tag in ("td", "th"):
                self._close_cell()
                if not self._rows:
                    self._rows.append([])
                self._cell = []
            elif self._table_depth == 1 and tag == "caption":
                self._caption = []
            elif self._cell is not None and tag in _BLOCK_TAGS:
                self._cell.append(" ")
            if tag == "img" and self._cell is not None and a.get("alt"):
                self._cell.append(f" {a['alt']} ")
            return True
        if tag == "figure":
            self._figure_depth += 1
        elif tag == "figcaption" and self._figure_depth:
            self._figcaption = []
        elif tag == "img" and self.options.images:
            path = resolve_local_image(a.get("src") or "", self.base_dir)
            if path is not None and usable_image(path, self.options.min_image_size):
                caption = a.get("alt") or a.get("title") or ""
                if self._figure_depth:  # its <figcaption> may come after it
                    self._figure_images.append((path, caption, self._recent()))
                else:
                    self.parts.append(f"\n{self.collector.image(path, caption, self._recent())}\n")
            return True
        return False

    def _element_end(self, tag: str) -> bool:
        """Handle a tag that ends or continues an element; True if it was consumed."""
        if self._math is not None:
            if tag == "annotation":
                if self._tex is not None:
                    self._tex_text = "".join(self._tex)
                self._tex = None
            elif tag == "math":
                text = " ".join("".join(self._math).split())
                latex = self._tex_text.strip() or self._math_alt.strip() or text
                self._math = None
                if latex:
                    marker = self.collector.equation(latex, surrounding=self._recent())
                    self.parts.append(f"\n{marker}\n")
            return True
        if self._table_depth:
            if tag in _NEVER_CELL_TEXT:
                return False
            if tag == "table":
                self._table_depth -= 1
                if self._table_depth == 0:
                    self._end_table()
            elif self._table_depth == 1 and tag in ("td", "th", "tr"):
                self._close_cell()
            elif self._table_depth == 1 and tag == "caption" and self._caption is not None:
                self._table_caption = " ".join("".join(self._caption).split())
                self._caption = None
            elif self._cell is not None and tag in _BLOCK_TAGS:
                self._cell.append(" ")
            return True
        if tag == "figcaption" and self._figcaption is not None:
            caption = " ".join("".join(self._figcaption).split())
            self._figcaption = None
            self._figure_images = [(p, caption or c, s) for p, c, s in self._figure_images]
            self.parts.append("\n")
            return True
        if tag == "figure" and self._figure_depth:
            self._figure_depth -= 1
            if not self._figure_depth:
                self._end_figure()
        return False

    def _end_figure(self) -> None:
        for path, caption, surrounding in self._figure_images:
            self.parts.append(f"\n{self.collector.image(path, caption, surrounding)}\n")
        self._figure_images = []

    def _close_cell(self) -> None:
        """Add the open cell, if any, to its row. HTML lets </td>, </th> and </tr> be left out,
        so the next cell or row, or the end of the table, closes it too."""
        if self._cell is not None:
            self._rows[-1].append("".join(self._cell))
            self._cell = None

    def close(self) -> None:
        super().close()
        if self._table_depth:  # the file ends inside a table or figure: keep what was read
            self._table_depth = 0
            self._end_table()
        self._end_figure()

    def _end_table(self) -> None:
        self._close_cell()
        rows = [r for r in self._rows if any(c.strip() for c in r)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:  # a layout table: keep it as text
            for row in rows:
                self.parts.append("\n" + " ".join(" ".join(c.split()) for c in row) + "\n")
            return
        marker = self.collector.table(markdown_table(rows), self._table_caption, self._recent())
        self.parts.append(f"\n{marker}\n")

    def _element_data(self, data: str) -> bool:
        if self._math is not None:
            (self._tex if self._tex is not None else self._math).append(data)
            return True
        if self._table_depth:
            if self._caption is not None:
                self._caption.append(data)
            elif self._cell is not None:
                self._cell.append(data)
            return True
        if self._figcaption is not None:
            self._figcaption.append(data)
        return False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if not self._skip_depth and self._element_start(tag, attrs):
            return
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
        if not self._skip_depth and self._element_end(tag):
            return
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
        if not self._skip_depth and self._element_data(data):
            return
        if self._in_title:
            self.title += data
        elif not self._skip_depth:
            self.parts.append(data)


class HTMLLoader(BaseLoader):
    """Load an HTML page as text (scripts, styles, navigation and footers left out).

    With `elements` (see `easyrag.multimodal`): each `<table>` becomes a table document (layout
    tables with a single row or column stay text), display `<math>` and `$$...$$` an equation
    (its TeX annotation or `alttext` when present), and each `<img>` of a local file an image,
    captioned by its `<figcaption>` or alt text.
    """

    def __init__(
        self,
        path: str | Path,
        encoding: str = "utf-8-sig",
        elements: ElementOptions | None = None,
    ) -> None:
        self.path = Path(path)
        self.encoding = encoding
        self.elements = elements

    def load(self) -> list[Document]:
        collector = ElementCollector({"source": str(self.path)})
        parser = _TextExtractor(self.elements, collector, self.path.parent)
        parser.feed(self.path.read_text(encoding=self.encoding, errors="replace"))
        parser.close()  # flushes trailing text held back, e.g. after a bare "&"
        lines = (" ".join(line.split()) for line in "".join(parser.parts).splitlines())
        content = "\n".join(line for line in lines if line)
        if self.elements and self.elements.equations:
            content = extract_equations(content, collector)
        metadata = {"source": str(self.path), "title": parser.title.strip()}
        return [Document(content=content, metadata=metadata), *collector.documents]
