"""Parse documents with Docling (`uv sync --extra docling`; `multimodal.parser: docling`).

Docling runs layout and table-structure models over PDFs, so it finds what pypdf cannot: tables
with their rows and columns, equations (as LaTeX, with `multimodal.equations`) and figures with
their captions. It also reads .pptx and .xlsx files. The first run downloads its models.
"""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

from easyrag.loaders.base import BaseLoader
from easyrag.multimodal import ElementCollector, ElementOptions, save_media
from easyrag.schema import Document

DOCLING_SUFFIXES = (".pdf", ".docx", ".pptx", ".xlsx")

_CONVERTERS: dict[tuple[bool, bool, bool], Any] = {}
_LOCK = threading.Lock()


def _converter(options: ElementOptions) -> Any:
    """One converter per set of options, kept: building one loads Docling's models."""
    key = (options.tables, options.equations, options.images)
    with _LOCK:
        if key not in _CONVERTERS:
            try:
                from docling.datamodel.base_models import InputFormat
                from docling.datamodel.pipeline_options import PdfPipelineOptions
                from docling.document_converter import DocumentConverter, PdfFormatOption
            except ImportError as e:
                raise ImportError("docling is not installed. Run: uv sync --extra docling") from e
            pdf = PdfPipelineOptions()
            pdf.do_table_structure = options.tables
            pdf.do_formula_enrichment = options.equations
            pdf.generate_picture_images = options.images
            pdf.images_scale = 2.0
            _CONVERTERS[key] = DocumentConverter(
                format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=pdf)}
            )
        return _CONVERTERS[key]


class DoclingLoader(BaseLoader):
    """Load a PDF, Word, PowerPoint or Excel file with Docling: one text document per page
    (headings as Markdown), plus the enabled elements (tables, equations, figures)."""

    def __init__(self, path: str | Path, elements: ElementOptions | None = None) -> None:
        self.path = Path(path)
        self.elements = elements or ElementOptions()

    def load(self) -> list[Document]:
        result = _converter(self.elements).convert(str(self.path))
        return documents_from_docling(result.document, self.path, self.elements)


def documents_from_docling(doc: Any, path: Path, options: ElementOptions) -> list[Document]:
    """Text documents (one per page) and element documents from a `DoclingDocument`."""
    from docling_core.types.doc import (
        DocItemLabel,
        PictureItem,
        SectionHeaderItem,
        TableItem,
        TextItem,
        TitleItem,
    )

    source = str(path)
    collector = ElementCollector({"source": source})
    pages: dict[int, list[str]] = {}
    recent: list[str] = []
    # Captions are read with their table or picture; a caption of neither stays text.
    attached = {ref.cref for item in [*doc.tables, *doc.pictures] for ref in item.captions}

    def add(page: int, text: str) -> None:
        pages.setdefault(page, []).append(text)
        recent.append(text)

    for item, _level in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else 0
        extra = {"page": page} if page else {}
        surrounding = "\n".join(recent[-5:])
        if isinstance(item, TableItem):
            markdown = item.export_to_markdown(doc=doc).strip()
            if options.tables and markdown:
                caption = item.caption_text(doc)
                if caption and markdown.startswith(caption):  # the export repeats it on top
                    markdown = markdown[len(caption) :].strip()
                add(page, collector.table(markdown, caption, surrounding, **extra))
            elif markdown:
                add(page, markdown)
        elif isinstance(item, PictureItem):
            caption = item.caption_text(doc)
            image = item.get_image(doc) if options.images else None
            saved = None
            if image is not None:
                buffer = io.BytesIO()
                image.save(buffer, format="PNG")
                saved = save_media(buffer.getvalue(), ".png", options)
            if saved is not None:
                add(page, collector.image(saved, caption, surrounding, name_caption=False, **extra))
            elif caption:
                add(page, caption)
        elif isinstance(item, TextItem):
            text = item.text.strip()
            if item.label == DocItemLabel.FORMULA:
                if options.equations and text:
                    add(page, collector.equation(text, "", surrounding, **extra))
                elif text:
                    add(page, text)
            elif item.label == DocItemLabel.CAPTION and item.self_ref in attached:
                continue
            elif isinstance(item, TitleItem):
                add(page, f"# {text}")
            elif isinstance(item, SectionHeaderItem):
                add(page, f"{'#' * min(item.level + 1, 6)} {text}")
            elif text:
                add(page, text)

    documents = []
    for page, lines in sorted(pages.items()):
        content = "\n\n".join(line for line in lines if line.strip())
        if content:
            metadata = {"source": source, **({"page": page} if page else {})}
            documents.append(Document(content=content, metadata=metadata))
    return documents + collector.documents
