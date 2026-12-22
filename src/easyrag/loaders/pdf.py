from __future__ import annotations

import re
import warnings
from pathlib import Path, PurePath

from easyrag.loaders.base import BaseLoader
from easyrag.multimodal import ElementCollector, ElementOptions, save_media
from easyrag.schema import Document

_FIGURE_LINE = re.compile(r"^\W{0,3}(?:figure|fig\.|chart|image)\s*\d+.*$", re.I | re.M)


class PDFLoader(BaseLoader):
    """Load a PDF, one document per page that has text.

    With `elements.images` and a media folder, the images on each page become image documents
    too (pypdf needs Pillow to decode them). Tables and equations are read as plain text: pypdf
    cannot tell them apart. Use `multimodal.parser: docling` for those.
    """

    def __init__(self, path: str | Path, elements: ElementOptions | None = None) -> None:
        self.path = Path(path)
        self.elements = elements

    def load(self) -> list[Document]:
        try:
            from pypdf import PdfReader
        except ImportError as e:
            raise ImportError("pypdf is not installed. Run: uv sync --extra pdf") from e

        reader = PdfReader(str(self.path))
        documents = []
        collector = ElementCollector({"source": str(self.path)})
        images = bool(self.elements and self.elements.images and self.elements.media_dir)
        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                documents.append(
                    Document(content=text, metadata={"source": str(self.path), "page": page_number})
                )
            if images:
                assert self.elements is not None
                self._images(page, page_number, text, collector, self.elements)
        return documents + collector.documents

    def _images(
        self,
        page: object,
        page_number: int,
        text: str,
        collector: ElementCollector,
        options: ElementOptions,
    ) -> None:
        try:
            page_images = list(page.images)  # type: ignore[attr-defined]
        except Exception as e:  # no Pillow, or an image pypdf cannot decode (many error types)
            warnings.warn(f"{self.path} p.{page_number}: images skipped ({e})", stacklevel=3)
            return
        # "Figure 2: ..." lines of the page, given to its images in order
        captions = [line.strip() for line in _FIGURE_LINE.findall(text)]
        saved = [
            save_media(image.data, PurePath(image.name).suffix, options) for image in page_images
        ]
        for path in filter(None, saved):
            caption = captions.pop(0) if captions else ""
            collector.image(path, caption, text[:1000], name_caption=False, page=page_number)
