from __future__ import annotations

from pathlib import Path

from easyrag.loaders.base import BaseLoader
from easyrag.multimodal import ElementCollector, ElementOptions, usable_image
from easyrag.schema import Document


class ImageLoader(BaseLoader):
    """Load an image file (.png, .jpg, .gif, .webp) as one image element.

    Its text is only a caption made from the file name ("office floor plan") until
    `multimodal.describe` has a vision model describe it. Icons smaller than
    `elements.min_image_size`, unsupported formats and files over 5 MB give no document.
    """

    def __init__(self, path: str | Path, elements: ElementOptions | None = None) -> None:
        self.path = Path(path)
        self.elements = elements or ElementOptions(images=True)

    def load(self) -> list[Document]:
        if not usable_image(self.path, self.elements.min_image_size):
            return []
        collector = ElementCollector({"source": str(self.path)})
        collector.image(self.path)
        return collector.documents
