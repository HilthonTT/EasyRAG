"""Document loaders: turn files and sources into `Document` objects."""

from easyrag.loaders.base import BaseLoader
from easyrag.loaders.directory import LOADERS_BY_SUFFIX, SKIPPED_DIRS, DirectoryLoader
from easyrag.loaders.docling import DoclingLoader
from easyrag.loaders.docx import DocxLoader
from easyrag.loaders.html import HTMLLoader
from easyrag.loaders.image import ImageLoader
from easyrag.loaders.pdf import PDFLoader
from easyrag.loaders.structured import CSVLoader, JSONLoader
from easyrag.loaders.text import CODE_LANGUAGES, CodeLoader, TextLoader

__all__ = [
    "CODE_LANGUAGES",
    "LOADERS_BY_SUFFIX",
    "SKIPPED_DIRS",
    "CodeLoader",
    "CSVLoader",
    "DoclingLoader",
    "DocxLoader",
    "ImageLoader",
    "JSONLoader",
    "BaseLoader",
    "DirectoryLoader",
    "TextLoader",
    "PDFLoader",
    "HTMLLoader",
]
