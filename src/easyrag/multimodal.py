"""Tables, equations and images as chunks of their own (multimodal RAG, after RAG-Anything).

With `multimodal.tables`, `equations` or `images` on, loaders take these elements out of the
running text and return each one as a separate `Document` whose `metadata["modality"]` is
`table`, `equation` or `image`. The text keeps a short marker where the element was
(`[Table 2: Office locations]`), so a passage that says "see the table below" still reads.

An element is never split mid-way: a table stays one chunk with its header row (a long one is cut
between rows, repeating the header), and an equation stays whole. Each is indexed as text:
a table as Markdown, an equation as LaTeX, an image as its caption or alt text. With
`multimodal.describe`, an LLM adds a description of each element while indexing (a vision model
looks at the images; see `easyrag.enrichers.ElementDescriber`), so a question in words can find
a table of numbers, a formula or a diagram.

Images found inside documents (Word, PDF) are written to a media folder, by default
`<index_dir>/media`, under a name taken from their content.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from easyrag.schema import Chunk, Document

if TYPE_CHECKING:
    from easyrag.config import MultimodalConfig
    from easyrag.splitters.length import LengthFunction

TABLE = "table"
EQUATION = "equation"
IMAGE = "image"
MODALITIES = (TABLE, EQUATION, IMAGE)

# Metadata keys of an element document (and its chunks).
MODALITY_KEY = "modality"
LABEL_KEY = "label"  # "Table 2"
CAPTION_KEY = "caption"
SURROUNDING_KEY = "surrounding"  # text just before the element, for the describing LLM
IMAGE_PATH_KEY = "image_path"
IMAGE_HASH_KEY = "image_hash"
DESCRIPTION_KEY = "description"

# Formats the Anthropic, OpenAI and Ollama vision APIs all accept.
IMAGE_MEDIA_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # the Anthropic API's limit per image
SURROUNDING_CHARS = 400
PARSERS = ("builtin", "docling")


@dataclass
class ElementOptions:
    """What loaders take out of the text as elements, and where embedded images go.

    `media_dir` receives the images found inside documents; without it, those images are left
    out (image files and images a Markdown or HTML file links to are still read in place).
    Images smaller than `min_image_size` pixels on either side (icons, rules, spacers) are
    skipped.
    """

    tables: bool = False
    equations: bool = False
    images: bool = False
    media_dir: Path | None = None
    min_image_size: int = 32
    parser: str = "builtin"

    def __post_init__(self) -> None:
        if self.parser not in PARSERS:
            raise ValueError(f"Unknown multimodal.parser: {self.parser!r}")
        if self.media_dir is not None:
            self.media_dir = Path(self.media_dir)

    @property
    def any(self) -> bool:
        return self.tables or self.equations or self.images

    @classmethod
    def from_config(
        cls, cfg: MultimodalConfig, index_dir: str | Path = ".rag_index"
    ) -> ElementOptions:
        return cls(
            tables=cfg.tables,
            equations=cfg.equations,
            images=cfg.images,
            media_dir=Path(cfg.media_dir) if cfg.media_dir else Path(index_dir) / "media",
            min_image_size=cfg.min_image_size,
            parser=cfg.parser,
        )


def is_element(item: Document | Chunk) -> bool:
    return item.metadata.get(MODALITY_KEY) in MODALITIES


class ElementCollector:
    """Numbers the elements of one source file and builds their documents.

    Labels count per modality across the whole file ("Table 1", "Table 2", ... over all pages
    of a PDF), and `element_index` makes two identical tables in one file two documents.
    """

    def __init__(self, metadata: dict[str, Any]) -> None:
        self.metadata = metadata
        self.documents: list[Document] = []
        self._counts: dict[str, int] = dict.fromkeys(MODALITIES, 0)

    def _add(
        self,
        modality: str,
        body: str,
        caption: str,
        surrounding: str,
        extra: dict[str, Any],
    ) -> str:
        self._counts[modality] += 1
        label = f"{modality.capitalize()} {self._counts[modality]}"
        caption = " ".join(caption.split())
        if not caption:
            header = label
        elif _NUMBERED_CAPTION.match(caption):  # "Table 3: ...": the document's own numbering
            header = caption
        else:
            header = f"{label}: {caption}"
        metadata = {
            **self.metadata,
            **extra,
            MODALITY_KEY: modality,
            LABEL_KEY: label,
            "element_index": len(self.documents),
        }
        if caption:
            metadata[CAPTION_KEY] = caption
        surrounding = _tail(surrounding, SURROUNDING_CHARS)
        if surrounding:
            metadata[SURROUNDING_KEY] = surrounding
        content = f"{header}\n{body}" if body else header
        self.documents.append(Document(content=content, metadata=metadata))
        return f"[{header}]"

    def table(self, markdown: str, caption: str = "", surrounding: str = "", **extra: Any) -> str:
        """Add a table (Markdown); returns the marker to leave in the text."""
        return self._add(TABLE, markdown.strip(), caption, surrounding, extra)

    def equation(self, latex: str, caption: str = "", surrounding: str = "", **extra: Any) -> str:
        """Add a display equation (LaTeX, without delimiters)."""
        return self._add(EQUATION, f"$$\n{latex.strip()}\n$$", caption, surrounding, extra)

    def image(
        self,
        path: str | Path,
        caption: str = "",
        surrounding: str = "",
        name_caption: bool = True,
        **extra: Any,
    ) -> str:
        """Add an image stored at `path`. Without a caption, one is made from the file name,
        unless `name_caption` is off (an image saved to the media folder has a hash for a name).
        """
        path = Path(path)
        extra = {IMAGE_PATH_KEY: str(path), **extra}
        # In the id: an image file edited in place is a new element (and described again).
        with contextlib.suppress(OSError):
            extra[IMAGE_HASH_KEY] = hashlib.sha256(path.read_bytes()).hexdigest()[:24]
        if not caption and name_caption:
            caption = _name_caption(path)
        return self._add(IMAGE, "", caption, surrounding, extra)


# --- Markdown (also used on text extracted from HTML) ----------------------------------------

# A fenced code block: possibly indented (in a list), closed by at least as many of the same
# characters, or running to the end of the text.
_FENCE = re.compile(
    r"^[ \t]*(?P<fence>`{3,}(?=[^`\n]*$)|~{3,})[^\n]*\n"
    r".*?(?:^[ \t]*(?P=fence)[`~]*[ \t]*$|\Z)",
    re.MULTILINE | re.DOTALL,
)
_TABLE_SEPARATOR = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?\s*$")
_DISPLAY_MATH = re.compile(
    r"\$\$(?P<a>.+?)\$\$"
    r"|\\\[(?P<b>.+?)\\\]"
    r"|\\begin\{(?P<env>equation|align|gather|multline|displaymath)(?P<star>\*?)\}"
    r"(?P<c>.+?)\\end\{(?P=env)(?P=star)\}",
    re.DOTALL,
)
_IMAGE_LINK = re.compile(
    r"!\[(?P<alt>[^\]]*)\]\((?P<src><[^>]+>|[^)\s]+)(?:\s+\"(?P<title>[^\"]*)\")?\)"
)
_NUMBERED_CAPTION = re.compile(
    r"^(?:table|tab\.|figure|fig\.|equation|eq\.|image|picture|chart)\s*\d", re.I
)
_CAPTION_LINE = re.compile(r"^\W{0,3}(?:table|tab\.)\s*\d", re.I)  # "**Table 2:** ..."


def extract_markdown(
    text: str, collector: ElementCollector, options: ElementOptions, base_dir: Path | None = None
) -> str:
    """Take the enabled elements out of Markdown `text` into `collector`; returns the text with
    a marker in place of each. Code blocks are left alone. Linked images are read only when they
    are local files (`base_dir` is the folder relative links start from)."""
    if not options.any:
        return text
    out: list[str] = []
    position = 0
    for fence in _FENCE.finditer(text):
        out.append(_extract_prose(text[position : fence.start()], collector, options, base_dir))
        out.append(fence.group(0))
        position = fence.end()
    out.append(_extract_prose(text[position:], collector, options, base_dir))
    return "".join(out)


def _extract_prose(
    text: str, collector: ElementCollector, options: ElementOptions, base_dir: Path | None
) -> str:
    if options.equations:
        text = extract_equations(text, collector)
    if options.tables:
        text = _extract_tables(text, collector)
    if options.images:
        text = _extract_image_links(text, collector, options, base_dir)
    return text


def extract_equations(text: str, collector: ElementCollector) -> str:
    """Display math (`$$...$$`, `\\[...\\]`, `\\begin{equation}`...) becomes equation elements."""

    def replace(match: re.Match[str]) -> str:
        latex = match.group("a") or match.group("b") or match.group("c") or ""
        if not latex.strip():
            return match.group(0)
        if match.group("env") and match.group("env") != "equation":
            env = match.group("env") + match.group("star")
            latex = rf"\begin{{{env}}}{latex}\end{{{env}}}"
        before = text[: match.start()]
        return collector.equation(latex, surrounding=before)

    return _DISPLAY_MATH.sub(replace, text)


def _extract_tables(text: str, collector: ElementCollector) -> str:
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and "|" in lines[i]
            and _TABLE_SEPARATOR.match(lines[i + 1])
            and lines[i].strip().strip("|").strip()
        ):
            end = i + 2
            while end < len(lines) and "|" in lines[end] and lines[end].strip():
                end += 1
            caption = ""
            previous = _last_nonblank(out)
            if previous is not None and _CAPTION_LINE.match(out[previous].strip()):
                caption = _strip_emphasis(out.pop(previous))
            elif end < len(lines) and _CAPTION_LINE.match(lines[end].strip()):
                caption = _strip_emphasis(lines[end])
                end += 1
            elif (
                end + 1 < len(lines)
                and not lines[end].strip()
                and _CAPTION_LINE.match(lines[end + 1].strip())
            ):
                caption = _strip_emphasis(lines[end + 1])
                end += 2
            table = "\n".join(line.strip() for line in lines[i:end] if "|" in line)
            out.append(collector.table(table, caption, surrounding="\n".join(out)))
            i = end
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


def _extract_image_links(
    text: str, collector: ElementCollector, options: ElementOptions, base_dir: Path | None
) -> str:
    def replace(match: re.Match[str]) -> str:
        src = match.group("src").strip("<>")
        path = resolve_local_image(src, base_dir)
        if path is None or not usable_image(path, options.min_image_size):
            return match.group(0)
        caption = match.group("alt") or match.group("title") or ""
        return collector.image(path, caption, surrounding=text[: match.start()])

    return _IMAGE_LINK.sub(replace, text)


def resolve_local_image(src: str, base_dir: Path | None) -> Path | None:
    """The local file an image link points to, or None (a URL, a data: URI, a missing file or
    a format the vision APIs don't take)."""
    if re.match(r"^[a-z][a-z0-9+.-]*:", src, re.I) and not re.match(r"^[a-z]:[\\/]", src, re.I):
        return None  # http:, data:, file: ... (but not a Windows drive letter)
    src = src.split("#", 1)[0].split("?", 1)[0]
    if not src or Path(src).suffix.lower() not in IMAGE_MEDIA_TYPES:
        return None
    path = Path(src) if Path(src).is_absolute() or base_dir is None else base_dir / src
    path = Path(os.path.normpath(path))
    return path if path.is_file() else None


# --- Tables and table splitting ---------------------------------------------------------------


def markdown_table(rows: list[list[str]]) -> str:
    """Rows of cell texts as a Markdown table; the first row is the header."""
    width = max((len(r) for r in rows), default=0)
    if not width:
        return ""

    def line(cells: list[str]) -> str:
        cells = [" ".join(c.split()).replace("|", "\\|") for c in cells]
        return "| " + " | ".join(cells + [""] * (width - len(cells))) + " |"

    return "\n".join(
        [line(rows[0]), "| " + " | ".join(["---"] * width) + " |", *map(line, rows[1:])]
    )


def element_pieces(document: Document, chunk_size: int, length: LengthFunction = len) -> list[str]:
    """The chunk texts of an element document: one, except a table longer than `chunk_size`,
    which is cut between rows with the label and header rows repeated in every piece."""
    content = document.content
    if document.metadata.get(MODALITY_KEY) != TABLE or length(content) <= chunk_size:
        return [content]
    lines = content.split("\n")
    start = next((i for i, line in enumerate(lines) if line.lstrip().startswith("|")), None)
    if start is None or start + 2 > len(lines):
        return [content]
    head = "\n".join(lines[: start + 2])  # label line(s), header row, separator
    rows = lines[start + 2 :]
    pieces: list[str] = []
    current: list[str] = []
    for row in rows:
        if current and length("\n".join([head, *current, row])) > chunk_size:
            pieces.append("\n".join([head, *current]))
            current = []
        current.append(row)
    if current or not pieces:
        pieces.append("\n".join([head, *current]))
    return pieces


# --- Images -----------------------------------------------------------------------------------


def image_dimensions(data: bytes) -> tuple[int, int] | None:
    """(width, height) of a PNG, GIF, JPEG or WebP image, read from its header; None otherwise."""
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return int(width), int(height)
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        width, height = struct.unpack("<HH", data[6:10])
        return int(width), int(height)
    if data[:2] == b"\xff\xd8":
        return _jpeg_dimensions(data)
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP" and len(data) >= 30:
        kind = data[12:16]
        if kind == b"VP8 ":
            width, height = struct.unpack("<HH", data[26:30])
            return int(width) & 0x3FFF, int(height) & 0x3FFF
        if kind == b"VP8L" and len(data) >= 25:
            bits = int.from_bytes(data[21:25], "little")
            return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if kind == b"VP8X":
            return int.from_bytes(data[24:27], "little") + 1, int.from_bytes(
                data[27:30], "little"
            ) + 1
    return None


def _jpeg_dimensions(data: bytes) -> tuple[int, int] | None:
    i = 2
    while i + 9 < len(data):
        if data[i] != 0xFF:
            return None
        marker = data[i + 1]
        if marker == 0xFF:  # padding before a marker
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # no length field
            i += 2
            continue
        (segment,) = struct.unpack(">H", data[i + 2 : i + 4])
        if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):  # start of frame
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return int(width), int(height)
        i += 2 + segment
    return None


def image_media_type(path: str | Path) -> str | None:
    return IMAGE_MEDIA_TYPES.get(Path(path).suffix.lower())


def read_image(path: str | Path) -> tuple[str, bytes] | None:
    """`(media type, bytes)` of an image file for a vision model; None if the file is missing,
    not a supported format or larger than `MAX_IMAGE_BYTES`."""
    media_type = image_media_type(path) if str(path) else None
    if media_type is None:
        return None
    try:
        if Path(path).stat().st_size > MAX_IMAGE_BYTES:
            return None
        return media_type, Path(path).read_bytes()
    except OSError:
        return None


def usable_image(path: Path, min_size: int) -> bool:
    """A supported format, at most `MAX_IMAGE_BYTES`, and at least `min_size` pixels a side."""
    if image_media_type(path) is None:
        return False
    try:
        if path.stat().st_size > MAX_IMAGE_BYTES:
            return False
        # All of it: a JPEG's size may come after 100s of KB of EXIF, thumbnail and color profile
        data = path.read_bytes()
    except OSError:
        return False
    return _big_enough(data, min_size)


def _big_enough(data: bytes, min_size: int) -> bool:
    size = image_dimensions(data)
    return size is not None and min(size) >= min_size


def save_media(data: bytes, suffix: str, options: ElementOptions) -> Path | None:
    """Write an image found inside a document to `options.media_dir` (named by its content, so
    the same image is stored once); None if it is unusable or there is no media folder."""
    suffix = suffix.lower()
    if suffix == ".jpe":
        suffix = ".jpg"
    if (
        options.media_dir is None
        or suffix not in IMAGE_MEDIA_TYPES
        or len(data) > MAX_IMAGE_BYTES
        or not _big_enough(data, options.min_image_size)
    ):
        return None
    options.media_dir.mkdir(parents=True, exist_ok=True)
    path = options.media_dir / f"{hashlib.sha256(data).hexdigest()[:24]}{suffix}"
    if not path.exists():
        tmp = path.with_name(f".{path.name}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


# The names `save_media` gives its files (and its temporary ones): a content hash.
_MEDIA_NAME = re.compile(r"\.?[0-9a-f]{24}\.(?:png|jpe?g|gif|webp)(?:\.tmp)?")


def prune_media(media_dir: str | Path, chunks: Iterable[Chunk]) -> int:
    """Delete images in `media_dir` that no chunk refers to any more; returns how many.

    Only files named the way `save_media` names them are touched: `multimodal.media_dir` may
    point at a folder that also holds the user's own files.
    """
    media_dir = Path(media_dir)
    if not media_dir.is_dir():
        return 0
    used = {
        os.path.normcase(os.path.abspath(str(c.metadata[IMAGE_PATH_KEY])))
        for c in chunks
        if c.metadata.get(IMAGE_PATH_KEY)
    }
    removed = 0
    for file in media_dir.iterdir():
        if not _MEDIA_NAME.fullmatch(file.name) or not file.is_file():
            continue
        if os.path.normcase(os.path.abspath(file)) not in used:
            file.unlink(missing_ok=True)
            removed += 1
    return removed


# --- Helpers ----------------------------------------------------------------------------------


def _tail(text: str, limit: int) -> str:
    """The last `limit` characters of `text`, from a word boundary, whitespace collapsed."""
    text = " ".join(re.sub(r"\[(?:Table|Equation|Image) \d+[^\]]*\]", " ", text).split())
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    space = cut.find(" ")
    return cut[space + 1 :] if 0 <= space < 40 else cut


def _last_nonblank(lines: list[str]) -> int | None:
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip():
            return i
    return None


def _strip_emphasis(line: str) -> str:
    return line.strip().strip("*_").replace("**", "").replace("__", "").strip()


def _name_caption(path: Path) -> str:
    """A caption from a file name: "office-floor_plan.png" -> "office floor plan"."""
    return " ".join(re.split(r"[-_\s]+", path.stem)).strip()
