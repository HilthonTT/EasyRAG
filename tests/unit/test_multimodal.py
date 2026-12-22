# ruff: noqa: E501  (HTML and Word XML fixtures)
"""Tables, equations and images as chunks of their own (easyrag.multimodal)."""

from __future__ import annotations

import json
import struct
import sys
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from xml.etree import ElementTree as ET

import pytest

from easyrag.cache import CachedGenerator
from easyrag.cli import main
from easyrag.config import Config
from easyrag.enrichers import ElementDescriber
from easyrag.factory import build_components, build_loader
from easyrag.generators.base import BaseGenerator, ImageInput
from easyrag.loaders import DirectoryLoader, DocxLoader, HTMLLoader, TextLoader
from easyrag.loaders.omml import omml_to_latex
from easyrag.loaders.pdf import PDFLoader
from easyrag.multimodal import (
    DESCRIPTION_KEY,
    IMAGE_PATH_KEY,
    MODALITY_KEY,
    ElementCollector,
    ElementOptions,
    element_pieces,
    extract_markdown,
    image_dimensions,
    prune_media,
    save_media,
    usable_image,
)
from easyrag.pipelines import NaiveRAGPipeline
from easyrag.retrievers import BM25Retriever
from easyrag.schema import Chunk, Document
from easyrag.splitters import ParentChildSplitter, RecursiveCharacterSplitter

ALL = ElementOptions(tables=True, equations=True, images=True)


def _png(width: int = 64, height: int = 48) -> bytes:
    """A real (tiny, red) PNG image."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    raw = b"".join(b"\x00" + b"\xff\x00\x00" * width for _ in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _elements(documents: list[Document], modality: str) -> list[Document]:
    return [d for d in documents if d.metadata.get(MODALITY_KEY) == modality]


MARKDOWN = """# Offices

Our offices and their sizes are listed below.

Table 1: Office locations

| City | Staff |
| ---- | ----- |
| Ghent | 120 |
| Lisbon | 45 |

The attention score is

$$
\\mathrm{softmax}\\left(\\frac{QK^T}{\\sqrt{d_k}}\\right)V
$$

![Floor plan of the Ghent office](plan.png)

```markdown
| not | a table |
| --- | ------- |
$$ not an equation $$
```
"""


def test_markdown_tables_equations_and_images_become_elements(tmp_path: Path) -> None:
    (tmp_path / "plan.png").write_bytes(_png())
    path = tmp_path / "offices.md"
    path.write_text(MARKDOWN, encoding="utf-8")

    text, *elements = TextLoader(path, elements=ALL).load()

    (table,) = _elements(elements, "table")
    (equation,) = _elements(elements, "equation")
    (image,) = _elements(elements, "image")
    assert table.content.startswith("Table 1: Office locations\n| City | Staff |")
    assert "| Lisbon | 45 |" in table.content
    assert "sizes are listed below" in table.metadata["surrounding"]
    assert "\\frac{QK^T}{\\sqrt{d_k}}" in equation.content
    assert image.metadata[IMAGE_PATH_KEY] == str(tmp_path / "plan.png")
    assert image.content == "Image 1: Floor plan of the Ghent office"
    # markers stay in the text; the code block is left alone
    assert "[Table 1: Office locations]" in text.content
    assert "| Ghent |" not in text.content
    assert "[Equation 1]" in text.content
    assert "[Image 1: Floor plan of the Ghent office]" in text.content
    assert "| not | a table |" in text.content and "$$ not an equation $$" in text.content
    assert len({d.id for d in [text, *elements]}) == 4


def test_elements_are_off_by_default(tmp_path: Path) -> None:
    (tmp_path / "plan.png").write_bytes(_png())
    (tmp_path / "offices.md").write_text(MARKDOWN, encoding="utf-8")

    documents = DirectoryLoader(tmp_path).load()

    assert len(documents) == 1  # the image file is not even read
    assert documents[0].content == MARKDOWN


def test_remote_missing_and_tiny_images_stay_in_the_text(tmp_path: Path) -> None:
    (tmp_path / "icon.png").write_bytes(_png(16, 16))
    path = tmp_path / "a.md"
    path.write_text(
        "![remote](https://example.com/a.png) ![gone](missing.png) ![icon](icon.png)",
        encoding="utf-8",
    )

    text, *elements = TextLoader(path, elements=ALL).load()

    assert elements == []
    assert text.content == path.read_text(encoding="utf-8")


def test_long_table_is_split_between_rows_with_its_header() -> None:
    collector = ElementCollector({"source": "t.md"})
    rows = "\n".join(f"| row {i} | {i * 10} |" for i in range(40))
    collector.table(f"| Name | Value |\n| --- | --- |\n{rows}", "Big")
    (document,) = collector.documents

    pieces = element_pieces(document, chunk_size=200)

    assert len(pieces) > 1
    for piece in pieces:
        assert piece.startswith("Table 1: Big\n| Name | Value |\n| --- | --- |\n| row")
        assert len(piece) <= 200
    assert sum(p.count("| row ") for p in pieces) == 40


@pytest.mark.parametrize(
    "splitter",
    [
        RecursiveCharacterSplitter(60, 10),
        ParentChildSplitter(RecursiveCharacterSplitter(200, 0), RecursiveCharacterSplitter(60, 10)),
    ],
)
def test_splitters_never_cut_an_equation(splitter: Any) -> None:
    collector = ElementCollector({"source": "e.md"})
    collector.equation("E = mc^2 + \\frac{1}{2} m v^2 + \\int_0^\\infty f(x) dx + \\sum_i x_i")
    (document,) = collector.documents

    (chunk,) = splitter.split_documents([document])

    assert chunk.content == document.content
    assert chunk.metadata[MODALITY_KEY] == "equation"


HTML = """<html><head><title>Report</title></head><body>
<p>Quarterly results follow.</p>
<table><caption>Revenue by region</caption>
<tr><th>Region</th><th>Q1</th></tr>
<tr><td>EMEA</td><td>1.2 M</td></tr>
</table>
<table><tr><td>layout only</td></tr></table>
<math display="block"><mi>x</mi><semantics><annotation encoding="application/x-tex">x^2 + y^2 = r^2</annotation></semantics></math>
<p>Inline <math><mi>z</mi></math> stays.</p>
<figure><img src="chart.png" alt="chart"><figcaption>Figure 3: Revenue trend</figcaption></figure>
</body></html>"""


def test_html_tables_math_and_figures(tmp_path: Path) -> None:
    (tmp_path / "chart.png").write_bytes(_png())
    path = tmp_path / "report.html"
    path.write_text(HTML, encoding="utf-8")

    text, *elements = HTMLLoader(path, elements=ALL).load()

    (table,) = _elements(elements, "table")
    assert table.content == (
        "Table 1: Revenue by region\n| Region | Q1 |\n| --- | --- |\n| EMEA | 1.2 M |"
    )
    (equation,) = _elements(elements, "equation")
    assert "x^2 + y^2 = r^2" in equation.content
    (image,) = _elements(elements, "image")
    assert image.metadata["caption"] == "Figure 3: Revenue trend"
    assert "layout only" in text.content  # a one-cell table is kept as text
    assert "Inline z stays." in text.content
    assert "EMEA" not in text.content
    assert text.metadata["title"] == "Report"


def test_html_without_elements_is_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "report.html"
    path.write_text(HTML, encoding="utf-8")

    (text,) = HTMLLoader(path).load()

    assert "EMEA" in text.content and "1.2 M" in text.content


_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"'
)

_FRACTION = (
    "<m:f><m:num><m:r><m:t>a</m:t></m:r></m:num><m:den><m:r><m:t>b</m:t></m:r></m:den></m:f>"
)

DOCX_BODY = f"""
<w:p><w:r><w:t>Staff per office.</w:t></w:r></w:p>
<w:p><w:r><w:t>Table 2: Headcount</w:t></w:r></w:p>
<w:tbl>
  <w:tr><w:tc><w:p><w:r><w:t>City</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>Staff</w:t></w:r></w:p></w:tc></w:tr>
  <w:tr><w:tc><w:p><w:r><w:t>Ghent</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>120</w:t></w:r></w:p></w:tc></w:tr>
</w:tbl>
<w:p><m:oMathPara><m:oMath>{_FRACTION}</m:oMath></m:oMathPara></w:p>
<w:p><w:r><w:t>Inline </w:t></w:r><m:oMath><m:sSup><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:oMath></w:p>
<w:p><w:r><w:drawing><wp:inline><wp:docPr id="1" name="Picture 1" descr="Org chart"/>
  <a:graphic><a:graphicData><a:blip r:embed="rId5"/></a:graphicData></a:graphic>
</wp:inline></w:drawing></w:r></w:p>
<w:p><w:pPr><w:pStyle w:val="Caption"/></w:pPr><w:r><w:t>Figure 1: Teams and leads</w:t></w:r></w:p>
"""


def _write_docx(path: Path) -> Path:
    rels = (
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId5" Type="image" Target="media/image1.png"/>'
        '<Relationship Id="rId9" Type="hyperlink" Target="https://x" TargetMode="External"/>'
        "</Relationships>"
    )
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "word/document.xml", f"<w:document {_NS}><w:body>{DOCX_BODY}</w:body></w:document>"
        )
        z.writestr("word/_rels/document.xml.rels", rels)
        z.writestr("word/media/image1.png", _png())
    return path


def test_docx_tables_equations_and_pictures(tmp_path: Path) -> None:
    path = _write_docx(tmp_path / "org.docx")
    media = tmp_path / "media"

    text, *elements = DocxLoader(path, elements=ElementOptions(True, True, True, media)).load()

    (table,) = _elements(elements, "table")
    assert table.content.startswith("Table 2: Headcount\n| City | Staff |")
    (equation,) = _elements(elements, "equation")
    assert "\\frac{a}{b}" in equation.content
    (image,) = _elements(elements, "image")
    assert image.metadata["caption"] == "Figure 1: Teams and leads"
    saved = Path(image.metadata[IMAGE_PATH_KEY])
    assert saved.parent == media and saved.read_bytes() == _png()
    assert "Inline ${x}^{2}$" in text.content
    assert "Ghent" not in text.content


def test_docx_without_elements_is_unchanged(tmp_path: Path) -> None:
    (text,) = DocxLoader(_write_docx(tmp_path / "org.docx")).load()

    assert "Ghent | 120" in text.content
    assert not (tmp_path / "media").exists()


def test_omml_to_latex() -> None:
    xml = (
        '<m:oMath xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        '<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr>'
        "<m:sub><m:r><m:t>i=1</m:t></m:r></m:sub><m:sup><m:r><m:t>n</m:t></m:r></m:sup>"
        "<m:e><m:sSub><m:e><m:r><m:t>x</m:t></m:r></m:e><m:sub><m:r><m:t>i</m:t></m:r></m:sub></m:sSub></m:e>"
        "</m:nary><m:r><m:t>≤</m:t></m:r>"
        "<m:rad><m:radPr/><m:deg/><m:e><m:r><m:t>α</m:t></m:r></m:e></m:rad>"
        "<m:d><m:e><m:r><m:t>y</m:t></m:r></m:e></m:d>"
        "</m:oMath>"
    )

    latex = omml_to_latex(ET.fromstring(xml))

    assert latex == r"\sum_{i=1}^{n} {x}_{i}\leq \sqrt{\alpha }\left( y \right)"


def test_image_dimensions() -> None:
    assert image_dimensions(_png(64, 48)) == (64, 48)
    assert image_dimensions(b"GIF89a" + struct.pack("<HH", 10, 20)) == (10, 20)
    jpeg = b"\xff\xd8" + b"\xff\xe0" + struct.pack(">H", 4) + b"\x00\x00"
    jpeg += b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 30, 40) + b"\x00" * 6
    assert image_dimensions(jpeg) == (40, 30)
    assert image_dimensions(b"not an image") is None


def test_media_is_stored_once_and_pruned(tmp_path: Path) -> None:
    options = ElementOptions(images=True, media_dir=tmp_path / "media")
    first = save_media(_png(), ".png", options)
    assert first is not None and save_media(_png(), ".PNG", options) == first
    assert save_media(_png(8, 8), ".png", options) is None  # an icon
    assert save_media(_png(), ".emf", options) is None  # not a format vision APIs take
    other = save_media(_png(80, 80), ".png", options)
    assert other is not None

    kept = Chunk("x", "d", {IMAGE_PATH_KEY: str(first)})
    assert prune_media(tmp_path / "media", [kept]) == 1
    assert first.exists() and not other.exists()


class _Recorder(BaseGenerator):
    def __init__(self, vision: bool = True) -> None:
        self.prompts: list[str] = []
        self.images: list[Sequence[ImageInput]] = []
        self.vision = vision

    def generate(self, prompt: str, system: str | None = None) -> str:
        self._record()
        self.prompts.append(prompt)
        return "Headcount per office: Ghent has the most staff."

    @property
    def supports_images(self) -> bool:
        return self.vision

    def generate_with_images(
        self, prompt: str, images: Sequence[ImageInput], system: str | None = None
    ) -> str:
        self._record()
        self.prompts.append(prompt)
        self.images.append(images)
        return "An org chart of four teams."


def test_describer_adds_descriptions_after_the_label(tmp_path: Path) -> None:
    image_path = tmp_path / "chart.png"
    image_path.write_bytes(_png())
    collector = ElementCollector({"source": "docs/org.md"})
    collector.table("| City | Staff |\n| --- | --- |\n| Ghent | 120 |", "Headcount", "Our offices.")
    collector.image(image_path, "Org chart")
    chunks = RecursiveCharacterSplitter(500, 0).split_documents(
        [Document("Plain text.", {"source": "docs/org.md"}), *collector.documents]
    )
    generator = _Recorder()

    text, table, image = ElementDescriber(generator, workers=1).enrich(chunks, {})

    assert text == chunks[0]
    assert table.content == (
        "Table 1: Headcount\nHeadcount per office: Ghent has the most staff.\n\n"
        "| City | Staff |\n| --- | --- |\n| Ghent | 120 |"
    )
    assert table.id == chunks[1].id
    assert "<context>\nOur offices.\n</context>" in generator.prompts[0]
    assert "org.md" in generator.prompts[0]
    assert image.content == "Image 1: Org chart\nAn org chart of four teams."
    assert image.metadata[DESCRIPTION_KEY] == "An org chart of four teams."
    assert generator.images == [[("image/png", _png())]]
    assert 'captioned "Org chart"' in generator.prompts[1]


def test_described_table_is_found_by_its_description(tmp_path: Path) -> None:
    collector = ElementCollector({"source": "org.md"})
    collector.table("| City | Staff |\n| --- | --- |\n| Ghent | 120 |")
    pipeline = NaiveRAGPipeline(
        retriever=BM25Retriever(),
        generator=_Recorder(),
        enrichers=[ElementDescriber(_Recorder(), workers=1)],
        top_k=1,
    )
    pipeline.index(
        [Document("Unrelated text about lunch.", {"source": "a.md"}), *collector.documents]
    )

    (result,) = pipeline.retrieve("which office has the most staff")

    assert result.chunk.metadata[MODALITY_KEY] == "table"


def test_cached_generator_keys_on_the_image(tmp_path: Path) -> None:
    inner = _Recorder()
    cached = CachedGenerator(inner, tmp_path / "llm.sqlite")
    assert cached.supports_images

    cached.generate_with_images("describe", [("image/png", _png())])
    cached.generate_with_images("describe", [("image/png", _png())])
    cached.generate_with_images("describe", [("image/png", _png(80, 80))])

    assert len(inner.images) == 2


def test_describe_needs_an_llm_and_images_a_vision_model(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    config.multimodal.describe = True
    with pytest.raises(ValueError, match="multimodal.describe: true needs an LLM"):
        build_components(config)

    import easyrag.factory as factory

    monkeypatch.setattr(factory, "build_generator", lambda cfg, section="": _Recorder(False))
    config.generator.provider = "openai"
    build_components(config)  # tables and equations only: any LLM will do
    config.multimodal.images = True
    with pytest.raises(ValueError, match="needs a vision model"):
        build_components(config)
    config.vision.provider = "ollama"
    monkeypatch.setattr(factory, "build_generator", lambda cfg, section="": _Recorder(True))
    assert build_components(config)["enrichers"][0].vision.supports_images


def test_anthropic_and_openai_send_images(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    calls: list[dict[str, Any]] = []

    class _Response:
        usage = types.SimpleNamespace(
            input_tokens=1, output_tokens=1, prompt_tokens=1, completion_tokens=1
        )
        stop_reason = "end_turn"
        content = [types.SimpleNamespace(type="text", text="ok")]
        choices = [types.SimpleNamespace(message=types.SimpleNamespace(content="ok"))]

    def create(**kwargs: Any) -> _Response:
        calls.append(kwargs)
        return _Response()

    client = types.SimpleNamespace(
        beta=types.SimpleNamespace(messages=types.SimpleNamespace(create=create)),
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
    )
    module = types.SimpleNamespace(Anthropic=lambda **_: client, OpenAI=lambda **_: client)
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setitem(sys.modules, "openai", module)
    from easyrag.generators.anthropic import AnthropicGenerator
    from easyrag.generators.openai import OpenAIGenerator

    AnthropicGenerator().generate_with_images("what is it?", [("image/png", b"\x01")])
    OpenAIGenerator().generate_with_images("what is it?", [("image/png", b"\x01")])

    anthropic_content = calls[0]["messages"][0]["content"]
    assert anthropic_content[0]["source"] == {
        "type": "base64",
        "media_type": "image/png",
        "data": "AQ==",
    }
    assert anthropic_content[1] == {"type": "text", "text": "what is it?"}
    openai_content = calls[1]["messages"][0]["content"]
    assert openai_content[1]["image_url"]["url"] == "data:image/png;base64,AQ=="


def test_cli_indexes_elements_and_image_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "plan.png").write_bytes(_png())
    (docs / "offices.md").write_text(MARKDOWN, encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        "multimodal:\n  tables: true\n  equations: true\n  images: true\n", encoding="utf-8"
    )
    index_dir = tmp_path / "index"

    main(["--config", str(config), "--index-dir", str(index_dir), "index", str(docs)])
    main(["--config", str(config), "--index-dir", str(index_dir), "ask", "Lisbon staff"])

    chunks = [
        json.loads(line) for line in (index_dir / "chunks.jsonl").read_text("utf-8").splitlines()
    ]
    modalities = sorted(c["metadata"].get(MODALITY_KEY, "text") for c in chunks)
    # the linked image and the image file are the same file, but two elements
    assert modalities == ["equation", "image", "image", "table", "text"]
    assert "offices.md (table)" in capsys.readouterr().out


def test_build_loader_uses_the_index_dir_for_media(tmp_path: Path) -> None:
    config = Config()
    config.multimodal.images = True
    config.pipeline.index_dir = str(tmp_path / "idx")

    loader = build_loader(config, tmp_path)

    assert loader.elements is not None
    assert loader.elements.media_dir == tmp_path / "idx" / "media"


def test_bad_parser_is_rejected() -> None:
    config = Config()
    config.multimodal.parser = "magic"
    with pytest.raises(ValueError, match="multimodal.parser"):
        config.validate()


def test_documents_from_docling(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The Docling adapter, against a stand-in for docling_core's document model."""
    import sys
    import types
    from enum import Enum

    class DocItemLabel(str, Enum):  # noqa: UP042 (as in docling_core, not a StrEnum)
        TEXT = "text"
        FORMULA = "formula"
        CAPTION = "caption"

    class _Item:
        def __init__(self, page: int, ref: str = "") -> None:
            self.prov = [types.SimpleNamespace(page_no=page)]
            self.self_ref = ref

    class TextItem(_Item):
        def __init__(
            self, text: str, page: int, label: DocItemLabel = DocItemLabel.TEXT, ref: str = ""
        ) -> None:
            super().__init__(page, ref)
            self.text, self.label = text, label

    class TitleItem(TextItem):
        pass

    class SectionHeaderItem(TextItem):
        level = 1

    class _Captioned(_Item):
        def __init__(self, page: int, caption: str) -> None:
            super().__init__(page)
            self.caption = caption
            self.captions = [types.SimpleNamespace(cref="#/texts/cap")] if caption else []

        def caption_text(self, doc: Any) -> str:
            return self.caption

    class TableItem(_Captioned):
        def export_to_markdown(self, doc: Any = None) -> str:
            return f"{self.caption}\n\n| A | B |\n|---|---|\n| 1 | 2 |"

    class _Image:
        def save(self, buffer: Any, format: str) -> None:
            buffer.write(_png())

    class PictureItem(_Captioned):
        def get_image(self, doc: Any) -> _Image:
            return _Image()

    module = types.ModuleType("docling_core.types.doc")
    for cls in (DocItemLabel, TextItem, TitleItem, SectionHeaderItem, TableItem, PictureItem):
        setattr(module, cls.__name__, cls)
    monkeypatch.setitem(sys.modules, "docling_core.types.doc", module)
    from easyrag.loaders.docling import documents_from_docling

    table = TableItem(1, "Table 1: Results")
    picture = PictureItem(2, "")
    items = [
        TitleItem("Report", 1),
        TextItem("Results follow.", 1),
        table,
        TextItem("Table 1: Results", 1, DocItemLabel.CAPTION, ref="#/texts/cap"),
        TextItem("E = mc^2", 2, DocItemLabel.FORMULA),
        picture,
        TextItem("A stray caption", 2, DocItemLabel.CAPTION, ref="#/texts/other"),
    ]
    doc = types.SimpleNamespace(
        iterate_items=lambda: [(item, 0) for item in items], tables=[table], pictures=[picture]
    )
    options = ElementOptions(True, True, True, tmp_path / "media")

    page1, page2, table_doc, equation_doc, image_doc = documents_from_docling(
        doc, Path("r.pdf"), options
    )

    assert page1.content == "# Report\n\nResults follow.\n\n[Table 1: Results]"
    assert page2.content == "[Equation 1]\n\n[Image 1]\n\nA stray caption"
    assert page2.metadata == {"source": "r.pdf", "page": 2}
    assert table_doc.content == "Table 1: Results\n| A | B |\n|---|---|\n| 1 | 2 |"
    assert equation_doc.content == "Equation 1\n$$\nE = mc^2\n$$"
    assert image_doc.content == "Image 1" and image_doc.metadata["page"] == 2
    assert Path(image_doc.metadata[IMAGE_PATH_KEY]).read_bytes() == _png()


def test_an_edited_image_file_is_a_new_element(tmp_path: Path) -> None:
    path = tmp_path / "chart.png"
    path.write_bytes(_png())
    (before,) = DirectoryLoader(tmp_path, elements=ALL).load()
    path.write_bytes(_png(80, 80))
    (after,) = DirectoryLoader(tmp_path, elements=ALL).load()

    assert before.content == after.content
    assert before.id != after.id


def _image_pipeline(tmp_path: Path, generator: BaseGenerator, answer_images: int) -> Any:
    image_path = tmp_path / "org.png"
    image_path.write_bytes(_png())
    collector = ElementCollector({"source": "org.md"})
    collector.image(image_path, "Org chart of the four teams")
    pipeline = NaiveRAGPipeline(
        retriever=BM25Retriever(), generator=generator, top_k=2, answer_images=answer_images
    )
    pipeline.index([Document("The teams report to the CTO.", {"source": "org.md"})])
    pipeline.index(collector.documents)
    return pipeline


def test_retrieved_images_are_shown_to_the_generator(tmp_path: Path) -> None:
    generator = _Recorder()
    pipeline = _image_pipeline(tmp_path, generator, answer_images=2)

    response = pipeline.run("org chart of the teams")

    numbers = [i for i, r in enumerate(response.contexts, 1) if r.chunk.metadata.get(MODALITY_KEY)]
    assert generator.images == [[("image/png", _png())]]
    assert generator.prompts[0].startswith(f"The attached image is passage [{numbers[0]}]")
    assert response.answer == "An org chart of four teams."


@pytest.mark.parametrize(("answer_images", "vision"), [(0, True), (2, False)])
def test_images_stay_text_when_off_or_the_model_cannot_see(
    tmp_path: Path, answer_images: int, vision: bool
) -> None:
    generator = _Recorder(vision)
    pipeline = _image_pipeline(tmp_path, generator, answer_images)

    pipeline.run("org chart of the teams")

    assert generator.images == []
    assert "Image 1: Org chart" in generator.prompts[0]


def test_answer_images_are_capped_and_missing_files_skipped(tmp_path: Path) -> None:
    collector = ElementCollector({"source": "a.md"})
    for name in ("one", "two", "three"):
        (tmp_path / f"{name}.png").write_bytes(_png())
        collector.image(tmp_path / f"{name}.png", f"chart {name}")
    collector.image(tmp_path / "gone.png", "chart gone")  # never written
    pipeline = NaiveRAGPipeline(
        retriever=BM25Retriever(), generator=_Recorder(), top_k=4, answer_images=2
    )
    pipeline.index(collector.documents)
    contexts = pipeline.retrieve("chart")

    images, numbers = pipeline.images_for(contexts)

    assert len(images) == 2
    assert all(Path(str(contexts[n - 1].chunk.metadata[IMAGE_PATH_KEY])).exists() for n in numbers)


def test_streamed_answer_with_images_is_cached_by_image(tmp_path: Path) -> None:
    inner = _Recorder()
    cached = CachedGenerator(inner, tmp_path / "llm.sqlite")

    first = "".join(cached.stream_with_images("describe", [("image/png", _png())]))
    again = cached.generate_with_images("describe", [("image/png", _png())])
    "".join(cached.stream_with_images("describe", [("image/png", _png(80, 80))]))

    assert first == again == "An org chart of four teams."
    assert len(inner.images) == 2


def test_answer_images_comes_from_config(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Config()
    config.multimodal.answer_images = 3
    assert build_components(config)["answer_images"] == 3
    config.multimodal.answer_images = -1
    with pytest.raises(ValueError):
        config.validate()


def test_providers_stream_images(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import types

    calls: list[dict[str, Any]] = []

    class _Stream:
        text_stream = iter(["o", "k"])

        def __enter__(self) -> _Stream:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def get_final_message(self) -> Any:
            return types.SimpleNamespace(
                usage=types.SimpleNamespace(input_tokens=1, output_tokens=1),
                stop_reason="end_turn",
            )

    def stream(**kwargs: Any) -> _Stream:
        calls.append(kwargs)
        return _Stream()

    def create(**kwargs: Any) -> list[Any]:
        calls.append(kwargs)
        delta = types.SimpleNamespace(delta=types.SimpleNamespace(content="ok"))
        return [types.SimpleNamespace(choices=[delta], usage=None)]

    client = types.SimpleNamespace(
        beta=types.SimpleNamespace(messages=types.SimpleNamespace(stream=stream)),
        chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)),
    )
    module = types.SimpleNamespace(Anthropic=lambda **_: client, OpenAI=lambda **_: client)
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setitem(sys.modules, "openai", module)
    from easyrag.generators.anthropic import AnthropicGenerator
    from easyrag.generators.openai import OpenAIGenerator

    image = [("image/png", b"\x01")]
    assert "".join(AnthropicGenerator().stream_with_images("what?", image)) == "ok"
    assert "".join(OpenAIGenerator().stream_with_images("what?", image)) == "ok"

    assert calls[0]["messages"][0]["content"][0]["source"]["data"] == "AQ=="
    assert calls[1]["messages"][0]["content"][1]["image_url"]["url"].endswith("AQ==")


def test_prune_media_keeps_files_it_did_not_write(tmp_path: Path) -> None:
    unused = tmp_path / f"{'a' * 24}.png"
    interrupted = tmp_path / f".{'b' * 24}.png.tmp"
    own = [tmp_path / "holiday.png", tmp_path / "notes.txt"]
    for path in (unused, interrupted, *own):
        path.write_bytes(b"x")

    assert prune_media(tmp_path, []) == 2
    assert sorted(tmp_path.iterdir()) == sorted(own)


def test_jpeg_with_a_long_header_is_usable(tmp_path: Path) -> None:
    profile = b"\xff\xe2" + struct.pack(">H", 60000) + b"\x00" * 59998
    jpeg = b"\xff\xd8" + profile * 2 + b"\xff"  # and a padding byte before the next marker
    jpeg += b"\xff\xc0" + struct.pack(">HBHH", 11, 8, 600, 800) + b"\x00" * 6
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(jpeg)

    assert image_dimensions(jpeg) == (800, 600)
    assert usable_image(photo, 32)


@pytest.mark.parametrize(
    "code",
    [
        "- item\n\n  ```\n{table}\n  ```",  # indented, in a list
        "```\n~~~\n{table}\n```",  # another fence inside
        "````\n```\n{table}\n```\n````",
        "```\n{table}",  # never closed
    ],
)
def test_tables_in_code_blocks_are_left_alone(code: str) -> None:
    collector = ElementCollector({})
    text = code.format(table="| a | b |\n|---|---|\n| 1 | 2 |")
    assert extract_markdown(text, collector, ALL) == text
    assert collector.documents == []


def test_tables_around_code_blocks_are_extracted() -> None:
    table = "| a | b |\n|---|---|\n| 1 | 2 |"
    collector = ElementCollector({})
    text = f"{table}\n\n```sh\nls | wc\n```\n\n{table}\n"
    assert extract_markdown(text, collector, ALL) == (
        "[Table 1]\n\n```sh\nls | wc\n```\n\n[Table 2]\n"
    )


def test_pdf_keeps_its_text_when_an_image_cannot_be_decoded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Page:
        def extract_text(self) -> str:
            return "Page text"

        @property
        def images(self) -> list[Any]:
            raise KeyError("/ColorSpace")

    class Reader:
        def __init__(self, path: str) -> None:
            self.pages = [Page()]

    monkeypatch.setitem(sys.modules, "pypdf", SimpleNamespace(PdfReader=Reader))
    options = ElementOptions(images=True, media_dir=tmp_path / "media")
    with pytest.warns(UserWarning, match="images skipped"):
        documents = PDFLoader(tmp_path / "x.pdf", options).load()
    assert [d.content for d in documents] == ["Page text"]
