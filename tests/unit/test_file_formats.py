"""Loaders for Word, CSV / TSV, JSON / JSON Lines and source code, and folder skipping."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from easyrag.loaders import CodeLoader, CSVLoader, DirectoryLoader, DocxLoader, JSONLoader

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def _write_docx(path: Path, body: str, styles: str | None = None, title: str = "") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("word/document.xml", f"<w:document {W}><w:body>{body}</w:body></w:document>")
        if styles is not None:
            z.writestr("word/styles.xml", f"<w:styles {W}>{styles}</w:styles>")
        if title:
            z.writestr(
                "docProps/core.xml",
                '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/'
                'metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/">'
                f"<dc:title>{title}</dc:title></cp:coreProperties>",
            )
    return path


def _p(text: str, style: str = "", numbered: bool = False) -> str:
    props = f'<w:pStyle w:val="{style}"/>' if style else ""
    props += "<w:numPr/>" if numbered else ""
    ppr = f"<w:pPr>{props}</w:pPr>" if props else ""
    return f"<w:p>{ppr}<w:r><w:t>{text}</w:t></w:r></w:p>"


def test_docx_headings_lists_tables_and_title(tmp_path: Path) -> None:
    styles = (
        '<w:style w:styleId="H1"><w:name w:val="heading 1"/></w:style>'
        '<w:style w:styleId="Sub"><w:name w:val="Heading 2"/></w:style>'
    )
    table = (
        "<w:tbl><w:tr><w:tc>" + _p("Plan") + "</w:tc><w:tc>" + _p("Days") + "</w:tc></w:tr>"
        "<w:tr><w:tc>" + _p("Basic") + "</w:tc><w:tc>" + _p("25") + "</w:tc></w:tr></w:tbl>"
    )
    body = (
        _p("Leave", "H1")
        + _p("You get time off.")
        + _p("Parental", "Sub")
        + _p("Ask HR", numbered=True)
        + table
        + "<w:sdt><w:sdtContent>"
        + _p("Inside a control")
        + "</w:sdtContent></w:sdt>"
    )
    path = _write_docx(tmp_path / "handbook.docx", body, styles, title="Handbook")
    [doc] = DocxLoader(path).load()
    assert doc.content.split("\n\n") == [
        "# Leave",
        "You get time off.",
        "## Parental",
        "- Ask HR",
        "Plan | Days\nBasic | 25",
        "Inside a control",
    ]
    assert doc.metadata == {"source": str(path), "title": "Handbook"}


def test_docx_without_styles_uses_style_ids(tmp_path: Path) -> None:
    path = _write_docx(tmp_path / "a.docx", _p("Intro", "Heading3") + _p("Text"))
    assert DocxLoader(path).load()[0].content == "### Intro\n\nText"


def test_csv_one_document_per_row(tmp_path: Path) -> None:
    path = tmp_path / "people.csv"
    path.write_text("﻿name,team,\nAda,Platform,x\n,,\nBob,,\n", encoding="utf-8")
    docs = CSVLoader(path).load()
    assert [d.content for d in docs] == ["name: Ada\nteam: Platform\ncolumn 3: x", "name: Bob"]
    assert [d.metadata["row"] for d in docs] == [1, 3]


def test_tsv_uses_tabs(tmp_path: Path) -> None:
    path = tmp_path / "t.tsv"
    path.write_text("a\tb\n1, 2\t3\n", encoding="utf-8")
    assert CSVLoader(path).load()[0].content == "a: 1, 2\nb: 3"


def test_json_array_object_and_lines(tmp_path: Path) -> None:
    array = tmp_path / "products.json"
    array.write_text(json.dumps([{"name": "Nimbus", "tags": ["cloud", "fast"]}, {}, 3]))
    docs = JSONLoader(array).load()
    assert [(d.content, d.metadata["record"]) for d in docs] == [
        ("name: Nimbus\ntags: cloud, fast", 1),
        ("3", 3),
    ]

    obj = tmp_path / "config.json"
    obj.write_text(json.dumps({"office": {"city": "Ghent", "rooms": [{"n": 1}]}, "open": True}))
    [doc] = JSONLoader(obj).load()
    assert doc.content == "office.city: Ghent\noffice.rooms[0].n: 1\nopen: true"
    assert "record" not in doc.metadata

    lines = tmp_path / "events.jsonl"
    lines.write_text('{"a": 1}\n\n{"a": 2}\n')
    assert [d.metadata["record"] for d in JSONLoader(lines).load()] == [1, 3]


def test_bad_json_line_names_the_line(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"a": 1}\nnope\n')
    with pytest.raises(ValueError, match="line 2"):
        JSONLoader(path).load()


def test_code_loader_records_language(tmp_path: Path) -> None:
    path = tmp_path / "app.py"
    path.write_text("def f():\n    pass\n")
    [doc] = CodeLoader(path).load()
    assert doc.metadata == {"source": str(path), "language": "python"}


def test_directory_loads_new_types_and_skips_hidden_and_vendored(tmp_path: Path) -> None:
    (tmp_path / "data.csv").write_text("a\n1\n")
    (tmp_path / "main.go").write_text("package main\n")
    for folder in (".rag_index", ".venv/lib", "node_modules/x", "src/__pycache__"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "junk.jsonl").write_text('{"a": 1}\n')
    sources = sorted(Path(d.metadata["source"]).name for d in DirectoryLoader(tmp_path).load())
    assert sources == ["data.csv", "main.go"]


def test_directory_inside_a_hidden_folder_still_loads(tmp_path: Path) -> None:
    root = tmp_path / ".notes"
    root.mkdir()
    (root / "a.md").write_text("hello")
    assert len(DirectoryLoader(root).load()) == 1
