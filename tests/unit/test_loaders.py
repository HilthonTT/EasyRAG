from pathlib import Path

from easyrag.loaders import DirectoryLoader, HTMLLoader
from easyrag.multimodal import ElementOptions


def test_html_loader_separates_table_cells(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text(
        "<html><head><title>T</title></head><body>"
        "<table><tr><td>Alpha</td><td>Beta</td></tr></table><h6>Six</h6></body></html>",
        encoding="utf-8",
    )

    doc = HTMLLoader(page).load()[0]

    assert doc.content.splitlines() == ["Alpha", "Beta", "Six"]
    assert doc.metadata["title"] == "T"


def test_directory_loader_tolerates_non_utf8_file(tmp_path: Path) -> None:
    (tmp_path / "good.txt").write_text("hello", encoding="utf-8")
    (tmp_path / "latin1.txt").write_bytes("caf\xe9".encode("latin-1"))

    docs = DirectoryLoader(tmp_path).load()

    assert sorted(Path(d.metadata["source"]).name for d in docs) == ["good.txt", "latin1.txt"]


def test_html_loader_keeps_body_when_head_is_not_closed(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text("<html><head><title>T</title><body><p>Hello body</p></body></html>")
    doc = HTMLLoader(page).load()[0]
    assert doc.content == "Hello body"
    assert doc.metadata["title"] == "T"


def test_html_loader_ignores_svg_titles(tmp_path: Path) -> None:
    page = tmp_path / "page.html"
    page.write_text(
        "<html><head><title>Page</title></head><body>"
        "<svg><title>menu icon</title><path d='M0'/></svg><p>Hello</p></body></html>",
        encoding="utf-8",
    )
    doc = HTMLLoader(page).load()[0]
    assert doc.metadata["title"] == "Page"
    assert doc.content == "Hello"


def _table_page(tmp_path: Path, html: str) -> list[str]:
    page = tmp_path / "page.html"
    page.write_text(html, encoding="utf-8")
    documents = HTMLLoader(page, elements=ElementOptions(tables=True)).load()
    return [d.content for d in documents]


def test_html_table_elements_allow_omitted_end_tags(tmp_path: Path) -> None:
    text, table = _table_page(
        tmp_path, "<table><tr><th>City<th>Staff<tr><td>Oslo<td>12<tr><td>Rome<td>7</table>After"
    )
    assert text == "[Table 1]\nAfter"
    assert table.splitlines()[1:] == [
        "| City | Staff |",
        "| --- | --- |",
        "| Oslo | 12 |",
        "| Rome | 7 |",
    ]


def test_html_table_elements_leave_out_scripts_styles_and_icon_labels(tmp_path: Path) -> None:
    text, table = _table_page(
        tmp_path,
        "<table><tr><th>A</th><th>B</th></tr>"
        "<tr><td>1<script>var x;</script></td>"
        "<td><svg><title>icon</title></svg>2<style>.a{}</style></td></tr></table><p>After</p>",
    )
    assert table.splitlines()[-1] == "| 1 | 2 |"
    assert text == "[Table 1]\nAfter"


def test_html_table_cut_off_by_the_end_of_the_file_is_kept(tmp_path: Path) -> None:
    _, table = _table_page(tmp_path, "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td>")
    assert table.splitlines()[-1] == "| 1 | 2 |"
