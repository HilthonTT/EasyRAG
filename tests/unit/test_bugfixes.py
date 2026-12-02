"""Regression tests for bugs found in review: each test failed before its fix."""

from __future__ import annotations

import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from easyrag.config import Config
from easyrag.evaluation.citations import parse_markers
from easyrag.evaluation.judge import LLMJudge
from easyrag.filters import compile_filter
from easyrag.generators.base import BaseGenerator, map_in_context, track_usage
from easyrag.loaders import DocxLoader, HTMLLoader, JSONLoader, TextLoader
from easyrag.pipelines.agent import AgentPipeline
from easyrag.schema import Chunk, Document
from easyrag.splitters import MarkdownSplitter, ParentChildSplitter
from easyrag.splitters.markdown import sections

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
MC = 'xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'


class _Reply(BaseGenerator):
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, prompt: str, system: str | None = None) -> str:
        self._record(1, 1)
        return self.reply


def test_judge_parses_json_followed_by_more_braces() -> None:
    judge = LLMJudge(_Reply('{"score": 1, "reason": "ok"}\nNote: the answer uses {braces}.'))
    assert judge.faithfulness("a", "c") == (1.0, "ok")


def test_judge_skips_objects_without_a_score() -> None:
    judge = LLMJudge(_Reply('Context {"x": 2} then {"score": 0.5, "reason": "half"}'))
    assert judge.faithfulness("a", "c") == (0.5, "half")


def test_citation_markers_ignore_code_indexing() -> None:
    assert parse_markers("Use arr[0] and x[1], as said [2][3].") == [2, 3]


def test_usage_from_worker_threads_counts_in_the_callers_scope() -> None:
    generator = _Reply("x")
    with track_usage() as usage:
        generator.generate("direct")
        with ThreadPoolExecutor(max_workers=2) as pool:
            map_in_context(pool, generator.generate, ["a", "b", "c"])
    assert usage.calls == 4


def test_heading_ending_in_hash_keeps_it() -> None:
    assert [path for path, _ in sections("# Learn C#\ntext\n## Closed ##\nmore")] == [
        ["Learn C#"],
        ["Learn C#", "Closed"],
    ]


def test_utf8_bom_does_not_hide_the_first_heading(tmp_path: Path) -> None:
    path = tmp_path / "bom.md"
    path.write_bytes("# Intro\nhello\n".encode("utf-8-sig"))
    [doc] = TextLoader(path).load()
    assert doc.content.startswith("# Intro")
    assert sections(doc.content)[0][0] == ["Intro"]


def test_html_keeps_trailing_text_with_a_bare_ampersand(tmp_path: Path) -> None:
    path = tmp_path / "page.html"
    path.write_text("<p>hello</p>Copyright AT&T", encoding="utf-8")
    assert HTMLLoader(path).load()[0].content.endswith("Copyright AT&T")


def test_jsonl_value_may_contain_unicode_line_separators(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": "linesep"}\n{"a": "next\x85line"}\n', encoding="utf-8")
    assert len(JSONLoader(path).load()) == 2


def test_parent_child_children_respect_child_size_with_heading() -> None:
    splitter = ParentChildSplitter(MarkdownSplitter(400, 0), MarkdownSplitter(100, 0))
    text = "# Chapter one\n## A rather long section title\n" + " ".join(["word"] * 120)
    chunks = splitter.split_documents([Document(content=text)])
    assert chunks
    assert all(len(c.content) <= 100 for c in chunks)
    assert all(c.content.startswith("Chapter one > A rather long section title") for c in chunks)


def _docx(path: Path, body: str) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "word/document.xml", f"<w:document {W} {MC}><w:body>{body}</w:body></w:document>"
        )
    return path


def _cell(inner: str) -> str:
    return f"<w:tc>{inner}</w:tc>"


def _para(text: str) -> str:
    return f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>"


def test_docx_nested_table_is_read_once(tmp_path: Path) -> None:
    inner = f"<w:tbl><w:tr>{_cell(_para('INNER'))}</w:tr></w:tbl>"
    body = f"<w:tbl><w:tr>{_cell(_para('outer') + inner)}{_cell(_para('B'))}</w:tr></w:tbl>"
    [doc] = DocxLoader(_docx(tmp_path / "t.docx", body)).load()
    assert doc.content == "outer INNER | B"


def test_docx_text_box_is_read_once(tmp_path: Path) -> None:
    box = (
        "<mc:AlternateContent><mc:Choice><w:t>BOX</w:t></mc:Choice>"
        "<mc:Fallback><w:t>BOX</w:t></mc:Fallback></mc:AlternateContent>"
    )
    body = f"<w:p><w:r><w:t>Para </w:t></w:r><w:r>{box}</w:r></w:p>"
    [doc] = DocxLoader(_docx(tmp_path / "b.docx", body)).load()
    assert doc.content == "Para BOX"


def test_agent_finish_answer_ends_at_its_bracket() -> None:
    parse = AgentPipeline._parse_action
    assert parse("Action: finish[Paris [1]]\nThought: I am finished.") == ("finish", "Paris [1]")
    assert parse("Action: finish[Paris [1]\nThought: done") == ("finish", "Paris [1]")
    assert parse("Action: search[capital of France]") == ("search", "capital of France")


def test_literal_source_filter_matches_windows_paths() -> None:
    predicate = compile_filter({"source": "docs/a.md"})
    assert predicate is not None
    assert predicate(Chunk(content="x", document_id="d", metadata={"source": "docs\\a.md"}))


def test_fractional_breakpoint_percentile_is_accepted() -> None:
    config = Config.from_dict({"splitter": {"breakpoint_percentile": 92.5}})
    assert config.splitter.breakpoint_percentile == 92.5
