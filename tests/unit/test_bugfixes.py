"""Regression tests for bugs found in review: each test failed before its fix."""

from __future__ import annotations

import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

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


# --- second review ---------------------------------------------------------------------------


def test_parent_child_keeps_text_that_merely_starts_like_the_heading() -> None:
    from easyrag.splitters import RecursiveCharacterSplitter

    splitter = ParentChildSplitter(
        MarkdownSplitter(200, 0, include_headings=False), RecursiveCharacterSplitter(50, 0)
    )
    text = "# Note\n\nNotes are important. Keep them short and sweet always."
    assert splitter.split_text(text)[0].startswith("Notes are important.")


def test_parent_child_markdown_child_ignores_comments_in_a_split_code_fence() -> None:
    lines = "\n".join(f"echo line {i}" for i in range(30))
    text = f"# Setup\n\n```bash\n{lines}\n# install deps now\npip install x\n```\n"
    splitter = ParentChildSplitter(MarkdownSplitter(400, 0), MarkdownSplitter(150, 0))
    chunks = splitter.split_documents([Document(content=text)])
    assert {c.metadata["section"] for c in chunks} == {"Setup"}
    assert any("# install deps now" in c.content for c in chunks)


def test_csv_rows_skip_blank_lines_and_empty_json_loads(tmp_path: Path) -> None:
    from easyrag.loaders import CSVLoader

    (tmp_path / "a.csv").write_text("a,b\n1,2\n\n3,4\n", encoding="utf-8")
    assert [d.metadata["row"] for d in CSVLoader(tmp_path / "a.csv").load()] == [1, 2]
    (tmp_path / "e.json").write_text("  \n", encoding="utf-8")
    assert JSONLoader(tmp_path / "e.json").load() == []


def test_dotenv_handles_bom_and_inline_comments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from easyrag.config import load_dotenv

    for key in ("EZ_TEST_A", "EZ_TEST_B", "EZ_TEST_C"):
        monkeypatch.delenv(key, raising=False)
    env = tmp_path / ".env"
    env.write_text("﻿EZ_TEST_A=8  # more\nEZ_TEST_B='x # y'\nEZ_TEST_C=a#b\n", "utf-8")
    load_dotenv(env)
    assert (os.environ["EZ_TEST_A"], os.environ["EZ_TEST_B"], os.environ["EZ_TEST_C"]) == (
        "8",
        "x # y",
        "a#b",
    )
    for key in ("EZ_TEST_A", "EZ_TEST_B", "EZ_TEST_C"):
        monkeypatch.delenv(key, raising=False)


def test_invalid_yaml_config_is_a_value_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid YAML"):
        Config.from_yaml(bad)


def test_ircot_first_sentence_survives_abbreviations() -> None:
    from easyrag.pipelines.ircot import _first_sentence

    assert _first_sentence("The U.S. leader was George H. W. Bush. Then X.") == (
        "The U.S. leader was George H. W. Bush."
    )
    assert _first_sentence("1. Jaws was directed by Spielberg. Next.") == (
        "1. Jaws was directed by Spielberg."
    )


def test_agent_search_query_ends_at_its_bracket_and_empty_finish_falls_back() -> None:
    assert AgentPipeline._parse_action("Action: search[leader 1990] and then") == (
        "search",
        "leader 1990",
    )
    from easyrag.embeddings.fake import FakeEmbeddings
    from easyrag.retrievers.vector import VectorRetriever
    from easyrag.vectorstores.in_memory import InMemoryVectorStore

    retriever = VectorRetriever(FakeEmbeddings(), InMemoryVectorStore())
    agent = AgentPipeline(retriever, _Reply("Thought: done\nAction: finish[]"))
    agent.index([Document(content="Paris is in France.")])
    assert agent.run("Where is Paris?").answer != ""


def test_ids_with_mixed_metadata_key_types() -> None:
    assert Document("x", {1: "a", "b": 2}).id


def test_filters_strip_values_and_match_list_metadata() -> None:
    from easyrag.filters import parse_filter_args

    assert parse_filter_args(["page = 3"]) == {"page": "3"}
    chunk = Chunk(content="x", document_id="d", metadata={"keywords": ["vacation", "leave"]})
    predicate = compile_filter({"keywords": "vac*"})
    assert predicate is not None and predicate(chunk)


def test_parse_entities_keeps_leading_decimals() -> None:
    from easyrag.enrichers import parse_entities

    assert parse_entities("2.5 GHz processor\n2024. budget\n1. Paris") == [
        "2.5 GHz processor",
        "budget",
        "Paris",
    ]


def test_graph_hops_reach_further_and_ties_are_deterministic() -> None:
    from easyrag.retrievers.graph import GraphRetriever

    chunks = [
        Chunk(content="a", document_id="1", metadata={"entities": ["Nimbus", "Platform"]}),
        Chunk(content="b", document_id="2", metadata={"entities": ["Platform", "Alice"]}),
        Chunk(content="c", document_id="3", metadata={"entities": ["Alice", "Berlin"]}),
        Chunk(content="d", document_id="4", metadata={"entities": ["Zed"]}),
    ]
    found = {}
    for hops in (1, 2):
        graph = GraphRetriever(top_k=10, hops=hops)
        graph.add_chunks(chunks)
        found[hops] = {r.chunk.content for r in graph.retrieve("What is Nimbus?")}
    assert found[1] == {"a", "b"}
    assert found[2] == {"a", "b", "c"}
