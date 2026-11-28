"""Chunking: sizes in tokens, code, Markdown sections, semantic and parent-child splitting."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from easyrag.config import Config
from easyrag.embeddings.fake import FakeEmbeddings
from easyrag.factory import build_pipeline, build_splitter
from easyrag.loaders import DocxLoader
from easyrag.retrievers import BM25Retriever, ParentDocumentRetriever
from easyrag.schema import Document
from easyrag.splitters import (
    CharacterSplitter,
    MarkdownSplitter,
    ParentChildSplitter,
    RecursiveCharacterSplitter,
    SemanticSplitter,
)
from easyrag.splitters.markdown import sections
from easyrag.splitters.parent import PARENT_CONTENT, PARENT_ID

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'


def test_docx_sections_feed_the_markdown_splitter(tmp_path: Path) -> None:
    path = tmp_path / "a.docx"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr(
            "word/document.xml",
            f"<w:document {W}><w:body>"
            '<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Benefits</w:t></w:r></w:p>'
            "<w:p><w:r><w:t>Free lunch.</w:t></w:r></w:p>"
            "</w:body></w:document>",
        )
    [chunk] = MarkdownSplitter(200, 0).split_documents(DocxLoader(path).load())
    assert chunk.metadata["section"] == "Benefits"
    assert chunk.content == "Benefits\n\nFree lunch."


# --- chunk size in tokens ------------------------------------------------------------------


def _words(text: str) -> int:
    return len(text.split())


def test_recursive_splitter_measures_with_length_function() -> None:
    text = " ".join(f"w{i}" for i in range(30))
    chunks = RecursiveCharacterSplitter(10, 0, length_function=_words).split_text(text)
    assert [_words(c) for c in chunks] == [10, 10, 10]


def test_character_splitter_refuses_tokens() -> None:
    with pytest.raises(ValueError, match="counts characters"):
        CharacterSplitter(10, 0, length_function=_words)


def test_tiktoken_length() -> None:
    pytest.importorskip("tiktoken")
    config = Config()
    config.splitter.length = "tokens"
    config.splitter.chunk_size, config.splitter.chunk_overlap = 8, 0
    splitter = build_splitter(config.splitter)
    chunks = splitter.split_text("The quick brown fox jumps over the lazy dog. " * 4)
    assert len(chunks) > 1
    assert all(splitter.length(c) <= 8 for c in chunks)


def test_unknown_length_unit() -> None:
    config = Config()
    config.splitter.length = "words"
    with pytest.raises(ValueError, match="splitter.length"):
        build_splitter(config.splitter)


# --- code ----------------------------------------------------------------------------------

CODE = """import os


class Store:
    def get(self):
        return 1

    def put(self):
        return 2


def main():
    pass
"""


def test_code_splits_at_definitions_and_keeps_indentation() -> None:
    doc = Document(CODE, {"language": "python"})
    pieces = [c.content for c in RecursiveCharacterSplitter(60, 0).split_documents([doc])]
    assert pieces == [
        "import os",
        "class Store:\n    def get(self):\n        return 1",
        "    def put(self):\n        return 2",
        "def main():\n    pass",
    ]


def test_custom_separators_win_over_language() -> None:
    doc = Document("a|b", {"language": "python"})
    assert [c.content for c in RecursiveCharacterSplitter(1, 0, ["|"]).split_documents([doc])] == [
        "a|",
        "b",
    ]


# --- markdown ------------------------------------------------------------------------------

MARKDOWN = """Preamble line.

# Leave

All staff get leave.

## Parental leave ##

You get 16 weeks.

```bash
# not a heading
```

# Travel

Book trains.
"""


def test_sections_track_heading_paths_and_ignore_code_fences() -> None:
    assert sections(MARKDOWN) == [
        ([], "Preamble line."),
        (["Leave"], "All staff get leave."),
        (["Leave", "Parental leave"], "You get 16 weeks.\n\n```bash\n# not a heading\n```"),
        (["Travel"], "Book trains."),
    ]


def test_markdown_chunks_carry_section_and_heading_line() -> None:
    chunks = MarkdownSplitter(500, 0).split_documents([Document(MARKDOWN, {"source": "h.md"})])
    assert [c.metadata.get("section") for c in chunks] == [
        None,
        "Leave",
        "Leave > Parental leave",
        "Travel",
    ]
    assert chunks[2].content.startswith("Leave > Parental leave\n\nYou get 16 weeks.")
    assert all(c.metadata["source"] == "h.md" for c in chunks)


def test_markdown_without_heading_lines_in_text() -> None:
    chunks = MarkdownSplitter(500, 0, include_headings=False).split_text(MARKDOWN)
    assert chunks[1] == "All staff get leave."


def test_markdown_chunk_size_includes_heading_line() -> None:
    text = "# A fairly long heading\n\n" + " ".join(["word"] * 60)
    chunks = MarkdownSplitter(80, 0).split_text(text)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    assert all(c.startswith("A fairly long heading\n\n") for c in chunks)


def test_markdown_leaves_code_comments_alone() -> None:
    doc = Document("# comment\nx = 1\n", {"language": "python"})
    [chunk] = MarkdownSplitter(500, 0).split_documents([doc])
    assert "section" not in chunk.metadata
    assert chunk.content == "# comment\nx = 1"


# --- semantic ------------------------------------------------------------------------------


def test_semantic_splitter_breaks_where_the_topic_changes() -> None:
    text = (
        "Cats purr softly. Cats sleep often. Cats chase mice. "
        "Rockets launch loudly. Rockets burn fuel. Rockets reach orbit."
    )
    splitter = SemanticSplitter(FakeEmbeddings(), 500, breakpoint_percentile=80, window=0)
    assert splitter.split_text(text) == [
        "Cats purr softly. Cats sleep often. Cats chase mice.",
        "Rockets launch loudly. Rockets burn fuel. Rockets reach orbit.",
    ]


def test_semantic_splitter_respects_chunk_size_and_long_sentences() -> None:
    long = "x" * 50
    splitter = SemanticSplitter(FakeEmbeddings(), 30, breakpoint_percentile=100)
    chunks = splitter.split_text(f"One two. Three four. {long}. Five nine.")
    assert all(len(c) <= 30 for c in chunks)
    assert "".join(chunks).count("x") == 50


def test_semantic_from_config_uses_pipeline_embeddings() -> None:
    config = Config()
    config.splitter.method = "semantic"
    pipeline = build_pipeline(config)
    assert isinstance(pipeline.splitter, SemanticSplitter)
    assert pipeline.index([Document("A b. C d. E f.")]) >= 1


# --- parent / child ------------------------------------------------------------------------


def _family() -> ParentChildSplitter:
    return ParentChildSplitter(RecursiveCharacterSplitter(60, 0), RecursiveCharacterSplitter(20, 0))


def test_children_point_at_their_parent() -> None:
    text = "Alpha beta gamma. Delta epsilon zeta.\n\nEta theta iota. Kappa lambda mu."
    chunks = _family().split_documents([Document(text, {"source": "g.txt"})])
    assert len({c.metadata[PARENT_ID] for c in chunks}) == 2
    assert all(c.content in c.metadata[PARENT_CONTENT] for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_parent_must_be_larger() -> None:
    with pytest.raises(ValueError, match="larger"):
        ParentChildSplitter(RecursiveCharacterSplitter(20, 0), RecursiveCharacterSplitter(20, 0))


def test_markdown_children_repeat_the_section_line() -> None:
    splitter = ParentChildSplitter(MarkdownSplitter(400, 0), MarkdownSplitter(40, 0))
    text = "# Leave\n\n" + "Leave is generous here. " * 5
    chunks = splitter.split_documents([Document(text)])
    assert len(chunks) > 1
    assert all(c.content.startswith("Leave\n\n") for c in chunks)
    assert all(c.metadata["section"] == "Leave" for c in chunks)


def test_parent_retriever_returns_each_parent_once() -> None:
    text = "Nimbus is fast. Nimbus is cheap. Nimbus is cloud.\n\nSkua is a bird. Skua flies."
    chunks = _family().split_documents([Document(text, {"source": "p.md"})])
    retriever = ParentDocumentRetriever(BM25Retriever(), top_k=2)
    retriever.add_chunks(chunks)
    results = retriever.retrieve("Nimbus")
    assert len(results) == 1  # three Nimbus children, one parent; Skua does not match
    parent = results[0].chunk
    assert parent.content.startswith("Nimbus is fast.")
    assert PARENT_CONTENT not in parent.metadata
    assert parent.id == chunks[0].metadata[PARENT_ID]
    assert parent.source == "p.md"


def test_parent_child_pipeline_from_config_saves_and_loads(tmp_path: Path) -> None:
    config = Config()
    config.splitter.chunk_size, config.splitter.chunk_overlap = 40, 0
    config.splitter.parent_chunk_size = 60  # each paragraph is one parent
    pipeline = build_pipeline(config)
    text = "The Nimbus device costs 40 euros. It is blue.\n\nSkua is a seabird. It flies far."
    pipeline.index([Document(text, {"source": "x.md"})])
    pipeline.save(tmp_path)

    loaded = build_pipeline(config)
    loaded.load(tmp_path)
    contexts = loaded.retrieve_for("How much does Nimbus cost?")
    assert contexts[0].chunk.content == text.split("\n\n")[0]


def test_parent_chunk_size_validation() -> None:
    config = Config()
    config.splitter.parent_chunk_size = 100  # below chunk_size 500
    with pytest.raises(ValueError, match="parent_chunk_size"):
        config.validate()


def test_breakpoint_percentile_is_validated() -> None:
    config = Config.from_dict({"splitter": {"breakpoint_percentile": "90"}})
    assert config.splitter.breakpoint_percentile == 90.0
    config.splitter.breakpoint_percentile = 0
    with pytest.raises(ValueError, match="breakpoint_percentile"):
        config.validate()
