"""Checks that the example evaluation sets stay consistent with their corpora."""

import json
import re
from pathlib import Path

import pytest

from easyrag.evaluation import EvalExample, load_examples
from easyrag.evaluation.evaluator import source_matches
from easyrag.evaluation.metrics import normalize_answer

EXAMPLES_DIR = Path(__file__).resolve().parents[2] / "examples"
# Each set: (folder, minimum number of questions).
SETS = {"eval": 20, "eval-multimodal": 30, "eval-long": 45}
# Answers to image questions are only in the pictures; figures.json lists what each one shows.
IMAGE_LINK = re.compile(r"""(?:\]\(|src=")([^)"]+\.png)""")


def _docs(name: str) -> list[Path]:
    return sorted(
        p for p in (EXAMPLES_DIR / name / "docs").rglob("*") if p.suffix in {".md", ".html"}
    )


CASES = [
    (name, example)
    for name in SETS
    for example in load_examples(EXAMPLES_DIR / name / "questions.jsonl")
]


def _files_for(name: str, source: str) -> list[Path]:
    return [p for p in _docs(name) if source_matches(p.as_posix(), source)]


def _figure_text(name: str, document: Path) -> str:
    """What the figures linked from `document` show, as written by make_multimodal_eval.py."""
    facts = json.loads((EXAMPLES_DIR / name / "figures.json").read_text(encoding="utf-8"))
    root = EXAMPLES_DIR / name
    parts = []
    for link in IMAGE_LINK.findall(document.read_text(encoding="utf-8")):
        figure = (document.parent / link).resolve()
        assert figure.is_file(), f"{document.name} links to missing {link}"
        parts += facts[figure.relative_to(root).as_posix()]["text"]
    return " ".join(parts)


@pytest.mark.parametrize("name", SETS)
def test_eval_set_is_not_empty(name: str) -> None:
    examples = [e for n, e in CASES if n == name]
    assert len(examples) >= SETS[name]
    assert len({e.question for e in examples}) == len(examples), "duplicate question"


@pytest.mark.parametrize(("name", "example"), CASES, ids=lambda c: getattr(c, "question", c)[:50])
def test_each_source_names_exactly_one_file(name: str, example: EvalExample) -> None:
    assert example.sources and example.answers
    for source in example.sources:
        files = _files_for(name, source)
        assert len(files) == 1, f"{source!r} matches {files}"


@pytest.mark.parametrize(("name", "example"), CASES, ids=lambda c: getattr(c, "question", c)[:50])
def test_an_accepted_answer_appears_in_the_sources(name: str, example: EvalExample) -> None:
    files = [f for s in example.sources for f in _files_for(name, s)]
    if example.modality == "image":
        text = " ".join(_figure_text(name, f) for f in files)
    else:
        text = " ".join(f.read_text(encoding="utf-8") for f in files)
    text = normalize_answer(text)
    assert any(normalize_answer(a) in text for a in example.answers), example.answers


def test_image_answers_are_not_in_the_text() -> None:
    """An image question must need the picture: its answer may not be in the document's text."""
    for name, example in CASES:
        if example.modality != "image":
            continue
        files = [f for s in example.sources for f in _files_for(name, s)]
        text = normalize_answer(" ".join(f.read_text(encoding="utf-8") for f in files))
        leaked = [a for a in example.answers if len(a) > 2 and normalize_answer(a) in text]
        assert not leaked, f"{example.question!r}: {leaked} is in the text"
