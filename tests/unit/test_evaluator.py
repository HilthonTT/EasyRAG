from pathlib import Path

import pytest

from easyrag import Config, Document, NaiveRAGPipeline
from easyrag.evaluation import EvalExample, LLMJudge, evaluate
from easyrag.evaluation.evaluator import source_matches
from easyrag.generators.base import BaseGenerator
from easyrag.pipelines import HyDEPipeline, IterativeRAGPipeline


class StubGenerator(BaseGenerator):
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def generate(self, prompt: str, system: str | None = None) -> str:
        return self.reply


def _pipeline(cls: type[NaiveRAGPipeline], docs: list[Document]) -> NaiveRAGPipeline:
    pipeline = cls.from_config(Config.from_dict({"retriever": {"top_k": 1}}))
    pipeline.index(docs)
    return pipeline


def test_summary_averages_each_metric_over_examples_that_have_it(
    sample_documents: list[Document],
) -> None:
    pipeline = _pipeline(NaiveRAGPipeline, sample_documents)
    examples = [
        EvalExample("What is the capital of France?"),  # no sources or answers: no scores
        EvalExample("What is the capital of France?", sources=["france.txt"]),
        EvalExample("What is the capital of Germany?", sources=["python.txt"]),
    ]
    summary = evaluate(pipeline, examples, generate=False).summary
    assert summary["hit_rate"] == 0.5


def test_retrieval_only_eval_uses_pipeline_search_query(sample_documents: list[Document]) -> None:
    class RewritingPipeline(HyDEPipeline):
        def search_query(self, question: str) -> str:
            return "Python programming language"

    pipeline = _pipeline(RewritingPipeline, sample_documents)
    report = evaluate(pipeline, [EvalExample("capital of France?", sources=["python.txt"])], False)
    assert report.summary["hit_rate"] == 1.0


def test_judge_parses_score_and_reason() -> None:
    judge = LLMJudge(StubGenerator('Sure: {"score": 1, "reason": "matches"}'))
    assert judge.correctness("q", "a", ["a"]) == (1.0, "matches")


def test_judge_garbage_reply_scores_zero() -> None:
    score, reason = LLMJudge(StubGenerator("no json here")).faithfulness("a", "ctx")
    assert score == 0.0
    assert "unparseable" in reason


def test_evaluate_with_judge(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(NaiveRAGPipeline, sample_documents)
    judge = LLMJudge(StubGenerator('{"score": 1, "reason": "ok"}'))
    examples = [EvalExample("capital of France?", answers=["Paris"]), EvalExample("unanswerable?")]
    report = evaluate(pipeline, examples, judge=judge)
    assert report.summary["judge_correct"] == 1.0
    assert all("faithfulness" in r.scores for r in report.results)
    assert report.results[0].judge_reasons["faithfulness"] == "ok"


def test_source_matches_trailing_path_parts() -> None:
    assert source_matches("data/docs/a/intro.md", "intro.md")
    assert source_matches(r"data\docs\a\intro.md", "a/intro.md")
    assert not source_matches("data/docs/a/intro.md", "b/intro.md")
    assert not source_matches("data/docs/myintro.md", "intro.md")
    assert not source_matches("intro.md", "")


def test_same_file_name_in_different_folders_is_not_a_hit() -> None:
    docs = [
        Document(content="Paris is the capital of France.", metadata={"source": "eu/capitals.txt"}),
        Document(
            content="Tokyo is the capital of Japan.", metadata={"source": "asia/capitals.txt"}
        ),
    ]
    pipeline = _pipeline(NaiveRAGPipeline, docs)
    examples = [
        EvalExample("What is the capital of France?", sources=["asia/capitals.txt"]),
        EvalExample("What is the capital of France?", sources=["eu/capitals.txt"]),
    ]
    report = evaluate(pipeline, examples, generate=False)
    assert [r.scores["hit_rate"] for r in report.results] == [0.0, 1.0]
    assert report.results[1].retrieved_sources == ["eu/capitals.txt"]


def test_retrieval_only_rejects_multistep_pipelines(sample_documents: list[Document]) -> None:
    pipeline = IterativeRAGPipeline.from_config(Config())
    pipeline.index(sample_documents)
    with pytest.raises(ValueError, match="retrieves based on generated text"):
        evaluate(pipeline, [EvalExample("q", sources=["france.txt"])], generate=False)


def _element_pipeline() -> NaiveRAGPipeline:
    from easyrag.multimodal import ElementCollector

    collector = ElementCollector({"source": "docs/offices.md"})
    collector.table("| City | Staff |\n| --- | --- |\n| Ghent | 120 |", "Staff per office")
    pipeline = NaiveRAGPipeline.from_config(Config(), top_k=1)
    pipeline.index([Document("Our offices are listed in a table.", {"source": "docs/offices.md"})])
    pipeline.index(collector.documents)
    return pipeline


def test_element_hit_needs_a_chunk_of_the_right_kind() -> None:
    pipeline = _element_pipeline()
    examples = [
        EvalExample("staff per office Ghent", ["120"], ["offices.md"], modality="table"),
        EvalExample("our offices are listed", ["table"], ["offices.md"], modality="text"),
        EvalExample("staff per office Ghent", ["120"], ["offices.md"], modality="image"),
        EvalExample("staff per office Ghent", ["120"], ["offices.md"]),
    ]

    report = evaluate(pipeline, examples, generate=False)

    assert [r.scores.get("element_hit") for r in report.results] == [1.0, 1.0, 0.0, None]
    assert all(r.scores["hit_rate"] == 1.0 for r in report.results)
    by = report.summary_by_modality()
    assert list(by) == ["image", "table", "text"]
    assert by["table"] == {"hit_rate": 1.0, "mrr": 1.0, "element_hit": 1.0, "questions": 1.0}
    assert report.to_dict()["by_modality"] == by
    assert report.to_dict()["results"][0]["modality"] == "table"


def test_load_examples_reads_and_checks_modality(tmp_path: Path) -> None:
    from easyrag.evaluation import load_examples

    path = tmp_path / "q.jsonl"
    path.write_text('{"question": "q", "modality": "equation"}\n{"question": "r"}\n')
    assert [e.modality for e in load_examples(path)] == ["equation", ""]
    path.write_text('{"question": "q", "modality": "chart"}\n')
    with pytest.raises(ValueError, match="line 1.*modality"):
        load_examples(path)


def test_cli_prints_scores_by_modality(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from easyrag.cli import main

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "offices.md").write_text(
        "# Offices\n\nTable 1: Staff\n\n| City | Staff |\n| --- | --- |\n| Ghent | 120 |\n"
    )
    questions = tmp_path / "q.jsonl"
    questions.write_text(
        '{"question": "staff in Ghent", "answers": ["120"], "sources": ["offices.md"],'
        ' "modality": "table"}\n'
    )
    monkeypatch.setenv("EASYRAG_MULTIMODAL_TABLES", "true")
    main(["eval", str(questions), "--docs", str(docs), "--retrieval-only"])

    out = capsys.readouterr().out
    assert "element_hit: 1.000" in out
    assert "by modality" in out and "table" in out


def test_recall_counts_every_source_of_a_multi_hop_question(
    sample_documents: list[Document],
) -> None:
    pipeline = NaiveRAGPipeline.from_config(Config(), top_k=1)
    pipeline.index(sample_documents)
    sources = [d.metadata["source"] for d in sample_documents[:2]]
    example = EvalExample(sample_documents[0].content[:40], ["x"], sources)

    (result,) = evaluate(pipeline, [example], generate=False).results

    assert result.scores["hit_rate"] == 1.0
    assert result.scores["recall"] == 0.5
    single = EvalExample(sample_documents[0].content[:40], ["x"], sources[:1])
    assert "recall" not in evaluate(pipeline, [single], generate=False).results[0].scores


class _FailingGenerator(BaseGenerator):
    """Declines every prompt that mentions `word`."""

    def __init__(self, word: str, reply: str) -> None:
        self.word, self.reply = word, reply

    def generate(self, prompt: str, system: str | None = None) -> str:
        self._record()
        if self.word in prompt:
            raise RuntimeError("The model declined to answer this request.")
        return self.reply


@pytest.mark.parametrize("workers", [1, 2])
def test_a_failed_question_counts_as_wrong_and_the_run_goes_on(
    sample_documents: list[Document], workers: int
) -> None:
    pipeline = _pipeline(NaiveRAGPipeline, sample_documents)
    pipeline.generator = _FailingGenerator("declined?", "Paris [1]")
    judge = LLMJudge(StubGenerator('{"score": 1, "reason": "ok"}'))
    examples = [
        EvalExample("capital of France, declined?", ["Paris"], ["france.txt"]),
        EvalExample("What is the capital of France?", ["Paris"], ["france.txt"]),
    ]

    report = evaluate(pipeline, examples, judge=judge, workers=workers)

    assert [r.example.question for r in report.failed] == ["capital of France, declined?"]
    assert report.failed[0].error == "RuntimeError: The model declined to answer this request."
    assert report.failed[0].usage.calls == 1
    assert report.summary["contains_answer"] == report.summary["judge_correct"] == 0.5
    assert report.summary["hit_rate"] == 1.0  # not known for the failed one
    rows = report.to_dict()["results"]
    assert "declined" in rows[0]["error"] and "error" not in rows[1]


def test_evaluate_raises_when_every_question_fails(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(NaiveRAGPipeline, sample_documents)
    pipeline.generator = _FailingGenerator("", "")
    with pytest.raises(RuntimeError, match="Every question failed.*declined"):
        evaluate(pipeline, [EvalExample("a", ["x"]), EvalExample("b", ["y"])])


def test_a_failed_judge_call_leaves_out_only_its_metric(sample_documents: list[Document]) -> None:
    pipeline = _pipeline(NaiveRAGPipeline, sample_documents)
    judge = LLMJudge(_FailingGenerator("Context passages:", '{"score": 1, "reason": "ok"}'))

    report = evaluate(pipeline, [EvalExample("capital of France?", ["Paris"])], judge=judge)

    assert report.summary["judge_correct"] == 1.0
    assert "faithfulness" not in report.summary
    assert "declined" in report.ungraded[0].ungraded["faithfulness"]
