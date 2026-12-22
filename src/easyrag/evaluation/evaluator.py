from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from easyrag.evaluation.citations import citation_validity
from easyrag.evaluation.judge import LLMJudge
from easyrag.evaluation.metrics import (
    contains_answer,
    exact_match,
    hit_rate,
    recall_at_k,
    reciprocal_rank,
    token_f1,
)
from easyrag.generators.base import Usage, map_in_context, track_usage
from easyrag.multimodal import MODALITIES, MODALITY_KEY
from easyrag.pipelines.base import BasePipeline
from easyrag.prompts import format_context
from easyrag.schema import RetrievedChunk


@dataclass
class EvalExample:
    question: str
    answers: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    # Where the answer is: "table", "equation", "image" (an element chunk; see
    # `easyrag.multimodal`) or "text". Optional; enables `element_hit` and the per-kind summary.
    modality: str = ""


@dataclass
class EvalResult:
    example: EvalExample
    answer: str
    retrieved_sources: list[str]
    scores: dict[str, float]
    judge_reasons: dict[str, str] = field(default_factory=dict)
    usage: Usage = field(default_factory=Usage)  # LLM use answering the question
    judge_usage: Usage = field(default_factory=Usage)  # LLM use grading the answer
    error: str = ""  # why the pipeline could not answer (a declined request, a timeout, ...)
    ungraded: dict[str, str] = field(default_factory=dict)  # judge metric -> why it has no score


@dataclass
class EvalReport:
    results: list[EvalResult]

    @property
    def usage(self) -> Usage:
        """LLM calls and tokens spent answering, summed over all questions."""
        return sum((r.usage for r in self.results), Usage())

    @property
    def judge_usage(self) -> Usage:
        """LLM calls and tokens spent by the judge, summed over all questions."""
        return sum((r.judge_usage for r in self.results), Usage())

    @property
    def failed(self) -> list[EvalResult]:
        """The questions the pipeline raised an error on. Their answers count as wrong."""
        return [r for r in self.results if r.error]

    @property
    def ungraded(self) -> list[EvalResult]:
        """The questions with a judge metric missing because the judge raised an error."""
        return [r for r in self.results if r.ungraded]

    @property
    def summary(self) -> dict[str, float]:
        # Examples without sources or answers skip those metrics: average each where present.
        totals: dict[str, list[float]] = {}
        for r in self.results:
            for k, v in r.scores.items():
                totals.setdefault(k, []).append(v)
        return {k: sum(vs) / len(vs) for k, vs in totals.items()}

    def summary_by_modality(self) -> dict[str, dict[str, float]]:
        """`summary` for each `modality` the examples name ("table", "image", ...), with the
        number of questions under "questions". Empty when no example names one."""
        groups: dict[str, list[EvalResult]] = {}
        for r in self.results:
            if r.example.modality:
                groups.setdefault(r.example.modality, []).append(r)
        return {
            modality: {**EvalReport(results).summary, "questions": float(len(results))}
            for modality, results in sorted(groups.items())
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            **({"by_modality": by} if (by := self.summary_by_modality()) else {}),
            "usage": {"generation": asdict(self.usage), "judge": asdict(self.judge_usage)},
            "results": [
                {
                    "question": r.example.question,
                    "answer": r.answer,
                    "expected": r.example.answers,
                    "expected_sources": r.example.sources,
                    **({"modality": r.example.modality} if r.example.modality else {}),
                    "retrieved_sources": r.retrieved_sources,
                    "scores": r.scores,
                    "judge_reasons": r.judge_reasons,
                    **({"error": r.error} if r.error else {}),
                    **({"ungraded": r.ungraded} if r.ungraded else {}),
                    "usage": asdict(r.usage),
                    "judge_usage": asdict(r.judge_usage),
                }
                for r in self.results
            ],
        }


def load_examples(path: str | Path) -> list[EvalExample]:
    """Read a JSONL eval set. Raises ValueError naming the line of any malformed row."""
    examples = []
    with open(path, encoding="utf-8-sig") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("expected a JSON object")
                question = data.get("question")
                if not isinstance(question, str) or not question.strip():
                    raise ValueError('needs a non-empty "question" string')
                answers, sources = data.get("answers", []), data.get("sources", [])
                if not isinstance(answers, list) or not isinstance(sources, list):
                    raise ValueError('"answers" and "sources" must be lists')
                modality = data.get("modality", "")
                if modality not in ("", "text", *MODALITIES):
                    raise ValueError(
                        f'"modality" must be text, {", ".join(MODALITIES)}; got {modality!r}'
                    )
            except ValueError as e:  # json.JSONDecodeError is a ValueError too
                raise ValueError(f"{path}, line {number}: {e}") from None
            examples.append(
                EvalExample(
                    question=question,
                    answers=[str(a) for a in answers],
                    sources=[str(s) for s in sources],
                    modality=modality,
                )
            )
    return examples


def source_matches(retrieved: str, expected: str) -> bool:
    """True if `expected` names the same file as `retrieved`, matching trailing path parts.

    "intro.md" matches any file called intro.md; "guide/intro.md" only the one under guide/.
    Backslashes are treated as separators, so eval sets work across Windows and POSIX.
    """
    want = PurePosixPath(expected.replace("\\", "/")).parts
    have = PurePosixPath(retrieved.replace("\\", "/")).parts
    want = tuple(p for p in want if p != ".")
    return bool(want) and have[-len(want) :] == want


def _match_sources(retrieved: list[str], expected: list[str]) -> list[str]:
    """Replace each retrieved source by the expected source it matches, so the id-based metrics
    can compare the two lists directly."""
    return [next((e for e in expected if source_matches(r, e)), r) for r in retrieved]


def element_hit(contexts: list[RetrievedChunk], sources: list[str], modality: str) -> float:
    """1.0 if a retrieved chunk from one of `sources` is of `modality` ("text" = a chunk that is
    not a table, equation or image), else 0.0. Stricter than `hit_rate`: finding the right file
    through its prose does not count when the answer is in its table."""
    for result in contexts:
        kind = result.chunk.metadata.get(MODALITY_KEY) or "text"
        if kind == modality and any(
            source_matches(Path(result.chunk.source).as_posix(), s) for s in sources
        ):
            return 1.0
    return 0.0


def evaluate(
    pipeline: BasePipeline,
    examples: list[EvalExample],
    generate: bool = True,
    judge: LLMJudge | None = None,
    workers: int = 1,
) -> EvalReport:
    """Score each example. With `generate=False` only retrieval is measured (fast, no LLM cost).
    With a `judge`, answers are also graded for correctness and faithfulness by an LLM.

    `workers > 1` answers that many questions at once (in threads), which mostly helps with
    API models where each question waits on the network. Results keep the order of `examples`.

    A question the pipeline fails on (a declined request, a timeout) does not stop the run: its
    answer scores 0, it has no retrieval scores, and its result says why (`error`). A failed
    judge call leaves only that metric out (`ungraded`). RuntimeError if every question fails,
    as with a wrong API key.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    if not generate and pipeline.retrieval_needs_generation:
        raise ValueError(
            f"{type(pipeline).__name__} retrieves based on generated text, so retrieval-only "
            "scores would only reflect its first search. Evaluate with generation, or use "
            "pipeline.type naive for retrieval-only numbers."
        )

    def score(example: EvalExample) -> EvalResult:
        return _evaluate_one(pipeline, example, generate, judge)

    if workers == 1 or len(examples) < 2:
        report = EvalReport([score(e) for e in examples])
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            report = EvalReport(map_in_context(pool, score, examples))
    if examples and len(report.failed) == len(examples):
        raise RuntimeError(f"Every question failed; the first with {report.failed[0].error}")
    return report


def _describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _evaluate_one(
    pipeline: BasePipeline, example: EvalExample, generate: bool, judge: LLMJudge | None
) -> EvalResult:
    # Usage is tracked per thread, so each question is measured on its own even while others
    # run in parallel. Answering and judging are tracked apart, which also works when the judge
    # shares the pipeline's generator.
    with track_usage() as usage:
        try:
            if generate:
                response = pipeline.run(example.question)
                contexts, answer = response.contexts, response.answer
            else:
                contexts, answer = pipeline.retrieve_for(example.question), ""
        except Exception as e:  # one failed question must not lose the rest of a (paid) run
            wrong = ["exact_match", "contains_answer", "f1"] + ["judge_correct"] * bool(judge)
            zeros = dict.fromkeys(wrong, 0.0) if generate and example.answers else {}
            return EvalResult(example, "", [], zeros, usage=usage, error=_describe(e))

    retrieved = [Path(c.chunk.source).as_posix() for c in contexts]
    scores: dict[str, float] = {}
    reasons: dict[str, str] = {}
    if example.sources:
        matched = _match_sources(retrieved, example.sources)
        scores["hit_rate"] = hit_rate(matched, example.sources)
        scores["mrr"] = reciprocal_rank(matched, example.sources)
        if len(set(example.sources)) > 1:  # multi-hop: were all the needed files found?
            scores["recall"] = recall_at_k(matched, example.sources)
        if example.modality:
            scores["element_hit"] = element_hit(contexts, example.sources, example.modality)
    if generate and example.answers:
        scores["exact_match"] = exact_match(answer, example.answers)
        scores["contains_answer"] = contains_answer(answer, example.answers)
        scores["f1"] = token_f1(answer, example.answers)
    if generate and (validity := citation_validity(answer, len(contexts))) is not None:
        scores["citation_valid"] = validity
    ungraded: dict[str, str] = {}

    def grade(metric: str, ask: Callable[[], tuple[float, str] | None]) -> None:
        try:
            graded = ask()
        except Exception as e:
            ungraded[metric] = _describe(e)
            return
        if graded is not None:
            scores[metric], reasons[metric] = graded

    with track_usage() as judge_usage:
        if generate and judge is not None:
            if example.answers:
                grade(
                    "judge_correct",
                    lambda: judge.correctness(example.question, answer, example.answers),
                )
            grade("faithfulness", lambda: judge.faithfulness(answer, format_context(contexts)))
            grade("citation_support", lambda: judge.citation_support(answer, contexts))
    return EvalResult(
        example, answer, retrieved, scores, reasons, usage, judge_usage, ungraded=ungraded
    )
