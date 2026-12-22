"""Answer-quality baselines: the roadmap measurements that need a real generator.

Runs each configuration below on the example sets, with generation and (optionally) the LLM
judge, and prints one table to paste into the eval READMEs. Every run also writes its
per-question results to `--output-dir`.

    uv run python scripts/answer_baselines.py --provider anthropic --model claude-haiku-5-5 --judge
    uv run python scripts/answer_baselines.py --provider ollama --model qwen3 --only long
    uv run python scripts/answer_baselines.py --provider echo   # check the harness, no LLM

Runs that need an LLM while indexing or retrieving (contextual retrieval, the LLM reranker, ...)
are skipped with `--provider echo`. Set the provider's API key in `.env` or the environment.
`--cache` replays identical prompts from `.rag_cache`, so a re-run after a crash is cheap.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from easyrag.config import Config, load_dotenv
from easyrag.evaluation import evaluate, load_examples
from easyrag.factory import build_judge, build_loader, build_pipeline

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
MULTIMODAL = {"multimodal.tables": True, "multimodal.equations": True, "multimodal.images": True}


@dataclass
class Run:
    name: str
    dataset: str  # folder under examples/ with questions.jsonl and docs/
    settings: dict[str, Any] = field(default_factory=dict)
    llm_indexing: bool = False  # needs an LLM before answering (refused with echo)


RUNS = [
    # Roadmap 2: answer baseline with a real generator.
    Run("small/naive", "eval"),
    # Roadmap 6: the LLM-powered options, on the long set where retrieval settings differ.
    Run("long/naive", "eval-long"),
    Run("long/contextual", "eval-long", {"splitter.contextual": True}, llm_indexing=True),
    Run("long/llm-reranker", "eval-long", {"reranker.provider": "llm"}, llm_indexing=True),
    Run("long/llm-compressor", "eval-long", {"compressor.provider": "llm"}, llm_indexing=True),
    Run(
        "long/llm-entities",
        "eval-long",
        {"retriever.graph": True, "retriever.graph_entities": "llm"},
        llm_indexing=True,
    ),
    # Multi-step pipelines on the long set, where most wrong answers are multi-hop questions.
    *(
        Run(f"long/{name}", "eval-long", {"pipeline.type": name}, llm_indexing=True)
        for name in ("multi_query", "iterative", "self_ask", "ircot", "self_rag", "agent")
    ),
    # Roadmap 7: multimodal answers, with and without descriptions and images shown.
    Run("multimodal/text", "eval-multimodal", MULTIMODAL),
    Run(
        "multimodal/describe",
        "eval-multimodal",
        {**MULTIMODAL, "multimodal.describe": True},
        llm_indexing=True,
    ),
    Run(
        "multimodal/describe+images",
        "eval-multimodal",
        {**MULTIMODAL, "multimodal.describe": True, "multimodal.answer_images": 2},
        llm_indexing=True,
    ),
]

COLUMNS = [
    "hit_rate",
    "mrr",
    "recall",
    "element_hit",
    "contains_answer",
    "f1",
    "citation_valid",
    "judge_correct",
    "faithfulness",
    "citation_support",
    "failed",
    "ungraded",
]
COUNTS = ("failed", "ungraded", "tokens", "seconds")  # shown as whole numbers


def configure(args: argparse.Namespace, run: Run, index_dir: Path) -> Config:
    config = Config.load(args.config)
    config.generator.provider = args.provider
    config.generator.model = args.model
    if args.vision_model:
        config.vision.provider, config.vision.model = args.provider, args.vision_model
    if args.embedding:
        config.embedding.provider = args.embedding
    config.cache.llm = args.cache
    config.pipeline.index_dir = str(index_dir)
    for dotted, value in run.settings.items():
        section, key = dotted.split(".")
        setattr(getattr(config, section), key, value)
    return config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--provider", required=True, help="anthropic | openai | ollama | echo")
    parser.add_argument("--model", default="", help="empty = the provider's default")
    parser.add_argument("--vision-model", default="", help="multimodal runs: describes images")
    parser.add_argument("--embedding", default="", help="e.g. sentence_transformer")
    parser.add_argument("--config", help="base config (default: configs/default.yaml)")
    parser.add_argument("--judge", action="store_true", help="also grade with the LLM judge")
    parser.add_argument("--only", action="append", default=[], help="runs whose name has this")
    parser.add_argument("--limit", type=int, default=0, help="first N questions of each set")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cache", action="store_true", help="replay identical prompts")
    parser.add_argument("--output-dir", default="results/baselines")
    args = parser.parse_args(argv)
    load_dotenv()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[tuple[str, dict[str, float] | str]] = []
    for run in RUNS:
        if args.only and not any(part in run.name for part in args.only):
            continue
        if run.llm_indexing and args.provider == "echo":
            rows.append((run.name, "skipped: needs an LLM"))
            continue
        slug = run.name.replace("/", "_").replace("+", "_")
        config = configure(args, run, out / "index" / slug)
        print(f"== {run.name}", file=sys.stderr)
        start = time.perf_counter()
        try:
            pipeline = build_pipeline(config)
            pipeline.index(build_loader(config, str(EXAMPLES / run.dataset / "docs")).load())
            examples = load_examples(EXAMPLES / run.dataset / "questions.jsonl")
            if args.limit:
                examples = examples[: args.limit]
            judge = build_judge(config) if args.judge and args.provider != "echo" else None
            report = evaluate(pipeline, examples, judge=judge, workers=args.workers)
        except Exception as e:  # report and go on: one broken run should not lose the rest
            rows.append((run.name, f"failed: {type(e).__name__}: {e}"))
            continue
        summary = dict(report.summary)
        summary["seconds"] = time.perf_counter() - start
        summary["tokens"] = float(report.usage.input_tokens + report.usage.output_tokens)
        if report.failed:  # counted as wrong answers
            summary["failed"] = float(len(report.failed))
        if report.ungraded:  # a judge call failed: that metric is averaged over the others
            summary["ungraded"] = float(len(report.ungraded))
        (out / f"{slug}.json").write_text(
            json.dumps({"settings": run.settings, **report.to_dict()}, indent=2), encoding="utf-8"
        )
        rows.append((run.name, summary))

    print(table(rows, args))


def table(rows: list[tuple[str, dict[str, float] | str]], args: argparse.Namespace) -> str:
    """A Markdown table: one row per run, the metrics any run reported as columns."""
    present = [c for c in COLUMNS if any(isinstance(s, dict) and c in s for _, s in rows)]
    columns = [*present, "tokens", "seconds"]
    model = f"{args.provider}:{args.model or 'default'}"
    lines = [
        f"Generator {model}" + (", judged" if args.judge else ""),
        "",
        "| run | " + " | ".join(columns) + " |",
        "|---|" + "---:|" * len(columns),
    ]
    for name, summary in rows:
        if isinstance(summary, str):
            lines.append(f"| {name} | {summary} |" + " |" * (len(columns) - 1))
            continue
        cells = []
        for column in columns:
            value = summary.get(column)
            if value is None:
                cells.append("")
            elif column in COUNTS:
                cells.append(f"{value:,.0f}")
            else:
                cells.append(f"{value:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
