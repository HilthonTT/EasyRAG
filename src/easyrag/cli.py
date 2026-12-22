"""Command-line entry point: `easyrag index <docs>`, then `easyrag ask "question"`."""

from __future__ import annotations

import argparse
import io
import json
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path

from easyrag.config import Config
from easyrag.conversation import Conversation
from easyrag.evaluation.citations import invalid_citations
from easyrag.factory import build_judge, build_loader, build_pipeline
from easyrag.filters import compile_filter, parse_filter_args
from easyrag.generators.base import Usage
from easyrag.multimodal import MODALITY_KEY, prune_media
from easyrag.pipelines.base import BasePipeline, IndexSettingsWarning
from easyrag.schema import Document, RetrievedChunk


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy code page
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        _main(argv)
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130) from None


def _main(argv: list[str] | None) -> None:
    parser = argparse.ArgumentParser(
        prog="easyrag", description="Retrieval-Augmented Generation CLI"
    )
    parser.add_argument("--config", help="YAML config file (default: configs/default.yaml)")
    parser.add_argument(
        "--index-dir", help="Where the index is saved (default: pipeline.index_dir)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="Index a folder (or file) of documents and save it")
    index.add_argument("docs", help="Directory or file: .txt .md .pdf .html .docx .csv ...")
    index.add_argument("--glob", default="**/*", help="File pattern inside the directory")
    index.add_argument(
        "--update",
        action="store_true",
        help="Update the saved index instead of replacing it: re-index changed files, add new "
        "ones and drop files deleted from DOCS",
    )

    remove = sub.add_parser("remove", help="Remove source files from the saved index")
    remove.add_argument("sources", nargs="+", help="Source file paths, as they were indexed")

    ask = sub.add_parser("ask", help="Ask one question")
    ask.add_argument("question")
    _add_query_options(ask)

    chat = sub.add_parser("chat", help="Ask questions interactively")
    _add_query_options(chat)

    ev = sub.add_parser("eval", help="Evaluate on a JSONL set of questions")
    ev.add_argument("dataset", help='JSONL: {"question", "answers": [...], "sources": [...]}')
    ev.add_argument("--docs", help="Index these documents instead of loading the saved index")
    ev.add_argument("--retrieval-only", action="store_true", help="Skip generation (no LLM)")
    ev.add_argument(
        "--judge", action="store_true", help="Also grade correctness and faithfulness with an LLM"
    )
    ev.add_argument("--output", help="Write per-question results to this JSON file")
    ev.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Answer this many questions at once (helps with API models; default 1)",
    )
    _add_filter_option(ev)

    args = parser.parse_args(argv)
    if getattr(args, "judge", False) and args.retrieval_only:
        parser.error("--judge needs generated answers; drop --retrieval-only")
    if getattr(args, "workers", 1) < 1:
        parser.error("--workers must be at least 1")
    try:
        metadata_filter = parse_filter_args(getattr(args, "filter", None) or [])
    except ValueError as e:
        parser.error(str(e))
    try:
        config = Config.load(args.config)
        if args.index_dir:  # also where qdrant / chroma keep a local database
            config.pipeline.index_dir = args.index_dir
        pipeline = build_pipeline(config)
        judge = build_judge(config) if getattr(args, "judge", False) else None
        if judge is not None and (config.judge.provider or config.generator.provider) == "echo":
            raise ValueError("--judge needs a real LLM: set judge.provider or generator.provider")
    except (ValueError, ImportError, OSError) as e:  # bad config value, missing extra, no file
        parser.error(str(e))
    index_dir = Path(args.index_dir or config.pipeline.index_dir)

    if args.command == "index":
        if args.update:
            _update(pipeline, config, args.docs, args.glob, index_dir)
        else:
            n_docs, n_chunks = _index(pipeline, config, args.docs, args.glob)
            print(f"Indexed {n_docs} documents into {n_chunks} chunks -> {index_dir}")
        pipeline.save(index_dir)
        _prune_media(pipeline, config)
        return
    if args.command == "remove":
        _prepare(pipeline, config, None, index_dir)
        removed = pipeline.remove(args.sources)
        if not removed:
            raise SystemExit(f"No indexed chunks come from: {', '.join(args.sources)}")
        pipeline.save(index_dir)
        _prune_media(pipeline, config)
        print(f"Removed {removed} chunks; {len(pipeline.chunks)} left -> {index_dir}")
        return

    _prepare(pipeline, config, getattr(args, "docs", None), index_dir)
    if metadata_filter:
        _apply_filter(pipeline, metadata_filter)

    if args.command == "ask":
        _answer(pipeline, args.question, args.show_context)
    elif args.command == "chat":
        _chat(Conversation(pipeline, config.pipeline.chat_history), args.show_context)
    elif args.command == "eval":
        from easyrag.evaluation import evaluate, load_examples

        try:
            examples = load_examples(args.dataset)
        except (OSError, ValueError) as e:  # missing file, or a malformed line
            parser.error(str(e))
        if not examples:
            parser.error(f"No questions in {args.dataset}")
        try:
            report = evaluate(
                pipeline,
                examples,
                generate=not args.retrieval_only,
                judge=judge,
                workers=args.workers,
            )
        except ValueError as e:
            parser.error(str(e))
        except RuntimeError as e:  # every question failed
            raise SystemExit(str(e)) from None
        for name, value in report.summary.items():
            print(f"{name:>16}: {value:.3f}")
        print(f"{'questions':>16}: {len(report.results)}")
        if report.failed:
            print(f"{'failed':>16}: {len(report.failed)} (answers scored as wrong)")
        if report.ungraded:
            print(f"{'ungraded':>16}: {len(report.ungraded)} (a judge call failed)")
        for r in report.failed:
            print(f"Failed: {r.example.question}: {r.error}", file=sys.stderr)
        for r in report.ungraded:
            why = "; ".join(f"{metric}: {error}" for metric, error in r.ungraded.items())
            print(f"Ungraded: {r.example.question}: {why}", file=sys.stderr)
        if by_modality := report.summary_by_modality():
            _print_by_modality(by_modality)
        if not args.retrieval_only or report.usage.calls:  # hyde searches with generated text
            _print_usage("generation", report.usage)
            if judge is not None:
                _print_usage("judge", report.judge_usage)
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            Path(args.output).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
            print(f"Per-question results -> {args.output}")


def _print_by_modality(by_modality: dict[str, dict[str, float]]) -> None:
    """One row per kind of answer (table, image, ...), one column per metric."""
    metrics = [m for m in next(iter(by_modality.values())) if m != "questions"]
    for scores in by_modality.values():
        metrics += [m for m in scores if m not in metrics and m != "questions"]
    width = max(len(m) for m in metrics)
    print()
    print(f"{'by modality':>16}  " + "  ".join(f"{m:>{width}}" for m in metrics) + "  n")
    for modality, scores in by_modality.items():
        cells = [f"{scores[m]:>{width}.3f}" if m in scores else " " * width for m in metrics]
        print(f"{modality:>16}  " + "  ".join(cells) + f"  {int(scores['questions'])}")


def _print_usage(label: str, usage: Usage) -> None:
    tokens = f", {usage.input_tokens:,} in / {usage.output_tokens:,} out tokens"
    print(f"{label:>16}: {usage.calls:,} LLM calls" + (tokens if usage.calls else ""))


def _add_query_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--docs", help="Index these documents on the fly instead of the saved index")
    p.add_argument("--show-context", action="store_true", help="Print the retrieved passages")
    _add_filter_option(p)


def _add_filter_option(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--filter",
        action="append",
        metavar="KEY=VALUE",
        help="Only search chunks whose metadata matches, e.g. source='*handbook/*' or page=3. "
        "Glob patterns allowed; repeat a key to accept any of its values, repeat with different "
        "keys to require all",
    )


def _apply_filter(pipeline: BasePipeline, metadata_filter: dict[str, object]) -> None:
    pipeline.filter = metadata_filter
    predicate = compile_filter(metadata_filter)
    matching = sum(1 for c in pipeline.chunks if predicate is None or predicate(c))
    shown = ", ".join(f"{k}={v}" for k, v in metadata_filter.items())
    if not matching:
        raise SystemExit(f"No indexed chunks match the filter ({shown}).")
    print(f"Filter {shown}: {matching} of {len(pipeline.chunks)} chunks.", file=sys.stderr)


def _load(config: Config, docs: str, glob: str = "**/*") -> list[Document]:
    loader = build_loader(config, docs, glob)
    try:
        documents = loader.load()
    except (OSError, ImportError) as e:  # bad path, or a .pdf without the pdf extra
        raise SystemExit(str(e)) from None
    except Exception as e:  # DOCS is one file, and it is corrupt or of an unsupported type
        raise SystemExit(f"Could not read {docs}: {type(e).__name__}: {e}") from None
    for path, error in loader.errors:
        print(f"Skipped {path}: {type(error).__name__}: {error}", file=sys.stderr)
    if not documents:
        raise SystemExit(f"No supported documents found in {docs}")
    return documents


def _index(
    pipeline: BasePipeline, config: Config, docs: str, glob: str = "**/*"
) -> tuple[int, int]:
    documents = _load(config, docs, glob)
    return len(documents), pipeline.index(documents)


def _update(pipeline: BasePipeline, config: Config, docs: str, glob: str, index_dir: Path) -> None:
    """Refresh the saved index (if any) with the current contents of `docs`."""
    if (index_dir / "manifest.json").exists():
        _load_index(pipeline, index_dir, quiet=True)
    documents = _load(config, docs, glob)
    changes = pipeline.settings_changes()
    if changes:  # chunks made with other settings: updating would keep some of the old ones
        outside = pipeline.chunks_outside(docs)
        print(
            f"Index settings changed ({_describe(changes)}): rebuilding the index from {docs} "
            "instead of updating it.",
            file=sys.stderr,
        )
        if outside:
            print(
                f"Dropped {outside} chunks from outside {docs}; add them back with "
                "`easyrag index --update <folder>`.",
                file=sys.stderr,
            )
        pipeline.clear()
    added, removed = pipeline.update(documents)
    removed += pipeline.remove_missing(docs)
    print(
        f"Updated from {len(documents)} documents: {added} chunks added, {removed} removed, "
        f"{len(pipeline.chunks)} total -> {index_dir}"
    )


def _prepare(pipeline: BasePipeline, config: Config, docs: str | None, index_dir: Path) -> None:
    if docs:
        n_docs, n_chunks = _index(pipeline, config, docs)
        print(f"Indexed {n_docs} documents into {n_chunks} chunks.", file=sys.stderr)
    else:
        try:
            _load_index(pipeline, index_dir)
        except FileNotFoundError as e:
            raise SystemExit(f"{e}\nOr pass --docs <folder> to index on the fly.") from None


def _load_index(pipeline: BasePipeline, index_dir: Path, quiet: bool = False) -> None:
    """Load the saved index; unless `quiet`, say so if it was built with other settings."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", IndexSettingsWarning)  # reported below instead
            pipeline.load(index_dir)
    except (OSError, ValueError, KeyError, TypeError) as e:  # unreadable or corrupt index
        if isinstance(e, FileNotFoundError) and not (index_dir / "manifest.json").exists():
            raise  # no index at all, not a broken one
        raise SystemExit(
            f"Could not load the index at {index_dir}: {e}\nRebuild it with `easyrag index <docs>`."
        ) from None
    changes = pipeline.settings_changes()
    if changes and not quiet:
        print(
            f"Warning: the index at {index_dir} was built with other settings "
            f"({_describe(changes)}), so it holds the old chunks. Rebuild it with "
            "`easyrag index <docs>` (or `--update`).",
            file=sys.stderr,
        )


def _describe(changes: dict[str, tuple[object, object]]) -> str:
    return ", ".join(f"{key} {old!r} -> {new!r}" for key, (old, new) in changes.items())


def _chat(conversation: Conversation, show_context: bool) -> None:
    print("Ask a question (/new to start over, empty line or Ctrl+C to quit).")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        if question == "/new":
            conversation.reset()
            print("Started a new conversation.")
            continue
        try:
            standalone, contexts, answer = conversation.stream(question)
            if standalone is None:  # answered from the conversation, so no sources
                print("(answering from the conversation, no search)")
            elif standalone != question:  # show how the follow-up was understood
                print(f"(searching for: {standalone})")
            _print_answer(contexts, answer, show_context)
        except KeyboardInterrupt:  # stop this answer, keep the session (the turn is not kept)
            print("\n[interrupted]")
        except Exception as e:  # a declined request, a network error, ...: same
            print(f"\nCould not answer: {type(e).__name__}: {e}", file=sys.stderr)


def _answer(pipeline: BasePipeline, question: str, show_context: bool) -> None:
    contexts, answer = pipeline.stream(question)
    _print_answer(contexts, answer, show_context)


def _print_answer(
    contexts: list[RetrievedChunk], answer: Iterator[str], show_context: bool
) -> None:
    if show_context:
        _print_contexts(contexts)
    pieces = []
    for piece in answer:
        print(piece, end="", flush=True)
        pieces.append(piece)
    print()
    bad = invalid_citations("".join(pieces), len(contexts))
    if bad:
        cited = ", ".join(f"[{n}]" for n in bad)
        print(f"\nWarning: the answer cites {cited}, but only {len(contexts)} passages were given.")
    if contexts:  # numbered like the [n] citations in the prompt and answer
        print("\nSources: " + ", ".join(f"[{i}] {_cite(c)}" for i, c in enumerate(contexts, 1)))


def _cite(result: RetrievedChunk) -> str:
    name = Path(result.chunk.source).name or "(unknown)"
    page = result.chunk.metadata.get("page")
    cite = f"{name} p.{page}" if page else name
    modality = result.chunk.metadata.get(MODALITY_KEY)
    return f"{cite} ({modality})" if modality else cite


def _prune_media(pipeline: BasePipeline, config: Config) -> None:
    """Delete images no chunk refers to any more (their file changed or was removed)."""
    media = config.multimodal.media_dir or str(Path(config.pipeline.index_dir) / "media")
    prune_media(media, pipeline.chunks)


def _print_contexts(contexts: list[RetrievedChunk]) -> None:
    for i, r in enumerate(contexts, start=1):
        snippet = " ".join(r.chunk.content.split())[:300]
        print(f"[{i}] {_cite(r)} (score {r.score:.3f})\n    {snippet}\n")


if __name__ == "__main__":
    main()
