"""Evaluate a pipeline on a JSONL dataset.

    uv run python scripts/evaluate.py examples/eval/questions.jsonl --docs examples/eval/docs
    uv run python scripts/evaluate.py data/my_eval.jsonl --retrieval-only --config configs/my.yaml

Equivalent to `easyrag eval ...`; kept as a script for experiments you want to customise.
"""

from __future__ import annotations

import argparse
import sys

from easyrag.cli import main

if __name__ == "__main__":
    # `--config` and `--index-dir` belong before the `eval` subcommand in `easyrag`.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    pre.add_argument("--index-dir")
    known, rest = pre.parse_known_args(sys.argv[1:])
    global_args = []
    if known.config:
        global_args += ["--config", known.config]
    if known.index_dir:
        global_args += ["--index-dir", known.index_dir]
    main([*global_args, "eval", *rest])
