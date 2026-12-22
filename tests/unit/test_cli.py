from pathlib import Path

import pytest

from easyrag.cli import main
from easyrag.config import Config
from easyrag.factory import build_judge
from easyrag.generators.echo import EchoGenerator


def test_cli_reports_bad_config_as_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EASYRAG_PIPELINE_TYPE", "bogus")

    with pytest.raises(SystemExit) as exc:
        main(["ask", "hi"])

    assert exc.value.code == 2
    assert "Unknown pipeline.type: 'bogus'" in capsys.readouterr().err


def test_cli_index_then_ask(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "france.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    index_dir = str(tmp_path / "index")

    main(["--index-dir", index_dir, "index", str(docs)])
    main(["--index-dir", index_dir, "ask", "What is the capital of France?"])

    out = capsys.readouterr().out
    assert "Indexed 1 documents into 1 chunks" in out
    assert "Sources: [1] france.txt" in out


def test_cli_judge_rejects_retrieval_only(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["eval", "x.jsonl", "--judge", "--retrieval-only"])

    assert exc.value.code == 2
    assert "--judge needs generated answers" in capsys.readouterr().err


def test_build_judge_falls_back_to_generator() -> None:
    config = Config()
    assert isinstance(build_judge(config).generator, EchoGenerator)

    config.judge.provider = "bogus"
    with pytest.raises(ValueError, match="Unknown judge.provider: 'bogus'"):
        build_judge(config)


def test_cli_index_reports_missing_path_without_traceback(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="No such file or directory"):
        main(["--index-dir", str(tmp_path / "idx"), "index", str(tmp_path / "missing")])


@pytest.mark.parametrize(
    ("name", "data", "message"),
    [
        ("broken.docx", b"not a zip", "Could not read .*BadZipFile"),
        ("photo.png", b"\x89PNG\r\n\x1a\n\0\0", "set multimodal.images"),
        ("sheet.xlsx", b"PK\x03\x04\0\0", "multimodal.parser: docling"),
        ("tool.exe", b"MZ\x90\0\x03", "binary file"),
    ],
)
def test_cli_index_reports_an_unreadable_file_without_traceback(
    tmp_path: Path, name: str, data: bytes, message: str
) -> None:
    (tmp_path / name).write_bytes(data)
    with pytest.raises(SystemExit, match=message):
        main(["--index-dir", str(tmp_path / "idx"), "index", str(tmp_path / name)])


def test_cli_index_reads_a_text_file_with_an_unknown_extension(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "server.log").write_text("The server started.", encoding="utf-8")
    main(["--index-dir", str(tmp_path / "idx"), "index", str(tmp_path / "server.log")])
    assert "Indexed 1 documents" in capsys.readouterr().out


def test_cli_chat_survives_a_failed_answer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "france.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    failures = [RuntimeError("The model declined to answer this request.")]

    def generate(self: EchoGenerator, prompt: str, system: str | None = None) -> str:
        if failures:
            raise failures.pop()
        return "Paris [1]"

    questions = iter(["first?", "second?", ""])
    monkeypatch.setattr(EchoGenerator, "generate", generate)
    monkeypatch.setattr("builtins.input", lambda _: next(questions))

    main(["--index-dir", str(tmp_path / "idx"), "chat", "--docs", str(tmp_path / "france.txt")])

    captured = capsys.readouterr()
    assert "Could not answer: RuntimeError: The model declined" in captured.err
    assert "Paris [1]" in captured.out


def test_cli_eval_reports_failed_questions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "france.txt").write_text("Paris is the capital of France.", encoding="utf-8")
    dataset = tmp_path / "q.jsonl"
    dataset.write_text(
        '{"question": "capital?", "answers": ["Paris"]}\n'
        '{"question": "declined?", "answers": ["Paris"]}\n',
        encoding="utf-8",
    )

    def generate(self: EchoGenerator, prompt: str, system: str | None = None) -> str:
        if "declined?" in prompt:
            raise RuntimeError("no")
        return "Paris"

    monkeypatch.setattr(EchoGenerator, "generate", generate)
    main(["eval", str(dataset), "--docs", str(tmp_path / "france.txt")])

    captured = capsys.readouterr()
    assert "contains_answer: 0.500" in captured.out
    assert "failed: 1" in captured.out
    assert "Failed: declined?: RuntimeError: no" in captured.err
