"""A saved index remembers the settings its chunks were built with (`manifest.json`)."""

import json
import warnings
from pathlib import Path

import pytest

from easyrag import Config, Document, IndexSettingsWarning, NaiveRAGPipeline
from easyrag.cli import main
from easyrag.factory import index_settings

DOCS = [Document("Paris is the capital of France. " * 40, {"source": "a.txt"})]


def _pipeline(chunk_size: int = 500, contextual: bool = False) -> NaiveRAGPipeline:
    config = Config()
    config.splitter.chunk_size = chunk_size
    config.splitter.contextual = contextual
    if contextual:  # the settings only; no LLM is called in these tests
        config.generator.provider = "openai"
        config.generator.model = "some-model"
    return NaiveRAGPipeline.from_config(config)


def test_manifest_records_the_settings(tmp_path: Path) -> None:
    pipeline = _pipeline(chunk_size=300)
    pipeline.index(DOCS)
    pipeline.save(tmp_path)

    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["settings"]["splitter.chunk_size"] == 300
    assert manifest["settings"] == pipeline.index_settings


def test_loading_with_the_same_settings_is_quiet(tmp_path: Path) -> None:
    saved = _pipeline()
    saved.index(DOCS)
    saved.save(tmp_path)

    loaded = _pipeline()
    with warnings.catch_warnings():
        warnings.simplefilter("error", IndexSettingsWarning)
        loaded.load(tmp_path)
    assert loaded.settings_changes() == {}


def test_loading_with_other_settings_warns(tmp_path: Path) -> None:
    saved = _pipeline(chunk_size=500)
    saved.index(DOCS)
    saved.save(tmp_path)

    loaded = _pipeline(chunk_size=200)
    with pytest.warns(IndexSettingsWarning, match=r"splitter.chunk_size: 500 -> 200"):
        loaded.load(tmp_path)
    assert loaded.settings_changes() == {"splitter.chunk_size": (500, 200)}


def test_saving_a_loaded_index_keeps_the_settings_it_was_built_with(tmp_path: Path) -> None:
    saved = _pipeline(chunk_size=500)
    saved.index(DOCS)
    saved.save(tmp_path)

    loaded = _pipeline(chunk_size=200)
    with pytest.warns(IndexSettingsWarning):
        loaded.load(tmp_path)
    loaded.save(tmp_path)  # e.g. after `easyrag remove`: the chunks are still the old ones

    with pytest.warns(IndexSettingsWarning):
        _pipeline(chunk_size=200).load(tmp_path)


def test_the_model_that_wrote_chunk_text_counts() -> None:
    plain = index_settings(Config())
    assert "generator.model" not in plain  # no LLM touches the chunks

    config = Config()
    config.splitter.contextual = True
    config.generator.provider, config.generator.model = "openai", "a"
    assert index_settings(config)["generator.model"] == "openai:a"


def test_an_index_saved_without_settings_loads_quietly(tmp_path: Path) -> None:
    saved = _pipeline()
    saved.index(DOCS)
    saved.save(tmp_path)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["settings"]  # as written by an older easyrag
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    loaded = _pipeline(chunk_size=200)
    loaded.load(tmp_path)
    assert loaded.settings_changes() == {}
    assert loaded.built_with is None


def test_clearing_takes_on_the_new_settings(tmp_path: Path) -> None:
    saved = _pipeline(chunk_size=500)
    saved.index(DOCS)
    saved.save(tmp_path)
    loaded = _pipeline(chunk_size=200)
    with pytest.warns(IndexSettingsWarning):
        loaded.load(tmp_path)

    assert loaded.clear() > 0
    loaded.index(DOCS)
    assert loaded.settings_changes() == {}
    assert all(len(c.content) <= 200 for c in loaded.chunks)


def test_cli_warns_on_ask_and_rebuilds_on_update(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.txt").write_text("Paris is the capital of France. " * 40, encoding="utf-8")
    other = tmp_path / "other"
    other.mkdir()
    (other / "b.txt").write_text("Berlin is the capital of Germany.", encoding="utf-8")
    index_dir = str(tmp_path / "index")
    main(["--index-dir", index_dir, "index", str(docs)])
    main(["--index-dir", index_dir, "index", "--update", str(other)])
    capsys.readouterr()

    monkeypatch.setenv("EASYRAG_SPLITTER_CHUNK_SIZE", "200")
    main(["--index-dir", index_dir, "ask", "What is the capital of France?"])
    err = capsys.readouterr().err
    assert "built with other settings (splitter.chunk_size 500 -> 200)" in err

    main(["--index-dir", index_dir, "index", "--update", str(docs)])
    err = capsys.readouterr().err
    assert "rebuilding the index" in err
    assert "Dropped 1 chunks from outside" in err

    main(["--index-dir", index_dir, "ask", "What is the capital of France?"])
    assert "other settings" not in capsys.readouterr().err
