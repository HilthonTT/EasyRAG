import io
import json
import sys
import types
import urllib.error
from email.message import Message
from typing import Any

import pytest

from easyrag import Config
from easyrag.embeddings import OllamaEmbeddings
from easyrag.factory import build_embeddings

# --- Ollama embeddings ------------------------------------------------------------------------


@pytest.fixture
def sleeps(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []
    monkeypatch.setattr("easyrag.generators.ollama.time.sleep", waited.append)
    return waited


def _fake_ollama(
    monkeypatch: pytest.MonkeyPatch, failures: list[Exception] | None = None
) -> list[dict[str, Any]]:
    """Answer /api/embed with one vector per input, [len(text), 1.0]; record request bodies."""
    bodies: list[dict[str, Any]] = []
    pending = list(failures or [])

    def urlopen(request: Any, timeout: float) -> io.BytesIO:
        assert request.full_url.endswith("/api/embed")
        body = json.loads(request.data)
        bodies.append(body)
        if pending:
            raise pending.pop(0)
        vectors = [[float(len(text)), 1.0] for text in body["input"]]
        return io.BytesIO(json.dumps({"embeddings": vectors}).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return bodies


def test_ollama_embeddings_batches_and_keeps_order(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _fake_ollama(monkeypatch)
    emb = OllamaEmbeddings("all-minilm", batch_size=2)
    vectors = emb.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]
    assert [len(b["input"]) for b in bodies] == [2, 2, 1]
    assert bodies[0]["model"] == "all-minilm"


def test_ollama_embeddings_adds_nomic_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _fake_ollama(monkeypatch)
    emb = OllamaEmbeddings()  # nomic-embed-text by default
    emb.embed_documents(["Paris is in France."])
    emb.embed_query("Where is Paris?")
    assert bodies[0]["input"] == ["search_document: Paris is in France."]
    assert bodies[1]["input"] == ["search_query: Where is Paris?"]


def test_ollama_embeddings_prefixes_can_be_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    bodies = _fake_ollama(monkeypatch)
    OllamaEmbeddings(query_prefix="", passage_prefix="").embed_query("q")
    assert bodies[0]["input"] == ["q"]


def test_ollama_embeddings_retries_transient_errors(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    bodies = _fake_ollama(monkeypatch, [urllib.error.URLError("refused")])
    assert OllamaEmbeddings(max_retries=1).embed_query("q")
    assert len(bodies) == 2 and len(sleeps) == 1


def test_ollama_embeddings_does_not_retry_a_missing_model(
    monkeypatch: pytest.MonkeyPatch, sleeps: list[float]
) -> None:
    error = urllib.error.HTTPError("http://x/api/embed", 404, "not found", Message(), None)
    bodies = _fake_ollama(monkeypatch, [error])
    with pytest.raises(urllib.error.HTTPError):
        OllamaEmbeddings().embed_query("q")
    assert len(bodies) == 1 and not sleeps


@pytest.mark.parametrize(
    "reply", [{"error": "model does not support embeddings"}, {"embeddings": []}, {}]
)
def test_ollama_embeddings_reports_a_bad_reply(
    monkeypatch: pytest.MonkeyPatch, reply: dict[str, Any]
) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda request, timeout: io.BytesIO(json.dumps(reply).encode())
    )
    with pytest.raises(RuntimeError, match="Ollama"):
        OllamaEmbeddings().embed_documents(["a"])


@pytest.mark.parametrize("url", ["file:///etc/passwd", "localhost:11434", ""])
def test_ollama_embeddings_rejects_non_http_base_url(url: str) -> None:
    with pytest.raises(ValueError, match="http"):
        OllamaEmbeddings(base_url=url)


def test_ollama_embeddings_name_ignores_the_server() -> None:
    a = OllamaEmbeddings("nomic-embed-text", "http://localhost:11434")
    b = OllamaEmbeddings("nomic-embed-text", "http://ollama:11434/")
    assert a.name == b.name == "ollama:nomic-embed-text"
    assert b.base_url == "http://ollama:11434"


# --- factory ----------------------------------------------------------------------------------


def test_factory_builds_ollama_embeddings() -> None:
    cfg = Config().embedding
    cfg.provider, cfg.base_url, cfg.batch_size, cfg.max_retries = "ollama", "http://h:1", 7, 0
    emb = build_embeddings(cfg)
    assert isinstance(emb, OllamaEmbeddings)
    assert (emb.model, emb.base_url, emb.batch_size, emb.max_retries) == (
        "nomic-embed-text",
        "http://h:1",
        7,
        0,
    )


@pytest.fixture
def fake_openai(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Stand-in `openai` module recording the client's constructor arguments."""
    clients: list[dict[str, Any]] = []

    class OpenAI:
        def __init__(self, **kwargs: Any) -> None:
            clients.append(kwargs)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=OpenAI))
    return clients


def test_factory_passes_base_url_to_openai_embeddings(fake_openai: list[dict[str, Any]]) -> None:
    cfg = Config().embedding
    cfg.provider, cfg.model, cfg.base_url, cfg.max_retries = "openai", "bge-m3", "http://h/v1", 5
    emb = build_embeddings(cfg)
    assert fake_openai == [{"base_url": "http://h/v1", "max_retries": 5}]
    assert emb.name == "openai:http://h/v1:bge-m3"


def test_openai_embeddings_name_is_unchanged_without_base_url(
    fake_openai: list[dict[str, Any]],
) -> None:
    cfg = Config().embedding
    cfg.provider = "openai"
    emb = build_embeddings(cfg)
    assert fake_openai[0]["base_url"] is None
    assert emb.name == "openai:text-embedding-3-small"  # indexes saved before still load


def test_embedding_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EASYRAG_EMBEDDING_PROVIDER", "ollama")
    monkeypatch.setenv("EASYRAG_EMBEDDING_BASE_URL", "http://ollama:11434")
    monkeypatch.setenv("EASYRAG_EMBEDDING_MAX_RETRIES", "4")
    cfg = Config.load().embedding
    assert (cfg.provider, cfg.base_url, cfg.max_retries) == ("ollama", "http://ollama:11434", 4)


def test_negative_embedding_max_retries_is_rejected() -> None:
    config = Config()
    config.embedding.max_retries = -1
    with pytest.raises(ValueError, match="embedding.max_retries"):
        config.validate()
