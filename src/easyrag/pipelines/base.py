from __future__ import annotations

import asyncio
import json
import os
import warnings
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from easyrag.compressors import BaseCompressor
from easyrag.config import Config
from easyrag.enrichers import BaseEnricher
from easyrag.filters import MetadataFilter
from easyrag.generators.base import BaseGenerator, ImageInput, map_in_context
from easyrag.multimodal import IMAGE, IMAGE_PATH_KEY, MODALITY_KEY, read_image
from easyrag.prompts import DEFAULT_RAG_PROMPT, SYSTEM_PROMPT
from easyrag.raptor import RaptorSummarizer, is_summary
from easyrag.rerankers.base import BaseReranker
from easyrag.retrievers.base import BaseRetriever
from easyrag.retrievers.vector import VectorRetriever
from easyrag.schema import Chunk, Document, RAGResponse, RetrievedChunk
from easyrag.splitters.base import BaseSplitter
from easyrag.splitters.recursive import RecursiveCharacterSplitter
from easyrag.vectorstores.base import VectorsUnavailable, read_vector_ids

P = TypeVar("P", bound="BasePipeline")

# 2: vectors in vectors_<i>.npz (version 1 used JSON, which load() still reads).
INDEX_FORMAT_VERSION = 2


class IndexSettingsWarning(UserWarning):
    """A loaded index was built with other chunking settings than the pipeline's."""


class BasePipeline(ABC):
    """Shared indexing, retrieval (with optional reranking) and persistence.

    Subclasses (naive, HyDE, iterative, ...) only decide how retrieval and generation are
    combined in `run`.
    """

    # True when later retrievals depend on generated text (iterative, self_ask, ircot), so
    # retrieval cannot be measured without running the LLM.
    retrieval_needs_generation: ClassVar[bool] = False

    def __init__(
        self,
        retriever: BaseRetriever,
        generator: BaseGenerator,
        splitter: BaseSplitter | None = None,
        reranker: BaseReranker | None = None,
        top_k: int = 4,
        fetch_k: int = 20,
        prompt_template: str = DEFAULT_RAG_PROMPT,
        system_prompt: str = SYSTEM_PROMPT,
        filter: MetadataFilter | None = None,
        enrichers: list[BaseEnricher] | None = None,
        compressor: BaseCompressor | None = None,
        summarizer: RaptorSummarizer | None = None,
        answer_images: int = 0,
        index_settings: dict[str, Any] | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.splitter = splitter or RecursiveCharacterSplitter()
        self.reranker = reranker
        self.top_k = top_k
        self.fetch_k = fetch_k
        self.prompt_template = prompt_template
        self.system_prompt = system_prompt
        # Every search is restricted to chunks matching this (see `easyrag.filters`); settable
        # between questions, e.g. `pipeline.filter = {"source": "*handbook/*"}`.
        self.filter = filter
        # Run on chunks new to the index, before they are embedded (contextual retrieval,
        # entity extraction); see `easyrag.enrichers`.
        self.enrichers = list(enrichers or [])
        # Trims retrieved passages before generation; see `easyrag.compressors`.
        self.compressor = compressor
        # Builds RAPTOR summary chunks per source while indexing; see `easyrag.raptor`.
        self.summarizer = summarizer
        # Show up to this many retrieved image chunks to the generator itself when answering
        # (it must be a vision model), not only their captions and descriptions; 0 = off.
        self.answer_images = answer_images
        # The settings that decide what chunks are (see `easyrag.factory.index_settings`), and
        # those the chunks held now were built with: they differ after loading an index built
        # with other settings, which `settings_changes` reports. None = not known.
        self.index_settings = index_settings
        self.built_with = index_settings
        self.chunks: list[Chunk] = []

    @classmethod
    def from_config(cls: type[P], config: Config | None = None, **overrides: Any) -> P:
        """Build the pipeline and all its components from config"""
        from easyrag.factory import build_components

        config = config or Config.load()
        return cls(**{**build_components(config), **cls.config_kwargs(config), **overrides})

    @classmethod
    def config_kwargs(cls, config: Config) -> dict[str, Any]:
        """Extra constructor arguments a subclass reads from config."""
        return {}

    def search_query(self, question: str) -> str:
        """The text used for retrieval. Subclasses may rewrite the question (see HyDE)."""
        return question

    @abstractmethod
    def run(self, question: str) -> RAGResponse:
        """Answer a single question."""

    def batch(self, questions: list[str], workers: int = 1) -> list[RAGResponse]:
        """Answer each question; `workers > 1` answers that many at once, in threads (useful
        with API models). Responses keep the order of `questions`."""
        if workers < 1:
            raise ValueError(f"workers must be at least 1, got {workers}")
        if workers == 1 or len(questions) < 2:
            return [self.run(q) for q in questions]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return map_in_context(pool, self.run, questions)

    def stream(self, question: str) -> tuple[list[RetrievedChunk], Iterator[str]]:
        """Return the contexts and an iterator over the answer text."""
        response = self.run(question)
        return response.contexts, iter([response.answer])

    # Async versions, for use from an event loop (a web server, a notebook). Each runs the
    # synchronous call in a worker thread (`asyncio.to_thread`, which keeps context variables
    # such as token usage tracking), so the loop is never blocked by a model or search call.

    async def arun(self, question: str) -> RAGResponse:
        """`run` without blocking the event loop."""
        return await asyncio.to_thread(self.run, question)

    async def abatch(self, questions: list[str], concurrency: int = 4) -> list[RAGResponse]:
        """Answer the questions with up to `concurrency` running at once; keeps their order."""
        if concurrency < 1:
            raise ValueError(f"concurrency must be at least 1, got {concurrency}")
        limit = asyncio.Semaphore(concurrency)

        async def one(question: str) -> RAGResponse:
            async with limit:
                return await self.arun(question)

        return list(await asyncio.gather(*(one(q) for q in questions)))

    async def astream(self, question: str) -> tuple[list[RetrievedChunk], AsyncIterator[str]]:
        """`stream` without blocking the event loop: the contexts, and the answer text as it
        is generated."""
        contexts, pieces = await asyncio.to_thread(self.stream, question)
        return contexts, _aiterate(pieces)

    def index(self, documents: list[Document]) -> int:
        """Split and index documents. Returns the number of chunks added.

        Chunk ids come from content, so chunks already indexed (re-indexing the same documents)
        are skipped instead of being stored, and retrieved, twice.
        """
        return self._add_chunks(self.splitter.split_documents(documents), documents)

    def update(self, documents: list[Document]) -> tuple[int, int]:
        """Index `documents`, replacing what is already indexed from the same source files.

        Use this to refresh a saved index after files change: chunks of a source that are not in
        its new version are removed, new ones are added, and a file whose content did not change
        is neither removed nor re-embedded. Returns `(chunks added, chunks removed)`.
        """
        new_chunks = self.splitter.split_documents(documents)
        new_ids = {c.id for c in new_chunks}
        sources = {_source_key(str(d.metadata.get("source", ""))) for d in documents} - {""}
        # RAPTOR summaries are never in `new_ids`; they are rebuilt below if their source changed
        stale = {
            c.id
            for c in self.chunks
            if _source_key(c.source) in sources and c.id not in new_ids and not is_summary(c)
        }
        changed = {_group_key(c) for c in self.chunks if c.id in stale}
        removed = self._remove_ids(stale, resummarize=False)
        return self._add_chunks(new_chunks, documents, changed), removed

    def remove(self, sources: Iterable[str]) -> int:
        """Remove every chunk from these source files. Returns the number of chunks removed."""
        keys = {_source_key(s) for s in sources} - {""}
        return self._remove_ids({c.id for c in self.chunks if _source_key(c.source) in keys})

    def clear(self) -> int:
        """Remove every chunk, so the next `index` builds with this pipeline's settings.
        Returns the number of chunks removed."""
        return self._remove_ids({c.id for c in self.chunks}, resummarize=False)

    def chunks_outside(self, root: str | Path) -> int:
        """How many chunks come from somewhere other than under `root`."""
        return sum(1 for c in self.chunks if not (c.source and _is_under(c.source, root)))

    def remove_missing(self, root: str | Path | None = None) -> int:
        """Remove chunks whose source file no longer exists (only under `root`, if given).

        Chunks without a source, e.g. documents indexed from strings, are kept.
        """
        sources = {c.source for c in self.chunks if c.source}  # check each file once, not per chunk
        missing = {
            source
            for source in sources
            if (root is None or _is_under(source, root)) and not Path(source).exists()
        }
        return self.remove(missing)

    def _add_chunks(
        self,
        candidates: list[Chunk],
        documents: list[Document] | None = None,
        changed_groups: set[str] | None = None,
    ) -> int:
        """Index the chunks not indexed yet. Chunk ids come from content, so this de-duplicates.

        Only these new chunks go through the enrichers, so unchanged files cost no LLM calls.
        With a summarizer, the RAPTOR summaries of every source that gained chunks (or is in
        `changed_groups`, having lost some) are rebuilt. Returns the number of chunks added,
        not counting summaries.
        """
        if not self.chunks:  # an empty index takes on this pipeline's settings
            self.built_with = self.index_settings
        seen = {c.id for c in self.chunks}
        chunks = []
        for chunk in candidates:
            if chunk.id not in seen:
                seen.add(chunk.id)
                chunks.append(chunk)
        if chunks and self.enrichers:
            by_id = {d.id: d for d in documents or []}
            for enricher in self.enrichers:
                chunks = enricher.enrich(chunks, by_id)
        self.retriever.add_chunks(chunks)
        self.chunks.extend(chunks)
        self._resummarize({_group_key(c) for c in chunks} | (changed_groups or set()))
        return len(chunks)

    def _remove_ids(self, ids: set[str], resummarize: bool = True) -> int:
        """Remove these chunks; returns how many, not counting RAPTOR summaries. Summaries of the
        sources that lost chunks are rebuilt, unless the caller will do it (`update`)."""
        if not ids:
            return 0
        removed = [c for c in self.chunks if c.id in ids]
        self.retriever.remove_chunks(ids)
        self.chunks = [c for c in self.chunks if c.id not in ids]
        if resummarize:
            self._resummarize({_group_key(c) for c in removed if not is_summary(c)})
        return sum(1 for c in removed if not is_summary(c))

    def _resummarize(self, groups: set[str]) -> None:
        """Replace the RAPTOR summaries of these sources with ones built from their current
        chunks (none, if a source has no chunks left)."""
        if not groups:
            return
        old = {c.id for c in self.chunks if is_summary(c) and _group_key(c) in groups}
        if old:  # also without a summarizer: an index built with raptor must not keep stale ones
            self.retriever.remove_chunks(old)
            self.chunks = [c for c in self.chunks if c.id not in old]
        if self.summarizer is None:
            return
        leaves: dict[str, list[Chunk]] = {}
        for chunk in self.chunks:
            if not is_summary(chunk) and _group_key(chunk) in groups:
                leaves.setdefault(_group_key(chunk), []).append(chunk)
        summaries = [s for key in sorted(leaves) for s in self.summarizer.build(leaves[key])]
        if summaries:
            self.retriever.add_chunks(summaries)
            self.chunks.extend(summaries)

    def images_for(self, contexts: list[RetrievedChunk]) -> tuple[list[ImageInput], list[int]]:
        """The images of the image chunks among `contexts` (at most `answer_images`), and their
        passage numbers (1-based, as in the prompt). Empty when `answer_images` is 0, the
        generator cannot read images, or no image file can be read."""
        if self.answer_images <= 0 or not self.generator.supports_images:
            return [], []
        images: list[ImageInput] = []
        numbers: list[int] = []
        for number, result in enumerate(contexts, start=1):
            if result.chunk.metadata.get(MODALITY_KEY) != IMAGE:
                continue
            image = read_image(str(result.chunk.metadata.get(IMAGE_PATH_KEY, "")))
            if image is not None:
                images.append(image)
                numbers.append(number)
                if len(images) >= self.answer_images:
                    break
        return images, numbers

    def generate_answer(self, prompt: str, contexts: list[RetrievedChunk]) -> str:
        """The generator's answer to `prompt`, which was built from `contexts`: with the
        contexts' images attached when `answer_images` is on (see `images_for`)."""
        images, numbers = self.images_for(contexts)
        if not images:
            return self.generator.generate(prompt, system=self.system_prompt)
        return self.generator.generate_with_images(
            _image_note(numbers) + prompt, images, system=self.system_prompt
        )

    def stream_generated_answer(self, prompt: str, contexts: list[RetrievedChunk]) -> Iterator[str]:
        """`generate_answer`, streamed."""
        images, numbers = self.images_for(contexts)
        if not images:
            return self.generator.stream(prompt, system=self.system_prompt)
        return self.generator.stream_with_images(
            _image_note(numbers) + prompt, images, system=self.system_prompt
        )

    def retrieve(self, query: str, question: str | None = None) -> list[RetrievedChunk]:
        """Search with `query`; rerank against `question` (default `query`).

        HyDE and iterative pipelines search with rewritten text, but the reranker should judge
        relevance to what the user actually asked.
        """
        if self.reranker is None:
            return self.compress(question or query, self.search(query, self.top_k))
        candidates = self.search(query, max(self.fetch_k, self.top_k))
        return self.compress(
            question or query, self.reranker.rerank(question or query, candidates, self.top_k)
        )

    def compress(self, question: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """`results` trimmed by `self.compressor` (unchanged without one)."""
        if self.compressor is None or not results:
            return results
        return self.compressor.compress(question, results)

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """One retriever call with `self.filter` applied, without reranking."""
        if self.filter is None:  # custom retrievers may predate the filter argument
            return self.retriever.retrieve(query, top_k)
        return self.retriever.retrieve(query, top_k, filter=self.filter)

    def retrieve_for(self, question: str) -> list[RetrievedChunk]:
        """The contexts for `question`, retrieved the way this pipeline searches.

        Defaults to one search with `search_query`; multi-query overrides it to search with
        several rewrites. The evaluator's retrieval-only mode uses this too.
        """
        return self.retrieve(self.search_query(question), question)

    def save(self, path: str | Path) -> None:
        """Write the index to the directory `path`.

        Every file is written under a temporary name first and only then renamed into place
        (manifest last), so an interrupted save leaves the previous index readable; `load`
        re-embeds if the chunks and vectors on disk still disagree.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        staged: list[tuple[Path, Path]] = []

        def stage(name: str) -> Path:
            tmp = path / f".{name}.tmp"
            staged.append((tmp, path / name))
            return tmp

        try:
            with open(stage("chunks.jsonl"), "w", encoding="utf-8") as f:
                for chunk in self.chunks:
                    f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")
            embeddings = []
            vector_retrievers = self._vector_retrievers()
            for i, retriever in enumerate(vector_retrievers):
                retriever.vectorstore.save(stage(f"vectors_{i}.npz"))
                embeddings.append(retriever.embeddings.name)
            manifest = {
                "version": INDEX_FORMAT_VERSION,
                "num_chunks": len(self.chunks),
                "embeddings": embeddings,
            }
            if self.built_with is not None:
                manifest["settings"] = self.built_with
            stage("manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            for tmp, final in staged:
                os.replace(tmp, final)
        finally:
            for tmp, _ in staged:
                tmp.unlink(missing_ok=True)

        # Vector files of retrievers this pipeline no longer has, and version-1 JSON files.
        for stale in path.glob("vectors_*"):
            if stale.name not in {f"vectors_{i}.npz" for i in range(len(vector_retrievers))}:
                stale.unlink(missing_ok=True)

    def load(self, path: str | Path) -> int:
        """Load a saved index into this (empty) pipeline. Returns the number of chunks."""
        if self.chunks:
            raise RuntimeError(
                f"Pipeline already holds {len(self.chunks)} chunks; load() into a fresh pipeline"
            )
        path = Path(path)
        manifest_path = path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No index found at {path}. Create one with `save()` first.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        version = manifest.get("version", 1)
        if not isinstance(version, int) or version > INDEX_FORMAT_VERSION:
            raise ValueError(
                f"The index at {path} has format version {version!r}, but this version of "
                f"easyrag reads up to {INDEX_FORMAT_VERSION}. Upgrade easyrag or re-index."
            )
        with open(path / "chunks.jsonl", encoding="utf-8") as f:
            chunks = [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
        by_id = {c.id: c for c in chunks}
        saved_embeddings: list[str] = manifest.get("embeddings", [])
        saved_settings = manifest.get("settings")
        self.built_with = saved_settings if isinstance(saved_settings, dict) else None

        vector_retrievers = self._vector_retrievers()
        for i, retriever in enumerate(vector_retrievers):
            vectors_path = _vectors_file(path, i)
            same_model = (
                i < len(saved_embeddings) and saved_embeddings[i] == retriever.embeddings.name
            )
            # Vectors for exactly the saved chunks, or the files are out of step (e.g. an index
            # written by an older, non-atomic save that was interrupted): then re-embed.
            if (
                vectors_path is not None
                and same_model
                and _same_ids(read_vector_ids(vectors_path), chunks)
            ):
                try:
                    retriever.vectorstore.load(vectors_path, by_id)
                    continue
                except VectorsUnavailable:  # e.g. a database that no longer holds them
                    pass
            retriever.vectorstore.clear()
            retriever.add_chunks(chunks)  # different model, or vectors unusable: re-embed

        for leaf in self.retriever.leaves():
            if leaf not in vector_retrievers:
                leaf.add_chunks(chunks)  # BM25 and other lexical indexes are cheap to rebuild

        self.chunks.extend(chunks)

        changes = self.settings_changes()
        if changes:
            shown = ", ".join(f"{k}: {old!r} -> {new!r}" for k, (old, new) in changes.items())
            warnings.warn(
                IndexSettingsWarning(
                    f"The index at {path} was built with other settings ({shown}); its chunks "
                    "are the old ones. Re-index the documents to use the new settings."
                ),
                stacklevel=2,
            )
        return len(chunks)

    def settings_changes(self) -> dict[str, tuple[Any, Any]]:
        """Settings that differ between the chunks held and this pipeline's config, as
        `{"splitter.chunk_size": (built with, configured)}`; empty when they agree or either
        side is unknown (an index saved before settings were recorded, or a pipeline built
        without `from_config`)."""
        built, now = self.built_with, self.index_settings
        if built is None or now is None:
            return {}
        return {
            key: (built.get(key), now.get(key))
            for key in sorted(built.keys() | now.keys())
            if built.get(key) != now.get(key)
        }

    def _vector_retrievers(self) -> list[VectorRetriever]:
        return [r for r in self.retriever.leaves() if isinstance(r, VectorRetriever)]


_DONE = object()


async def _aiterate(pieces: Iterator[str]) -> AsyncIterator[str]:
    """Yield from a blocking iterator, fetching each item in a worker thread."""
    while True:
        piece = await asyncio.to_thread(next, pieces, _DONE)
        if piece is _DONE:
            return
        yield piece  # type: ignore[misc]


def merge_contexts(
    existing: list[RetrievedChunk], new: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """Union of two result lists, de-duplicated by chunk id (keeping the best score), best first."""
    best: dict[str, RetrievedChunk] = {}
    for r in [*existing, *new]:
        if r.chunk.id not in best or r.score > best[r.chunk.id].score:
            best[r.chunk.id] = r
    return sorted(best.values(), key=lambda r: -r.score)


def _image_note(numbers: list[int]) -> str:
    """Tells the model which passages the attached images belong to."""
    passages = ", ".join(f"[{n}]" for n in numbers)
    noun = "image is passage" if len(numbers) == 1 else "images are passages"
    return f"The attached {noun} {passages}, in that order.\n\n"


def _group_key(chunk: Chunk) -> str:
    """What RAPTOR summarizes together: a source file, else the one document."""
    return _source_key(chunk.source) or f"document:{chunk.document_id}"


def _source_key(source: str) -> str:
    """Compare sources as absolute, case-normalized paths, so "docs/a.md" matches "./docs/a.md"
    (and the backslash spelling on Windows)."""
    return os.path.normcase(os.path.abspath(source)) if source else ""


def _is_under(source: str, root: str | Path) -> bool:
    key, prefix = _source_key(source), _source_key(str(root))
    return key == prefix or key.startswith(prefix.rstrip(os.sep) + os.sep)


def _same_ids(ids: list[str], chunks: list[Chunk]) -> bool:
    return len(ids) == len(chunks) and set(ids) == {c.id for c in chunks}


def _vectors_file(index_dir: Path, i: int) -> Path | None:
    """The saved vectors of the i-th vector retriever: .npz, or .json from format version 1."""
    for suffix in (".npz", ".json"):
        candidate = index_dir / f"vectors_{i}{suffix}"
        if candidate.exists():
            return candidate
    return None
