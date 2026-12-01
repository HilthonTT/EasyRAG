"""Chunk enrichers: add LLM-written information to chunks once, while indexing.

The pipeline runs its enrichers on chunks that are new to the index (`BasePipeline.enrichers`),
before they are embedded, and saves the result with the index. So loading an index, or
`easyrag index --update` on unchanged files, never calls the LLM again. An enriched chunk keeps
the id of the chunk it came from, so incremental updates still recognise it.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from easyrag.generators.base import BaseGenerator, map_in_context
from easyrag.schema import Chunk, Document

CONTEXT_PROMPT = """<document>
{document}
</document>

Here is a chunk from that document:
<chunk>
{chunk}
</chunk>

Write one or two short sentences that situate this chunk within the overall document, to improve \
search retrieval of the chunk (name the document's subject and what this part is about). Answer \
with only those sentences."""

ENTITY_PROMPT = """List the named entities in the passage: people, organizations, teams, \
products, places, projects, policies, events and technical terms that someone might search for. \
Write one per line, as they appear in the passage, with no numbering or explanation. If there \
are none, reply NONE.

Passage:
{chunk}"""

CONTEXT_KEY = "context"
ENTITIES_KEY = "entities"


class BaseEnricher(ABC):
    @abstractmethod
    def enrich(self, chunks: list[Chunk], documents: Mapping[str, Document]) -> list[Chunk]:
        """Return `chunks` (same order and ids), enriched. `documents` maps document id to the
        document each chunk came from, when it is known."""


class _ParallelEnricher(BaseEnricher):
    def __init__(self, generator: BaseGenerator, workers: int = 4) -> None:
        self.generator = generator
        self.workers = max(1, workers)

    def enrich(self, chunks: list[Chunk], documents: Mapping[str, Document]) -> list[Chunk]:
        def one(chunk: Chunk) -> Chunk:
            return self.enrich_one(chunk, documents.get(chunk.document_id))

        if self.workers == 1 or len(chunks) < 2:
            return [one(c) for c in chunks]
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            return map_in_context(pool, one, chunks)

    @abstractmethod
    def enrich_one(self, chunk: Chunk, document: Document | None) -> Chunk: ...


class ContextualEnricher(_ParallelEnricher):
    """Contextual retrieval (Anthropic, 2024): an LLM writes a sentence or two placing each chunk
    in its document ("This section of the ACME handbook covers parental leave ..."), which is
    put in front of the chunk's text before it is embedded and indexed for BM25.

    A chunk that says "It lasts 16 weeks" then also matches "how long is parental leave". The
    context is kept in `metadata["context"]` too. It costs one LLM call per chunk, with the
    document in the prompt (cut to `max_document_chars` around the chunk); turn on `cache.llm`
    so re-indexing does not pay again.
    """

    def __init__(
        self, generator: BaseGenerator, workers: int = 4, max_document_chars: int = 20000
    ) -> None:
        super().__init__(generator, workers)
        self.max_document_chars = max_document_chars

    def enrich_one(self, chunk: Chunk, document: Document | None) -> Chunk:
        if document is None or not document.content.strip():
            return chunk
        prompt = CONTEXT_PROMPT.format(
            document=_window(document.content, chunk.content, self.max_document_chars),
            chunk=chunk.content,
        )
        context = " ".join(self.generator.generate(prompt).split())
        if not context:
            return chunk
        return replace(
            chunk,
            content=f"{context}\n\n{chunk.content}",
            metadata={**chunk.metadata, CONTEXT_KEY: context},
        )


class EntityEnricher(_ParallelEnricher):
    """An LLM lists the named entities of each chunk into `metadata["entities"]`, for
    `GraphRetriever` (`retriever.graph_entities: llm`). Better than the built-in heuristic on
    lowercase terms and entities spelled in several ways, at one LLM call per chunk."""

    def enrich_one(self, chunk: Chunk, document: Document | None) -> Chunk:
        reply = self.generator.generate(ENTITY_PROMPT.format(chunk=chunk.content))
        return replace(chunk, metadata={**chunk.metadata, ENTITIES_KEY: parse_entities(reply)})


def parse_entities(reply: str) -> list[str]:
    """Entity names from an LLM reply with one per line (bullets and numbering removed)."""
    entities: list[str] = []
    seen: set[str] = set()
    for line in reply.splitlines():
        name = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip("\"'`").strip()
        if not name or name.upper() == "NONE" or len(name) > 80:
            continue
        if name.casefold() not in seen:
            seen.add(name.casefold())
            entities.append(name)
    return entities


def _window(document: str, chunk: str, limit: int) -> str:
    """`document`, or the `limit` characters of it centred on where `chunk` appears."""
    if len(document) <= limit:
        return document
    position = document.find(chunk[:200])
    if position < 0:  # the chunk may start with a heading line the document lacks
        tail = document.find(chunk[-200:])
        position = max(tail + len(chunk[-200:]) - len(chunk), 0) if tail >= 0 else -1
    center = position + len(chunk) // 2 if position >= 0 else 0
    start = max(0, min(center - limit // 2, len(document) - limit))
    return document[start : start + limit]
