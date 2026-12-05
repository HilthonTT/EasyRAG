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
from pathlib import Path

from easyrag.generators.base import BaseGenerator, ImageInput, map_in_context
from easyrag.multimodal import (
    CAPTION_KEY,
    DESCRIPTION_KEY,
    EQUATION,
    IMAGE,
    IMAGE_PATH_KEY,
    MAX_IMAGE_BYTES,
    MODALITY_KEY,
    SURROUNDING_KEY,
    TABLE,
    image_media_type,
)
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

KEYWORD_PROMPT = """List the {count} most important keywords or short key phrases of the \
passage: the terms someone searching for it would type, including synonyms the passage does not \
use itself. Write one per line, with no numbering or explanation.

Passage:
{chunk}"""

QUESTION_PROMPT = """Write {count} different questions that the passage answers, the way a \
user would ask them. Write one per line, with no numbering or answers.

Passage:
{chunk}"""

TABLE_PROMPT = """{context}Here is a table from {source}:
<table>
{content}
</table>

Describe this table for a search index in two to four sentences: what it is about, what its \
rows and columns hold, and the main facts, figures or trends in it (name the key values). \
Answer with only the description."""

EQUATION_PROMPT = """{context}Here is an equation from {source}:
<equation>
{content}
</equation>

Explain this equation for a search index in one to three sentences: what it states or \
computes, what its symbols stand for (as far as the context says) and what it is used for. \
Answer with only the explanation."""

IMAGE_PROMPT = """{context}The image above is from {source}{caption}.

Describe it for a search index in two to four sentences: what it shows (diagram, chart, photo, \
screenshot, ...), any text, labels, numbers or data in it, and what it tells the reader. \
Answer with only the description."""

CONTEXT_KEY = "context"
ENTITIES_KEY = "entities"
KEYWORDS_KEY = "keywords"
QUESTIONS_KEY = "questions"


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


class _ListEnricher(_ParallelEnricher):
    """An LLM writes up to `count` lines about each chunk (`prompt`), stored in
    `metadata[key]` and appended to the chunk's text under `label`, so embeddings and BM25 match
    them (RAGFlow's auto-keywords / auto-questions)."""

    prompt: str
    key: str
    label: str

    def __init__(self, generator: BaseGenerator, count: int = 5, workers: int = 4) -> None:
        super().__init__(generator, workers)
        if count < 1:
            raise ValueError("count must be at least 1")
        self.count = count

    def enrich_one(self, chunk: Chunk, document: Document | None) -> Chunk:
        reply = self.generator.generate(self.prompt.format(count=self.count, chunk=chunk.content))
        items = parse_entities(reply, max_length=200)[: self.count]
        if not items:
            return chunk
        return replace(
            chunk,
            content=f"{chunk.content}\n\n{self.label}: {self.join(items)}",
            metadata={**chunk.metadata, self.key: items},
        )

    @staticmethod
    def join(items: list[str]) -> str:
        return "; ".join(items)


class KeywordEnricher(_ListEnricher):
    """Adds LLM-chosen keywords, synonyms included, to each chunk: "Keywords: PTO; vacation; ...".
    A question using a word the chunk never says ("vacation" for "paid leave") then still finds
    it by BM25, and its embedding moves closer. One LLM call per chunk."""

    prompt = KEYWORD_PROMPT
    key = KEYWORDS_KEY
    label = "Keywords"


class QuestionEnricher(_ListEnricher):
    """Adds questions the chunk answers: "Questions: How long is parental leave? ...". Users ask
    questions, and a question matches another question better than it matches the statement
    answering it (as in HyDE, but paid once while indexing, not per query). One LLM call per
    chunk."""

    prompt = QUESTION_PROMPT
    key = QUESTIONS_KEY
    label = "Questions"

    @staticmethod
    def join(items: list[str]) -> str:
        return " ".join(items)


class ElementDescriber(_ParallelEnricher):
    """An LLM describes each table and equation chunk, and a vision model each image chunk
    (`multimodal.describe`; see `easyrag.multimodal`), as RAG-Anything does.

    The description goes right after the chunk's label line ("Table 2: Office locations"), so
    "which office is the largest" can find a table that only holds names and numbers, and an
    image is searchable by what it shows rather than its file name. It is also kept in
    `metadata["description"]`. Text chunks pass through unchanged. One LLM call per element;
    an image that is missing or too large is left as it is.
    """

    def __init__(
        self,
        generator: BaseGenerator,
        vision: BaseGenerator | None = None,
        workers: int = 4,
    ) -> None:
        super().__init__(generator, workers)
        self.vision = vision or generator

    def enrich_one(self, chunk: Chunk, document: Document | None) -> Chunk:
        modality = chunk.metadata.get(MODALITY_KEY)
        if modality not in (TABLE, EQUATION, IMAGE) or chunk.metadata.get(DESCRIPTION_KEY):
            return chunk
        surrounding = str(chunk.metadata.get(SURROUNDING_KEY, ""))
        context = f"<context>\n{surrounding}\n</context>\n\n" if surrounding else ""
        source = Path(chunk.source).name or "a document"
        if modality == IMAGE:
            image = _read_image(str(chunk.metadata.get(IMAGE_PATH_KEY, "")))
            if image is None:
                return chunk
            caption = chunk.metadata.get(CAPTION_KEY)
            prompt = IMAGE_PROMPT.format(
                context=context,
                source=source,
                caption=f', captioned "{caption}"' if caption else "",
            )
            reply = self.vision.generate_with_images(prompt, [image])
        else:
            template = TABLE_PROMPT if modality == TABLE else EQUATION_PROMPT
            reply = self.generator.generate(
                template.format(context=context, source=source, content=chunk.content)
            )
        description = " ".join(reply.split())
        if not description:
            return chunk
        label, _, body = chunk.content.partition("\n")
        content = f"{label}\n{description}" + (f"\n\n{body}" if body else "")
        metadata = {**chunk.metadata, DESCRIPTION_KEY: description}
        return replace(chunk, content=content, metadata=metadata)


def _read_image(path: str) -> ImageInput | None:
    media_type = image_media_type(path) if path else None
    if media_type is None:
        return None
    try:
        if Path(path).stat().st_size > MAX_IMAGE_BYTES:
            return None
        return media_type, Path(path).read_bytes()
    except OSError:
        return None


def parse_entities(reply: str, max_length: int = 80) -> list[str]:
    """Entity names from an LLM reply with one per line (bullets and numbering removed)."""
    entities: list[str] = []
    seen: set[str] = set()
    for line in reply.splitlines():
        name = re.sub(r"^\s*(?:[-*•]|\d+[.)](?=\s))\s*", "", line).strip().strip("\"'`").strip()
        if not name or name.upper() == "NONE" or len(name) > max_length:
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
