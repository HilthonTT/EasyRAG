from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Collection

from easyrag.enrichers import ENTITIES_KEY
from easyrag.filters import MetadataFilter, compile_filter
from easyrag.retrievers.base import BaseRetriever
from easyrag.schema import Chunk, RetrievedChunk
from easyrag.text import STOPWORDS

# A capitalized word ("Nimbus", "O'Brien", "AT&T") or a code with a digit ("SKU-42", "v2", "2024").
_WORD = r"(?:[A-Z][\w&'-]*\w|[A-Z]|[A-Za-z]*\d[\w.-]*\w|\d)"
_CANDIDATE_RE = re.compile(rf"(?<![\w-]){_WORD}(?:[ \t]+{_WORD})*(?![\w-])")
_NORMALIZE_RE = re.compile(r"[^\w&'-]+")
_LIST_MARKER_RE = re.compile(r"(?:[-*+>#|]+|\d+[.)])[ \t]*$")


def normalize_entity(name: str) -> str:
    return " ".join(_NORMALIZE_RE.sub(" ", name.casefold()).split())


def _starts_sentence(text: str, start: int) -> bool:
    before = _LIST_MARKER_RE.sub("", text[max(0, start - 16) : start]).rstrip(" \t")
    if not before:
        return start <= 16 or not text[max(0, start - 16) : start].strip(" \t")
    return before[-1] in ".!?:\n"


def entity_candidates(text: str) -> tuple[list[str], list[str]]:
    """`(entities, maybe)`: entity-like phrases in `text`, found without a model.

    Entities are runs of capitalized words ("Nimbus Pro", "Berlin Office"), codes with digits
    ("SKU-42", "2024") and acronyms ("HR"); leading stopwords are dropped ("The Nimbus Team" ->
    "Nimbus Team"). A single capitalized word that starts a sentence ("Employees get ...",
    "Platform builds ...") may only be capitalized for that reason: it is in `maybe`, unless the
    same text also capitalizes it mid-sentence. `GraphRetriever` counts a `maybe` word once
    another chunk confirms it.
    """
    found: list[tuple[str, bool]] = []
    mid_sentence: set[str] = set()
    for match in _CANDIDATE_RE.finditer(text):
        words = match.group(0).split()
        dropped = False
        while words and words[0].casefold() in STOPWORDS:
            words.pop(0)
            dropped = True
        if not words:
            continue
        if words[0].isdigit() and len(words[0]) < 4 and len(words) == 1:
            continue  # "3 days": a small number is not an entity, a year is
        phrase = " ".join(words)
        at_start = not dropped and _starts_sentence(text, match.start())
        # Only a lone ordinary word can be capitalized just for starting a sentence; codes
        # ("SKU-42") and acronyms ("HR") are entities wherever they are.
        plain_word = len(words) == 1 and not any(ch.isdigit() for ch in phrase)
        plain_word = plain_word and not (len(phrase) > 1 and phrase.isupper())
        found.append((phrase, at_start and plain_word))
        if not at_start:
            mid_sentence.add(phrase)
    entities: list[str] = []
    maybe: list[str] = []
    seen: set[str] = set()
    for phrase, ambiguous in found:
        key = normalize_entity(phrase)
        if key and key not in seen:
            seen.add(key)
            (maybe if ambiguous and phrase not in mid_sentence else entities).append(phrase)
    return entities, maybe


def heuristic_entities(text: str) -> list[str]:
    """The confident entities of `text` (see `entity_candidates`). Lowercase terms are missed:
    use the LLM extractor (`retriever.graph_entities: llm`) for those."""
    return entity_candidates(text)[0]


class GraphRetriever(BaseRetriever):
    """Retrieve through an entity graph: chunks are linked by the entities they mention.

    A chunk's entities come from `metadata["entities"]` (written by `EntityEnricher`, see
    `retriever.graph_entities: llm`), else from `extractor`, else from `entity_candidates`.
    Two entities are neighbours when they appear in the same chunk.

    A query is matched against the known entity names. Chunks mentioning a matched entity score
    its IDF; with `hops=1` (the default), chunks mentioning a neighbour of a matched entity also
    score, at `hop_decay` times its IDF (and with `hops=2`, neighbours of those neighbours at
    `hop_decay ** 2`, and so on). That second step finds passages that never name what the
    question asks about: "Who leads the team that builds Nimbus?" reaches the chunk about the
    Platform team's lead through the chunk saying Platform builds Nimbus. Use it next to BM25
    and vectors (`retriever.graph: true` fuses it into hybrid search), not alone.
    """

    def __init__(
        self,
        top_k: int = 4,
        hops: int = 1,
        hop_decay: float = 0.5,
        max_neighbors: int = 10,
        extractor: Callable[[str], list[str]] | None = None,
    ) -> None:
        super().__init__(top_k)
        self.hops = max(0, hops)
        self.hop_decay = hop_decay
        self.max_neighbors = max_neighbors
        self.extractor = extractor
        self._reset()

    def _reset(self) -> None:
        self.chunks: list[Chunk] = []
        self._entities: list[set[str]] = []  # per chunk: certain entities
        self._maybe: list[set[str]] = []  # per chunk: sentence-initial words, if confirmed
        self._mentions: defaultdict[str, set[int]] = defaultdict(set)
        self._maybe_mentions: defaultdict[str, set[int]] = defaultdict(set)
        self._longest = 1  # words in the longest entity name, bounds query matching

    def candidates_of(self, chunk: Chunk) -> tuple[list[str], list[str]]:
        stored = chunk.metadata.get(ENTITIES_KEY)
        if isinstance(stored, list):
            return [str(e) for e in stored], []
        if self.extractor is not None:
            return self.extractor(chunk.content), []
        return entity_candidates(chunk.content)

    def add_chunks(self, chunks: list[Chunk]) -> None:
        for chunk in chunks:
            index = len(self.chunks)
            certain, maybe = (
                {key for key in map(normalize_entity, names) if key}
                for names in self.candidates_of(chunk)
            )
            maybe -= certain
            self.chunks.append(chunk)
            self._entities.append(certain)
            self._maybe.append(maybe)
            for entity in certain:
                self._mentions[entity].add(index)
                self._longest = max(self._longest, len(entity.split()))
            for entity in maybe:
                self._maybe_mentions[entity].add(index)

    def remove_chunks(self, chunk_ids: Collection[str]) -> None:
        ids = set(chunk_ids)
        kept = [c for c in self.chunks if c.id not in ids]
        if len(kept) == len(self.chunks):
            return
        self._reset()
        self.add_chunks(kept)

    def chunks_mentioning(self, entity: str) -> set[int]:
        """Positions of the chunks that mention `entity`, counting unconfirmed mentions only
        once some chunk names it for certain."""
        certain = self._mentions.get(entity)
        if not certain:
            return set()
        return certain | self._maybe_mentions.get(entity, set())

    def entities_in(self, index: int) -> set[str]:
        return self._entities[index] | {e for e in self._maybe[index] if self._mentions.get(e)}

    def neighbors(self, entity: str) -> Counter[str]:
        """Entities sharing a chunk with `entity`, with how many chunks they share."""
        counts: Counter[str] = Counter()
        for i in self.chunks_mentioning(entity):
            counts.update(self.entities_in(i) - {entity})
        return counts

    def query_entities(self, query: str) -> set[str]:
        """Known entities named in `query` (any word n-gram that is an entity name)."""
        words = normalize_entity(query).split()
        found = set()
        for n in range(1, self._longest + 1):
            for i in range(len(words) - n + 1):
                gram = " ".join(words[i : i + n])
                if self._mentions.get(gram) and gram not in STOPWORDS:
                    found.add(gram)
        return found

    def retrieve(
        self, query: str, top_k: int | None = None, filter: MetadataFilter | None = None
    ) -> list[RetrievedChunk]:
        n = len(self.chunks)
        seeds = self.query_entities(query)
        if not n or not seeds:
            return []

        mentions: dict[str, set[int]] = {}  # chunks_mentioning builds a set: once per entity

        def mentioning(entity: str) -> set[int]:
            if entity not in mentions:
                mentions[entity] = self.chunks_mentioning(entity)
            return mentions[entity]

        def idf(entity: str) -> float:
            return math.log(1 + n / max(1, len(mentioning(entity))))

        scores: defaultdict[int, float] = defaultdict(float)
        for entity in seeds:
            weight = idf(entity)
            for i in mentioning(entity):
                scores[i] += weight
        hop_weights: dict[str, float] = {}
        reached, frontier = set(seeds), set(seeds)
        for hop in range(1, self.hops + 1):
            decay = self.hop_decay**hop  # each further hop counts `hop_decay` times less
            found: set[str] = set()
            for entity in sorted(frontier):
                # Ties broken by name, so results don't depend on the process's hash seed.
                counts = self.neighbors(entity).items()
                ranked = sorted(counts, key=lambda kv: (-kv[1], kv[0]))[: self.max_neighbors]
                for neighbor, _ in ranked:
                    if neighbor not in reached:
                        weight = decay * idf(neighbor)
                        hop_weights[neighbor] = max(hop_weights.get(neighbor, 0.0), weight)
                        found.add(neighbor)
            if not found:
                break
            reached |= found
            frontier = found
        if hop_weights:
            for neighbor, weight in hop_weights.items():
                for i in mentioning(neighbor):
                    scores[i] += weight

        predicate = compile_filter(filter)
        if predicate is not None:
            scores = defaultdict(
                float, {i: s for i, s in scores.items() if predicate(self.chunks[i])}
            )
        best = heapq.nlargest(top_k or self.top_k, scores.items(), key=lambda kv: (kv[1], -kv[0]))
        return [RetrievedChunk(self.chunks[i], score) for i, score in best]
