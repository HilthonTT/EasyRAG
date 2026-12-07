from __future__ import annotations

import re

# Apostrophes only inside a word ("don't"), so quoted words ('Paris') match their plain form.
_TOKEN_RE = re.compile(r"\w+(?:'\w+)*", re.UNICODE)

# A short English stopword list; enough to keep BM25 and hashing embeddings from matching on glue.
_STOPWORDS_TEXT = """
a an and are as at be but by can do does for from has have how i if in into is it its me my not
of on or our so than that the their them then there these they this to was we were what when where
which who why will with you your
"""
STOPWORDS = frozenset(_STOPWORDS_TEXT.split())


def tokenize(text: str, remove_stopwords: bool = True, stem: bool = False) -> list[str]:
    """Lowercase word tokens of `text`; `stem` reduces each to its Porter stem (English), so
    "returns" and "returned" become the same token."""
    tokens = [t.lower() for t in _TOKEN_RE.findall(text)]
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if stem:
        from easyrag.stemmer import stem as porter

        tokens = [porter(t) for t in tokens]
    return tokens


# A sentence ends at ., ! or ? followed by whitespace, or at a line break (list items, headings and
# table rows are units of their own). Abbreviations like "e.g. this" do split; for chunking and
# compression a sentence that is slightly too short costs little.
_SENTENCE_BREAK_RE = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\s*\n\s*")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """`(start, end)` offsets of the sentences in `text`, without surrounding whitespace.

    Offsets rather than strings, so callers can cut runs of sentences out of the original text
    and keep its line breaks and spacing.
    """
    spans: list[tuple[int, int]] = []
    start = 0
    for match in _SENTENCE_BREAK_RE.finditer(text):
        end = match.start() + len(match.group(0).strip())  # keeps closing quotes and brackets
        _add_span(text, start, end, spans)
        start = match.end()
    _add_span(text, start, len(text), spans)
    return spans


def _add_span(text: str, start: int, end: int, spans: list[tuple[int, int]]) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start < end:
        spans.append((start, end))


def split_sentences(text: str) -> list[str]:
    """The sentences of `text` (see `sentence_spans`)."""
    return [text[start:end] for start, end in sentence_spans(text)]
