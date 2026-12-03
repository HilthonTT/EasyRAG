"""Loaders for tabular and structured files: CSV / TSV, JSON and JSON Lines.

Each row or record becomes its own `Document`, written as `key: value` lines, so a question about
one row retrieves that row, and its field names are part of the text that is searched.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from easyrag.loaders.base import BaseLoader
from easyrag.schema import Document


class CSVLoader(BaseLoader):
    """One document per row of a CSV or TSV file whose first row names the columns.

    Content is `column: value` lines (empty cells left out); `metadata["row"]` is the 1-based
    data row. The delimiter is a tab for `.tsv` files and a comma otherwise.
    """

    def __init__(
        self, path: str | Path, delimiter: str | None = None, encoding: str = "utf-8-sig"
    ) -> None:
        self.path = Path(path)
        self.delimiter = delimiter or ("\t" if self.path.suffix.lower() == ".tsv" else ",")
        self.encoding = encoding  # utf-8-sig drops the byte-order mark Excel writes

    def load(self) -> list[Document]:
        documents = []
        with open(self.path, encoding=self.encoding, errors="replace", newline="") as f:
            reader = csv.reader(f, delimiter=self.delimiter)
            header = next(reader, None)
            if header is None:
                return []
            columns = [name.strip() or f"column {i}" for i, name in enumerate(header, start=1)]
            rows = (row for row in reader if row)  # csv gives [] for a blank line
            for row_number, row in enumerate(rows, start=1):
                lines = [
                    f"{columns[i] if i < len(columns) else f'column {i + 1}'}: {value.strip()}"
                    for i, value in enumerate(row)
                    if value.strip()
                ]
                if lines:
                    metadata = {"source": str(self.path), "row": row_number}
                    documents.append(Document(content="\n".join(lines), metadata=metadata))
        return documents


class JSONLoader(BaseLoader):
    """A `.json` file, or a `.jsonl` / `.ndjson` file with one JSON value per line.

    A top-level JSON array, and every line of a JSON Lines file, gives one document per item
    (`metadata["record"]`, 1-based); any other JSON value is one document. Nested values are
    flattened to `path.to[0].key: value` lines.
    """

    def __init__(self, path: str | Path, encoding: str = "utf-8-sig") -> None:
        self.path = Path(path)
        self.encoding = encoding

    def load(self) -> list[Document]:
        text = self.path.read_text(encoding=self.encoding, errors="replace")
        records: list[tuple[int | None, Any]] = []
        if self.path.suffix.lower() in (".jsonl", ".ndjson"):
            # Only a newline ends a record: splitlines() would also split on U+2028, U+0085
            # and others, which are legal unescaped inside JSON strings.
            for line_number, line in enumerate(text.split("\n"), start=1):
                if not line.strip():
                    continue
                try:
                    records.append((line_number, json.loads(line)))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{self.path}: line {line_number} is not JSON: {e}") from e
        else:
            if not text.strip():
                return []
            data = json.loads(text)
            if not isinstance(data, list):
                return self._documents([(None, data)])
            records.extend(enumerate(data, start=1))
        return self._documents(records)

    def _documents(self, records: list[tuple[int | None, Any]]) -> list[Document]:
        documents = []
        for record, value in records:
            content = "\n".join(_flatten(value))
            if content.strip():
                metadata: dict[str, Any] = {"source": str(self.path)}
                if record is not None:
                    metadata["record"] = record
                documents.append(Document(content=content, metadata=metadata))
        return documents


def _flatten(value: Any, path: str = "") -> Iterator[str]:
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _flatten(item, f"{path}.{key}" if path else str(key))
    elif isinstance(value, list):
        if all(not isinstance(v, dict | list) for v in value):  # a list of scalars on one line
            if value:
                yield _line(path, ", ".join(_scalar(v) for v in value))
        else:
            for i, item in enumerate(value):
                yield from _flatten(item, f"{path}[{i}]")
    elif value is not None and value != "":
        yield _line(path, _scalar(value))


def _line(path: str, text: str) -> str:
    return f"{path}: {text}" if path else text


def _scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)
