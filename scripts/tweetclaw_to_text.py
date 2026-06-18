#!/usr/bin/env python3
"""Extract tweet text from TweetClaw JSON, JSONL, NDJSON, or CSV exports."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Iterable

TEXT_FIELDS = (
    "text",
    "full_text",
    "fullText",
    "tweetText",
    "tweet_text",
    "content",
    "body",
    "rawContent",
)

CONTAINER_FIELDS = (
    "tweets",
    "data",
    "items",
    "results",
    "records",
    "posts",
)

NESTED_FIELDS = (
    "tweet",
    "post",
    "legacy",
)

WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    return WHITESPACE_RE.sub(" ", value).strip()


def text_from_mapping(record: dict[str, Any]) -> str | None:
    for field in TEXT_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            normalized = normalize_text(value)
            if normalized:
                return normalized

    for field in NESTED_FIELDS:
        value = record.get(field)
        if isinstance(value, dict):
            nested = text_from_mapping(value)
            if nested is not None:
                return nested

    return None


def iter_json_records(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, list):
        for item in value:
            yield from iter_json_records(item)
        return

    if not isinstance(value, dict):
        return

    direct_text = text_from_mapping(value)
    if direct_text is not None:
        yield value
        return

    for field in CONTAINER_FIELDS:
        nested = value.get(field)
        if isinstance(nested, list):
            for item in nested:
                yield from iter_json_records(item)


def read_json(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return collect_text(iter_json_records(data))


def read_json_lines(path: Path) -> list[str]:
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON on line {line_number}: {error}") from error
        records.extend(iter_json_records(value))
    return collect_text(records)


def read_csv(path: Path) -> list[str]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames is None:
            return []
        return collect_text(dict(row) for row in reader)


def collect_text(records: Iterable[dict[str, Any]]) -> list[str]:
    texts: list[str] = []
    seen: set[str] = set()

    for record in records:
        text = text_from_mapping(record)
        if text is None or text in seen:
            continue
        seen.add(text)
        texts.append(text)

    return texts


def read_export(path: Path) -> list[str]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv(path)

    if suffix in {".jsonl", ".ndjson"}:
        return read_json_lines(path)

    if suffix == ".json":
        return read_json(path)

    try:
        return read_json_lines(path)
    except ValueError:
        return read_json(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract tweet text from TweetClaw JSON, JSONL, NDJSON, or CSV exports.",
    )
    parser.add_argument("input", type=Path, help="TweetClaw export file")
    parser.add_argument("output", type=Path, help="Output text file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.is_file():
        raise SystemExit(f"Input file not found: {args.input}")

    texts = read_export(args.input)
    if not texts:
        raise SystemExit("No tweet text fields found in export.")

    args.output.write_text("\n".join(texts) + "\n", encoding="utf-8")
    print(f"Wrote {len(texts)} tweet texts to {args.output}")


if __name__ == "__main__":
    main()
