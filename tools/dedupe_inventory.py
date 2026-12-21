#!/usr/bin/env python3
"""Count distinct prompts in JSONL/JSONL.GZ datasets using constant memory per prompt.

Built for screening multi-trace SFT datasets (where one prompt may appear with many
sampled solutions) before using row counts to plan experiments or controls.
Standard library only.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?")
WHITESPACE_RE = re.compile(r"\s+")


def open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def lookup_field(record: dict, field_path: str):
    """Fetch a nested field path (e.g. 'meta.subject') or None if missing."""
    current = record
    for part in field_path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def extract_prompt(record: dict, field_path: str) -> str | None:
    """Return prompt text from a field path or from the first user turn in 'messages'."""
    if field_path == "messages:user":
        messages = record.get("messages")
        if not isinstance(messages, list):
            return None
        for msg in messages:
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                # A later user turn can be a follow-up to an unreadable question.
                return content if isinstance(content, str) and content.strip() else None
        return None
    value = lookup_field(record, field_path)
    if isinstance(value, str) and value.strip():
        return value
    return None


def matches_filters(record: dict, filters: list[tuple[str, str]]) -> bool:
    for key, expected in filters:
        actual = lookup_field(record, key)
        if actual is None:
            return False
        if isinstance(actual, list):
            if expected not in [str(item) for item in actual]:
                return False
        elif str(actual) != expected:
            return False
    return True


def normalize_prompt(text: str) -> str:
    return WHITESPACE_RE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def mask_numbers(normalized: str) -> str:
    return NUMBER_RE.sub("<NUM>", normalized)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inventory_stream(
    lines: Iterable[str],
    field_path: str = "prompt",
    filters: list[tuple[str, str]] | None = None,
    targets: list[int] | None = None,
) -> tuple[dict, set[str]]:
    filters = filters or []
    targets = targets or []
    total_rows = 0
    matching_rows = 0
    unresolved_rows = 0
    exact_hashes: set[str] = set()
    norm_counts: Counter[str] = Counter()
    masked_hashes: set[str] = set()

    for line in lines:
        line = line.strip()
        if not line:
            continue
        total_rows += 1
        record = json.loads(line)
        if not isinstance(record, dict):
            # No fields to match. Without filters the row remains unresolved.
            record = {}
        if not matches_filters(record, filters):
            continue
        matching_rows += 1
        prompt = extract_prompt(record, field_path)
        if prompt is None:
            unresolved_rows += 1
            continue
        exact_hashes.add(sha256_hex(prompt))
        norm = normalize_prompt(prompt)
        norm_counts[sha256_hex(norm)] += 1
        masked_hashes.add(sha256_hex(mask_numbers(norm)))

    distinct_norm = len(norm_counts)
    freq_hist = Counter(norm_counts.values())
    upper_bound = distinct_norm + unresolved_rows
    summary = {
        "total_rows": total_rows,
        "matching_rows": matching_rows,
        "unresolved_rows": unresolved_rows,
        "distinct_exact": len(exact_hashes),
        "distinct_normalized_nfc": distinct_norm,
        "distinct_number_masked": len(masked_hashes),
        "duplicate_excess": matching_rows - unresolved_rows - distinct_norm,
        "upper_bound_distinct": upper_bound,
        "frequency_histogram": {str(k): freq_hist[k] for k in sorted(freq_hist)},
        "shortfall_by_target": {str(t): max(0, t - upper_bound) for t in targets},
    }
    return summary, set(norm_counts.keys())


def parse_filter(raw: str) -> tuple[str, str]:
    if "=" not in raw:
        raise argparse.ArgumentTypeError(f"Filter must be key=value, got: {raw!r}")
    key, value = raw.split("=", 1)
    if not key:
        raise argparse.ArgumentTypeError(f"Filter key cannot be empty: {raw!r}")
    return key, value


def parse_targets(raw: str) -> list[int]:
    if not raw.strip():
        return []
    targets = []
    for part in raw.split(","):
        value = int(part.strip())
        if value < 0:
            raise argparse.ArgumentTypeError(f"Target must be non-negative, got: {value}")
        targets.append(value)
    return targets


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Measure unique prompt counts and duplication in JSONL/JSONL.GZ files."
    )
    parser.add_argument("input", type=Path, help="Primary .jsonl or .jsonl.gz file")
    parser.add_argument(
        "--field",
        default="prompt",
        help="Dotted field path for prompt text, or 'messages:user' (default: prompt)",
    )
    parser.add_argument(
        "--filter",
        dest="filters",
        action="append",
        type=parse_filter,
        default=[],
        help="Optional exact match filter key=value (repeatable; matches list membership too)",
    )
    parser.add_argument(
        "--targets",
        type=parse_targets,
        default=[432, 1728, 6912],
        help="Comma-separated unique-prompt targets for shortfall calculation",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="Optional second .jsonl/.jsonl.gz file to measure exact normalized overlap",
    )
    parser.add_argument(
        "--compare-field",
        help="Prompt field for the second file only (defaults to --field)",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--compare-filter",
        action="append",
        type=parse_filter,
        help="Replace inherited filters on the second file with key=value (repeatable)",
    )
    selection.add_argument(
        "--compare-unfiltered",
        action="store_true",
        help="Apply --filter to the primary file only",
    )
    args = parser.parse_args(argv)
    if args.compare is None and (
        args.compare_field is not None or args.compare_filter or args.compare_unfiltered
    ):
        parser.error("comparison options require --compare")
    if args.compare_field is not None and not args.compare_field.strip():
        parser.error("--compare-field cannot be empty")

    with open_jsonl(args.input) as handle:
        summary, primary_hashes = inventory_stream(
            handle, field_path=args.field, filters=args.filters, targets=args.targets
        )

    output = {"input": str(args.input), "field": args.field, **summary}
    if args.compare is not None:
        field = args.compare_field or args.field
        filters = [] if args.compare_unfiltered else (args.compare_filter or args.filters)
        with open_jsonl(args.compare) as handle:
            compare_summary, compare_hashes = inventory_stream(
                handle, field_path=field, filters=filters, targets=args.targets
            )
        # Zero shared hashes can also mean that one schema yielded no usable text.
        if not primary_hashes or not compare_hashes:
            coverage = "no_resolved_prompts_on_one_or_both_sides"
        elif summary["unresolved_rows"] or compare_summary["unresolved_rows"]:
            coverage = "some_unresolved"
        else:
            coverage = "all_matching_prompts_resolved"
        output["compare"] = {
            "input": str(args.compare),
            "field": field,
            "overlap_coverage": coverage,
            **compare_summary,
            "overlap_exact_normalized": len(primary_hashes & compare_hashes),
        }

    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
