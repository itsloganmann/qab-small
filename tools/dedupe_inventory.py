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

# Consume the whole scientific literal before masking its individual factors.
# Keep other caret powers intact so that cm^2 and cm^3 stay distinguishable.
DECIMAL = r"(?:\d+(?:\.\d+)?|\.\d+)"
# Fractional powers can encode physical dimensions, as in MPa m^{1/2}.
# Only integer powers of ten are part of scientific notation.
# For bare powers only a compact slash belongs to the exponent.
# In "m^2 / 3" the separate divisor is still a measured value.
# Treat signed integer fractions inside TeX exponents as one unit power.
# A fraction elsewhere in the prompt can still contain measured values.
EXPONENT_SIGN = r"(?:[+−-]\s*)?"
GROUPED_INTEGER = rf"\s*{EXPONENT_SIGN}\d+\s*"
TEX_FRACTION = rf"\\[dt]?frac\s*\{{{GROUPED_INTEGER}\}}\s*\{{{GROUPED_INTEGER}\}}"
UNIT_EXPONENT = rf"{EXPONENT_SIGN}(?:{TEX_FRACTION}|\d+\s*/\s*\d+|{DECIMAL})"
BARE_FRACTION = r"\d+/\d+(?!\d|\.\d)"
BARE_EXPONENT = rf"{EXPONENT_SIGN}(?:{BARE_FRACTION}|{DECIMAL})"
CARET_POWER = rf"\^\s*(?:\{{\s*{UNIT_EXPONENT}\s*\}}|\(\s*{UNIT_EXPONENT}\s*\)|{BARE_EXPONENT})"
# Don't consume the numerator of a compact exponent such as 10^1/2.
BARE_INTEGER = rf"{EXPONENT_SIGN}(?!{BARE_FRACTION})\d+(?!\d|\.\d)"
INTEGER_POWER = rf"\^\s*(?:\{{{GROUPED_INTEGER}\}}|\({GROUPED_INTEGER}\)|{BARE_INTEGER})"
POWER_OF_TEN = rf"10(?:[⁺⁻]?[⁰¹²³⁴⁵⁶⁷⁸⁹]+|\s*{INTEGER_POWER})"
SCIENTIFIC = rf"(?:{DECIMAL}\s*(?:[×xX·⋅]|\\times|\\cdotp?)\s*)?{POWER_OF_TEN}|{DECIMAL}[eE][+−-]?\d+"
# A numeric subscript identifies a quantity, even if the label itself is a
# scientific literal. Consume the whole index before masking measurements.
INDEX = rf"(?:{UNIT_EXPONENT}|{EXPONENT_SIGN}(?:{SCIENTIFIC}|{DECIMAL}\s*{CARET_POWER}))"
SUBSCRIPT = rf"_\s*\{{\s*{INDEX}\s*\}}"
NUMBER_RE = re.compile(
    rf"(?P<symbol>{CARET_POWER}|{SUBSCRIPT})|"
    rf"(?<![A-Za-z0-9_])[+−-]?(?:{SCIENTIFIC}|{DECIMAL})"
)
WHITESPACE_RE = re.compile(r"\s+")


# A secondary comparison only. Compatibility normalization could conflate
# exponents, subscripts and ordinary digits, changing the scientific question.
_TYPOGRAPHY = str.maketrans({"−": "-", "\u200b": None, "\u2060": None, "\ufeff": None, "\u00ad": None})


class DuplicateKeyError(ValueError):
    """An ambiguous JSON object could change either the prompt or its filters."""


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise DuplicateKeyError
    return obj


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


def _prompt_and_prefix(record: dict, field_path: str) -> tuple[str | None, list]:
    if field_path == "messages:user":
        messages = record.get("messages")
        if not isinstance(messages, list):
            return None, []
        for i, msg in enumerate(messages):
            if isinstance(msg, dict) and msg.get("role") == "user":
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    return content, messages[:i]
                # A later turn can be a follow-up to an unreadable question.
                break
        return None, []
    value = lookup_field(record, field_path)
    if isinstance(value, str) and value.strip():
        return value, []
    return None, []


def _first_turn_has_tool_message(messages: list, user_index: int) -> bool:
    """Check roles only. A later question starts a separate turn."""
    for i in range(user_index + 1, len(messages)):
        msg = messages[i]
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "user":
            break
        if msg.get("role") == "tool":
            return True
    return False


def extract_prompt(record: dict, field_path: str) -> str | None:
    """Return prompt text from a field path or the first user turn."""
    return _prompt_and_prefix(record, field_path)[0]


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


def typography_key(text: str) -> str:
    """Strip selected layout marks before composing accents and folding spaces."""
    return normalize_prompt(text.translate(_TYPOGRAPHY))


def mask_numbers(normalized: str) -> str:
    return NUMBER_RE.sub(lambda match: match["symbol"] or "<NUM>", normalized)


def sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def inventory_stream(
    lines: Iterable[str],
    field_path: str = "prompt",
    filters: list[tuple[str, str]] | None = None,
    targets: list[int] | None = None,
) -> tuple[dict, set[str]]:
    summary, hashes, _ = _inventory_stream(lines, field_path, filters, targets)
    return summary, hashes


def _instructions(parser: argparse.ArgumentParser, paths: list[Path], label: str) -> tuple[str, ...]:
    guides = set()
    for path in paths:
        try:
            guide = normalize_prompt(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError):
            parser.error(f"cannot read {label} as UTF-8 text")
        if not guide:
            parser.error(f"{label} must contain text")
        guides.add(guide)
    return tuple(guides)


def _without_preamble(text: str, preambles: tuple[str, ...]) -> Iterable[str]:
    for preamble in preambles:
        if text.startswith(preamble + " "):
            yield text[len(preamble) + 1:]


def _wrapped_bodies(
    text: str, preambles: tuple[str, ...], endings: tuple[str, ...],
) -> Iterable[tuple[bool, str]]:
    """Yield (removed ending, body) after removing at most one guide at each end."""
    for body in _without_preamble(text, preambles):
        yield False, body
    for ending in endings:
        if text.endswith(" " + ending):
            stem = text[:-(len(ending) + 1)]
            yield True, stem
            for body in _without_preamble(stem, preambles):
                yield True, body


def _varies(left: str | None, right: str | None) -> bool:
    # None already means more than one value within that file, even on both sides.
    return left is None or left != right


class _BodyTemplates:
    """Group by masked body, keeping only hashes for the two simpler comparisons."""

    def __init__(self):
        self.bodies: set[tuple[str, str]] = set()
        self.prompts: set[tuple[str, str]] = set()

    def add(self, template: str, body: str, full_template: str) -> None:
        self.bodies.add((template, body))
        self.prompts.add((template, full_template))

    def combined_only(self, other: "_BodyTemplates") -> int:
        # Count distinct groups, even if a question has many copies or possible guides.
        shared = {key for key, _ in self.bodies} & {key for key, _ in other.bodies}
        shared.difference_update(key for key, _ in self.bodies & other.bodies)
        shared.difference_update(key for key, _ in self.prompts & other.prompts)
        return len(shared)


def _inventory_stream(
    lines: Iterable[str],
    field_path: str,
    filters: list[tuple[str, str]] | None,
    targets: list[int] | None,
    *,
    templates: dict[str, str] | None = None,
    toolsets: dict[str, str | None] | None = None,
    preambles: tuple[str, ...] = (),
    bodies: set[str] | None = None,
    endings: tuple[str, ...] = (),
    ending_bodies: set[str] | None = None,
    wrapped: dict[str, str | None] | None = None,
    typography: dict[str, set[str]] | None = None,
    body_templates: _BodyTemplates | None = None,
) -> tuple[dict, set[str], dict[str, str | None]]:
    # Keep one digest per question. None means at least two prefixes occurred.
    prefixes: dict[str, str | None] = {}
    empty_after_typography = 0
    prefixed_rows = 0
    tool_message_rows = 0
    undeclared_rows = 0
    undeclared_prompts: set[str] = set()
    filters = filters or []
    targets = targets or []
    total_rows = 0
    matching_rows = 0
    unresolved_rows = 0
    exact_hashes: set[str] = set()
    norm_counts: Counter[str] = Counter()
    masked_hashes: set[str] = set()

    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line:
            continue
        total_rows += 1
        try:
            record = json.loads(line, object_pairs_hook=_unique_object)
        except DuplicateKeyError:
            name = getattr(lines, "name", "input")
            raise DuplicateKeyError(f"duplicate JSON key on line {line_number} of {name}") from None
        if not isinstance(record, dict):
            # No fields to match. Without filters the row remains unresolved.
            record = {}
        if not matches_filters(record, filters):
            continue
        matching_rows += 1
        prompt, prefix = _prompt_and_prefix(record, field_path)
        if prompt is None:
            unresolved_rows += 1
            continue
        exact_hashes.add(sha256_hex(prompt))
        norm = normalize_prompt(prompt)
        key = sha256_hex(norm)
        if typography is not None:
            cleaned = typography_key(prompt)
            if cleaned:
                typography.setdefault(sha256_hex(cleaned), set()).add(key)
            else:
                empty_after_typography += 1
        masked = sha256_hex(mask_numbers(norm))
        if body_templates is not None:
            # A wrapped question can also match one with no instructions.
            body_templates.add(masked, key, masked)
        # Record candidate bodies separately. Keep the original for ordinary counts.
        if preambles or endings:
            for has_ending, body in _wrapped_bodies(norm, preambles, endings):
                body_key = sha256_hex(body)
                if body_templates is not None:
                    body_templates.add(sha256_hex(mask_numbers(body)), body_key, masked)
                seen = ending_bodies if has_ending else bodies
                if seen is not None:
                    seen.add(body_key)
                # Different instructions can hide a match even without a bare copy.
                # None records that at least two normalized originals share this body.
                if wrapped is not None and wrapped.setdefault(body_key, key) != key:
                    wrapped[body_key] = None
        norm_counts[key] += 1
        if toolsets is not None:
            tools = record.get("tools")
            if tools is None:
                tools = []
            schema = sha256_hex(json.dumps(tools, sort_keys=True, separators=(",", ":")))
            # Keep one digest per question, or None once two declarations differ.
            if toolsets.setdefault(key, schema) != schema:
                toolsets[key] = None
            if field_path == "messages:user" and _first_turn_has_tool_message(record["messages"], len(prefix)):
                tool_message_rows += 1
                if tools == []:
                    undeclared_rows += 1
                    undeclared_prompts.add(key)
        if field_path == "messages:user":
            prefixed_rows += bool(prefix)
            digest = sha256_hex(json.dumps(prefix, sort_keys=True, separators=(",", ":")))
            if prefixes.setdefault(key, digest) != digest:
                prefixes[key] = None
        masked_hashes.add(masked)
        if templates is not None:
            templates[key] = masked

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
    if field_path == "messages:user":
        summary["chat_context"] = {
            "resolved_rows_with_prefix": prefixed_rows,
            "normalized_prompts_with_varying_prefix": sum(v is None for v in prefixes.values()),
        }
    if typography is not None:
        summary["typography_variant_groups"] = sum(len(values) > 1 for values in typography.values())
        summary["empty_after_typography"] = empty_after_typography
    if bodies is not None:
        summary["preamble_pairs"] = len(bodies.intersection(norm_counts))
    if ending_bodies is not None:
        summary["ending_pairs"] = len(ending_bodies.intersection(norm_counts))
    if toolsets is not None:
        summary["normalized_prompts_with_varying_tools"] = sum(v is None for v in toolsets.values())
        if field_path == "messages:user":
            summary["first_turn_tool_messages"] = {
                "rows": tool_message_rows,
                "rows_without_declarations": undeclared_rows,
                "prompts_without_declarations": len(undeclared_prompts),
            }
            summary["chat_context"]["normalized_prompts_with_varying_prefix_or_tools"] = sum(
                prefix is None or toolsets[key] is None for key, prefix in prefixes.items()
            )
    if wrapped is not None:
        summary["wrapped_pairs"] = sum(v is None for v in wrapped.values())
    return summary, set(norm_counts), prefixes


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
    parser.add_argument(
        "--compare-templates",
        action="store_true",
        help="Also count shared prompts after masking numbers (requires --compare)",
    )
    parser.add_argument(
        "--check-typography", action="store_true",
        help="Flag prompts differing only in selected invisible marks or Unicode minus signs",
    )
    parser.add_argument(
        "--check-tools", action="store_true",
        help="Compare tools declarations and count first-turn tool messages in chat data",
    )
    parser.add_argument(
        "--check-preamble", type=Path, action="append", default=[],
        help="Flag questions repeated with and without an instruction (one UTF-8 file per flag, repeatable)",
    )
    parser.add_argument(
        "--check-ending", type=Path, action="append", default=[],
        help="Match a final instruction and optionally a supplied preamble (one UTF-8 file per flag, repeatable)",
    )
    parser.add_argument(
        "--check-wrapped", action="store_true",
        help="Find questions inside different supplied instructions. With --compare-templates, "
             "also count body templates that require both instruction removal and number masking.",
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
        or args.compare_templates
    ):
        parser.error("comparison options require --compare")
    if args.compare_field is not None and not args.compare_field.strip():
        parser.error("--compare-field cannot be empty")

    if args.check_wrapped and not (args.check_preamble or args.check_ending):
        parser.error("--check-wrapped requires --check-preamble or --check-ending")
    combined = args.check_wrapped and args.compare_templates
    primary_body_templates = _BodyTemplates() if combined else None
    compare_body_templates = _BodyTemplates() if combined else None
    primary_wrapped = {} if args.check_wrapped else None
    compare_wrapped = {} if args.check_wrapped else None
    preambles = _instructions(parser, args.check_preamble, "preamble")
    endings = _instructions(parser, args.check_ending, "ending")
    primary_endings = set() if endings else None
    compare_endings = set() if endings else None
    primary_bodies = set() if preambles else None
    compare_bodies = set() if preambles else None
    primary_templates: dict[str, str] = {}
    compare_templates: dict[str, str] = {}
    primary_typography = {} if args.check_typography else None
    compare_typography = {} if args.check_typography else None
    primary_tools = {} if args.check_tools else None
    compare_tools = {} if args.check_tools else None
    with open_jsonl(args.input) as handle:
        summary, primary_hashes, primary_prefixes = _inventory_stream(
            handle, field_path=args.field, filters=args.filters, targets=args.targets,
            preambles=preambles, bodies=primary_bodies,
            endings=endings, ending_bodies=primary_endings, wrapped=primary_wrapped,
            templates=primary_templates if args.compare_templates else None,
            typography=primary_typography,
            toolsets=primary_tools, body_templates=primary_body_templates,
        )

    output = {"input": str(args.input), "field": args.field, **summary}
    if args.compare is not None:
        field = args.compare_field or args.field
        filters = [] if args.compare_unfiltered else (args.compare_filter or args.filters)
        with open_jsonl(args.compare) as handle:
            compare_summary, compare_hashes, compare_prefixes = _inventory_stream(
                handle, field_path=field, filters=filters, targets=args.targets,
                preambles=preambles, bodies=compare_bodies,
                endings=endings, ending_bodies=compare_endings, wrapped=compare_wrapped,
                templates=compare_templates if args.compare_templates else None,
                typography=compare_typography,
                toolsets=compare_tools, body_templates=compare_body_templates,
            )
        # Zero shared hashes can also mean that one schema yielded no usable text.
        if not primary_hashes or not compare_hashes:
            coverage = "no_resolved_prompts_on_one_or_both_sides"
        elif summary["unresolved_rows"] or compare_summary["unresolved_rows"]:
            coverage = "some_unresolved"
        else:
            coverage = "all_matching_prompts_resolved"
        shared = primary_hashes & compare_hashes
        output["compare"] = {
            "input": str(args.compare),
            "field": field,
            "overlap_coverage": coverage,
            **compare_summary,
            "overlap_exact_normalized": len(shared),
        }
        if primary_typography is not None and compare_typography is not None:
            # A group with any exact shared spelling was already detectable.
            output["compare"]["overlap_only_after_typography"] = sum(
                primary_typography[k].isdisjoint(compare_typography[k])
                for k in primary_typography.keys() & compare_typography.keys()
            )
        if primary_bodies is not None and compare_bodies is not None:
            pairs = (primary_bodies & compare_hashes) | (compare_bodies & primary_hashes)
            output["compare"]["overlap_across_preamble"] = len(pairs)
        if primary_endings is not None and compare_endings is not None:
            pairs = (primary_endings & compare_hashes) | (compare_endings & primary_hashes)
            output["compare"]["overlap_across_ending"] = len(pairs)
        if primary_wrapped is not None and compare_wrapped is not None:
            output["compare"]["overlap_across_wrappers"] = sum(
                primary_wrapped[k] is None or primary_wrapped[k] != compare_wrapped[k]
                for k in primary_wrapped.keys() & compare_wrapped.keys()
            )
        if args.compare_templates:
            common = set(primary_templates.values()).intersection(compare_templates.values())
            # Multiple exact matches can belong to a single shared template.
            exact_templates = {primary_templates[key] for key in shared}
            output["compare"]["overlap_number_masked"] = len(common)
            output["compare"]["overlap_only_after_number_masking"] = len(common - exact_templates)
        if primary_body_templates is not None and compare_body_templates is not None:
            output["compare"]["overlap_only_after_unwrapping_and_masking"] = (
                primary_body_templates.combined_only(compare_body_templates)
            )
        if primary_tools is not None and compare_tools is not None:
            output["compare"]["overlap_with_varying_tools"] = sum(
                _varies(primary_tools[key], compare_tools[key])
                for key in shared
            )
        if args.field == field == "messages:user":
            output["compare"]["overlap_with_varying_prefix"] = sum(
                _varies(primary_prefixes[key], compare_prefixes[key])
                for key in shared
            )
            if primary_tools is not None and compare_tools is not None:
                output["compare"]["overlap_with_varying_prefix_or_tools"] = sum(
                    _varies(primary_prefixes[key], compare_prefixes[key])
                    or _varies(primary_tools[key], compare_tools[key])
                    for key in shared
                )

    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except DuplicateKeyError as exc:
        sys.exit(str(exc))
