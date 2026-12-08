"""Reusable Pydantic field types and normalization helpers for SZZ models."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from typing import Annotated, Any

from pydantic import BeforeValidator


def dedupe_preserve_order(items: Iterable[str]) -> tuple[str, ...]:
    """Remove duplicates while preserving insertion order and dropping blanks."""
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            result.append(cleaned)
    return tuple(result)


def split_csv_field(value: Any) -> tuple[str, ...]:
    """Split a comma-separated string (or iterable) into a deduplicated tuple."""
    if value is None:
        return ()
    if isinstance(value, str):
        return dedupe_preserve_order(part for part in value.split(","))
    if isinstance(value, Iterable):
        return dedupe_preserve_order(str(part) for part in value if part is not None)
    return ()


def parse_bool_flag(value: Any, *, field_name: str = "flag") -> bool:
    """Parse boolean dataset flags (including known typos such as `'Fase'`)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes"}:
            return True
        if normalized in {"false", "fase", "0", "no"}:
            return False
    raise ValueError(f"Invalid boolean value for '{field_name}': {value!r}")


def parse_cwe_list(value: Any) -> tuple[str, ...]:
    """Extract a deduplicated tuple of CWE IDs from a string, iterable, or list literal."""
    if value is None:
        return ()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return ()
        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                return (text,)
            if isinstance(parsed, (list, tuple, set)):
                return dedupe_preserve_order(str(item) for item in parsed if item)
        return (text,)
    if isinstance(value, Iterable):
        return dedupe_preserve_order(str(item) for item in value if item)
    return ()


def _coerce_str_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return dedupe_preserve_order((value,))
    if isinstance(value, Iterable):
        return dedupe_preserve_order(str(item) for item in value if item is not None)
    return ()


def _coerce_optional_stripped_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


FlexibleBool = Annotated[bool, BeforeValidator(parse_bool_flag)]
CsvTuple = Annotated[tuple[str, ...], BeforeValidator(split_csv_field)]
CweTuple = Annotated[tuple[str, ...], BeforeValidator(parse_cwe_list)]
DeduplicatedStrTuple = Annotated[tuple[str, ...], BeforeValidator(_coerce_str_tuple)]
OptionalStrippedStr = Annotated[str | None, BeforeValidator(_coerce_optional_stripped_str)]
