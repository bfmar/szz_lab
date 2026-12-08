"""Base dataset loader implementations and auxiliary file utilities."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import csv
import json
from pathlib import Path
from typing import Any, TypeVar

from szz_agent.domain.models import DatasetEntry
from szz_agent.domain.types import dedupe_preserve_order, parse_cwe_list
from szz_agent.ports.interfaces import DatasetLoader

T_Entry = TypeVar("T_Entry", bound=DatasetEntry)


def resolve_sibling_file(
    dataset_path: Path,
    *,
    explicit_path: Path | None,
    sibling_filename: str,
    auto_discover: bool,
) -> Path | None:
    """Resolve an auxiliary file via explicit path or sibling auto-discovery."""
    if explicit_path is not None:
        return explicit_path if explicit_path.is_file() else None
    if auto_discover:
        candidate = dataset_path.parent / sibling_filename
        if candidate.is_file():
            return candidate
    return None


def load_cwe_csv_map(path: Path) -> dict[str, tuple[str, ...]]:
    """Load an auxiliary CSV with `cve` and `cwe` columns into a `cve_id -> tuple[cwe, ...]` map."""
    cwe_map: dict[str, tuple[str, ...]] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as fp:
        for row in csv.DictReader(fp):
            cve = str(row.get("cve", "")).strip()
            if not cve:
                continue
            cwes = parse_cwe_list(row.get("cwe"))
            if cwes:
                existing = cwe_map.get(cve, ())
                cwe_map[cve] = dedupe_preserve_order((*existing, *cwes))
    return cwe_map


class JsonListDatasetLoader(DatasetLoader[T_Entry]):
    """Concrete Template Method base for datasets stored as a top-level JSON array."""

    def _read_raw_records(self, path: Path) -> Iterable[Mapping[str, Any]]:
        with path.open("r", encoding="utf-8") as fp:
            payload = json.load(fp)
        if not isinstance(payload, list):
            raise ValueError(
                f"Expected a JSON list in {path}, got {type(payload).__name__}."
            )
        return payload
