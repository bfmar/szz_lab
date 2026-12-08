"""Concrete dataset entry implementation for `back_to_the_roots/tool_assisted_manual_dataset.json`."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self

from datasets.base import (
    DatasetEntry,
    JsonListDatasetLoader,
    canonical_repo_url,
    dedupe_preserve_order,
    extract_project_name,
    load_cwe_csv_map,
    normalize_repo_url,
)


@dataclass(frozen=True, slots=True)
class CommitDiffStats:
    """Line addition and deletion counts for a commit."""

    added: int
    deleted: int

    @classmethod
    def from_raw(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            added=int(data.get("add", 0)),
            deleted=int(data.get("del", 0)),
        )


def _parse_stats_map(raw_stats: Any) -> dict[str, CommitDiffStats]:
    """Parse `intro_stats`/`fixing_stats` (handles entries where JSON stores `0` instead of a dict)."""
    if not isinstance(raw_stats, Mapping):
        return {}
    result: dict[str, CommitDiffStats] = {}
    for commit_hash, stats in raw_stats.items():
        if isinstance(stats, Mapping):
            result[str(commit_hash).strip()] = CommitDiffStats.from_raw(stats)
    return result


def _parse_lines_map(raw_lines: Any) -> dict[str, str]:
    if not isinstance(raw_lines, Mapping):
        return {}
    return {str(file_path): str(lines) for file_path, lines in raw_lines.items()}


@dataclass(frozen=True, slots=True)
class BackToTheRootsEntry(DatasetEntry):
    """Concrete entry representing one record of `tool_assisted_manual_dataset.json`."""

    cve: str
    cwe: str | None
    repository: str
    fixing: tuple[str, ...]
    introducing: str
    intro_stats: dict[str, CommitDiffStats] = field(default_factory=dict)
    fixing_stats: dict[str, CommitDiffStats] = field(default_factory=dict)
    days_between: int = 0
    fixing_lines: dict[str, str] = field(default_factory=dict)
    introducing_lines: dict[str, str] = field(default_factory=dict)
    extra_cwes: tuple[str, ...] = ()
    raw_data: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    @property
    def source_dataset(self) -> str:
        return "back_to_the_roots"

    @property
    def cve_id(self) -> str:
        return self.cve

    @property
    def project_name(self) -> str:
        return extract_project_name(self.repository)

    @property
    def normalized_repository_url(self) -> str | None:
        return normalize_repo_url(self.repository)

    @property
    def repository_url(self) -> str | None:
        return canonical_repo_url(self.repository)

    @property
    def fixing_commits(self) -> tuple[str, ...]:
        return self.fixing

    @property
    def inducing_commits(self) -> tuple[str, ...]:
        return (self.introducing,) if self.introducing else ()

    @property
    def cwes(self) -> tuple[str, ...]:
        primary = (self.cwe,) if self.cwe else ()
        return dedupe_preserve_order((*primary, *self.extra_cwes))

    @classmethod
    def from_raw(cls, record: Mapping[str, Any]) -> Self:
        raw_cwe = str(record.get("cwe", "") or "").strip()
        raw_fixing = record.get("fixing") or []
        if isinstance(raw_fixing, str):
            raw_fixing = [raw_fixing]

        return cls(
            cve=str(record["cve"]).strip(),
            cwe=raw_cwe or None,
            repository=str(record["repository"]).strip(),
            fixing=dedupe_preserve_order(str(commit) for commit in raw_fixing),
            introducing=str(record["introducing"]).strip(),
            intro_stats=_parse_stats_map(record.get("intro_stats")),
            fixing_stats=_parse_stats_map(record.get("fixing_stats")),
            days_between=int(record.get("days_between", 0)),
            fixing_lines=_parse_lines_map(record.get("fixing_lines")),
            introducing_lines=_parse_lines_map(record.get("introducing_lines")),
            raw_data=dict(record),
        )


class BackToTheRootsLoader(JsonListDatasetLoader[BackToTheRootsEntry]):
    """Loader for `dataset/back_to_the_roots/tool_assisted_manual_dataset.json`.

    By default, automatically enriches CWE annotations from the sibling
    `manual_cwe.csv` file when present in the same directory.
    """

    entry_cls = BackToTheRootsEntry

    def __init__(
        self,
        *,
        manual_cwe_path: str | Path | None = None,
        auto_discover_siblings: bool = True,
    ) -> None:
        self._manual_cwe_path = Path(manual_cwe_path) if manual_cwe_path else None
        self._auto_discover_siblings = auto_discover_siblings

    def _resolve_cwe_map(self, dataset_path: Path) -> dict[str, tuple[str, ...]]:
        cwe_path = self._manual_cwe_path
        if cwe_path is None and self._auto_discover_siblings:
            candidate = dataset_path.parent / "manual_cwe.csv"
            if candidate.is_file():
                cwe_path = candidate
        if cwe_path is None or not cwe_path.is_file():
            return {}
        return load_cwe_csv_map(cwe_path)

    def iter_entries(self, path: str | Path) -> Iterator[BackToTheRootsEntry]:
        dataset_path = Path(path)
        cwe_map = self._resolve_cwe_map(dataset_path)
        for entry in super().iter_entries(dataset_path):
            extra_cwes = cwe_map.get(entry.cve_id, ())
            if extra_cwes:
                yield replace(
                    entry,
                    cwe=entry.cwe or extra_cwes[0],
                    extra_cwes=extra_cwes,
                )
            else:
                yield entry
