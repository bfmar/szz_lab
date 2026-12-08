"""Concrete dataset entry and loader for `back_to_the_roots/tool_assisted_manual_dataset.json`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

from szz_agent.datasets.base import JsonListDatasetLoader
from szz_agent.datasets.enrichers import CweCsvEnricher
from szz_agent.domain.models import DatasetEntry
from szz_agent.domain.types import (
    DeduplicatedStrTuple,
    OptionalStrippedStr,
    dedupe_preserve_order,
)
from szz_agent.domain.urls import (
    canonical_repo_url,
    extract_project_name,
    normalize_repo_url,
)


class CommitDiffStats(BaseModel):
    """Line addition and deletion counts for a commit."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    added: int = Field(default=0, alias="add")
    deleted: int = Field(default=0, alias="del")

    @classmethod
    def from_raw(cls, data: Mapping[str, Any]) -> Self:
        return cls.model_validate(data)


def _parse_stats_map(raw_stats: Any) -> dict[str, CommitDiffStats]:
    """Parse `intro_stats`/`fixing_stats` (handles entries where JSON stores `0` instead of a dict)."""
    if not isinstance(raw_stats, Mapping):
        return {}
    result: dict[str, CommitDiffStats] = {}
    for commit_hash, stats in raw_stats.items():
        if isinstance(stats, Mapping):
            result[str(commit_hash).strip()] = CommitDiffStats.model_validate(stats)
    return result


def _parse_lines_map(raw_lines: Any) -> dict[str, str]:
    if not isinstance(raw_lines, Mapping):
        return {}
    return {str(file_path): str(lines) for file_path, lines in raw_lines.items()}


class BackToTheRootsEntry(DatasetEntry):
    """Concrete entry representing one record of `tool_assisted_manual_dataset.json`."""

    cve: str
    cwe: OptionalStrippedStr = None
    repository: str
    fixing: DeduplicatedStrTuple = ()
    introducing: str = ""
    intro_stats: dict[str, CommitDiffStats] = Field(default_factory=dict)
    fixing_stats: dict[str, CommitDiffStats] = Field(default_factory=dict)
    days_between: int = 0
    fixing_lines: dict[str, str] = Field(default_factory=dict)
    introducing_lines: dict[str, str] = Field(default_factory=dict)
    extra_cwes: DeduplicatedStrTuple = ()
    raw_data: dict[str, Any] = Field(default_factory=dict, repr=False, exclude=True)

    @field_validator("cve", "repository", "introducing", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("intro_stats", "fixing_stats", mode="before")
    @classmethod
    def _validate_stats(cls, value: Any) -> dict[str, CommitDiffStats]:
        if isinstance(value, Mapping) and all(
            isinstance(v, CommitDiffStats) for v in value.values()
        ):
            return dict(value)
        return _parse_stats_map(value)

    @field_validator("fixing_lines", "introducing_lines", mode="before")
    @classmethod
    def _validate_lines(cls, value: Any) -> dict[str, str]:
        return _parse_lines_map(value)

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
        return cls.model_validate({**record, "raw_data": dict(record)})


def _apply_btr_cwes(
    entry: BackToTheRootsEntry, cwes: tuple[str, ...]
) -> BackToTheRootsEntry:
    return entry.model_copy(
        update={
            "cwe": entry.cwe or cwes[0],
            "extra_cwes": cwes,
        }
    )


class BackToTheRootsLoader(JsonListDatasetLoader[BackToTheRootsEntry]):
    """Loader for `dataset/back_to_the_roots/tool_assisted_manual_dataset.json`.

    Automatically enriches CWE annotations from the sibling `manual_cwe.csv`
    file via `CweCsvEnricher` when present.
    """

    entry_cls = BackToTheRootsEntry

    def __init__(
        self,
        *,
        manual_cwe_path: str | Path | None = None,
        auto_discover_siblings: bool = True,
    ) -> None:
        enricher = CweCsvEnricher[BackToTheRootsEntry](
            sibling_filename="manual_cwe.csv",
            apply_fn=_apply_btr_cwes,
            csv_path=Path(manual_cwe_path) if manual_cwe_path else None,
            auto_discover_siblings=auto_discover_siblings,
        )
        super().__init__(enrichers=(enricher,))
