"""Concrete dataset entry and loader for `vszz/v-szz-verified_oracle.json`."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator

from szz_agent.datasets.base import JsonListDatasetLoader, resolve_sibling_file
from szz_agent.datasets.enrichers import (
    CveIndexStep,
    CweCsvEnricher,
    FixCommitIndexStep,
    KnownFallbackStep,
    ProjectNameIndexStep,
    ProjectOverrideStep,
    RepositoryResolutionChain,
    RepositoryResolutionStep,
    VszzRepositoryIndex,
)
from szz_agent.domain.models import DatasetEntry
from szz_agent.domain.types import (
    CsvTuple,
    DeduplicatedStrTuple,
    FlexibleBool,
    OptionalStrippedStr,
    dedupe_preserve_order,
)
from szz_agent.domain.urls import canonical_repo_url
from szz_agent.ports.interfaces import EntryEnricher

# Verified fallback mapping for oracle projects absent from `v-szz.json`.
KNOWN_PROJECT_REPOSITORIES: dict[str, str] = {
    "blynk-server": "https://github.com/blynkkk/blynk-server",
}


class OracleInducingCommit(BaseModel):
    """Candidate inducing commit manually verified in the V-SZZ oracle."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    commit_id: str
    manual_annotated_version: OptionalStrippedStr = None
    is_true_inducing: FlexibleBool
    is_version_correct: FlexibleBool
    duplicated_inducing_commits: CsvTuple = Field(
        default=(), alias="duplicated_inducing_commit"
    )
    affected_version_tags: CsvTuple = ()

    @field_validator("commit_id", mode="before")
    @classmethod
    def _strip_commit_id(cls, value: Any) -> str:
        return str(value).strip()

    @classmethod
    def from_raw(cls, data: Mapping[str, Any]) -> Self:
        return cls.model_validate(data)


class OracleFixingDetail(BaseModel):
    """Details of a fixing commit and its candidate inducing commits in the V-SZZ oracle."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    fixing_commit: str
    duplicated_fixing_commits: CsvTuple = Field(
        default=(), alias="duplicated_fixing_commit"
    )
    comment: OptionalStrippedStr = None
    inducing_commits: tuple[OracleInducingCommit, ...] = ()

    @field_validator("fixing_commit", mode="before")
    @classmethod
    def _strip_fixing_commit(cls, value: Any) -> str:
        return str(value).strip()

    @field_validator("inducing_commits", mode="before")
    @classmethod
    def _coerce_inducing_commits(cls, value: Any) -> Any:
        return value or ()

    @property
    def true_inducing_commits(self) -> tuple[str, ...]:
        return dedupe_preserve_order(
            ic.commit_id for ic in self.inducing_commits if ic.is_true_inducing
        )

    @classmethod
    def from_raw(cls, data: Mapping[str, Any]) -> Self:
        return cls.model_validate(data)


class VszzVerifiedOracleEntry(DatasetEntry):
    """Concrete entry representing one record of `v-szz-verified_oracle.json`."""

    model_config = ConfigDict(frozen=True, populate_by_name=True)

    project: str
    cve: str = Field(alias="cve_id")
    cve_version_description: str = ""
    cve_version_consistent: FlexibleBool
    fixing_details: tuple[OracleFixingDetail, ...] = ()
    resolved_repository_url: str | None = None
    repository_resolution_source: str | None = None
    cwe_ids: DeduplicatedStrTuple = ()
    raw_data: dict[str, Any] = Field(default_factory=dict, repr=False, exclude=True)

    @field_validator("project", "cve", "cve_version_description", mode="before")
    @classmethod
    def _strip_text(cls, value: Any) -> str:
        return "" if value is None else str(value).strip()

    @field_validator("fixing_details", mode="before")
    @classmethod
    def _coerce_fixing_details(cls, value: Any) -> Any:
        return value or ()

    @property
    def source_dataset(self) -> str:
        return "vszz_verified_oracle"

    @property
    def cve_id(self) -> str:
        return self.cve

    @property
    def project_name(self) -> str:
        return self.project

    @property
    def repository_url(self) -> str | None:
        return canonical_repo_url(self.resolved_repository_url)

    @property
    def cwes(self) -> tuple[str, ...]:
        return self.cwe_ids

    @property
    def fixing_commits(self) -> tuple[str, ...]:
        return dedupe_preserve_order(fd.fixing_commit for fd in self.fixing_details)

    @property
    def all_fixing_commits_with_duplicates(self) -> tuple[str, ...]:
        commits: list[str] = []
        for fd in self.fixing_details:
            commits.append(fd.fixing_commit)
            commits.extend(fd.duplicated_fixing_commits)
        return dedupe_preserve_order(commits)

    @property
    def candidate_fixing_commits(self) -> tuple[str, ...]:
        return self.all_fixing_commits_with_duplicates

    @property
    def inducing_commits(self) -> tuple[str, ...]:
        return dedupe_preserve_order(
            commit_id
            for fd in self.fixing_details
            for commit_id in fd.true_inducing_commits
        )

    @property
    def candidate_inducing_commits(self) -> tuple[str, ...]:
        return dedupe_preserve_order(
            ic.commit_id
            for fd in self.fixing_details
            for ic in fd.inducing_commits
        )

    @classmethod
    def from_raw(cls, record: Mapping[str, Any]) -> Self:
        return cls.model_validate({**record, "raw_data": dict(record)})


class VszzRepositoryEnricher(EntryEnricher[VszzVerifiedOracleEntry]):
    """Enricher that resolves `resolved_repository_url` via a Chain of Responsibility."""

    def __init__(
        self,
        *,
        vszz_index_path: Path | None = None,
        auto_discover_siblings: bool = True,
        use_known_fallbacks: bool = True,
        project_repository_overrides: Mapping[str, str] | None = None,
    ) -> None:
        self._vszz_index_path = vszz_index_path
        self._auto_discover = auto_discover_siblings
        self._index = VszzRepositoryIndex.empty()

        steps: list[RepositoryResolutionStep] = []
        if project_repository_overrides:
            steps.append(ProjectOverrideStep(project_repository_overrides))
        steps.extend((CveIndexStep(), FixCommitIndexStep(), ProjectNameIndexStep()))
        if use_known_fallbacks:
            steps.append(KnownFallbackStep(KNOWN_PROJECT_REPOSITORIES))
        self._chain = RepositoryResolutionChain(steps)

    def prepare(self, dataset_path: Path) -> None:
        resolved = resolve_sibling_file(
            dataset_path,
            explicit_path=self._vszz_index_path,
            sibling_filename="v-szz.json",
            auto_discover=self._auto_discover,
        )
        self._index = (
            VszzRepositoryIndex.from_vszz_json(resolved)
            if resolved
            else VszzRepositoryIndex.empty()
        )

    def enrich(self, entry: VszzVerifiedOracleEntry) -> VszzVerifiedOracleEntry:
        repo_url, source = self._chain.resolve(entry, self._index)
        return entry.model_copy(
            update={
                "resolved_repository_url": repo_url,
                "repository_resolution_source": source,
            }
        )


def _apply_vszz_cwes(
    entry: VszzVerifiedOracleEntry, cwes: tuple[str, ...]
) -> VszzVerifiedOracleEntry:
    return entry.model_copy(update={"cwe_ids": cwes})


class VszzVerifiedOracleLoader(JsonListDatasetLoader[VszzVerifiedOracleEntry]):
    """Loader for `dataset/vszz/v-szz-verified_oracle.json`.

    Enriches entries via two composable enrichers:
    1. `VszzRepositoryEnricher` (cross-referencing `v-szz.json` + fallbacks).
    2. `CweCsvEnricher` (cross-referencing `vszz_cwes.csv`).
    """

    entry_cls = VszzVerifiedOracleEntry

    def __init__(
        self,
        *,
        vszz_index_path: str | Path | None = None,
        cwes_csv_path: str | Path | None = None,
        auto_discover_siblings: bool = True,
        use_known_fallbacks: bool = True,
        project_repository_overrides: Mapping[str, str] | None = None,
    ) -> None:
        repo_enricher = VszzRepositoryEnricher(
            vszz_index_path=Path(vszz_index_path) if vszz_index_path else None,
            auto_discover_siblings=auto_discover_siblings,
            use_known_fallbacks=use_known_fallbacks,
            project_repository_overrides=project_repository_overrides,
        )
        cwe_enricher = CweCsvEnricher[VszzVerifiedOracleEntry](
            sibling_filename="vszz_cwes.csv",
            apply_fn=_apply_vszz_cwes,
            csv_path=Path(cwes_csv_path) if cwes_csv_path else None,
            auto_discover_siblings=auto_discover_siblings,
        )
        super().__init__(enrichers=(repo_enricher, cwe_enricher))
