"""Concrete dataset entry implementation for `vszz/v-szz-verified_oracle.json`."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from typing import Any, Self

from datasets.base import (
    DatasetEntry,
    JsonListDatasetLoader,
    canonical_repo_url,
    dedupe_preserve_order,
    extract_project_name,
    load_cwe_csv_map,
    parse_bool_flag,
    split_csv_field,
)

# Verified fallback mapping for oracle projects absent from `v-szz.json`.
KNOWN_PROJECT_REPOSITORIES: dict[str, str] = {
    "blynk-server": "https://github.com/blynkkk/blynk-server",
}


def _parse_version_str(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


@dataclass(frozen=True, slots=True)
class OracleInducingCommit:
    """Candidate inducing commit manually verified in the V-SZZ oracle."""

    commit_id: str
    manual_annotated_version: str | None
    is_true_inducing: bool
    is_version_correct: bool
    duplicated_inducing_commits: tuple[str, ...] = ()
    affected_version_tags: tuple[str, ...] = ()

    @classmethod
    def from_raw(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            commit_id=str(data["commit_id"]).strip(),
            manual_annotated_version=_parse_version_str(
                data.get("manual_annotated_version")
            ),
            is_true_inducing=parse_bool_flag(
                data["is_true_inducing"], field_name="is_true_inducing"
            ),
            is_version_correct=parse_bool_flag(
                data["is_version_correct"], field_name="is_version_correct"
            ),
            duplicated_inducing_commits=split_csv_field(
                data.get("duplicated_inducing_commit")
            ),
            affected_version_tags=split_csv_field(data.get("affected_version_tags")),
        )


@dataclass(frozen=True, slots=True)
class OracleFixingDetail:
    """Details of a fixing commit and its candidate inducing commits in the V-SZZ oracle."""

    fixing_commit: str
    duplicated_fixing_commits: tuple[str, ...] = ()
    comment: str | None = None
    inducing_commits: tuple[OracleInducingCommit, ...] = ()

    @property
    def true_inducing_commits(self) -> tuple[str, ...]:
        return dedupe_preserve_order(
            ic.commit_id for ic in self.inducing_commits if ic.is_true_inducing
        )

    @classmethod
    def from_raw(cls, data: Mapping[str, Any]) -> Self:
        raw_comment = data.get("comment")
        comment = str(raw_comment).strip() if raw_comment is not None else None
        raw_inducing = data.get("inducing_commits") or []
        return cls(
            fixing_commit=str(data["fixing_commit"]).strip(),
            duplicated_fixing_commits=split_csv_field(
                data.get("duplicated_fixing_commit")
            ),
            comment=comment or None,
            inducing_commits=tuple(
                OracleInducingCommit.from_raw(ic) for ic in raw_inducing
            ),
        )


@dataclass(frozen=True, slots=True)
class VszzVerifiedOracleEntry(DatasetEntry):
    """Concrete entry representing one record of `v-szz-verified_oracle.json`."""

    project: str
    cve: str
    cve_version_description: str
    cve_version_consistent: bool
    fixing_details: tuple[OracleFixingDetail, ...] = ()
    resolved_repository_url: str | None = None
    repository_resolution_source: str | None = None
    cwe_ids: tuple[str, ...] = ()
    raw_data: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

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
        raw_details = record.get("fixing_details") or []
        return cls(
            project=str(record["project"]).strip(),
            cve=str(record["cve_id"]).strip(),
            cve_version_description=str(record.get("cve_version_description", "")).strip(),
            cve_version_consistent=parse_bool_flag(
                record["cve_version_consistent"], field_name="cve_version_consistent"
            ),
            fixing_details=tuple(
                OracleFixingDetail.from_raw(fd) for fd in raw_details
            ),
            raw_data=dict(record),
        )


@dataclass(frozen=True, slots=True)
class _VszzRepositoryIndex:
    cve_to_repos: dict[str, set[str]]
    fix_to_repos: dict[str, set[str]]
    project_to_repos: dict[str, set[str]]

    @classmethod
    def empty(cls) -> Self:
        return cls(cve_to_repos={}, fix_to_repos={}, project_to_repos={})

    @classmethod
    def from_vszz_json(cls, path: Path) -> Self:
        cve_to_repos: dict[str, set[str]] = defaultdict(set)
        fix_to_repos: dict[str, set[str]] = defaultdict(set)
        project_to_repos: dict[str, set[str]] = defaultdict(set)

        with path.open("r", encoding="utf-8") as fp:
            records = json.load(fp)

        for row in records:
            repo = canonical_repo_url(row.get("repo"))
            if not repo:
                continue
            cve = str(row.get("cve", "")).strip()
            fix = str(row.get("fix", "")).strip()
            if cve:
                cve_to_repos[cve].add(repo)
            if fix:
                fix_to_repos[fix].add(repo)
            project_to_repos[extract_project_name(repo).lower()].add(repo)

        return cls(
            cve_to_repos=dict(cve_to_repos),
            fix_to_repos=dict(fix_to_repos),
            project_to_repos=dict(project_to_repos),
        )


class VszzVerifiedOracleLoader(JsonListDatasetLoader[VszzVerifiedOracleEntry]):
    """Loader for `dataset/vszz/v-szz-verified_oracle.json`.

    By default, automatically enriches each entry with:
    - `resolved_repository_url` by cross-referencing `v-szz.json` (plus a verified
      fallback for projects absent from `v-szz.json`, such as `blynk-server`);
    - `cwes` by cross-referencing `vszz_cwes.csv`.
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
        self._vszz_index_path = Path(vszz_index_path) if vszz_index_path else None
        self._cwes_csv_path = Path(cwes_csv_path) if cwes_csv_path else None
        self._auto_discover_siblings = auto_discover_siblings
        self._use_known_fallbacks = use_known_fallbacks
        self._project_overrides = {
            project.strip().lower(): canonical_repo_url(url) or url.strip()
            for project, url in (project_repository_overrides or {}).items()
        }

    def _build_repo_index(self, dataset_path: Path) -> _VszzRepositoryIndex:
        index_path = self._vszz_index_path
        if index_path is None and self._auto_discover_siblings:
            candidate = dataset_path.parent / "v-szz.json"
            if candidate.is_file():
                index_path = candidate
        if index_path is None or not index_path.is_file():
            return _VszzRepositoryIndex.empty()
        return _VszzRepositoryIndex.from_vszz_json(index_path)

    def _build_cwe_map(self, dataset_path: Path) -> dict[str, tuple[str, ...]]:
        cwe_path = self._cwes_csv_path
        if cwe_path is None and self._auto_discover_siblings:
            candidate = dataset_path.parent / "vszz_cwes.csv"
            if candidate.is_file():
                cwe_path = candidate
        if cwe_path is None or not cwe_path.is_file():
            return {}
        return load_cwe_csv_map(cwe_path)

    def _resolve_repository(
        self,
        entry: VszzVerifiedOracleEntry,
        index: _VszzRepositoryIndex,
    ) -> tuple[str | None, str | None]:
        project_key = entry.project_name.lower()

        if project_key in self._project_overrides:
            return self._project_overrides[project_key], "override"

        cve_repos = index.cve_to_repos.get(entry.cve_id, set())
        if len(cve_repos) == 1:
            return next(iter(cve_repos)), "vszz_cve"

        fix_repos: set[str] = set()
        for commit in entry.all_fixing_commits_with_duplicates:
            fix_repos |= index.fix_to_repos.get(commit, set())
        if len(fix_repos) == 1:
            return next(iter(fix_repos)), "vszz_fix_commit"

        proj_repos = index.project_to_repos.get(project_key, set())
        if len(proj_repos) == 1:
            return next(iter(proj_repos)), "vszz_project_name"

        if self._use_known_fallbacks and project_key in KNOWN_PROJECT_REPOSITORIES:
            return KNOWN_PROJECT_REPOSITORIES[project_key], "known_fallback"

        return None, None

    def iter_entries(self, path: str | Path) -> Iterator[VszzVerifiedOracleEntry]:
        dataset_path = Path(path)
        repo_index = self._build_repo_index(dataset_path)
        cwe_map = self._build_cwe_map(dataset_path)

        for entry in super().iter_entries(dataset_path):
            repo_url, source = self._resolve_repository(entry, repo_index)
            cwes = cwe_map.get(entry.cve_id, ())
            yield replace(
                entry,
                resolved_repository_url=repo_url,
                repository_resolution_source=source,
                cwe_ids=cwes,
            )
