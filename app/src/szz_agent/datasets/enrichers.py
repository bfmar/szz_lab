"""Composable dataset entry enrichers (Chain of Responsibility / Strategy patterns)."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
import json
from pathlib import Path
from typing import Protocol, Self, TypeVar

from pydantic import BaseModel, ConfigDict

from szz_agent.datasets.base import load_cwe_csv_map, resolve_sibling_file
from szz_agent.domain.models import DatasetEntry
from szz_agent.domain.urls import canonical_repo_url, extract_project_name
from szz_agent.ports.interfaces import EntryEnricher

T_Entry = TypeVar("T_Entry", bound=DatasetEntry)


class CweCsvEnricher(EntryEnricher[T_Entry]):
    """Generic enricher that attaches CWE annotations from an auxiliary CSV file."""

    def __init__(
        self,
        *,
        sibling_filename: str,
        apply_fn: Callable[[T_Entry, tuple[str, ...]], T_Entry],
        csv_path: Path | None = None,
        auto_discover_siblings: bool = True,
    ) -> None:
        self._sibling_filename = sibling_filename
        self._apply_fn = apply_fn
        self._csv_path = csv_path
        self._auto_discover = auto_discover_siblings
        self._cwe_map: dict[str, tuple[str, ...]] = {}

    def prepare(self, dataset_path: Path) -> None:
        resolved = resolve_sibling_file(
            dataset_path,
            explicit_path=self._csv_path,
            sibling_filename=self._sibling_filename,
            auto_discover=self._auto_discover,
        )
        self._cwe_map = load_cwe_csv_map(resolved) if resolved else {}

    def enrich(self, entry: T_Entry) -> T_Entry:
        cwes = self._cwe_map.get(entry.cve_id, ())
        if not cwes:
            return entry
        return self._apply_fn(entry, cwes)


class VszzRepositoryIndex(BaseModel):
    """Cross-reference lookup index built from `v-szz.json`."""

    model_config = ConfigDict(frozen=True)

    cve_to_repos: dict[str, frozenset[str]] = {}
    fix_to_repos: dict[str, frozenset[str]] = {}
    project_to_repos: dict[str, frozenset[str]] = {}

    @classmethod
    def empty(cls) -> Self:
        return cls()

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
            cve_to_repos={k: frozenset(v) for k, v in cve_to_repos.items()},
            fix_to_repos={k: frozenset(v) for k, v in fix_to_repos.items()},
            project_to_repos={k: frozenset(v) for k, v in project_to_repos.items()},
        )


class RepositoryResolutionStep(Protocol):
    """Single step in the Chain of Responsibility for resolving a repository URL."""

    source_name: str

    def resolve(
        self,
        entry: DatasetEntry,
        index: VszzRepositoryIndex,
    ) -> str | None: ...


class ProjectOverrideStep:
    """Resolve repository URL from explicit caller-provided project overrides."""

    source_name = "override"

    def __init__(self, overrides: Mapping[str, str]) -> None:
        self._overrides = {
            project.strip().lower(): canonical_repo_url(url) or url.strip()
            for project, url in overrides.items()
        }

    def resolve(self, entry: DatasetEntry, index: VszzRepositoryIndex) -> str | None:
        return self._overrides.get(entry.project_name.lower())


class CveIndexStep:
    """Resolve repository URL unambiguously by CVE ID from `v-szz.json`."""

    source_name = "vszz_cve"

    def resolve(self, entry: DatasetEntry, index: VszzRepositoryIndex) -> str | None:
        repos = index.cve_to_repos.get(entry.cve_id, frozenset())
        return next(iter(repos)) if len(repos) == 1 else None


class FixCommitIndexStep:
    """Resolve repository URL unambiguously by candidate fixing commits."""

    source_name = "vszz_fix_commit"

    def resolve(self, entry: DatasetEntry, index: VszzRepositoryIndex) -> str | None:
        repos: set[str] = set()
        for commit in entry.candidate_fixing_commits:
            repos |= set(index.fix_to_repos.get(commit, frozenset()))
        return next(iter(repos)) if len(repos) == 1 else None


class ProjectNameIndexStep:
    """Resolve repository URL unambiguously by normalized project name."""

    source_name = "vszz_project_name"

    def resolve(self, entry: DatasetEntry, index: VszzRepositoryIndex) -> str | None:
        repos = index.project_to_repos.get(entry.project_name.lower(), frozenset())
        return next(iter(repos)) if len(repos) == 1 else None


class KnownFallbackStep:
    """Resolve repository URL from verified fallback mappings."""

    source_name = "known_fallback"

    def __init__(self, fallbacks: Mapping[str, str]) -> None:
        self._fallbacks = {
            project.strip().lower(): canonical_repo_url(url) or url.strip()
            for project, url in fallbacks.items()
        }

    def resolve(self, entry: DatasetEntry, index: VszzRepositoryIndex) -> str | None:
        return self._fallbacks.get(entry.project_name.lower())


class RepositoryResolutionChain:
    """Ordered chain of repository URL resolution steps."""

    def __init__(self, steps: Sequence[RepositoryResolutionStep]) -> None:
        self._steps = tuple(steps)

    def resolve(
        self,
        entry: DatasetEntry,
        index: VszzRepositoryIndex,
    ) -> tuple[str | None, str | None]:
        for step in self._steps:
            url = step.resolve(entry, index)
            if url is not None:
                return url, step.source_name
        return None, None
