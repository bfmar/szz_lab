"""Hexagonal architecture ports (abstract interfaces) for `szz_agent`.

Adapters (datasets, Git client, LLM runners, persistence stores, CLI renderers)
implement these contracts so core orchestration stays decoupled from external
libraries and I/O details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Generic, Protocol, TypeVar, runtime_checkable

from szz_agent.domain.models import (
    CheckoutTarget,
    DatasetEntry,
    EntryWorkspace,
    PipelineResult,
)
from szz_agent.domain.prediction import ExperimentPrediction, ExperimentRunSummary

T_Entry = TypeVar("T_Entry", bound=DatasetEntry)


class EntryEnricher(ABC, Generic[T_Entry]):
    """Composable enrichment step applied to parsed entries during dataset loading."""

    @abstractmethod
    def prepare(self, dataset_path: Path) -> None:
        """Load any auxiliary indices or sibling files relative to `dataset_path`."""

    @abstractmethod
    def enrich(self, entry: T_Entry) -> T_Entry:
        """Return an enriched copy of `entry`."""


class DatasetLoader(ABC, Generic[T_Entry]):
    """Template Method base class for reading and enriching dataset entries."""

    entry_cls: type[T_Entry]

    def __init__(
        self,
        *,
        enrichers: Sequence[EntryEnricher[T_Entry]] = (),
    ) -> None:
        self._enrichers: tuple[EntryEnricher[T_Entry], ...] = tuple(enrichers)

    @abstractmethod
    def _read_raw_records(self, path: Path) -> Iterable[Mapping[str, Any]]:
        """Read raw records from the given dataset file."""

    def iter_entries(self, path: str | Path) -> Iterator[T_Entry]:
        """Yield validated and enriched entries one by one."""
        dataset_path = Path(path)
        for enricher in self._enrichers:
            enricher.prepare(dataset_path)

        for record in self._read_raw_records(dataset_path):
            entry = self.entry_cls.from_raw(record)
            for enricher in self._enrichers:
                entry = enricher.enrich(entry)
            yield entry

    def load(self, path: str | Path) -> list[T_Entry]:
        """Load all entries from the dataset file into memory."""
        return list(self.iter_entries(path))


@runtime_checkable
class GitClient(Protocol):
    """Port abstracting Git repository and worktree operations."""

    def is_bare_repo(self, repo_path: Path) -> bool: ...

    def clone_bare(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: float,
    ) -> None: ...

    def resolve_commit(self, repo_path: Path, rev: str) -> str | None: ...

    def fetch_commit(
        self,
        repo_path: Path,
        commit_hash: str,
        *,
        timeout_seconds: float,
    ) -> bool: ...

    def fetch_all(
        self,
        repo_path: Path,
        *,
        timeout_seconds: float,
    ) -> bool: ...

    def list_worktree_paths(self, bare_repo_path: Path) -> set[Path]: ...

    def prune_worktrees(self, bare_repo_path: Path) -> None: ...

    def add_worktree(
        self,
        bare_repo_path: Path,
        worktree_path: Path,
        commit: str,
    ) -> None: ...

    def checkout_detached(self, worktree_path: Path, commit: str) -> None: ...

    def remove_worktree(
        self,
        bare_repo_path: Path,
        worktree_path: Path,
        *,
        force: bool = True,
    ) -> None: ...


@runtime_checkable
class WorkspaceProvider(Protocol):
    """Port for preparing isolated Git worktrees for dataset entries."""

    def prepare_entry(
        self,
        entry: DatasetEntry,
        *,
        checkout_target: CheckoutTarget | None = None,
    ) -> EntryWorkspace: ...

    def run(
        self,
        entries: Iterable[DatasetEntry],
        *,
        checkout_target: CheckoutTarget | None = None,
        max_workers: int = 1,
        fail_fast: bool = False,
    ) -> PipelineResult: ...


@runtime_checkable
class PromptStrategy(Protocol):
    """Strategy port for rendering SZZ prompts and declaring their JSON output schema."""

    @property
    def version(self) -> str: ...

    @property
    def output_schema(self) -> dict[str, Any]: ...

    def render(self, workspace: EntryWorkspace) -> str: ...


class AgentRunner(ABC):
    """Abstract asynchronous runner that predicts inducing commits for one workspace."""

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Short identifier for the evaluated agent or SZZ method."""

    @abstractmethod
    async def run(
        self,
        workspace: EntryWorkspace,
        *,
        run_id: str,
    ) -> ExperimentPrediction:
        """Execute the agent against `workspace` and return a structured prediction."""


@runtime_checkable
class ResultStore(Protocol):
    """Repository port for persisting and resuming experiment predictions and manifests."""

    def run_dir_for(self, run_id: str) -> Path: ...

    def prediction_path_for(self, run_id: str, entry: DatasetEntry) -> Path: ...

    def load_successful(
        self, run_id: str, entry: DatasetEntry
    ) -> ExperimentPrediction | None: ...

    def save_prediction(
        self, run_id: str, entry: DatasetEntry, prediction: ExperimentPrediction
    ) -> Path: ...

    def save_manifest(self, summary: ExperimentRunSummary) -> Path: ...


@runtime_checkable
class OutputRenderer(Protocol):
    """Strategy port for rendering CLI outputs (human-readable text, JSON, etc.)."""

    def render_prepare(self, result: PipelineResult) -> str: ...

    def render_experiment(self, summary: ExperimentRunSummary) -> str: ...
