"""Core domain models for SZZ dataset entries and prepared workspaces."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field


class CheckoutTarget(StrEnum):
    """Commit target checked out when creating a dataset entry's worktree."""

    FIX_COMMIT = "fix_commit"
    FIX_PARENT = "fix_parent"
    DEFAULT_HEAD = "default_head"


PipelineStage = Literal["validation", "clone", "commit_resolution", "worktree"]


class DatasetEntry(BaseModel, ABC):
    """Abstract contract for any SZZ vulnerability dataset entry.

    Concrete dataset implementations inherit from `DatasetEntry` and expose the
    canonical properties below so pipelines, agents, and evaluators can process
    heterogeneous datasets polymorphically.
    """

    model_config = ConfigDict(frozen=True)

    @property
    @abstractmethod
    def source_dataset(self) -> str:
        """Identifier of the origin dataset for this entry."""

    @property
    @abstractmethod
    def cve_id(self) -> str:
        """CVE identifier of the vulnerability (e.g., `CVE-2017-2617`)."""

    @property
    @abstractmethod
    def project_name(self) -> str:
        """Target project/repository name."""

    @property
    @abstractmethod
    def repository_url(self) -> str | None:
        """Canonical Git repository URL, when available."""

    @property
    @abstractmethod
    def fixing_commits(self) -> tuple[str, ...]:
        """Primary fixing commit hashes."""

    @property
    @abstractmethod
    def inducing_commits(self) -> tuple[str, ...]:
        """Ground-truth vulnerability-introducing (inducing) commit hashes."""

    @property
    @abstractmethod
    def cwes(self) -> tuple[str, ...]:
        """CWE identifiers associated with the vulnerability, when available."""

    @property
    def candidate_fixing_commits(self) -> tuple[str, ...]:
        """Fixing commit hashes in resolution priority order (including duplicates if any)."""
        return self.fixing_commits

    @classmethod
    @abstractmethod
    def from_raw(cls, record: Mapping[str, Any]) -> Self:
        """Build a validated typed entry instance from a raw dataset record."""

    def to_generic_dict(self) -> dict[str, Any]:
        """Serialize into the dataset-agnostic dictionary schema."""
        return {
            "source_dataset": self.source_dataset,
            "cve_id": self.cve_id,
            "project_name": self.project_name,
            "repository_url": self.repository_url,
            "cwes": list(self.cwes),
            "fixing_commits": list(self.fixing_commits),
            "inducing_commits": list(self.inducing_commits),
        }


class EntryWorkspace(BaseModel):
    """Association between a `DatasetEntry`, its bare clone, and its isolated Git worktree."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    entry: DatasetEntry
    repository_url: str
    clone_path: Path
    worktree_path: Path
    checkout_target: CheckoutTarget
    target_ref: str
    resolved_commit: str
    cloned_now: bool = False
    worktree_created_now: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize the entry-to-worktree association for logging or agent handoff."""
        return {
            "entry": self.entry.to_generic_dict(),
            "repository_url": self.repository_url,
            "clone_path": str(self.clone_path),
            "worktree_path": str(self.worktree_path),
            "checkout_target": self.checkout_target.value,
            "target_ref": self.target_ref,
            "resolved_commit": self.resolved_commit,
            "cloned_now": self.cloned_now,
            "worktree_created_now": self.worktree_created_now,
        }


class PipelineFailure(BaseModel):
    """Error encountered while preparing a single dataset entry."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    entry: DatasetEntry
    stage: PipelineStage
    message: str

    def to_summary_dict(self) -> dict[str, str]:
        return {
            "cve_id": self.entry.cve_id,
            "source_dataset": self.entry.source_dataset,
            "stage": self.stage,
            "message": self.message,
        }


class PipelineResult(BaseModel):
    """Aggregated outcome of preparing workspaces across multiple entries."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    workspaces: list[EntryWorkspace] = Field(default_factory=list)
    failures: list[PipelineFailure] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.workspaces) + len(self.failures)

    @property
    def succeeded(self) -> int:
        return len(self.workspaces)

    @property
    def failed(self) -> int:
        return len(self.failures)

    def by_cve(self) -> dict[str, list[EntryWorkspace]]:
        """Group prepared workspaces by CVE identifier."""
        grouped: dict[str, list[EntryWorkspace]] = {}
        for ws in self.workspaces:
            grouped.setdefault(ws.entry.cve_id, []).append(ws)
        return grouped
