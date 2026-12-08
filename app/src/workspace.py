"""Data models for dataset entry workspaces and repository pipeline results."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
import re
from typing import Any, Literal
from urllib.parse import urlparse

from git import Repo

from datasets.base import DatasetEntry, canonical_repo_url


class CheckoutTarget(StrEnum):
    """Commit target checked out when creating a dataset entry's worktree."""

    FIX_COMMIT = "fix_commit"
    FIX_PARENT = "fix_parent"
    DEFAULT_HEAD = "default_head"


PipelineStage = Literal["validation", "clone", "commit_resolution", "worktree"]


def slugify_segment(value: str) -> str:
    """Convert an arbitrary identifier into a filesystem-safe slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value.strip())
    cleaned = cleaned.strip("._-")
    return cleaned or "unknown"


def repo_clone_slug(repo_url: str) -> str:
    """Derive a deterministic, collision-free bare clone directory slug from a repo URL.

    Example:
        `https://github.com/apache/struts.git` -> `github.com__apache__struts`
    """
    canonical = canonical_repo_url(repo_url) or repo_url.strip()
    parsed = urlparse(canonical)
    parts: list[str] = []
    if parsed.netloc:
        parts.append(slugify_segment(parsed.netloc))
    if parsed.path:
        for segment in parsed.path.strip("/").split("/"):
            if segment:
                parts.append(slugify_segment(segment))
    if not parts:
        parts.append(slugify_segment(canonical))
    return "__".join(parts)


@dataclass(frozen=True, slots=True)
class EntryWorkspace:
    """Association between a `DatasetEntry`, its bare clone, and its isolated Git worktree."""

    entry: DatasetEntry
    repository_url: str
    clone_path: Path
    worktree_path: Path
    checkout_target: CheckoutTarget
    target_ref: str
    resolved_commit: str
    cloned_now: bool = False
    worktree_created_now: bool = False

    def open_repo(self) -> Repo:
        """Open this entry's isolated worktree as a GitPython `Repo`."""
        return Repo(self.worktree_path)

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


@dataclass(frozen=True, slots=True)
class PipelineFailure:
    """Captures an error encountered while preparing a single dataset entry."""

    entry: DatasetEntry
    stage: PipelineStage
    message: str


@dataclass(slots=True)
class PipelineResult:
    """Aggregated outcome of running `RepositoryPipeline` across multiple entries."""

    workspaces: list[EntryWorkspace] = field(default_factory=list)
    failures: list[PipelineFailure] = field(default_factory=list)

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
