"""Strategy pattern for naming isolated Git worktree directories."""

from __future__ import annotations

from enum import StrEnum
import hashlib
from pathlib import Path
from typing import Protocol

from szz_agent.domain.models import DatasetEntry
from szz_agent.domain.urls import slugify_segment


class WorktreeNamingMode(StrEnum):
    """Built-in naming policies for per-entry worktree directories."""

    ANONYMIZED = "anonymized"
    EXPLICIT = "explicit"


class WorktreeNamingStrategy(Protocol):
    """Strategy interface mapping a `DatasetEntry` to a relative worktree path."""

    def subpath_for(self, entry: DatasetEntry) -> Path: ...


class AnonymizedWorktreeNaming:
    """Deterministic naming without CVE ID or dataset name leakage.

    Produces `<fix_prefix>_<case_hash>` (e.g., `fix_8cf6848f_3a91c4e2`), keeping
    a traceable reference to the fixing commit (already given in the prompt) plus
    an opaque 8-char SHA-256 hash of `(source_dataset, cve_id)` to isolate entries
    across datasets while keeping the agent's `cwd` free of CVE/dataset labels.
    """

    def subpath_for(self, entry: DatasetEntry) -> Path:
        identity = f"{entry.source_dataset}\0{entry.cve_id}".encode("utf-8")
        case_hash = hashlib.sha256(identity).hexdigest()[:8]
        candidates = entry.candidate_fixing_commits
        if candidates:
            fix_prefix = slugify_segment(candidates[0])[:8].lower()
            return Path(f"fix_{fix_prefix}_{case_hash}")
        return Path(f"case_{case_hash}")


class ExplicitWorktreeNaming:
    """Human-readable `<source_dataset>/<cve_id>` naming (for debugging/legacy layouts)."""

    def subpath_for(self, entry: DatasetEntry) -> Path:
        return (
            Path(slugify_segment(entry.source_dataset))
            / slugify_segment(entry.cve_id)
        )


def get_worktree_naming(
    mode: WorktreeNamingMode | WorktreeNamingStrategy,
) -> WorktreeNamingStrategy:
    """Resolve a `WorktreeNamingMode` enum (or strategy instance) to a strategy."""
    if not isinstance(mode, WorktreeNamingMode):
        return mode
    if mode is WorktreeNamingMode.EXPLICIT:
        return ExplicitWorktreeNaming()
    return AnonymizedWorktreeNaming()
