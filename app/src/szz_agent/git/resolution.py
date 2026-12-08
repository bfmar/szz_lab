"""Strategy pattern for resolving target Git commits from a `DatasetEntry`."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

from szz_agent.domain.models import CheckoutTarget, DatasetEntry, PipelineStage
from szz_agent.ports.interfaces import GitClient

logger = logging.getLogger(__name__)


class CommitResolutionError(RuntimeError):
    """Raised when a `CommitResolutionStrategy` cannot resolve a target commit."""

    def __init__(self, stage: PipelineStage, message: str) -> None:
        self.stage = stage
        self.detail = message
        super().__init__(message)


class CommitResolutionStrategy(Protocol):
    """Strategy interface for resolving `(target_ref, resolved_sha)` inside a bare clone."""

    def resolve(
        self,
        entry: DatasetEntry,
        clone_path: Path,
        git_client: GitClient,
        *,
        fetch_if_missing: bool,
        timeout_seconds: float,
    ) -> tuple[str, str]: ...


class DefaultHeadStrategy:
    """Resolves the bare clone's default `HEAD` commit."""

    def resolve(
        self,
        entry: DatasetEntry,
        clone_path: Path,
        git_client: GitClient,
        *,
        fetch_if_missing: bool,
        timeout_seconds: float,
    ) -> tuple[str, str]:
        commit = git_client.resolve_commit(clone_path, "HEAD")
        if commit is None:
            raise CommitResolutionError(
                "commit_resolution",
                f"Could not resolve HEAD in bare clone {clone_path}.",
            )
        return "HEAD", commit


class FixingCommitStrategy:
    """Resolves the first available candidate fixing commit (or its N-th parent)."""

    def __init__(self, *, parent_offset: int = 0) -> None:
        self._suffix = f"~{parent_offset}" if parent_offset > 0 else ""

    def _try_resolve_any(
        self,
        candidates: tuple[str, ...],
        clone_path: Path,
        git_client: GitClient,
    ) -> tuple[str, str] | None:
        for commit_hash in candidates:
            rev = f"{commit_hash}{self._suffix}"
            resolved = git_client.resolve_commit(clone_path, rev)
            if resolved is not None:
                return rev, resolved
        return None

    def resolve(
        self,
        entry: DatasetEntry,
        clone_path: Path,
        git_client: GitClient,
        *,
        fetch_if_missing: bool,
        timeout_seconds: float,
    ) -> tuple[str, str]:
        candidates = entry.candidate_fixing_commits
        if not candidates:
            raise CommitResolutionError(
                "validation",
                "Entry has no fixing commits to resolve.",
            )

        found = self._try_resolve_any(candidates, clone_path, git_client)
        if found is not None:
            return found

        if fetch_if_missing:
            for commit_hash in candidates:
                logger.info(
                    "Fetching missing commit %s in %s",
                    commit_hash[:10],
                    clone_path.name,
                )
                if git_client.fetch_commit(
                    clone_path, commit_hash, timeout_seconds=timeout_seconds
                ):
                    found = self._try_resolve_any(candidates, clone_path, git_client)
                    if found is not None:
                        return found

            logger.info("Fetching all refs/tags in %s", clone_path.name)
            git_client.fetch_all(clone_path, timeout_seconds=timeout_seconds)
            found = self._try_resolve_any(candidates, clone_path, git_client)
            if found is not None:
                return found

        tried = ", ".join(f"{commit}{self._suffix}" for commit in candidates)
        raise CommitResolutionError(
            "commit_resolution",
            f"None of the target revisions could be resolved in {clone_path}: [{tried}]",
        )


DEFAULT_COMMIT_STRATEGIES: dict[CheckoutTarget, CommitResolutionStrategy] = {
    CheckoutTarget.FIX_COMMIT: FixingCommitStrategy(parent_offset=0),
    CheckoutTarget.FIX_PARENT: FixingCommitStrategy(parent_offset=1),
    CheckoutTarget.DEFAULT_HEAD: DefaultHeadStrategy(),
}
