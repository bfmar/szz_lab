"""Repository pipeline: bare-clones repositories on demand and manages isolated Git worktrees."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import shutil
import threading
import time
from typing import Any

from szz_agent.domain.models import (
    CheckoutTarget,
    DatasetEntry,
    EntryWorkspace,
    PipelineFailure,
    PipelineResult,
    PipelineStage,
)
from szz_agent.domain.urls import (
    DEFAULT_URL_NORMALIZER,
    RepositoryUrlNormalizer,
)
from szz_agent.git.client import GitPythonClient
from szz_agent.git.locks import KeyedLockManager
from szz_agent.git.naming import (
    WorktreeNamingMode,
    WorktreeNamingStrategy,
    get_worktree_naming,
)
from szz_agent.git.resolution import (
    CommitResolutionError,
    CommitResolutionStrategy,
    DEFAULT_COMMIT_STRATEGIES,
)
from szz_agent.ports.interfaces import GitClient

logger = logging.getLogger(__name__)


class RepositoryPipelineError(RuntimeError):
    """Raised when a single dataset entry fails during repository or worktree preparation."""

    def __init__(
        self,
        entry: DatasetEntry,
        stage: PipelineStage,
        message: str,
    ) -> None:
        self.entry = entry
        self.stage = stage
        self.detail = message
        super().__init__(
            f"[{stage}] Failed to prepare {entry.cve_id} ({entry.source_dataset}): {message}"
        )


class RepositoryPipeline:
    """Clones missing bare repositories and creates/reuses an isolated Git worktree per entry.

    Directory layout under `repository_root`:
        - `<repository_root>/clones/<repo_slug>.git`
        - `<repository_root>/worktrees/<worktree_subpath>` (anonymized `fix_<sha8>_<hash8>` by default)
        - `<repository_root>/worktree_index.json` (reverse lookup mapping worktrees back to CVE/dataset)
    """

    def __init__(
        self,
        repository_root: str | Path,
        *,
        checkout_target: CheckoutTarget = CheckoutTarget.FIX_COMMIT,
        fetch_if_missing: bool = True,
        clone_timeout_seconds: float = 300.0,
        worktree_naming: WorktreeNamingMode
        | WorktreeNamingStrategy = WorktreeNamingMode.ANONYMIZED,
        worktree_subpath_fn: Callable[[DatasetEntry], Path] | None = None,
        git_client: GitClient | None = None,
        url_normalizer: RepositoryUrlNormalizer | None = None,
        resolution_strategies: Mapping[CheckoutTarget, CommitResolutionStrategy]
        | None = None,
    ) -> None:
        self.repository_root = Path(repository_root).resolve()
        self.clones_dir = self.repository_root / "clones"
        self.worktrees_dir = self.repository_root / "worktrees"
        self.worktree_index_path = self.repository_root / "worktree_index.json"
        self.checkout_target = checkout_target
        self.fetch_if_missing = fetch_if_missing
        self.clone_timeout_seconds = clone_timeout_seconds
        self._worktree_naming = get_worktree_naming(worktree_naming)
        self._worktree_subpath_fn = worktree_subpath_fn
        self._git: GitClient = git_client or GitPythonClient()
        self._urls = url_normalizer or DEFAULT_URL_NORMALIZER
        self._strategies = dict(
            DEFAULT_COMMIT_STRATEGIES
            if resolution_strategies is None
            else resolution_strategies
        )
        self._repo_locks: KeyedLockManager[Path] = KeyedLockManager()
        self._index_lock = threading.Lock()

    def clone_path_for(self, repository_url: str) -> Path:
        """Compute the bare clone path for a repository URL."""
        return self.clones_dir / f"{self._urls.clone_slug(repository_url)}.git"

    def worktree_path_for(self, entry: DatasetEntry) -> Path:
        """Compute the isolated worktree path for a dataset entry."""
        if self._worktree_subpath_fn is not None:
            return self.worktrees_dir / self._worktree_subpath_fn(entry)
        return self.worktrees_dir / self._worktree_naming.subpath_for(entry)

    def _record_worktree_index(self, workspace: EntryWorkspace) -> None:
        """Persist a local reverse-lookup entry in `repository/worktree_index.json`."""
        try:
            key = str(workspace.worktree_path.relative_to(self.worktrees_dir))
        except ValueError:
            key = workspace.worktree_path.name

        record: dict[str, Any] = {
            "source_dataset": workspace.entry.source_dataset,
            "cve_id": workspace.entry.cve_id,
            "project_name": workspace.entry.project_name,
            "repository_url": workspace.repository_url,
            "fixing_commits": list(workspace.entry.fixing_commits),
            "resolved_commit": workspace.resolved_commit,
            "worktree_path": str(workspace.worktree_path),
        }
        with self._index_lock:
            index: dict[str, Any] = {}
            if self.worktree_index_path.is_file():
                try:
                    loaded = json.loads(
                        self.worktree_index_path.read_text(encoding="utf-8")
                    )
                    if isinstance(loaded, dict):
                        index = loaded
                except (OSError, json.JSONDecodeError):
                    index = {}
            index[key] = record
            self.worktree_index_path.parent.mkdir(parents=True, exist_ok=True)
            self.worktree_index_path.write_text(
                json.dumps(index, indent=2, sort_keys=True),
                encoding="utf-8",
            )

    def ensure_bare_clone(self, repository_url: str) -> tuple[Path, bool]:
        """Ensure the bare repository exists locally; returns `(clone_path, cloned_now)`."""
        clone_path = self.clone_path_for(repository_url)
        with self._repo_locks.acquire(clone_path.resolve()):
            return self._ensure_bare_clone_locked(repository_url, clone_path)

    def _ensure_bare_clone_locked(
        self, repository_url: str, clone_path: Path
    ) -> tuple[Path, bool]:
        if self._git.is_bare_repo(clone_path):
            return clone_path, False

        if clone_path.exists():
            if clone_path.is_dir() and not any(clone_path.iterdir()):
                clone_path.rmdir()
            else:
                raise RuntimeError(
                    f"Existing path is not a valid bare Git repository: {clone_path}"
                )

        self.clones_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.clones_dir.glob(f"{clone_path.name}.tmp-*"):
            shutil.rmtree(stale, ignore_errors=True)
        temp_clone = clone_path.with_name(
            f"{clone_path.name}.tmp-{threading.get_ident()}"
        )

        try:
            logger.info(
                "Cloning bare repository %s -> %s", repository_url, clone_path.name
            )
            started = time.perf_counter()
            self._git.clone_bare(
                repository_url,
                temp_clone,
                timeout_seconds=self.clone_timeout_seconds,
            )
            temp_clone.rename(clone_path)
            logger.info(
                "Cloned %s in %.1fs",
                clone_path.name,
                time.perf_counter() - started,
            )
        except Exception:
            if temp_clone.exists():
                shutil.rmtree(temp_clone, ignore_errors=True)
            raise

        return clone_path, True

    def _ensure_worktree_locked(
        self,
        entry: DatasetEntry,
        clone_path: Path,
        worktree_path: Path,
        resolved_commit: str,
    ) -> bool:
        self._git.prune_worktrees(clone_path)
        registered_paths = self._git.list_worktree_paths(clone_path)
        resolved_wt = worktree_path.resolve()

        if resolved_wt in registered_paths and worktree_path.is_dir():
            current_head = self._git.resolve_commit(worktree_path, "HEAD")
            if current_head != resolved_commit:
                logger.info(
                    "Updating worktree [%s] %s -> %s",
                    entry.source_dataset,
                    entry.cve_id,
                    resolved_commit[:10],
                )
                self._git.checkout_detached(worktree_path, resolved_commit)
            else:
                logger.debug(
                    "Reusing worktree [%s] %s @ %s",
                    entry.source_dataset,
                    entry.cve_id,
                    resolved_commit[:10],
                )
            return False

        if worktree_path.exists():
            if worktree_path.is_dir() and not any(worktree_path.iterdir()):
                worktree_path.rmdir()
            else:
                raise RepositoryPipelineError(
                    entry,
                    "worktree",
                    f"Target worktree path already exists and is not registered with {clone_path}: {worktree_path}",
                )

        worktree_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Creating worktree [%s] %s @ %s (%s)",
            entry.source_dataset,
            entry.cve_id,
            resolved_commit[:10],
            worktree_path,
        )
        self._git.add_worktree(clone_path, worktree_path, resolved_commit)
        return True

    def prepare_entry(
        self,
        entry: DatasetEntry,
        *,
        checkout_target: CheckoutTarget | None = None,
    ) -> EntryWorkspace:
        """Clone the entry's repository if needed and associate it with a worktree."""
        repository_url = entry.repository_url
        if not repository_url:
            raise RepositoryPipelineError(
                entry,
                "validation",
                "Entry has no resolved repository_url.",
            )

        effective_target = checkout_target or self.checkout_target
        strategy = self._strategies[effective_target]
        clone_path = self.clone_path_for(repository_url)
        worktree_path = self.worktree_path_for(entry)

        with self._repo_locks.acquire(clone_path.resolve()):
            try:
                clone_path, cloned_now = self._ensure_bare_clone_locked(
                    repository_url, clone_path
                )
            except RepositoryPipelineError:
                raise
            except Exception as exc:
                raise RepositoryPipelineError(entry, "clone", str(exc)) from exc

            try:
                target_ref, resolved_commit = strategy.resolve(
                    entry,
                    clone_path,
                    self._git,
                    fetch_if_missing=self.fetch_if_missing,
                    timeout_seconds=self.clone_timeout_seconds,
                )
            except CommitResolutionError as exc:
                raise RepositoryPipelineError(
                    entry, exc.stage, exc.detail
                ) from exc

            try:
                worktree_created_now = self._ensure_worktree_locked(
                    entry, clone_path, worktree_path, resolved_commit
                )
            except RepositoryPipelineError:
                raise
            except Exception as exc:
                raise RepositoryPipelineError(entry, "worktree", str(exc)) from exc

        workspace = EntryWorkspace(
            entry=entry,
            repository_url=repository_url,
            clone_path=clone_path,
            worktree_path=worktree_path,
            checkout_target=effective_target,
            target_ref=target_ref,
            resolved_commit=resolved_commit,
            cloned_now=cloned_now,
            worktree_created_now=worktree_created_now,
        )
        self._record_worktree_index(workspace)
        return workspace

    def run(
        self,
        entries: Iterable[DatasetEntry],
        *,
        checkout_target: CheckoutTarget | None = None,
        max_workers: int = 1,
        fail_fast: bool = False,
    ) -> PipelineResult:
        """Prepare clones and worktrees for a batch of dataset entries.

        Preserves input ordering and serializes mutations per bare clone.
        """
        entry_list = list(entries)
        total = len(entry_list)
        logger.info("Preparing %d entries (workers=%d)", total, max_workers)

        completed = 0
        counter_lock = threading.Lock()

        def _process_one(entry: DatasetEntry) -> EntryWorkspace | PipelineFailure:
            nonlocal completed
            try:
                ws = self.prepare_entry(entry, checkout_target=checkout_target)
                with counter_lock:
                    completed += 1
                    done = completed
                logger.info(
                    "Prepared %d/%d: [%s] %s @ %s",
                    done,
                    total,
                    entry.source_dataset,
                    entry.cve_id,
                    ws.resolved_commit[:10],
                )
                return ws
            except RepositoryPipelineError as err:
                with counter_lock:
                    completed += 1
                    done = completed
                logger.warning(
                    "Preparation failed %d/%d: [%s] %s (%s): %s",
                    done,
                    total,
                    err.entry.source_dataset,
                    err.entry.cve_id,
                    err.stage,
                    err.detail,
                )
                if fail_fast:
                    raise
                return PipelineFailure(
                    entry=err.entry, stage=err.stage, message=err.detail
                )

        if max_workers <= 1 or total <= 1:
            outcomes: Iterable[EntryWorkspace | PipelineFailure] = (
                _process_one(entry) for entry in entry_list
            )
            return self._collect_outcomes(outcomes)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            return self._collect_outcomes(executor.map(_process_one, entry_list))

    @staticmethod
    def _collect_outcomes(
        outcomes: Iterable[EntryWorkspace | PipelineFailure],
    ) -> PipelineResult:
        result = PipelineResult()
        for outcome in outcomes:
            if isinstance(outcome, EntryWorkspace):
                result.workspaces.append(outcome)
            else:
                result.failures.append(outcome)
        return result

    def remove_worktree(
        self,
        workspace: EntryWorkspace,
        *,
        force: bool = True,
    ) -> None:
        """Remove a prepared worktree and prune stale metadata from its bare clone."""
        with self._repo_locks.acquire(workspace.clone_path.resolve()):
            self._git.remove_worktree(
                workspace.clone_path,
                workspace.worktree_path,
                force=force,
            )
