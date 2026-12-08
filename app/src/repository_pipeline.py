"""Pipeline that bare-clones repositories on demand and binds each DatasetEntry to a Git worktree."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
import logging
from pathlib import Path
import shutil
import threading
import time

from git import (
    BadName,
    BadObject,
    GitCommandError,
    InvalidGitRepositoryError,
    NoSuchPathError,
    Repo,
)

from datasets.base import DatasetEntry
from workspace import (
    CheckoutTarget,
    EntryWorkspace,
    PipelineFailure,
    PipelineResult,
    PipelineStage,
    repo_clone_slug,
    slugify_segment,
)

logger = logging.getLogger(__name__)

NON_INTERACTIVE_GIT_ENV: dict[str, str] = {
    "GIT_TERMINAL_PROMPT": "0",
    "GCM_INTERACTIVE": "never",
}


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


def _candidate_fixing_commits(entry: DatasetEntry) -> tuple[str, ...]:
    """Return candidate fixing commit hashes in priority order."""
    extra = getattr(entry, "all_fixing_commits_with_duplicates", None)
    if extra:
        return tuple(extra)
    return entry.fixing_commits


def _is_bare_repo(repo_path: Path) -> bool:
    """Return True if `repo_path` is an initialized bare Git repository."""
    if not repo_path.is_dir() or not (repo_path / "HEAD").is_file():
        return False
    try:
        with Repo(repo_path) as repo:
            return repo.bare
    except (InvalidGitRepositoryError, NoSuchPathError):
        return False


def _resolve_commit(repo: Repo, rev: str) -> str | None:
    """Resolve and verify `rev` as an existing 40-character commit SHA, or None if missing."""
    try:
        return repo.git.rev_parse("--verify", f"{rev}^{{commit}}").strip()
    except (BadName, BadObject, ValueError, GitCommandError):
        return None


def _list_worktree_paths(repo: Repo) -> set[Path]:
    """Return all registered worktree paths attached to a bare repository."""
    output = repo.git.worktree("list", "--porcelain")
    paths: set[Path] = set()
    for line in output.splitlines():
        if line.startswith("worktree "):
            raw_path = line.removeprefix("worktree ").strip()
            paths.add(Path(raw_path).resolve())
    return paths


class RepositoryPipeline:
    """Clones missing bare repositories and creates/reuses an isolated Git worktree per entry.

    Directory layout under `repository_root`:
        - `<repository_root>/clones/<repo_slug>.git`
        - `<repository_root>/worktrees/<source_dataset>/<cve_id>`
    """

    def __init__(
        self,
        repository_root: str | Path,
        *,
        checkout_target: CheckoutTarget = CheckoutTarget.FIX_COMMIT,
        fetch_if_missing: bool = True,
        clone_timeout_seconds: float = 300.0,
        worktree_subpath_fn: Callable[[DatasetEntry], Path] | None = None,
    ) -> None:
        self.repository_root = Path(repository_root).resolve()
        self.clones_dir = self.repository_root / "clones"
        self.worktrees_dir = self.repository_root / "worktrees"
        self.checkout_target = checkout_target
        self.fetch_if_missing = fetch_if_missing
        self.clone_timeout_seconds = clone_timeout_seconds
        self._worktree_subpath_fn = worktree_subpath_fn
        self._locks_guard = threading.Lock()
        self._repo_locks: dict[Path, threading.Lock] = {}

    def _get_repo_lock(self, clone_path: Path) -> threading.Lock:
        resolved = clone_path.resolve()
        with self._locks_guard:
            lock = self._repo_locks.get(resolved)
            if lock is None:
                lock = threading.Lock()
                self._repo_locks[resolved] = lock
            return lock

    def clone_path_for(self, repository_url: str) -> Path:
        """Compute the bare clone path for a repository URL."""
        return self.clones_dir / f"{repo_clone_slug(repository_url)}.git"

    def worktree_path_for(self, entry: DatasetEntry) -> Path:
        """Compute the isolated worktree path for a dataset entry."""
        if self._worktree_subpath_fn is not None:
            return self.worktrees_dir / self._worktree_subpath_fn(entry)
        dataset_slug = slugify_segment(entry.source_dataset)
        cve_slug = slugify_segment(entry.cve_id)
        return self.worktrees_dir / dataset_slug / cve_slug

    def ensure_bare_clone(self, repository_url: str) -> tuple[Path, bool]:
        """Ensure the bare repository exists locally; returns `(clone_path, cloned_now)`."""
        clone_path = self.clone_path_for(repository_url)
        lock = self._get_repo_lock(clone_path)
        with lock:
            return self._ensure_bare_clone_locked(repository_url, clone_path)

    def _ensure_bare_clone_locked(
        self, repository_url: str, clone_path: Path
    ) -> tuple[Path, bool]:
        if _is_bare_repo(clone_path):
            return clone_path, False

        if clone_path.exists():
            # Clean up empty clone directories left by aborted runs.
            if clone_path.is_dir() and not any(clone_path.iterdir()):
                clone_path.rmdir()
            else:
                raise RuntimeError(
                    f"Existing path is not a valid bare Git repository: {clone_path}"
                )

        self.clones_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.clones_dir.glob(f"{clone_path.name}.tmp-*"):
            shutil.rmtree(stale, ignore_errors=True)
        temp_clone = clone_path.with_name(f"{clone_path.name}.tmp-{threading.get_ident()}")

        try:
            logger.info("Cloning bare repository %s -> %s", repository_url, clone_path.name)
            started = time.perf_counter()
            with Repo.clone_from(
                repository_url,
                temp_clone,
                bare=True,
                env=NON_INTERACTIVE_GIT_ENV,
                kill_after_timeout=self.clone_timeout_seconds,
            ):
                pass
            temp_clone.rename(clone_path)
            logger.info(
                "Cloned %s in %.1fs", clone_path.name, time.perf_counter() - started
            )
        except Exception:
            if temp_clone.exists():
                shutil.rmtree(temp_clone, ignore_errors=True)
            raise

        return clone_path, True

    def _resolve_target_ref_locked(
        self,
        entry: DatasetEntry,
        bare_repo: Repo,
        clone_path: Path,
        checkout_target: CheckoutTarget,
    ) -> tuple[str, str]:
        if checkout_target is CheckoutTarget.DEFAULT_HEAD:
            commit = _resolve_commit(bare_repo, "HEAD")
            if commit is None:
                raise RepositoryPipelineError(
                    entry,
                    "commit_resolution",
                    f"Could not resolve HEAD in bare clone {clone_path}.",
                )
            return "HEAD", commit

        candidates = _candidate_fixing_commits(entry)
        if not candidates:
            raise RepositoryPipelineError(
                entry,
                "validation",
                "Entry has no fixing commits to resolve.",
            )

        suffix = "~1" if checkout_target is CheckoutTarget.FIX_PARENT else ""

        def try_resolve_all() -> tuple[str, str] | None:
            for commit_hash in candidates:
                rev = f"{commit_hash}{suffix}"
                resolved = _resolve_commit(bare_repo, rev)
                if resolved is not None:
                    return rev, resolved
            return None

        found = try_resolve_all()
        if found is not None:
            return found

        if self.fetch_if_missing:
            for commit_hash in candidates:
                try:
                    logger.info("Fetching missing commit %s in %s", commit_hash[:10], clone_path.name)
                    bare_repo.git.fetch(
                        "origin",
                        commit_hash,
                        env=NON_INTERACTIVE_GIT_ENV,
                        kill_after_timeout=self.clone_timeout_seconds,
                    )
                except GitCommandError:
                    continue
                found = try_resolve_all()
                if found is not None:
                    return found
            try:
                logger.info("Fetching all refs/tags in %s", clone_path.name)
                bare_repo.git.fetch(
                    "--all",
                    "--tags",
                    env=NON_INTERACTIVE_GIT_ENV,
                    kill_after_timeout=self.clone_timeout_seconds,
                )
            except GitCommandError:
                pass
            found = try_resolve_all()
            if found is not None:
                return found

        tried = ", ".join(f"{c}{suffix}" for c in candidates)
        raise RepositoryPipelineError(
            entry,
            "commit_resolution",
            f"None of the target revisions could be resolved in {clone_path}: [{tried}]",
        )

    def _ensure_worktree_locked(
        self,
        entry: DatasetEntry,
        bare_repo: Repo,
        clone_path: Path,
        worktree_path: Path,
        resolved_commit: str,
    ) -> bool:
        bare_repo.git.worktree("prune")
        registered_paths = _list_worktree_paths(bare_repo)
        resolved_wt = worktree_path.resolve()

        if resolved_wt in registered_paths and worktree_path.is_dir():
            with Repo(worktree_path) as wt_repo:
                current_head = _resolve_commit(wt_repo, "HEAD")
                if current_head != resolved_commit:
                    logger.info(
                        "Updating worktree [%s] %s -> %s",
                        entry.source_dataset,
                        entry.cve_id,
                        resolved_commit[:10],
                    )
                    wt_repo.git.checkout("--detach", "--force", resolved_commit)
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
        bare_repo.git.worktree("add", "--detach", str(worktree_path), resolved_commit)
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
        clone_path = self.clone_path_for(repository_url)
        worktree_path = self.worktree_path_for(entry)
        lock = self._get_repo_lock(clone_path)

        with lock:
            try:
                clone_path, cloned_now = self._ensure_bare_clone_locked(
                    repository_url, clone_path
                )
            except RepositoryPipelineError:
                raise
            except Exception as exc:
                raise RepositoryPipelineError(entry, "clone", str(exc)) from exc

            with Repo(clone_path) as bare_repo:
                target_ref, resolved_commit = self._resolve_target_ref_locked(
                    entry, bare_repo, clone_path, effective_target
                )

                try:
                    worktree_created_now = self._ensure_worktree_locked(
                        entry, bare_repo, clone_path, worktree_path, resolved_commit
                    )
                except RepositoryPipelineError:
                    raise
                except Exception as exc:
                    raise RepositoryPipelineError(entry, "worktree", str(exc)) from exc

        return EntryWorkspace(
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

    def run(
        self,
        entries: Iterable[DatasetEntry],
        *,
        checkout_target: CheckoutTarget | None = None,
        max_workers: int = 1,
        fail_fast: bool = False,
    ) -> PipelineResult:
        """Prepare clones and worktrees for a batch of dataset entries.

        Args:
            entries: Dataset entries to prepare.
            checkout_target: Optional override for the checkout target.
            max_workers: Number of concurrent worker threads (per-repository locking
                prevents concurrent mutations on the same bare clone).
            fail_fast: If True, re-raise the first `RepositoryPipelineError`.
        """
        entry_list = list(entries)
        result = PipelineResult()
        total = len(entry_list)
        logger.info("Preparing %d entries (workers=%d)", total, max_workers)

        if max_workers <= 1 or len(entry_list) <= 1:
            for idx, entry in enumerate(entry_list, start=1):
                try:
                    ws = self.prepare_entry(entry, checkout_target=checkout_target)
                    result.workspaces.append(ws)
                    logger.info(
                        "Prepared %d/%d: [%s] %s @ %s",
                        idx,
                        total,
                        entry.source_dataset,
                        entry.cve_id,
                        ws.resolved_commit[:10],
                    )
                except RepositoryPipelineError as err:
                    logger.warning(
                        "Preparation failed %d/%d: [%s] %s (%s): %s",
                        idx,
                        total,
                        err.entry.source_dataset,
                        err.entry.cve_id,
                        err.stage,
                        err.detail,
                    )
                    if fail_fast:
                        raise
                    result.failures.append(
                        PipelineFailure(
                            entry=err.entry, stage=err.stage, message=err.detail
                        )
                    )
            return result

        completed_counter = 0
        counter_lock = threading.Lock()

        def _worker(entry: DatasetEntry) -> EntryWorkspace | PipelineFailure:
            nonlocal completed_counter
            try:
                ws = self.prepare_entry(entry, checkout_target=checkout_target)
                with counter_lock:
                    completed_counter += 1
                    done = completed_counter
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
                    completed_counter += 1
                    done = completed_counter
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

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for outcome in executor.map(_worker, entry_list):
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
        lock = self._get_repo_lock(workspace.clone_path)
        with lock:
            with Repo(workspace.clone_path) as bare_repo:
                if workspace.worktree_path.exists():
                    args = ["remove"]
                    if force:
                        args.append("--force")
                    args.append(str(workspace.worktree_path))
                    bare_repo.git.worktree(*args)
                bare_repo.git.worktree("prune")
