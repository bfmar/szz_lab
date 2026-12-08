"""GitPython adapter implementing the `GitClient` port."""

from __future__ import annotations

from pathlib import Path

from git import (
    BadName,
    BadObject,
    GitCommandError,
    InvalidGitRepositoryError,
    NoSuchPathError,
    Repo,
)

NON_INTERACTIVE_GIT_ENV: dict[str, str] = {
    "GIT_TERMINAL_PROMPT": "0",
    "GCM_INTERACTIVE": "never",
}


class GitPythonClient:
    """Adapter around `gitpython` that satisfies the `GitClient` port."""

    def __init__(self, *, env: dict[str, str] | None = None) -> None:
        self._env = dict(NON_INTERACTIVE_GIT_ENV if env is None else env)

    def is_bare_repo(self, repo_path: Path) -> bool:
        """Return True if `repo_path` is an initialized bare Git repository."""
        if not repo_path.is_dir() or not (repo_path / "HEAD").is_file():
            return False
        try:
            with Repo(repo_path) as repo:
                return repo.bare
        except (InvalidGitRepositoryError, NoSuchPathError):
            return False

    def clone_bare(
        self,
        repository_url: str,
        destination: Path,
        *,
        timeout_seconds: float,
    ) -> None:
        """Bare-clone `repository_url` into `destination` non-interactively."""
        with Repo.clone_from(
            repository_url,
            destination,
            bare=True,
            env=self._env,
            kill_after_timeout=timeout_seconds,
        ):
            pass

    def resolve_commit(self, repo_path: Path, rev: str) -> str | None:
        """Resolve and verify `rev` as a full 40-char commit SHA, or None if missing."""
        try:
            with Repo(repo_path) as repo:
                return repo.git.rev_parse("--verify", f"{rev}^{{commit}}").strip()
        except (
            BadName,
            BadObject,
            ValueError,
            GitCommandError,
            InvalidGitRepositoryError,
            NoSuchPathError,
        ):
            return None

    def fetch_commit(
        self,
        repo_path: Path,
        commit_hash: str,
        *,
        timeout_seconds: float,
    ) -> bool:
        """Attempt to fetch a specific commit hash from `origin`."""
        try:
            with Repo(repo_path) as repo:
                repo.git.fetch(
                    "origin",
                    commit_hash,
                    env=self._env,
                    kill_after_timeout=timeout_seconds,
                )
            return True
        except GitCommandError:
            return False

    def fetch_all(
        self,
        repo_path: Path,
        *,
        timeout_seconds: float,
    ) -> bool:
        """Attempt to fetch all refs and tags from configured remotes."""
        try:
            with Repo(repo_path) as repo:
                repo.git.fetch(
                    "--all",
                    "--tags",
                    env=self._env,
                    kill_after_timeout=timeout_seconds,
                )
            return True
        except GitCommandError:
            return False

    def list_worktree_paths(self, bare_repo_path: Path) -> set[Path]:
        """Return all registered worktree paths attached to `bare_repo_path`."""
        with Repo(bare_repo_path) as repo:
            output = repo.git.worktree("list", "--porcelain")
        paths: set[Path] = set()
        for line in output.splitlines():
            if line.startswith("worktree "):
                raw_path = line.removeprefix("worktree ").strip()
                paths.add(Path(raw_path).resolve())
        return paths

    def prune_worktrees(self, bare_repo_path: Path) -> None:
        """Prune stale worktree metadata in `bare_repo_path`."""
        with Repo(bare_repo_path) as repo:
            repo.git.worktree("prune")

    def add_worktree(
        self,
        bare_repo_path: Path,
        worktree_path: Path,
        commit: str,
    ) -> None:
        """Create a detached Git worktree at `worktree_path` pointing to `commit`."""
        with Repo(bare_repo_path) as repo:
            repo.git.worktree("add", "--detach", str(worktree_path), commit)

    def checkout_detached(self, worktree_path: Path, commit: str) -> None:
        """Force-checkout a detached commit inside an existing worktree."""
        with Repo(worktree_path) as repo:
            repo.git.checkout("--detach", "--force", commit)

    def remove_worktree(
        self,
        bare_repo_path: Path,
        worktree_path: Path,
        *,
        force: bool = True,
    ) -> None:
        """Remove a worktree and prune stale metadata from its bare clone."""
        with Repo(bare_repo_path) as repo:
            if worktree_path.exists():
                args = ["remove"]
                if force:
                    args.append("--force")
                args.append(str(worktree_path))
                repo.git.worktree(*args)
            repo.git.worktree("prune")
