"""Git adapter, commit resolution strategies, locking, and repository pipeline."""

from szz_agent.git.client import GitPythonClient, NON_INTERACTIVE_GIT_ENV
from szz_agent.git.locks import KeyedLockManager
from szz_agent.git.naming import (
    AnonymizedWorktreeNaming,
    ExplicitWorktreeNaming,
    WorktreeNamingMode,
    WorktreeNamingStrategy,
    get_worktree_naming,
)
from szz_agent.git.pipeline import RepositoryPipeline, RepositoryPipelineError
from szz_agent.git.resolution import (
    CommitResolutionError,
    CommitResolutionStrategy,
    DEFAULT_COMMIT_STRATEGIES,
    DefaultHeadStrategy,
    FixingCommitStrategy,
)

__all__ = [
    "AnonymizedWorktreeNaming",
    "CommitResolutionError",
    "CommitResolutionStrategy",
    "DEFAULT_COMMIT_STRATEGIES",
    "DefaultHeadStrategy",
    "ExplicitWorktreeNaming",
    "FixingCommitStrategy",
    "GitPythonClient",
    "KeyedLockManager",
    "NON_INTERACTIVE_GIT_ENV",
    "RepositoryPipeline",
    "RepositoryPipelineError",
    "WorktreeNamingMode",
    "WorktreeNamingStrategy",
    "get_worktree_naming",
]
