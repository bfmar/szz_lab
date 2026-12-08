"""Abstract and concrete entry models and loaders for SZZ datasets."""

from datasets.back_to_the_roots import (
    BackToTheRootsEntry,
    BackToTheRootsLoader,
    CommitDiffStats,
)
from datasets.base import (
    DatasetEntry,
    DatasetLoader,
    JsonListDatasetLoader,
    canonical_repo_url,
    normalize_repo_url,
)
from datasets.vszz_verified_oracle import (
    KNOWN_PROJECT_REPOSITORIES,
    OracleFixingDetail,
    OracleInducingCommit,
    VszzVerifiedOracleEntry,
    VszzVerifiedOracleLoader,
)

__all__ = [
    "BackToTheRootsEntry",
    "BackToTheRootsLoader",
    "CommitDiffStats",
    "DatasetEntry",
    "DatasetLoader",
    "JsonListDatasetLoader",
    "KNOWN_PROJECT_REPOSITORIES",
    "OracleFixingDetail",
    "OracleInducingCommit",
    "VszzVerifiedOracleEntry",
    "VszzVerifiedOracleLoader",
    "canonical_repo_url",
    "normalize_repo_url",
]
