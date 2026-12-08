"""Dataset loaders, enrichers, and registry for SZZ datasets."""

from szz_agent.datasets.back_to_the_roots import (
    BackToTheRootsEntry,
    BackToTheRootsLoader,
    CommitDiffStats,
)
from szz_agent.datasets.base import (
    JsonListDatasetLoader,
    load_cwe_csv_map,
    resolve_sibling_file,
)
from szz_agent.datasets.enrichers import (
    CweCsvEnricher,
    RepositoryResolutionChain,
    VszzRepositoryIndex,
)
from szz_agent.datasets.registry import (
    DEFAULT_DATASET_REGISTRY,
    DatasetRegistry,
    DatasetSpec,
    build_default_dataset_registry,
)
from szz_agent.datasets.vszz_verified_oracle import (
    KNOWN_PROJECT_REPOSITORIES,
    OracleFixingDetail,
    OracleInducingCommit,
    VszzRepositoryEnricher,
    VszzVerifiedOracleEntry,
    VszzVerifiedOracleLoader,
)

__all__ = [
    "BackToTheRootsEntry",
    "BackToTheRootsLoader",
    "CommitDiffStats",
    "CweCsvEnricher",
    "DEFAULT_DATASET_REGISTRY",
    "DatasetRegistry",
    "DatasetSpec",
    "JsonListDatasetLoader",
    "KNOWN_PROJECT_REPOSITORIES",
    "OracleFixingDetail",
    "OracleInducingCommit",
    "RepositoryResolutionChain",
    "VszzRepositoryEnricher",
    "VszzRepositoryIndex",
    "VszzVerifiedOracleEntry",
    "VszzVerifiedOracleLoader",
    "build_default_dataset_registry",
    "load_cwe_csv_map",
    "resolve_sibling_file",
]
