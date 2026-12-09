"""Analysis utilities for SZZ dataset exploration and experiment evaluation (RQ1/RQ2/RQ3)."""

from szz_analysis.error_analysis import (
    CommitMetadata,
    assign_error_mode,
    build_error_analysis_dataframe,
    classify_git_relation,
    inspect_commit,
    resolve_bare_clone_path,
    summarize_error_modes,
)
from szz_analysis.models import (
    AggregateMetrics,
    EntryScore,
    PredictionRecord,
    ToolCallRecord,
)
from szz_analysis.org_report import (
    build_ascii_graph,
    export_error_report_org,
)
from szz_analysis.repository import (
    DEFAULT_RUN_REPOSITORY,
    JsonRunRepository,
    RunRepository,
    load_run_records,
)
from szz_analysis.scoring import (
    DEFAULT_SCORER,
    ExactShaScorer,
    PredictionScorer,
    aggregate_metrics,
    build_scores_dataframe,
    compare_runs,
    compute_aggregate_metrics,
    score_prediction,
    summarize_by_dataset,
)
from szz_analysis.trajectory import (
    CommandTaxonomy,
    DEFAULT_STRATEGY_CLASSIFIER,
    SearchStrategy,
    SearchStrategyClassifier,
    build_trajectory_dataframe,
    classify_initial_strategy,
    count_git_subcommands,
    used_history_before_blame,
)

__all__ = [
    "AggregateMetrics",
    "CommandTaxonomy",
    "CommitMetadata",
    "DEFAULT_RUN_REPOSITORY",
    "DEFAULT_SCORER",
    "DEFAULT_STRATEGY_CLASSIFIER",
    "EntryScore",
    "ExactShaScorer",
    "JsonRunRepository",
    "PredictionRecord",
    "PredictionScorer",
    "RunRepository",
    "SearchStrategy",
    "SearchStrategyClassifier",
    "ToolCallRecord",
    "aggregate_metrics",
    "assign_error_mode",
    "build_ascii_graph",
    "build_error_analysis_dataframe",
    "build_scores_dataframe",
    "build_trajectory_dataframe",
    "classify_git_relation",
    "classify_initial_strategy",
    "compare_runs",
    "compute_aggregate_metrics",
    "count_git_subcommands",
    "export_error_report_org",
    "inspect_commit",
    "load_run_records",
    "resolve_bare_clone_path",
    "score_prediction",
    "summarize_by_dataset",
    "summarize_error_modes",
    "used_history_before_blame",
]
