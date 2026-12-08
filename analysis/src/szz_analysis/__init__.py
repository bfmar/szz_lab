"""Analysis utilities for SZZ dataset exploration and experiment evaluation (RQ1/RQ2/RQ3)."""

from szz_analysis.models import (
    AggregateMetrics,
    EntryScore,
    PredictionRecord,
    ToolCallRecord,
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
    "build_scores_dataframe",
    "build_trajectory_dataframe",
    "classify_initial_strategy",
    "compare_runs",
    "compute_aggregate_metrics",
    "count_git_subcommands",
    "load_run_records",
    "score_prediction",
    "summarize_by_dataset",
    "used_history_before_blame",
]
