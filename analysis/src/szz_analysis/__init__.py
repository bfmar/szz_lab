"""Analysis utilities for SZZ dataset exploration and experiment evaluation (RQ1/RQ2/RQ3)."""

from szz_analysis.metrics import (
    EntryScore,
    aggregate_metrics,
    build_scores_dataframe,
    load_run_records,
    score_prediction,
    summarize_by_dataset,
)
from szz_analysis.trajectory import (
    SearchStrategy,
    build_trajectory_dataframe,
    classify_initial_strategy,
    count_git_subcommands,
    used_history_before_blame,
)

__all__ = [
    "EntryScore",
    "SearchStrategy",
    "aggregate_metrics",
    "build_scores_dataframe",
    "build_trajectory_dataframe",
    "classify_initial_strategy",
    "count_git_subcommands",
    "load_run_records",
    "score_prediction",
    "summarize_by_dataset",
    "used_history_before_blame",
]
