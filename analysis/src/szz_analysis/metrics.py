"""Backwards-compatible facade re-exporting RQ1 scoring and run loading utilities."""

from szz_analysis.models import AggregateMetrics, EntryScore, PredictionRecord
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

__all__ = [
    "AggregateMetrics",
    "DEFAULT_RUN_REPOSITORY",
    "DEFAULT_SCORER",
    "EntryScore",
    "ExactShaScorer",
    "JsonRunRepository",
    "PredictionRecord",
    "PredictionScorer",
    "RunRepository",
    "aggregate_metrics",
    "build_scores_dataframe",
    "compare_runs",
    "compute_aggregate_metrics",
    "load_run_records",
    "score_prediction",
    "summarize_by_dataset",
]
