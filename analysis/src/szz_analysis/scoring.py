"""RQ1 evaluation scoring strategies (Strategy pattern) and Pandas aggregation helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

import pandas as pd

from szz_analysis.models import AggregateMetrics, EntryScore, PredictionRecord


def _safe_f1(precision: float, recall: float) -> float:
    return (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )


def _as_prediction_record(
    record: PredictionRecord | Mapping[str, Any],
) -> PredictionRecord:
    if isinstance(record, PredictionRecord):
        return record
    return PredictionRecord.model_validate(record)


@runtime_checkable
class PredictionScorer(Protocol):
    """Strategy port for scoring a single SZZ prediction against ground truth."""

    def score(self, record: PredictionRecord) -> EntryScore: ...


class ExactShaScorer:
    """Default SZZ scorer comparing normalized predicted vs. ground-truth commit SHA sets."""

    def score(self, record: PredictionRecord) -> EntryScore:
        predicted = record.predicted_set
        ground_truth = record.ground_truth_set

        tp = len(predicted & ground_truth)
        fp = len(predicted - ground_truth)
        fn = len(ground_truth - predicted)

        has_gt = len(ground_truth) > 0
        if has_gt:
            precision: float | None = tp / len(predicted) if predicted else 0.0
            recall: float | None = tp / len(ground_truth)
            f1: float | None = _safe_f1(precision, recall)
            exact_match = predicted == ground_truth
            any_match = tp > 0
        else:
            # Preserve explicit empty-ground-truth semantics (e.g., 2 CVEs in vszz_verified_oracle).
            precision = 1.0 if not predicted else 0.0
            recall = None
            f1 = None
            exact_match = len(predicted) == 0
            any_match = False

        return EntryScore(
            cve_id=record.cve_id,
            source_dataset=record.source_dataset,
            project_name=record.project_name,
            status=record.status,
            tp=tp,
            fp=fp,
            fn=fn,
            precision=precision,
            recall=recall,
            f1=f1,
            exact_match=exact_match,
            any_match=any_match,
            has_ground_truth=has_gt,
            num_predicted=len(predicted),
            num_ground_truth=len(ground_truth),
            num_turns=record.num_turns,
            num_tool_calls=len(record.tool_calls),
            duration_ms=record.duration_ms,
            total_cost_usd=record.total_cost_usd,
        )


DEFAULT_SCORER = ExactShaScorer()


def score_prediction(
    record: PredictionRecord | Mapping[str, Any],
    *,
    scorer: PredictionScorer = DEFAULT_SCORER,
) -> EntryScore:
    """Compute per-entry SZZ accuracy metrics from a prediction record or mapping."""
    return scorer.score(_as_prediction_record(record))


def build_scores_dataframe(
    records: Iterable[PredictionRecord | Mapping[str, Any]],
    *,
    scorer: PredictionScorer = DEFAULT_SCORER,
) -> pd.DataFrame:
    """Convert prediction records into a scored DataFrame for RQ1/RQ3 analysis."""
    rows: list[dict[str, Any]] = []
    for raw in records:
        rec = _as_prediction_record(raw)
        score = scorer.score(rec)
        rows.append(
            {
                "run_id": rec.run_id,
                "method_name": rec.method_name,
                "model": rec.model,
                "source_dataset": score.source_dataset,
                "cve_id": score.cve_id,
                "project_name": score.project_name,
                "cwes": rec.cwes,
                "status": score.status,
                "tp": score.tp,
                "fp": score.fp,
                "fn": score.fn,
                "precision": score.precision,
                "recall": score.recall,
                "f1": score.f1,
                "exact_match": score.exact_match,
                "any_match": score.any_match,
                "has_ground_truth": score.has_ground_truth,
                "num_predicted": score.num_predicted,
                "num_ground_truth": score.num_ground_truth,
                "num_turns": score.num_turns,
                "num_tool_calls": score.num_tool_calls,
                "duration_s": score.duration_ms / 1000.0,
                "total_cost_usd": score.total_cost_usd,
                "predicted_commits": rec.predicted_commits,
                "ground_truth_inducing_commits": rec.ground_truth_inducing_commits,
                "reasoning": rec.reasoning,
                "error": rec.error,
            }
        )
    return pd.DataFrame(rows)


def compute_aggregate_metrics(scores_df: pd.DataFrame) -> AggregateMetrics:
    """Compute typed micro/macro Precision, Recall, F1, Exact Match, and cost metrics."""
    if scores_df.empty:
        return AggregateMetrics.empty()

    gt_df = scores_df[scores_df["has_ground_truth"]]
    total_tp = int(gt_df["tp"].sum())
    total_fp = int(gt_df["fp"].sum())
    total_fn = int(gt_df["fn"].sum())

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = _safe_f1(micro_p, micro_r)

    macro_p = float(gt_df["precision"].mean()) if not gt_df.empty else 0.0
    macro_r = float(gt_df["recall"].mean()) if not gt_df.empty else 0.0
    macro_f1 = float(gt_df["f1"].mean()) if not gt_df.empty else 0.0

    costs = scores_df["total_cost_usd"].dropna()
    return AggregateMetrics(
        entries=int(len(scores_df)),
        with_ground_truth=int(len(gt_df)),
        micro_precision=round(micro_p, 4),
        micro_recall=round(micro_r, 4),
        micro_f1=round(micro_f1, 4),
        macro_precision=round(macro_p, 4),
        macro_recall=round(macro_r, 4),
        macro_f1=round(macro_f1, 4),
        exact_match_rate=round(float(gt_df["exact_match"].mean()), 4)
        if not gt_df.empty
        else 0.0,
        any_match_rate=round(float(gt_df["any_match"].mean()), 4)
        if not gt_df.empty
        else 0.0,
        total_cost_usd=round(float(costs.sum()), 4) if not costs.empty else 0.0,
        mean_cost_usd=round(float(costs.mean()), 4) if not costs.empty else 0.0,
        mean_duration_s=round(float(scores_df["duration_s"].mean()), 2),
        mean_turns=round(float(scores_df["num_turns"].mean()), 2),
    )


def aggregate_metrics(scores_df: pd.DataFrame) -> dict[str, Any]:
    """Compute micro/macro Precision, Recall, F1, Exact Match, and cost summary dict."""
    return compute_aggregate_metrics(scores_df).to_dict()


def summarize_by_dataset(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Return an aggregated RQ1 summary table grouped by `source_dataset` plus overall total."""
    if scores_df.empty:
        return pd.DataFrame()
    rows = [
        {"scope": dataset_name, **aggregate_metrics(group)}
        for dataset_name, group in scores_df.groupby("source_dataset", sort=True)
    ]
    rows.append({"scope": "overall", **aggregate_metrics(scores_df)})
    return pd.DataFrame(rows)


def compare_runs(
    runs: Mapping[str, Iterable[PredictionRecord | Mapping[str, Any]]],
    *,
    scorer: PredictionScorer = DEFAULT_SCORER,
) -> pd.DataFrame:
    """Compare overall RQ1 metrics across multiple experiment runs side-by-side."""
    rows = [
        {
            "run_name": run_name,
            **aggregate_metrics(build_scores_dataframe(records, scorer=scorer)),
        }
        for run_name, records in runs.items()
    ]
    return pd.DataFrame(rows)
