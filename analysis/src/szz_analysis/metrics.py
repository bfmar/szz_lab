"""RQ1 evaluation metrics (Precision, Recall, F1, Exact Match, cost/latency) for SZZ runs."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True, slots=True)
class EntryScore:
    """Per-entry classification metrics comparing predicted vs. ground-truth inducing commits."""

    cve_id: str
    source_dataset: str
    project_name: str
    status: str
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    exact_match: bool
    any_match: bool
    has_ground_truth: bool
    num_predicted: int
    num_ground_truth: int
    num_turns: int
    num_tool_calls: int
    duration_ms: int
    total_cost_usd: float | None


def score_prediction(record: Mapping[str, Any]) -> EntryScore:
    """Compute per-entry SZZ accuracy metrics from a serialized prediction dictionary."""
    predicted = {str(c).strip().lower() for c in (record.get("predicted_commits") or ()) if str(c).strip()}
    ground_truth = {
        str(c).strip().lower()
        for c in (record.get("ground_truth_inducing_commits") or ())
        if str(c).strip()
    }

    tp = len(predicted & ground_truth)
    fp = len(predicted - ground_truth)
    fn = len(ground_truth - predicted)

    has_gt = len(ground_truth) > 0
    if has_gt:
        precision = tp / len(predicted) if predicted else 0.0
        recall = tp / len(ground_truth)
        f1 = (
            (2 * precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        exact_match = predicted == ground_truth
        any_match = tp > 0
    else:
        # Preserve explicit empty-ground-truth semantics (e.g., 2 CVEs in vszz_verified_oracle).
        precision = 1.0 if not predicted else 0.0
        recall = None
        f1 = None
        exact_match = len(predicted) == 0
        any_match = False

    cost_raw = record.get("total_cost_usd")
    return EntryScore(
        cve_id=str(record.get("cve_id", "")),
        source_dataset=str(record.get("source_dataset", "")),
        project_name=str(record.get("project_name", "")),
        status=str(record.get("status", "error")),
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
        num_turns=int(record.get("num_turns", 0)),
        num_tool_calls=len(record.get("tool_calls") or ()),
        duration_ms=int(record.get("duration_ms", 0)),
        total_cost_usd=float(cost_raw) if cost_raw is not None else None,
    )


def load_run_records(run_dir: str | Path) -> list[dict[str, Any]]:
    """Load all per-entry prediction JSON files from a `results/<run_id>/` directory."""
    root = Path(run_dir)
    if not root.is_dir():
        return []
    records: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        if path.name == "run_summary.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "cve_id" in payload:
            records.append(payload)
    return records


def build_scores_dataframe(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Convert raw prediction records into a scored DataFrame for RQ1/RQ3 analysis."""
    rows = []
    for rec in records:
        score = score_prediction(rec)
        rows.append(
            {
                "run_id": rec.get("run_id"),
                "method_name": rec.get("method_name"),
                "model": rec.get("model"),
                "source_dataset": score.source_dataset,
                "cve_id": score.cve_id,
                "project_name": score.project_name,
                "cwes": tuple(rec.get("cwes") or ()),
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
                "predicted_commits": tuple(rec.get("predicted_commits") or ()),
                "ground_truth_inducing_commits": tuple(
                    rec.get("ground_truth_inducing_commits") or ()
                ),
                "reasoning": rec.get("reasoning", ""),
                "error": rec.get("error"),
            }
        )
    return pd.DataFrame(rows)


def aggregate_metrics(scores_df: pd.DataFrame) -> dict[str, Any]:
    """Compute micro/macro Precision, Recall, F1, Exact Match, and cost summary."""
    if scores_df.empty:
        return {
            "entries": 0,
            "with_ground_truth": 0,
            "micro_precision": 0.0,
            "micro_recall": 0.0,
            "micro_f1": 0.0,
            "macro_precision": 0.0,
            "macro_recall": 0.0,
            "macro_f1": 0.0,
            "exact_match_rate": 0.0,
            "any_match_rate": 0.0,
            "total_cost_usd": 0.0,
            "mean_cost_usd": 0.0,
            "mean_duration_s": 0.0,
            "mean_turns": 0.0,
        }

    gt_df = scores_df[scores_df["has_ground_truth"]]
    total_tp = int(gt_df["tp"].sum())
    total_fp = int(gt_df["fp"].sum())
    total_fn = int(gt_df["fn"].sum())

    micro_p = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_r = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    micro_f1 = (2 * micro_p * micro_r) / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0.0

    macro_p = float(gt_df["precision"].mean()) if not gt_df.empty else 0.0
    macro_r = float(gt_df["recall"].mean()) if not gt_df.empty else 0.0
    macro_f1 = float(gt_df["f1"].mean()) if not gt_df.empty else 0.0

    costs = scores_df["total_cost_usd"].dropna()
    return {
        "entries": int(len(scores_df)),
        "with_ground_truth": int(len(gt_df)),
        "micro_precision": round(micro_p, 4),
        "micro_recall": round(micro_r, 4),
        "micro_f1": round(micro_f1, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "exact_match_rate": round(float(gt_df["exact_match"].mean()), 4) if not gt_df.empty else 0.0,
        "any_match_rate": round(float(gt_df["any_match"].mean()), 4) if not gt_df.empty else 0.0,
        "total_cost_usd": round(float(costs.sum()), 4) if not costs.empty else 0.0,
        "mean_cost_usd": round(float(costs.mean()), 4) if not costs.empty else 0.0,
        "mean_duration_s": round(float(scores_df["duration_s"].mean()), 2),
        "mean_turns": round(float(scores_df["num_turns"].mean()), 2),
    }


def summarize_by_dataset(scores_df: pd.DataFrame) -> pd.DataFrame:
    """Return an aggregated RQ1 summary table grouped by `source_dataset` plus overall total."""
    if scores_df.empty:
        return pd.DataFrame()
    rows = []
    for dataset_name, group in scores_df.groupby("source_dataset", sort=True):
        rows.append({"scope": dataset_name, **aggregate_metrics(group)})
    rows.append({"scope": "overall", **aggregate_metrics(scores_df)})
    return pd.DataFrame(rows)
