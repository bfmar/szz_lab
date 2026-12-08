"""Filesystem JSON repository implementing the `ResultStore` port."""

from __future__ import annotations

import json
from pathlib import Path

from szz_agent.domain.models import DatasetEntry
from szz_agent.domain.prediction import ExperimentPrediction, ExperimentRunSummary
from szz_agent.domain.urls import slugify_segment


class JsonFileResultStore:
    """Repository persisting per-entry predictions and run manifests as JSON files.

    Layout under `results_root`:
        - `<results_root>/<run_id>/<source_dataset>/<cve_id>.json`
        - `<results_root>/<run_id>/run_summary.json`
    """

    def __init__(self, results_root: str | Path) -> None:
        self.results_root = Path(results_root).resolve()

    def run_dir_for(self, run_id: str) -> Path:
        return self.results_root / slugify_segment(run_id)

    def prediction_path_for(self, run_id: str, entry: DatasetEntry) -> Path:
        return (
            self.run_dir_for(run_id)
            / slugify_segment(entry.source_dataset)
            / f"{slugify_segment(entry.cve_id)}.json"
        )

    def load_successful(
        self, run_id: str, entry: DatasetEntry
    ) -> ExperimentPrediction | None:
        """Load an existing prediction if it exists on disk and succeeded."""
        path = self.prediction_path_for(run_id, entry)
        if not path.is_file():
            return None
        existing = ExperimentPrediction.load_json(path)
        return existing if existing.status == "success" else None

    def save_prediction(
        self, run_id: str, entry: DatasetEntry, prediction: ExperimentPrediction
    ) -> Path:
        """Persist a single prediction to disk and return its path."""
        path = self.prediction_path_for(run_id, entry)
        prediction.save_json(path)
        return path

    def save_manifest(self, summary: ExperimentRunSummary) -> Path:
        """Persist the run-level summary manifest (`run_summary.json`)."""
        run_dir = self.run_dir_for(summary.run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = run_dir / "run_summary.json"
        manifest_path.write_text(
            json.dumps(summary.to_manifest_dict(), indent=2),
            encoding="utf-8",
        )
        return manifest_path
