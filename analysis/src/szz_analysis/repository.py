"""Repository pattern for loading and discovering SZZ experiment run results."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from szz_analysis.models import PredictionRecord


@runtime_checkable
class RunRepository(Protocol):
    """Port for reading stored experiment prediction records."""

    def load_raw_records(self, run_dir: str | Path) -> list[dict[str, Any]]: ...

    def load_records(self, run_dir: str | Path) -> list[PredictionRecord]: ...

    def discover_runs(self, results_root: str | Path) -> list[Path]: ...


class JsonRunRepository:
    """Filesystem repository reading per-entry prediction JSON files from `results/<run_id>/`."""

    def __init__(self, *, manifest_filename: str = "run_summary.json") -> None:
        self._manifest_filename = manifest_filename

    def load_raw_records(self, run_dir: str | Path) -> list[dict[str, Any]]:
        """Load all per-entry prediction JSON dictionaries from a run directory."""
        root = Path(run_dir)
        if not root.is_dir():
            return []
        records: list[dict[str, Any]] = []
        for path in sorted(root.rglob("*.json")):
            if path.name == self._manifest_filename:
                continue
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and "cve_id" in payload:
                records.append(payload)
        return records

    def load_records(self, run_dir: str | Path) -> list[PredictionRecord]:
        """Load and validate all per-entry records as `PredictionRecord` models."""
        return [
            PredictionRecord.model_validate(raw)
            for raw in self.load_raw_records(run_dir)
        ]

    def discover_runs(self, results_root: str | Path) -> list[Path]:
        """Return run directories under `results_root` ordered by modification time."""
        root = Path(results_root)
        if not root.is_dir():
            return []
        return sorted(
            (entry for entry in root.iterdir() if entry.is_dir()),
            key=lambda p: p.stat().st_mtime,
        )

    def load_multiple_runs(
        self, run_dirs: Sequence[str | Path]
    ) -> dict[str, list[dict[str, Any]]]:
        """Load multiple runs keyed by run directory name for side-by-side comparison."""
        return {Path(d).name: self.load_raw_records(d) for d in run_dirs}


DEFAULT_RUN_REPOSITORY = JsonRunRepository()


def load_run_records(run_dir: str | Path) -> list[dict[str, Any]]:
    """Load all per-entry prediction JSON files from a `results/<run_id>/` directory."""
    return DEFAULT_RUN_REPOSITORY.load_raw_records(run_dir)
