"""Batch orchestrator with incremental persistence, resume support, and concurrency control."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from datasets.base import DatasetEntry
from experiments.claude_runner import SzzAgentRunner
from experiments.models import ExperimentPrediction
from repository_pipeline import RepositoryPipeline
from workspace import CheckoutTarget, EntryWorkspace, PipelineFailure, slugify_segment

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class ExperimentRunSummary:
    """Aggregated outcome of running an experiment over a set of dataset entries."""

    run_id: str
    method_name: str
    results_dir: Path
    predictions: list[ExperimentPrediction] = field(default_factory=list)
    skipped_existing: list[ExperimentPrediction] = field(default_factory=list)
    preparation_failures: list[PipelineFailure] = field(default_factory=list)

    @property
    def all_predictions(self) -> list[ExperimentPrediction]:
        return [*self.skipped_existing, *self.predictions]

    @property
    def succeeded(self) -> int:
        return sum(1 for p in self.all_predictions if p.status == "success")

    @property
    def errored(self) -> int:
        return sum(1 for p in self.all_predictions if p.status == "error")

    @property
    def total_cost_usd(self) -> float:
        return sum(
            p.total_cost_usd
            for p in self.all_predictions
            if p.total_cost_usd is not None
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "method_name": self.method_name,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_predictions": len(self.all_predictions),
            "executed_now": len(self.predictions),
            "resumed_from_disk": len(self.skipped_existing),
            "succeeded": self.succeeded,
            "errored": self.errored,
            "preparation_failures": [
                {
                    "cve_id": f.entry.cve_id,
                    "source_dataset": f.entry.source_dataset,
                    "stage": f.stage,
                    "message": f.message,
                }
                for f in self.preparation_failures
            ],
            "total_cost_usd": round(self.total_cost_usd, 6),
        }


class ExperimentOrchestrator:
    """Prepares workspaces via `RepositoryPipeline` and runs an `SzzAgentRunner` across entries."""

    def __init__(
        self,
        pipeline: RepositoryPipeline,
        runner: SzzAgentRunner,
        results_root: str | Path,
    ) -> None:
        self.pipeline = pipeline
        self.runner = runner
        self.results_root = Path(results_root).resolve()

    def run_dir_for(self, run_id: str) -> Path:
        return self.results_root / slugify_segment(run_id)

    def prediction_path_for(self, run_id: str, entry: DatasetEntry) -> Path:
        return (
            self.run_dir_for(run_id)
            / slugify_segment(entry.source_dataset)
            / f"{slugify_segment(entry.cve_id)}.json"
        )

    async def run_async(
        self,
        entries: Iterable[DatasetEntry],
        *,
        run_id: str,
        checkout_target: CheckoutTarget | None = None,
        clone_workers: int = 4,
        agent_concurrency: int = 2,
        skip_existing: bool = True,
    ) -> ExperimentRunSummary:
        """Prepare worktrees and execute the configured agent with resume and concurrency control."""
        entry_list = list(entries)
        run_dir = self.run_dir_for(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        summary = ExperimentRunSummary(
            run_id=run_id,
            method_name=self.runner.method_name,
            results_dir=run_dir,
        )

        pending_entries: list[DatasetEntry] = []
        for entry in entry_list:
            pred_path = self.prediction_path_for(run_id, entry)
            if skip_existing and pred_path.is_file():
                existing = ExperimentPrediction.load_json(pred_path)
                if existing.status == "success":
                    summary.skipped_existing.append(existing)
                    continue
            pending_entries.append(entry)

        if summary.skipped_existing:
            logger.info(
                "Resuming run '%s': skipped %d already-completed entries",
                run_id,
                len(summary.skipped_existing),
            )

        if pending_entries:
            logger.info(
                "Run '%s': preparing %d pending entries (clone_workers=%d)",
                run_id,
                len(pending_entries),
                clone_workers,
            )
            prep_result = self.pipeline.run(
                pending_entries,
                checkout_target=checkout_target,
                max_workers=clone_workers,
            )
            summary.preparation_failures.extend(prep_result.failures)

            total_workspaces = len(prep_result.workspaces)
            logger.info(
                "Run '%s': executing %s on %d prepared workspaces (concurrency=%d)",
                run_id,
                self.runner.method_name,
                total_workspaces,
                agent_concurrency,
            )
            semaphore = asyncio.Semaphore(max(1, agent_concurrency))
            completed = 0

            async def _run_workspace(ws: EntryWorkspace) -> ExperimentPrediction:
                nonlocal completed
                async with semaphore:
                    prediction = await self.runner.run(ws, run_id=run_id)
                out_path = self.prediction_path_for(run_id, ws.entry)
                prediction.save_json(out_path)
                completed += 1
                logger.info(
                    "Run '%s' progress %d/%d saved -> %s",
                    run_id,
                    completed,
                    total_workspaces,
                    out_path.name,
                )
                return prediction

            predictions = await asyncio.gather(
                *(_run_workspace(ws) for ws in prep_result.workspaces)
            )
            summary.predictions.extend(predictions)

        manifest_path = run_dir / "run_summary.json"
        manifest_path.write_text(
            json.dumps(summary.to_manifest_dict(), indent=2),
            encoding="utf-8",
        )
        logger.info("Run '%s' summary written -> %s", run_id, manifest_path)
        return summary

    def run(
        self,
        entries: Iterable[DatasetEntry],
        *,
        run_id: str,
        checkout_target: CheckoutTarget | None = None,
        clone_workers: int = 4,
        agent_concurrency: int = 2,
        skip_existing: bool = True,
    ) -> ExperimentRunSummary:
        """Synchronous convenience wrapper around `run_async`."""
        return asyncio.run(
            self.run_async(
                entries,
                run_id=run_id,
                checkout_target=checkout_target,
                clone_workers=clone_workers,
                agent_concurrency=agent_concurrency,
                skip_existing=skip_existing,
            )
        )
