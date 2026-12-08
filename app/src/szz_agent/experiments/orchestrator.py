"""Batch experiment orchestrator with incremental persistence, resume, and concurrency control."""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
import logging
from pathlib import Path

from szz_agent.domain.models import CheckoutTarget, DatasetEntry, EntryWorkspace
from szz_agent.domain.prediction import ExperimentPrediction, ExperimentRunSummary
from szz_agent.experiments.store import JsonFileResultStore
from szz_agent.ports.interfaces import AgentRunner, ResultStore, WorkspaceProvider

logger = logging.getLogger(__name__)


class ExperimentOrchestrator:
    """Coordinates workspace preparation, agent execution, and result persistence via ports."""

    def __init__(
        self,
        pipeline: WorkspaceProvider,
        runner: AgentRunner,
        results_store: ResultStore | str | Path,
    ) -> None:
        self.pipeline = pipeline
        self.runner = runner
        self.store: ResultStore = (
            results_store
            if isinstance(results_store, ResultStore)
            else JsonFileResultStore(results_store)
        )

    def run_dir_for(self, run_id: str) -> Path:
        return self.store.run_dir_for(run_id)

    def prediction_path_for(self, run_id: str, entry: DatasetEntry) -> Path:
        return self.store.prediction_path_for(run_id, entry)

    def _partition_entries(
        self,
        entries: list[DatasetEntry],
        *,
        run_id: str,
        skip_existing: bool,
    ) -> tuple[list[DatasetEntry], list[ExperimentPrediction]]:
        pending: list[DatasetEntry] = []
        skipped: list[ExperimentPrediction] = []

        for entry in entries:
            if skip_existing:
                existing = self.store.load_successful(run_id, entry)
                if existing is not None:
                    skipped.append(existing)
                    continue
            pending.append(entry)

        return pending, skipped

    async def _execute_workspaces(
        self,
        workspaces: list[EntryWorkspace],
        *,
        run_id: str,
        agent_concurrency: int,
    ) -> list[ExperimentPrediction]:
        total = len(workspaces)
        logger.info(
            "Run '%s': executing %s on %d prepared workspaces (concurrency=%d)",
            run_id,
            self.runner.method_name,
            total,
            agent_concurrency,
        )
        semaphore = asyncio.Semaphore(max(1, agent_concurrency))
        completed = 0

        async def _run_one(ws: EntryWorkspace) -> ExperimentPrediction:
            nonlocal completed
            async with semaphore:
                prediction = await self.runner.run(ws, run_id=run_id)
            out_path = self.store.save_prediction(run_id, ws.entry, prediction)
            completed += 1
            logger.info(
                "Run '%s' progress %d/%d saved -> %s",
                run_id,
                completed,
                total,
                out_path.name,
            )
            return prediction

        return list(await asyncio.gather(*(_run_one(ws) for ws in workspaces)))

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
        run_dir = self.store.run_dir_for(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)

        pending, skipped = self._partition_entries(
            entry_list, run_id=run_id, skip_existing=skip_existing
        )
        summary = ExperimentRunSummary(
            run_id=run_id,
            method_name=self.runner.method_name,
            results_dir=run_dir,
            skipped_existing=skipped,
        )

        if skipped:
            logger.info(
                "Resuming run '%s': skipped %d already-completed entries",
                run_id,
                len(skipped),
            )

        if pending:
            logger.info(
                "Run '%s': preparing %d pending entries (clone_workers=%d)",
                run_id,
                len(pending),
                clone_workers,
            )
            prep_result = self.pipeline.run(
                pending,
                checkout_target=checkout_target,
                max_workers=clone_workers,
            )
            summary.preparation_failures.extend(prep_result.failures)
            predictions = await self._execute_workspaces(
                prep_result.workspaces,
                run_id=run_id,
                agent_concurrency=agent_concurrency,
            )
            summary.predictions.extend(predictions)

        manifest_path = self.store.save_manifest(summary)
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
