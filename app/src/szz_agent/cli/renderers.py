"""Output rendering strategies for CLI results (Strategy pattern)."""

from __future__ import annotations

import json

from szz_agent.domain.models import PipelineResult
from szz_agent.domain.prediction import ExperimentRunSummary
from szz_agent.ports.interfaces import OutputRenderer


class JsonOutputRenderer:
    """Renders pipeline and experiment results as formatted JSON."""

    def render_prepare(self, result: PipelineResult) -> str:
        payload = {
            "summary": {
                "total": result.total,
                "succeeded": result.succeeded,
                "failed": result.failed,
            },
            "workspaces": [ws.to_dict() for ws in result.workspaces],
            "failures": [failure.to_summary_dict() for failure in result.failures],
        }
        return json.dumps(payload, indent=2)

    def render_experiment(self, summary: ExperimentRunSummary) -> str:
        payload = {
            "summary": summary.to_manifest_dict(),
            "predictions": [pred.to_dict() for pred in summary.all_predictions],
        }
        return json.dumps(payload, indent=2)


class TextOutputRenderer:
    """Renders pipeline and experiment results as concise human-readable text."""

    def render_prepare(self, result: PipelineResult) -> str:
        lines = [
            f"Pipeline finished: total={result.total} | "
            f"succeeded={result.succeeded} | failed={result.failed}"
        ]

        if result.workspaces:
            lines.append("\n=== Prepared Workspaces ===")
            for ws in result.workspaces:
                flags: list[str] = []
                if ws.cloned_now:
                    flags.append("cloned")
                if ws.worktree_created_now:
                    flags.append("new-worktree")
                status = ", ".join(flags) if flags else "reused"
                lines.append(
                    f"- [{ws.entry.source_dataset}] {ws.entry.cve_id} "
                    f"({ws.entry.project_name}) @ {ws.resolved_commit[:10]} [{status}]\n"
                    f"    repo:     {ws.repository_url}\n"
                    f"    clone:    {ws.clone_path}\n"
                    f"    worktree: {ws.worktree_path}"
                )

        if result.failures:
            lines.append("\n=== Failures ===")
            for failure in result.failures:
                lines.append(
                    f"- [{failure.entry.source_dataset}] {failure.entry.cve_id} "
                    f"({failure.stage}): {failure.message}"
                )

        return "\n".join(lines)

    def render_experiment(self, summary: ExperimentRunSummary) -> str:
        lines = [
            f"Experiment '{summary.run_id}' finished: "
            f"succeeded={summary.succeeded} | errored={summary.errored} | "
            f"prep_failures={len(summary.preparation_failures)} | "
            f"resumed={len(summary.skipped_existing)} | "
            f"cost=${summary.total_cost_usd:.4f}",
            f"Results directory: {summary.results_dir}",
        ]

        if summary.all_predictions:
            lines.append("\n=== Predictions ===")
            for pred in summary.all_predictions:
                cost_str = (
                    f"${pred.total_cost_usd:.4f}"
                    if pred.total_cost_usd is not None
                    else "n/a"
                )
                lines.append(
                    f"- [{pred.outcome_label}] [{pred.source_dataset}] {pred.cve_id} "
                    f"(turns={pred.num_turns}, tools={len(pred.tool_calls)}, cost={cost_str})\n"
                    f"    predicted:    {list(pred.predicted_commits)}\n"
                    f"    ground_truth: {list(pred.ground_truth_inducing_commits)}"
                )
                if pred.error:
                    lines.append(f"    error:        {pred.error}")

        if summary.preparation_failures:
            lines.append("\n=== Preparation Failures ===")
            for failure in summary.preparation_failures:
                lines.append(
                    f"- [{failure.entry.source_dataset}] {failure.entry.cve_id} "
                    f"({failure.stage}): {failure.message}"
                )

        return "\n".join(lines)


def get_renderer(*, as_json: bool) -> OutputRenderer:
    """Factory selecting the appropriate `OutputRenderer` strategy."""
    return JsonOutputRenderer() if as_json else TextOutputRenderer()
