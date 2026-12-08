"""CLI entrypoint to prepare SZZ workspaces and run Claude Code SZZ experiments."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys

from datasets import (
    BackToTheRootsLoader,
    DatasetEntry,
    VszzVerifiedOracleLoader,
)
from experiments import (
    ClaudeCodeRunner,
    ClaudeRunnerConfig,
    ExperimentOrchestrator,
    ExperimentRunSummary,
)
from repository_pipeline import RepositoryPipeline
from workspace import CheckoutTarget, PipelineResult


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (or this file) to locate the workspace root containing `dataset/`."""
    origin = (start or Path(__file__)).resolve()
    candidates = [origin, *origin.parents]
    for directory in candidates:
        if (directory / "dataset").is_dir():
            return directory
    return Path.cwd().resolve()


def load_entries(
    dataset_root: Path,
    *,
    dataset_choice: str = "all",
    cve_filter: set[str] | None = None,
    limit: int | None = None,
) -> list[DatasetEntry]:
    """Load dataset entries according to the selected dataset filter and limit."""
    entries: list[DatasetEntry] = []

    if dataset_choice in {"all", "back_to_the_roots"}:
        btr_path = dataset_root / "back_to_the_roots" / "tool_assisted_manual_dataset.json"
        entries.extend(BackToTheRootsLoader().load(btr_path))

    if dataset_choice in {"all", "vszz"}:
        vszz_path = dataset_root / "vszz" / "v-szz-verified_oracle.json"
        entries.extend(VszzVerifiedOracleLoader().load(vszz_path))

    if cve_filter:
        normalized = {cve.strip().upper() for cve in cve_filter}
        entries = [e for e in entries if e.cve_id.upper() in normalized]

    if limit is not None:
        entries = entries[:limit]

    return entries


def _add_common_selection_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--dataset",
        choices=("all", "back_to_the_roots", "vszz"),
        default="all",
        help="Which dataset to process (default: all).",
    )
    parser.add_argument(
        "--cve",
        action="append",
        default=[],
        help="Filter by specific CVE ID (can be passed multiple times).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of entries processed.",
    )
    parser.add_argument(
        "--target",
        choices=tuple(t.value for t in CheckoutTarget),
        default=CheckoutTarget.FIX_COMMIT.value,
        help="Commit target for each worktree checkout (default: fix_commit).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Number of concurrent worker threads for cloning/worktrees (default: 4).",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Path to the dataset directory (default: auto-detected <root>/dataset).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Path to store clones and worktrees (default: auto-detected <root>/repository).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print the full output formatted as JSON.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default=None,
        help="Logging verbosity sent to stderr (default: INFO, or WARNING with --json).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser with `prepare` and `run` subcommands."""
    parser = argparse.ArgumentParser(
        prog="szz-agent",
        description=(
            "Prepare SZZ dataset worktrees and run Claude Code SZZ experiments "
            "via claude-agent-sdk."
        ),
    )
    subparsers = parser.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser(
        "prepare",
        help="Bare-clone missing repositories and associate each entry with a Git worktree.",
    )
    _add_common_selection_args(prepare_parser)
    prepare_parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Abort immediately on the first entry failure.",
    )

    run_parser = subparsers.add_parser(
        "run",
        help="Prepare worktrees and run Claude Code (via claude-agent-sdk) across entries.",
    )
    _add_common_selection_args(run_parser)
    run_parser.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Experiment run identifier (default: UTC timestamp, e.g., run_20261208T165000Z).",
    )
    run_parser.add_argument(
        "--results-root",
        type=Path,
        default=None,
        help="Directory to store JSON experiment results (default: auto-detected <root>/results).",
    )
    run_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Claude model identifier to pass to claude-agent-sdk (default: CLI default).",
    )
    run_parser.add_argument(
        "--max-turns",
        type=int,
        default=30,
        help="Maximum agent turns per entry (default: 30).",
    )
    run_parser.add_argument(
        "--max-budget-usd",
        type=float,
        default=1.0,
        help="Hard per-entry API budget cap in USD (default: 1.0).",
    )
    run_parser.add_argument(
        "--concurrency",
        type=int,
        default=2,
        help="Maximum number of concurrent Claude Code runs (default: 2).",
    )
    run_parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Re-run entries even if a successful JSON result already exists for this run-id.",
    )

    return parser


def print_prepare_result(result: PipelineResult, *, as_json: bool = False) -> None:
    """Render a `RepositoryPipeline` result to stdout."""
    if as_json:
        payload = {
            "summary": {
                "total": result.total,
                "succeeded": result.succeeded,
                "failed": result.failed,
            },
            "workspaces": [ws.to_dict() for ws in result.workspaces],
            "failures": [
                {
                    "cve_id": failure.entry.cve_id,
                    "source_dataset": failure.entry.source_dataset,
                    "stage": failure.stage,
                    "message": failure.message,
                }
                for failure in result.failures
            ],
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Pipeline finished: total={result.total} | "
        f"succeeded={result.succeeded} | failed={result.failed}"
    )

    if result.workspaces:
        print("\n=== Prepared Workspaces ===")
        for ws in result.workspaces:
            flags = []
            if ws.cloned_now:
                flags.append("cloned")
            if ws.worktree_created_now:
                flags.append("new-worktree")
            status = ", ".join(flags) if flags else "reused"
            print(
                f"- [{ws.entry.source_dataset}] {ws.entry.cve_id} "
                f"({ws.entry.project_name}) @ {ws.resolved_commit[:10]} [{status}]\n"
                f"    repo:     {ws.repository_url}\n"
                f"    clone:    {ws.clone_path}\n"
                f"    worktree: {ws.worktree_path}"
            )

    if result.failures:
        print("\n=== Failures ===")
        for failure in result.failures:
            print(
                f"- [{failure.entry.source_dataset}] {failure.entry.cve_id} "
                f"({failure.stage}): {failure.message}"
            )


def print_experiment_summary(
    summary: ExperimentRunSummary, *, as_json: bool = False
) -> None:
    """Render an `ExperimentRunSummary` to stdout."""
    if as_json:
        payload = {
            "summary": summary.to_manifest_dict(),
            "predictions": [p.to_dict() for p in summary.all_predictions],
        }
        print(json.dumps(payload, indent=2))
        return

    print(
        f"Experiment '{summary.run_id}' finished: "
        f"succeeded={summary.succeeded} | errored={summary.errored} | "
        f"prep_failures={len(summary.preparation_failures)} | "
        f"resumed={len(summary.skipped_existing)} | "
        f"cost=${summary.total_cost_usd:.4f}"
    )
    print(f"Results directory: {summary.results_dir}")

    if summary.all_predictions:
        print("\n=== Predictions ===")
        for pred in summary.all_predictions:
            hit = bool(
                set(pred.predicted_commits) & set(pred.ground_truth_inducing_commits)
            )
            marker = "HIT" if hit else ("ERR" if pred.status == "error" else "MISS")
            cost_str = (
                f"${pred.total_cost_usd:.4f}"
                if pred.total_cost_usd is not None
                else "n/a"
            )
            print(
                f"- [{marker}] [{pred.source_dataset}] {pred.cve_id} "
                f"(turns={pred.num_turns}, tools={len(pred.tool_calls)}, cost={cost_str})\n"
                f"    predicted:    {list(pred.predicted_commits)}\n"
                f"    ground_truth: {list(pred.ground_truth_inducing_commits)}"
            )
            if pred.error:
                print(f"    error:        {pred.error}")

    if summary.preparation_failures:
        print("\n=== Preparation Failures ===")
        for failure in summary.preparation_failures:
            print(
                f"- [{failure.entry.source_dataset}] {failure.entry.cve_id} "
                f"({failure.stage}): {failure.message}"
            )


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    """Default to the `prepare` subcommand when flags are passed without a subcommand."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return ["prepare"]
    if args_list[0] in {"prepare", "run", "-h", "--help"}:
        return args_list
    return ["prepare", *args_list]


def _configure_logging(level_name: str | None, *, as_json: bool) -> None:
    """Configure concise timestamped progress logging on stderr."""
    resolved_name = level_name or ("WARNING" if as_json else "INFO")
    level = getattr(logging, resolved_name, logging.INFO)
    logging.basicConfig(
        level=level,
        stream=sys.stderr,
        format="%(asctime)s | %(levelname)-5s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    if level > logging.DEBUG:
        # Keep third-party libraries quiet unless DEBUG is explicitly requested.
        for noisy in ("git", "claude_agent_sdk", "httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    _configure_logging(args.log_level, as_json=args.as_json)

    workspace_root = find_repo_root()
    dataset_root = (args.dataset_root or (workspace_root / "dataset")).resolve()
    repo_root = (args.repo_root or (workspace_root / "repository")).resolve()

    entries = load_entries(
        dataset_root,
        dataset_choice=args.dataset,
        cve_filter=set(args.cve) if args.cve else None,
        limit=args.limit,
    )

    pipeline = RepositoryPipeline(
        repository_root=repo_root,
        checkout_target=CheckoutTarget(args.target),
    )

    if args.command == "prepare":
        if not args.as_json:
            print(
                f"Loaded {len(entries)} entries from {dataset_root} "
                f"(dataset={args.dataset}, target={args.target}, workers={args.workers})"
            )
        result = pipeline.run(
            entries,
            max_workers=args.workers,
            fail_fast=args.fail_fast,
        )
        print_prepare_result(result, as_json=args.as_json)
        return 0 if result.failed == 0 else 1

    if args.command == "run":
        run_id = args.run_id or datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
        results_root = (args.results_root or (workspace_root / "results")).resolve()

        if not args.as_json:
            print(
                f"Starting experiment '{run_id}' with {len(entries)} entries "
                f"(dataset={args.dataset}, model={args.model or 'default'}, "
                f"concurrency={args.concurrency}, budget=${args.max_budget_usd:.2f}/entry)"
            )

        runner = ClaudeCodeRunner(
            ClaudeRunnerConfig(
                model=args.model,
                max_turns=args.max_turns,
                max_budget_usd=args.max_budget_usd,
            )
        )
        orchestrator = ExperimentOrchestrator(
            pipeline=pipeline,
            runner=runner,
            results_root=results_root,
        )
        summary = orchestrator.run(
            entries,
            run_id=run_id,
            clone_workers=args.workers,
            agent_concurrency=args.concurrency,
            skip_existing=not args.no_resume,
        )
        print_experiment_summary(summary, as_json=args.as_json)
        return 0 if (summary.errored == 0 and not summary.preparation_failures) else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
