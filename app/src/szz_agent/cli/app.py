"""Click-based CLI entrypoint for `szz-agent`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys
from typing import Any

import click

from szz_agent.cli.renderers import get_renderer
from szz_agent.datasets.registry import DEFAULT_DATASET_REGISTRY, DatasetRegistry
from szz_agent.domain.models import CheckoutTarget
from szz_agent.experiments.orchestrator import ExperimentOrchestrator
from szz_agent.experiments.prompts import DEFAULT_PROMPT_REGISTRY, PROMPT_VERSION
from szz_agent.experiments.runners.registry import (
    DEFAULT_RUNNER_REGISTRY,
    RunnerRegistry,
)
from szz_agent.experiments.store import JsonFileResultStore
from szz_agent.git.naming import WorktreeNamingMode
from szz_agent.git.pipeline import RepositoryPipeline

_KNOWN_SUBCOMMANDS = frozenset(
    {
        "prepare",
        "run",
        "list-datasets",
        "list-prompts",
        "list-runners",
        "-h",
        "--help",
    }
)


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` (or this file) to locate the workspace root containing `dataset/`."""
    origin = (start or Path(__file__)).resolve()
    for directory in (origin, *origin.parents):
        if (directory / "dataset").is_dir():
            return directory
    return Path.cwd().resolve()


def configure_logging(level_name: str | None, *, as_json: bool) -> None:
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
        for noisy in ("git", "claude_agent_sdk", "httpx", "httpcore"):
            logging.getLogger(noisy).setLevel(logging.WARNING)


def _common_selection_options(
    dataset_registry: DatasetRegistry = DEFAULT_DATASET_REGISTRY,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Composable Click decorator adding dataset/workspace selection options."""
    dataset_choices = ("all", *dataset_registry.names())
    target_choices = tuple(t.value for t in CheckoutTarget)
    options = [
        click.option(
            "--dataset",
            "dataset_choice",
            type=click.Choice(dataset_choices),
            default="all",
            show_default=True,
            help="Which registered dataset to process.",
        ),
        click.option(
            "--cve",
            "cves",
            multiple=True,
            help="Filter by specific CVE ID (repeatable).",
        ),
        click.option(
            "--limit",
            type=int,
            default=None,
            help="Limit the number of entries processed.",
        ),
        click.option(
            "--target",
            "target_value",
            type=click.Choice(target_choices),
            default=CheckoutTarget.FIX_COMMIT.value,
            show_default=True,
            help="Commit target for each worktree checkout.",
        ),
        click.option(
            "--worktree-naming",
            "worktree_naming",
            type=click.Choice(tuple(m.value for m in WorktreeNamingMode)),
            default=WorktreeNamingMode.ANONYMIZED.value,
            show_default=True,
            help=(
                "Worktree directory naming policy: 'anonymized' hides CVE/dataset "
                "labels from the agent cwd; 'explicit' uses <dataset>/<cve_id>."
            ),
        ),
        click.option(
            "--workers",
            type=int,
            default=4,
            show_default=True,
            help="Number of concurrent worker threads for cloning/worktrees.",
        ),
        click.option(
            "--dataset-root",
            type=click.Path(path_type=Path),
            default=None,
            help="Path to the dataset directory (default: auto-detected <root>/dataset).",
        ),
        click.option(
            "--repo-root",
            type=click.Path(path_type=Path),
            default=None,
            help="Path to store clones and worktrees (default: auto-detected <root>/repository).",
        ),
        click.option(
            "--json",
            "as_json",
            is_flag=True,
            default=False,
            help="Print the full output formatted as JSON.",
        ),
        click.option(
            "--log-level",
            type=click.Choice(("DEBUG", "INFO", "WARNING", "ERROR")),
            default=None,
            help="Logging verbosity sent to stderr (default: INFO, or WARNING with --json).",
        ),
    ]

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        for option in reversed(options):
            fn = option(fn)
        return fn

    return _decorator


def build_cli(
    *,
    dataset_registry: DatasetRegistry = DEFAULT_DATASET_REGISTRY,
    runner_registry: RunnerRegistry = DEFAULT_RUNNER_REGISTRY,
) -> click.Group:
    """Factory creating the Click CLI group wired to the given registries."""

    @click.group(
        name="szz-agent",
        context_settings={"help_option_names": ["-h", "--help"]},
        help=(
            "Prepare SZZ dataset worktrees and run agentic SZZ experiments "
            "using pluggable datasets, prompts, and runners."
        ),
    )
    def cli() -> None:
        pass

    @cli.command("prepare", help="Bare-clone missing repositories and prepare isolated worktrees.")
    @_common_selection_options(dataset_registry)
    @click.option(
        "--fail-fast",
        is_flag=True,
        default=False,
        help="Abort immediately on the first entry failure.",
    )
    def prepare_cmd(
        dataset_choice: str,
        cves: tuple[str, ...],
        limit: int | None,
        target_value: str,
        worktree_naming: str,
        workers: int,
        dataset_root: Path | None,
        repo_root: Path | None,
        as_json: bool,
        log_level: str | None,
        fail_fast: bool,
    ) -> int:
        configure_logging(log_level, as_json=as_json)
        workspace_root = find_repo_root()
        resolved_dataset_root = (dataset_root or (workspace_root / "dataset")).resolve()
        resolved_repo_root = (repo_root or (workspace_root / "repository")).resolve()

        entries = dataset_registry.load_entries(
            resolved_dataset_root,
            dataset_choice=dataset_choice,
            cve_filter=cves or None,
            limit=limit,
        )
        pipeline = RepositoryPipeline(
            repository_root=resolved_repo_root,
            checkout_target=CheckoutTarget(target_value),
            worktree_naming=WorktreeNamingMode(worktree_naming),
        )

        if not as_json:
            click.echo(
                f"Loaded {len(entries)} entries from {resolved_dataset_root} "
                f"(dataset={dataset_choice}, target={target_value}, workers={workers})"
            )

        result = pipeline.run(entries, max_workers=workers, fail_fast=fail_fast)
        click.echo(get_renderer(as_json=as_json).render_prepare(result))
        return 0 if result.failed == 0 else 1

    @cli.command("run", help="Prepare worktrees and run an SZZ agent across entries.")
    @_common_selection_options(dataset_registry)
    @click.option(
        "--runner",
        "runner_name",
        type=click.Choice(runner_registry.names()),
        default="claude_code",
        show_default=True,
        help="Registered SZZ agent runner backend to execute.",
    )
    @click.option(
        "--prompt-version",
        type=click.Choice(DEFAULT_PROMPT_REGISTRY.versions()),
        default=PROMPT_VERSION,
        show_default=True,
        help="Registered prompt template version.",
    )
    @click.option(
        "--run-id",
        type=str,
        default=None,
        help="Experiment run identifier (default: UTC timestamp).",
    )
    @click.option(
        "--results-root",
        type=click.Path(path_type=Path),
        default=None,
        help="Directory to store JSON experiment results (default: auto-detected <root>/results).",
    )
    @click.option(
        "--model",
        type=str,
        default=None,
        help="Model identifier passed to the runner (default: runner default).",
    )
    @click.option(
        "--effort",
        type=click.Choice(("none", "low", "medium", "high", "xhigh", "max")),
        default=None,
        help="Reasoning effort level passed to the runner when supported.",
    )
    @click.option(
        "--timeout",
        "timeout_seconds",
        type=int,
        default=600,
        show_default=True,
        help="Per-entry timeout in seconds for CLI-based runners (e.g., antigravity).",
    )
    @click.option(
        "--max-turns",
        type=int,
        default=30,
        show_default=True,
        help="Maximum agent turns per entry.",
    )
    @click.option(
        "--max-budget-usd",
        type=float,
        default=1.0,
        show_default=True,
        help="Hard per-entry API budget cap in USD.",
    )
    @click.option(
        "--concurrency",
        type=int,
        default=2,
        show_default=True,
        help="Maximum number of concurrent agent runs.",
    )
    @click.option(
        "--no-resume",
        is_flag=True,
        default=False,
        help="Re-run entries even if a successful JSON result already exists for this run-id.",
    )
    def run_cmd(
        dataset_choice: str,
        cves: tuple[str, ...],
        limit: int | None,
        target_value: str,
        worktree_naming: str,
        workers: int,
        dataset_root: Path | None,
        repo_root: Path | None,
        as_json: bool,
        log_level: str | None,
        runner_name: str,
        prompt_version: str,
        run_id: str | None,
        results_root: Path | None,
        model: str | None,
        effort: str | None,
        timeout_seconds: int,
        max_turns: int,
        max_budget_usd: float,
        concurrency: int,
        no_resume: bool,
    ) -> int:
        configure_logging(log_level, as_json=as_json)
        workspace_root = find_repo_root()
        resolved_dataset_root = (dataset_root or (workspace_root / "dataset")).resolve()
        resolved_repo_root = (repo_root or (workspace_root / "repository")).resolve()
        resolved_results_root = (results_root or (workspace_root / "results")).resolve()
        effective_run_id = run_id or datetime.now(timezone.utc).strftime(
            "run_%Y%m%dT%H%M%SZ"
        )

        entries = dataset_registry.load_entries(
            resolved_dataset_root,
            dataset_choice=dataset_choice,
            cve_filter=cves or None,
            limit=limit,
        )
        pipeline = RepositoryPipeline(
            repository_root=resolved_repo_root,
            checkout_target=CheckoutTarget(target_value),
            worktree_naming=WorktreeNamingMode(worktree_naming),
        )

        if not as_json:
            click.echo(
                f"Starting experiment '{effective_run_id}' with {len(entries)} entries "
                f"(dataset={dataset_choice}, runner={runner_name}, "
                f"prompt={prompt_version}, model={model or 'default'}, "
                f"concurrency={concurrency}, budget=${max_budget_usd:.2f}/entry)"
            )

        runner = runner_registry.create(
            runner_name,
            model=model,
            effort=effort,
            timeout_seconds=timeout_seconds,
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            prompt_version=prompt_version,
        )
        orchestrator = ExperimentOrchestrator(
            pipeline=pipeline,
            runner=runner,
            results_store=JsonFileResultStore(resolved_results_root),
        )
        summary = orchestrator.run(
            entries,
            run_id=effective_run_id,
            clone_workers=workers,
            agent_concurrency=concurrency,
            skip_existing=not no_resume,
        )
        click.echo(get_renderer(as_json=as_json).render_experiment(summary))
        return 0 if (summary.errored == 0 and not summary.preparation_failures) else 1

    @cli.command("list-datasets", help="List all registered SZZ datasets.")
    def list_datasets_cmd() -> int:
        for spec in dataset_registry.list_specs():
            click.echo(f"- {spec.name}: {spec.relative_path} ({spec.description})")
        return 0

    @cli.command("list-prompts", help="List all registered SZZ prompt template versions.")
    def list_prompts_cmd() -> int:
        for strategy in DEFAULT_PROMPT_REGISTRY.list_strategies():
            desc = getattr(strategy, "description", "")
            click.echo(f"- {strategy.version}: {desc}")
        return 0

    @cli.command("list-runners", help="List all registered SZZ agent runner backends.")
    def list_runners_cmd() -> int:
        for name in runner_registry.names():
            click.echo(f"- {name}")
        return 0

    return cli


cli = build_cli()


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    """Default to the `prepare` subcommand when flags are passed without a subcommand."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    if not args_list:
        return ["prepare"]
    if args_list[0] in _KNOWN_SUBCOMMANDS:
        return args_list
    return ["prepare", *args_list]


def main(
    argv: Sequence[str] | None = None,
    *,
    dataset_registry: DatasetRegistry = DEFAULT_DATASET_REGISTRY,
    runner_registry: RunnerRegistry = DEFAULT_RUNNER_REGISTRY,
) -> int:
    """Programmatic and console-script CLI entrypoint returning an integer exit code."""
    app = (
        cli
        if (
            dataset_registry is DEFAULT_DATASET_REGISTRY
            and runner_registry is DEFAULT_RUNNER_REGISTRY
        )
        else build_cli(
            dataset_registry=dataset_registry,
            runner_registry=runner_registry,
        )
    )
    try:
        result = app.main(
            args=_normalize_argv(argv),
            prog_name="szz-agent",
            standalone_mode=False,
        )
        return int(result) if isinstance(result, int) else 0
    except click.ClickException as exc:
        exc.show()
        return exc.exit_code
    except click.exceptions.Exit as exc:
        return exc.exit_code


if __name__ == "__main__":
    sys.exit(main())
