"""End-to-end Click CLI tests for `szz_agent.cli`."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from claude_agent_sdk import ResultMessage
from git import Repo

from szz_agent.cli import main as cli_main
from szz_agent.experiments import (
    ClaudeCodeRunner,
    ClaudeRunnerConfig,
    RunnerRegistry,
)


def _init_local_repo(repo_dir: Path) -> tuple[str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    with Repo.init(repo_dir, initial_branch="main") as repo:
        with repo.config_writer() as cfg:
            cfg.set_value("user", "name", "Test User")
            cfg.set_value("user", "email", "test@example.com")
        target = repo_dir / "Demo.java"
        target.write_text("class Demo { int v = 1; }\n", encoding="utf-8")
        repo.index.add(["Demo.java"])
        intro_sha = repo.index.commit("Intro").hexsha

        target.write_text("class Demo { int v = 2; }\n", encoding="utf-8")
        repo.index.add(["Demo.java"])
        fix_sha = repo.index.commit("Fix").hexsha
    return intro_sha, fix_sha


class MainCliTest(unittest.TestCase):
    def test_list_subcommands_expose_registered_datasets_prompts_and_runners(self) -> None:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli_main(["list-datasets"]), 0)
            self.assertEqual(cli_main(["list-prompts"]), 0)
            self.assertEqual(cli_main(["list-runners"]), 0)

        rendered = out.getvalue()
        self.assertIn("back_to_the_roots", rendered)
        self.assertIn("vszz", rendered)
        self.assertIn("v1-hash-only", rendered)
        self.assertIn("claude_code", rendered)
        self.assertIn("antigravity", rendered)

    def test_cli_loads_dataset_clones_repo_and_runs_experiment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            origin_dir = root / "origin" / "demo"
            intro_sha, fix_sha = _init_local_repo(origin_dir)

            dataset_root = root / "dataset"
            btr_dir = dataset_root / "back_to_the_roots"
            btr_dir.mkdir(parents=True)
            btr_file = btr_dir / "tool_assisted_manual_dataset.json"
            btr_file.write_text(
                json.dumps(
                    [
                        {
                            "cve": "CVE-2026-4242",
                            "cwe": "CWE-79",
                            "repository": origin_dir.as_uri(),
                            "fixing": [fix_sha],
                            "introducing": intro_sha,
                            "intro_stats": {},
                            "fixing_stats": {},
                            "days_between": 10,
                            "fixing_lines": {},
                            "introducing_lines": {},
                        }
                    ]
                ),
                encoding="utf-8",
            )

            repo_root = root / "repository"

            # 1) Human-readable text mode (defaulting to `prepare` when flags precede subcommand)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                exit_code = cli_main(
                    [
                        "--dataset",
                        "back_to_the_roots",
                        "--dataset-root",
                        str(dataset_root),
                        "--repo-root",
                        str(repo_root),
                        "--workers",
                        "1",
                    ]
                )

            self.assertEqual(exit_code, 0)
            text_out = stdout.getvalue()
            self.assertIn("CVE-2026-4242", text_out)
            self.assertIn("succeeded=1 | failed=0", text_out)
            self.assertIn(fix_sha[:10], text_out)

            # 2) JSON mode (reusing already-cloned repo and worktree)
            json_stdout = io.StringIO()
            with contextlib.redirect_stdout(json_stdout):
                exit_code_json = cli_main(
                    [
                        "prepare",
                        "--dataset",
                        "back_to_the_roots",
                        "--dataset-root",
                        str(dataset_root),
                        "--repo-root",
                        str(repo_root),
                        "--json",
                    ]
                )

            self.assertEqual(exit_code_json, 0)
            payload = json.loads(json_stdout.getvalue())
            self.assertEqual(payload["summary"], {"total": 1, "succeeded": 1, "failed": 0})
            self.assertEqual(payload["workspaces"][0]["entry"]["cve_id"], "CVE-2026-4242")
            self.assertFalse(payload["workspaces"][0]["cloned_now"])
            self.assertFalse(payload["workspaces"][0]["worktree_created_now"])

            # 3) `run` subcommand injecting a custom RunnerRegistry (zero monkey-patching!)
            results_root = root / "results"

            async def fake_query(*, prompt: str, options: object):
                yield ResultMessage(
                    subtype="success",
                    duration_ms=400,
                    duration_api_ms=300,
                    is_error=False,
                    num_turns=2,
                    session_id="cli_sess",
                    total_cost_usd=0.02,
                    structured_output={
                        "inducing_commits": [intro_sha],
                        "reasoning": "Verified via git log.",
                    },
                )

            custom_runners = RunnerRegistry()
            custom_runners.register(
                "claude_code",
                lambda **kw: ClaudeCodeRunner(
                    ClaudeRunnerConfig(
                        model=kw.get("model"),
                        max_turns=kw["max_turns"],
                        max_budget_usd=kw["max_budget_usd"],
                        prompt_version=kw["prompt_version"],
                    ),
                    query_fn=fake_query,
                ),
            )

            run_stdout = io.StringIO()
            with contextlib.redirect_stdout(run_stdout):
                exit_code_run = cli_main(
                    [
                        "run",
                        "--dataset",
                        "back_to_the_roots",
                        "--dataset-root",
                        str(dataset_root),
                        "--repo-root",
                        str(repo_root),
                        "--results-root",
                        str(results_root),
                        "--run-id",
                        "cli_pilot",
                        "--json",
                    ],
                    runner_registry=custom_runners,
                )

            self.assertEqual(exit_code_run, 0)
            run_payload = json.loads(run_stdout.getvalue())
            self.assertEqual(run_payload["summary"]["succeeded"], 1)
            self.assertEqual(
                run_payload["predictions"][0]["predicted_commits"],
                [intro_sha],
            )
            self.assertTrue(
                (results_root / "cli_pilot" / "back_to_the_roots" / "CVE-2026-4242.json").is_file()
            )


if __name__ == "__main__":
    unittest.main()
