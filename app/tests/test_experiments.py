"""Unit and integration tests for experiments, prompts, registries, store, and runners."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path
import tempfile
import unittest

from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock
from git import Repo

from szz_agent.datasets import BackToTheRootsEntry
from szz_agent.domain import ExperimentPrediction, SzzStructuredOutput
from szz_agent.experiments import (
    ClaudeCodeRunner,
    ClaudeRunnerConfig,
    DEFAULT_PROMPT_REGISTRY,
    DEFAULT_RUNNER_REGISTRY,
    ExperimentOrchestrator,
    JinjaPromptStrategy,
    JsonFileResultStore,
    PromptRegistry,
    SZZ_OUTPUT_SCHEMA,
    build_szz_prompt,
    extract_git_subcommands,
)
from szz_agent.git import RepositoryPipeline


def _init_local_repo(repo_dir: Path) -> tuple[str, str]:
    repo_dir.mkdir(parents=True, exist_ok=True)
    with Repo.init(repo_dir, initial_branch="main") as repo:
        with repo.config_writer() as cfg:
            cfg.set_value("user", "name", "Test User")
            cfg.set_value("user", "email", "test@example.com")
        target = repo_dir / "Service.java"
        target.write_text("class Service { boolean ok = false; }\n", encoding="utf-8")
        repo.index.add(["Service.java"])
        intro_sha = repo.index.commit("Add buggy service").hexsha

        target.write_text("class Service { boolean ok = true; }\n", encoding="utf-8")
        repo.index.add(["Service.java"])
        fix_sha = repo.index.commit("Fix service bug").hexsha
    return intro_sha, fix_sha


class GitSubcommandExtractionTest(unittest.TestCase):
    def test_extracts_subcommands_from_compound_shell_commands(self) -> None:
        self.assertEqual(
            extract_git_subcommands("git show --stat HEAD && git log -n 20 --oneline"),
            ("show", "log"),
        )
        self.assertEqual(
            extract_git_subcommands("git -C /tmp/repo blame -L 10,20 src/App.java | head -n 5"),
            ("blame",),
        )
        self.assertEqual(extract_git_subcommands("ls -la"), ())


class PromptAndRegistryTest(unittest.TestCase):
    def test_pydantic_generates_strict_json_schema(self) -> None:
        self.assertEqual(SZZ_OUTPUT_SCHEMA, SzzStructuredOutput.model_json_schema())
        self.assertIn("inducing_commits", SZZ_OUTPUT_SCHEMA["properties"])
        self.assertIn("reasoning", SZZ_OUTPUT_SCHEMA["properties"])
        self.assertFalse(SZZ_OUTPUT_SCHEMA.get("additionalProperties", True))

    def test_default_registries_contain_builtin_implementations(self) -> None:
        self.assertIn("v1-hash-only", DEFAULT_PROMPT_REGISTRY.versions())
        self.assertIn("claude_code", DEFAULT_RUNNER_REGISTRY.names())

    def test_custom_jinja_prompt_strategy_registration(self) -> None:
        registry = PromptRegistry()
        strategy = JinjaPromptStrategy(
            version="v2-custom",
            template_source="Fix={{ fixing_hashes[0] }} Project={{ workspace.entry.project_name }}",
        )
        registry.register(strategy)
        self.assertEqual(registry.versions(), ("v2-custom",))
        with self.assertRaises(KeyError):
            registry.get("missing")


class ClaudeCodeRunnerAndOrchestratorTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.origin = self.root / "origin" / "service"
        self.intro_sha, self.fix_sha = _init_local_repo(self.origin)
        self.pipeline = RepositoryPipeline(self.root / "repository")
        self.entry = BackToTheRootsEntry(
            cve="CVE-2026-7777",
            cwe="CWE-22",
            repository=self.origin.as_uri(),
            fixing=(self.fix_sha,),
            introducing=self.intro_sha,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_prompt_passes_only_fixing_hash_without_cve_or_ground_truth(self) -> None:
        ws = self.pipeline.prepare_entry(self.entry)
        prompt = build_szz_prompt(ws)
        self.assertIn(self.fix_sha, prompt)
        self.assertNotIn("CVE-2026-7777", prompt)
        self.assertNotIn("CWE-22", prompt)
        self.assertNotIn(self.intro_sha, prompt)

    def test_runner_captures_options_tool_calls_cost_and_resolves_short_sha(self) -> None:
        ws = self.pipeline.prepare_entry(self.entry)
        captured: dict[str, object] = {}

        async def fake_query(*, prompt: str, options: object) -> AsyncIterator[object]:
            captured["prompt"] = prompt
            captured["options"] = options
            yield AssistantMessage(
                content=[
                    ToolUseBlock(
                        id="toolu_1",
                        name="Bash",
                        input={"command": f"git show {self.fix_sha}"},
                    ),
                    ToolUseBlock(
                        id="toolu_2",
                        name="Bash",
                        input={"command": "git log --oneline -n 10"},
                    ),
                ],
                model="claude-sonnet-4-6",
            )
            yield ResultMessage(
                subtype="success",
                duration_ms=2500,
                duration_api_ms=1800,
                is_error=False,
                num_turns=3,
                session_id="sess_abc",
                total_cost_usd=0.042,
                usage={"input_tokens": 1200, "output_tokens": 300},
                structured_output={
                    # Return an abbreviated 10-char SHA to verify worktree normalization.
                    "inducing_commits": [self.intro_sha[:10]],
                    "reasoning": "Found via git log history.",
                },
            )

        runner = ClaudeCodeRunner(
            ClaudeRunnerConfig(model="claude-sonnet-4-6", max_turns=15, max_budget_usd=0.5),
            query_fn=fake_query,
        )
        pred = asyncio.run(runner.run(ws, run_id="test_run"))

        opts = captured["options"]
        self.assertEqual(opts.cwd, ws.worktree_path)  # type: ignore[attr-defined]
        self.assertIn("WebSearch", opts.disallowed_tools)  # type: ignore[attr-defined]
        self.assertIn("Write", opts.disallowed_tools)  # type: ignore[attr-defined]
        self.assertEqual(opts.setting_sources, [])  # type: ignore[attr-defined]
        self.assertEqual(opts.output_format["type"], "json_schema")  # type: ignore[attr-defined]

        self.assertEqual(pred.status, "success")
        self.assertEqual(pred.outcome_label, "HIT")
        self.assertEqual(pred.predicted_commits, (self.intro_sha,))
        self.assertEqual(pred.predicted_commits_raw, (self.intro_sha[:10],))
        self.assertEqual(pred.ground_truth_inducing_commits, (self.intro_sha,))
        self.assertEqual(pred.total_cost_usd, 0.042)
        self.assertEqual(pred.num_turns, 3)
        self.assertEqual(len(pred.tool_calls), 2)
        self.assertEqual(pred.tool_calls[0].git_subcommands, ("show",))
        self.assertEqual(pred.tool_calls[1].git_subcommands, ("log",))

        round_trip = ExperimentPrediction.from_dict(pred.to_dict())
        self.assertEqual(round_trip.predicted_commits, pred.predicted_commits)
        self.assertEqual(round_trip.tool_calls, pred.tool_calls)

    def test_runner_handles_sdk_errors_and_result_errors_gracefully(self) -> None:
        ws = self.pipeline.prepare_entry(self.entry)

        async def failing_query(*, prompt: str, options: object) -> AsyncIterator[object]:
            yield AssistantMessage(content=[TextBlock(text="working")], model="claude-sonnet-4-6")
            yield ResultMessage(
                subtype="error_max_budget_usd",
                duration_ms=1000,
                duration_api_ms=900,
                is_error=True,
                num_turns=2,
                session_id="sess_err",
                total_cost_usd=0.50,
                errors=["Budget exceeded"],
            )

        runner = ClaudeCodeRunner(query_fn=failing_query)
        pred = asyncio.run(runner.run(ws, run_id="err_run"))
        self.assertEqual(pred.status, "error")
        self.assertEqual(pred.outcome_label, "ERR")
        self.assertIn("Budget exceeded", pred.error or "")

    def test_orchestrator_persists_results_and_resumes_completed_entries(self) -> None:
        calls = 0

        async def counting_query(*, prompt: str, options: object) -> AsyncIterator[object]:
            nonlocal calls
            calls += 1
            yield ResultMessage(
                subtype="success",
                duration_ms=500,
                duration_api_ms=400,
                is_error=False,
                num_turns=1,
                session_id=f"sess_{calls}",
                total_cost_usd=0.01,
                structured_output={
                    "inducing_commits": [self.intro_sha],
                    "reasoning": "Matched.",
                },
            )

        runner = ClaudeCodeRunner(query_fn=counting_query)
        results_root = self.root / "results"
        store = JsonFileResultStore(results_root)
        orchestrator = ExperimentOrchestrator(self.pipeline, runner, store)

        # First run executes the agent and writes per-entry JSON + manifest.
        first = orchestrator.run([self.entry], run_id="pilot_01", agent_concurrency=1)
        self.assertEqual(calls, 1)
        self.assertEqual(first.succeeded, 1)
        self.assertEqual(len(first.skipped_existing), 0)
        pred_file = orchestrator.prediction_path_for("pilot_01", self.entry)
        self.assertTrue(pred_file.is_file())
        self.assertTrue((results_root / "pilot_01" / "run_summary.json").is_file())

        # Second run with skip_existing=True resumes from disk without calling the agent.
        second = orchestrator.run([self.entry], run_id="pilot_01", skip_existing=True)
        self.assertEqual(calls, 1)
        self.assertEqual(len(second.skipped_existing), 1)
        self.assertEqual(len(second.predictions), 0)

        # Third run with skip_existing=False forces re-execution.
        third = orchestrator.run([self.entry], run_id="pilot_01", skip_existing=False)
        self.assertEqual(calls, 2)
        self.assertEqual(len(third.predictions), 1)


if __name__ == "__main__":
    unittest.main()
