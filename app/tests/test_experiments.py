"""Unit and integration tests for experiments, prompts, registries, store, and runners."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
import json
from pathlib import Path
import tempfile
import unittest

from claude_agent_sdk import AssistantMessage, ResultMessage, TextBlock, ToolUseBlock
from git import Repo

from szz_agent.datasets import BackToTheRootsEntry
from szz_agent.domain import ExperimentPrediction, SzzStructuredOutput
from szz_agent.experiments import (
    AntigravityRunner,
    AntigravityRunnerConfig,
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
    build_tool_call_event,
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

    def test_extracts_git_subcommands_from_antigravity_run_command(self) -> None:
        event = build_tool_call_event(
            step_index=0,
            tool_use_id="agy_step_2",
            tool_name="run_command",
            tool_input={"CommandLine": "git show abc123 && git blame src/App.java"},
        )
        self.assertEqual(event.git_subcommands, ("show", "blame"))


class PromptAndRegistryTest(unittest.TestCase):
    def test_pydantic_generates_strict_json_schema(self) -> None:
        self.assertEqual(SZZ_OUTPUT_SCHEMA, SzzStructuredOutput.model_json_schema())
        self.assertIn("inducing_commits", SZZ_OUTPUT_SCHEMA["properties"])
        self.assertIn("reasoning", SZZ_OUTPUT_SCHEMA["properties"])
        self.assertFalse(SZZ_OUTPUT_SCHEMA.get("additionalProperties", True))

    def test_default_registries_contain_builtin_implementations(self) -> None:
        self.assertEqual(
            DEFAULT_PROMPT_REGISTRY.versions(),
            (
                "v1-hash-only",
                "v2-boundary-verified",
                "v3-blame-first",
                "v3-history-first",
            ),
        )
        self.assertIn("claude_code", DEFAULT_RUNNER_REGISTRY.names())
        self.assertIn("antigravity", DEFAULT_RUNNER_REGISTRY.names())
        agy_runner = DEFAULT_RUNNER_REGISTRY.create(
            "antigravity",
            model="gemini-4-neon-high",
            effort="high",
            timeout_seconds=120,
        )
        self.assertIsInstance(agy_runner, AntigravityRunner)
        self.assertEqual(agy_runner.method_name, "antigravity")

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
        for version in DEFAULT_PROMPT_REGISTRY.versions():
            prompt = build_szz_prompt(ws, version=version)
            self.assertIn(self.fix_sha, prompt)
            self.assertNotIn("CVE-2026-7777", prompt)
            self.assertNotIn("CWE-22", prompt)
            self.assertNotIn(self.intro_sha, prompt)
        self.assertIn("git rev-parse", build_szz_prompt(ws, version="v2-boundary-verified"))
        self.assertIn("git blame", build_szz_prompt(ws, version="v3-blame-first"))
        self.assertIn("git log --follow", build_szz_prompt(ws, version="v3-history-first"))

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


class AntigravityRunnerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.origin = self.root / "origin" / "service"
        self.intro_sha, self.fix_sha = _init_local_repo(self.origin)
        self.pipeline = RepositoryPipeline(self.root / "repository")
        self.entry = BackToTheRootsEntry(
            cve="CVE-2026-8888",
            cwe="CWE-79",
            repository=self.origin.as_uri(),
            fixing=(self.fix_sha,),
            introducing=self.intro_sha,
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_build_command_enforces_sandbox_schema_and_deny_permissions(self) -> None:
        runner = AntigravityRunner(
            AntigravityRunnerConfig(
                model="gemini-4-neon-high",
                effort="high",
                timeout_seconds=300,
            )
        )
        cmd = runner.build_command("test prompt")
        self.assertEqual(cmd[0], "agy")
        self.assertIn("--print", cmd)
        self.assertIn("--output-format", cmd)
        self.assertIn("stream-json", cmd)
        self.assertIn("--json-schema", cmd)
        self.assertIn("--sandbox", cmd)
        self.assertIn("--dangerously-skip-permissions", cmd)
        self.assertIn("--disable-slash-commands", cmd)
        self.assertIn("--model", cmd)
        self.assertIn("gemini-4-neon-high", cmd)
        self.assertIn("--effort", cmd)
        self.assertIn("high", cmd)
        self.assertIn("--print-timeout", cmd)
        self.assertIn("300s", cmd)
        self.assertIn("--settings", cmd)
        settings_json = json.loads(cmd[cmd.index("--settings") + 1])
        self.assertIn("write_file(*)", settings_json["permissions"]["deny"])
        self.assertIn("read_url(*)", settings_json["permissions"]["deny"])

    def test_runner_parses_stream_json_dedupes_steps_and_resolves_short_sha(self) -> None:
        ws = self.pipeline.prepare_entry(self.entry)
        captured: dict[str, object] = {}

        async def fake_stream(
            cmd: Sequence[str],
            cwd: Path,
            env: Mapping[str, str] | None,
        ) -> AsyncIterator[str]:
            captured["cmd"] = list(cmd)
            captured["cwd"] = cwd
            events = [
                {
                    "event": "init",
                    "conversation_id": "conv-123",
                    "init": {"model": "gemini-4-neon-high", "cwd": str(cwd)},
                },
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 1,
                        "state": "DONE",
                        "step_type": "agent_response",
                    },
                },
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 2,
                        "state": "ACTIVE",
                        "step_type": "tool",
                        "tool_name": "run_command",
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": f"git show {self.fix_sha}"},
                        },
                    },
                },
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 2,
                        "state": "DONE",
                        "step_type": "tool",
                        "tool_name": "run_command",
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": f"git show {self.fix_sha}"},
                            "output": "diff ...",
                        },
                    },
                },
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 3,
                        "state": "DONE",
                        "step_type": "tool",
                        "tool_name": "run_command",
                        "tool_info": {
                            "name": "run_command",
                            "parameters": {"CommandLine": "git log --oneline -n 5"},
                        },
                    },
                },
                {
                    "event": "step_update",
                    "step_update": {
                        "step_index": 4,
                        "state": "DONE",
                        "step_type": "agent_response",
                        "text_delta": "done",
                    },
                },
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-123",
                        "status": "SUCCESS",
                        "duration_seconds": 3.5,
                        "num_turns": 1,
                        "structured_output": {
                            "inducing_commits": [self.intro_sha[:10]],
                            "reasoning": "Identified via git show and git log.",
                        },
                        "usage": {"input_tokens": 5000, "output_tokens": 200},
                    },
                },
            ]
            for ev in events:
                yield json.dumps(ev)

        runner = AntigravityRunner(
            AntigravityRunnerConfig(model="gemini-4-neon-high"),
            stream_fn=fake_stream,
        )
        pred = asyncio.run(runner.run(ws, run_id="agy_run"))

        self.assertEqual(captured["cwd"], ws.worktree_path)
        self.assertEqual(pred.method_name, "antigravity")
        self.assertEqual(pred.model, "gemini-4-neon-high")
        self.assertEqual(pred.session_id, "conv-123")
        self.assertEqual(pred.status, "success")
        self.assertEqual(pred.outcome_label, "HIT")
        self.assertEqual(pred.predicted_commits, (self.intro_sha,))
        self.assertEqual(pred.predicted_commits_raw, (self.intro_sha[:10],))
        self.assertEqual(pred.duration_ms, 3500)
        self.assertEqual(pred.num_turns, 2)
        self.assertEqual(pred.usage["input_tokens"], 5000)
        # ACTIVE + DONE for step_index 2 must be deduplicated into a single tool call.
        self.assertEqual(len(pred.tool_calls), 2)
        self.assertEqual(pred.tool_calls[0].git_subcommands, ("show",))
        self.assertEqual(pred.tool_calls[1].git_subcommands, ("log",))

    def test_runner_handles_canceled_result_and_subprocess_errors(self) -> None:
        ws = self.pipeline.prepare_entry(self.entry)

        async def canceled_stream(
            cmd: Sequence[str],
            cwd: Path,
            env: Mapping[str, str] | None,
        ) -> AsyncIterator[str]:
            yield json.dumps(
                {
                    "event": "result",
                    "result": {
                        "conversation_id": "conv-err",
                        "status": "CANCELED",
                        "error": "Timed out",
                    },
                }
            )

        runner = AntigravityRunner(stream_fn=canceled_stream)
        pred = asyncio.run(runner.run(ws, run_id="agy_err"))
        self.assertEqual(pred.status, "error")
        self.assertEqual(pred.result_subtype, "canceled")
        self.assertIn("Timed out", pred.error or "")

        async def crashing_stream(
            cmd: Sequence[str],
            cwd: Path,
            env: Mapping[str, str] | None,
        ) -> AsyncIterator[str]:
            if False:
                yield ""
            raise RuntimeError("agy binary not found")

        pred2 = asyncio.run(
            AntigravityRunner(stream_fn=crashing_stream).run(ws, run_id="agy_crash")
        )
        self.assertEqual(pred2.status, "error")
        self.assertIn("agy binary not found", pred2.error or "")


if __name__ == "__main__":
    unittest.main()
