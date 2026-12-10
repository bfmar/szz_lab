"""Antigravity CLI (`agy`) runner adapter for headless SZZ experiments."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from szz_agent.domain.models import EntryWorkspace
from szz_agent.domain.prediction import ExperimentPrediction, ToolCallEvent
from szz_agent.experiments.prompts import DEFAULT_PROMPT_REGISTRY, PROMPT_VERSION
from szz_agent.experiments.runners.common import (
    extract_structured_payload,
    log_prediction_outcome,
    normalize_predicted_commits,
)
from szz_agent.experiments.shell_parser import (
    build_tool_call_event,
    summarize_tool_call,
)
from szz_agent.git.client import GitPythonClient
from szz_agent.ports.interfaces import AgentRunner, GitClient, PromptStrategy

AntigravityEffort = Literal["none", "low", "medium", "high", "xhigh", "max"]
AntigravityMode = Literal["accept-edits", "auto", "plan"]

# Deny write and URL-fetch actions by default so SZZ experiments remain read-only
# and cannot leak ground-truth information from external web lookups.
DEFAULT_ANTIGRAVITY_DENY_PERMISSIONS: tuple[str, ...] = (
    "write_file(*)",
    "read_url(*)",
)

# Asyncio stream readline limit (16 MiB) to accommodate verbose tool outputs in NDJSON.
_SUBPROCESS_STREAM_LIMIT = 16 * 1024 * 1024

ProcessStreamFn = Callable[
    [Sequence[str], Path, Mapping[str, str] | None],
    AsyncIterator[str],
]

logger = logging.getLogger(__name__)


class AntigravityRunnerConfig(BaseModel):
    """Validated configuration for running Antigravity CLI (`agy`) headlessly."""

    model_config = ConfigDict(frozen=True)

    model: str | None = None
    effort: AntigravityEffort | None = None
    mode: AntigravityMode | None = None
    sandbox: bool = True
    skip_permissions: bool = True
    disable_slash_commands: bool = True
    timeout_seconds: int | None = Field(default=600, ge=1)
    deny_permissions: tuple[str, ...] = DEFAULT_ANTIGRAVITY_DENY_PERMISSIONS
    prompt_version: str = PROMPT_VERSION
    method_name: str = "antigravity"
    cli_path: str = "agy"
    env: dict[str, str] = Field(default_factory=dict)


@dataclass(slots=True)
class _AgyStreamTrace:
    """Internal accumulator populated while reading `agy --output-format stream-json`."""

    observed_model: str | None
    conversation_id: str | None = None
    tool_calls_by_step: dict[int, ToolCallEvent] = field(default_factory=dict)
    fallback_texts: list[str] = field(default_factory=list)
    agent_response_turns: int = 0
    result_payload: dict[str, Any] | None = None
    error_message: str | None = None

    @property
    def ordered_tool_calls(self) -> tuple[ToolCallEvent, ...]:
        return tuple(
            self.tool_calls_by_step[key]
            for key in sorted(self.tool_calls_by_step)
        )


async def _stream_agy_subprocess(
    command: Sequence[str],
    cwd: Path,
    env: Mapping[str, str] | None = None,
) -> AsyncIterator[str]:
    """Execute `agy` as a subprocess and yield NDJSON lines from stdout."""
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)

    process = await asyncio.create_subprocess_exec(
        *command,
        cwd=str(cwd),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=merged_env,
        limit=_SUBPROCESS_STREAM_LIMIT,
    )
    assert process.stdout is not None
    assert process.stderr is not None

    stderr_task = asyncio.create_task(process.stderr.read())
    try:
        while True:
            raw_line = await process.stdout.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                yield line

        return_code = await process.wait()
        stderr_text = (await stderr_task).decode("utf-8", errors="replace").strip()
        if return_code != 0:
            detail = stderr_text or f"agy exited with non-zero code {return_code}"
            raise RuntimeError(detail)
    except BaseException:
        if process.returncode is None:
            process.kill()
            await process.wait()
        if not stderr_task.done():
            stderr_task.cancel()
        raise


class AntigravityRunner(AgentRunner):
    """Adapter executing Google Antigravity CLI (`agy`) inside an `EntryWorkspace`."""

    def __init__(
        self,
        config: AntigravityRunnerConfig | None = None,
        *,
        stream_fn: ProcessStreamFn | None = None,
        prompt_strategy: PromptStrategy | None = None,
        git_client: GitClient | None = None,
    ) -> None:
        self.config = config or AntigravityRunnerConfig()
        self._stream_fn: ProcessStreamFn = stream_fn or _stream_agy_subprocess
        self._prompt_strategy: PromptStrategy = (
            prompt_strategy
            or DEFAULT_PROMPT_REGISTRY.get(self.config.prompt_version)
        )
        self._git: GitClient = git_client or GitPythonClient()

    @property
    def method_name(self) -> str:
        return self.config.method_name

    def build_command(self, prompt: str) -> list[str]:
        """Build the non-interactive `agy` CLI command with structured JSON output."""
        cmd: list[str] = [
            self.config.cli_path,
            "--print",
            prompt,
            "--output-format",
            "stream-json",
            "--json-schema",
            json.dumps(self._prompt_strategy.output_schema),
        ]
        if self.config.model:
            cmd.extend(["--model", self.config.model])
        if self.config.effort:
            cmd.extend(["--effort", self.config.effort])
        if self.config.mode:
            cmd.extend(["--mode", self.config.mode])
        if self.config.sandbox:
            cmd.append("--sandbox")
        if self.config.skip_permissions:
            cmd.append("--dangerously-skip-permissions")
        if self.config.disable_slash_commands:
            cmd.append("--disable-slash-commands")
        if self.config.timeout_seconds is not None:
            cmd.extend(["--print-timeout", f"{self.config.timeout_seconds}s"])
        if self.config.deny_permissions:
            settings_payload = {
                "permissions": {
                    "deny": list(self.config.deny_permissions),
                }
            }
            cmd.extend(["--settings", json.dumps(settings_payload)])
        return cmd

    def _consume_event(
        self,
        workspace: EntryWorkspace,
        event: Mapping[str, Any],
        trace: _AgyStreamTrace,
    ) -> None:
        event_type = event.get("event")

        if event_type == "init":
            if event.get("conversation_id"):
                trace.conversation_id = str(event["conversation_id"])
            init_data = event.get("init")
            if isinstance(init_data, Mapping) and init_data.get("model"):
                trace.observed_model = str(init_data["model"])
            return

        if event_type == "step_update":
            step = event.get("step_update")
            if not isinstance(step, Mapping):
                return
            if step.get("conversation_id") and not trace.conversation_id:
                trace.conversation_id = str(step["conversation_id"])

            step_type = step.get("step_type")
            state = str(step.get("state", "")).upper()

            if step_type == "tool":
                self._record_tool_step(workspace, step, trace)
            elif step_type == "agent_response":
                text_delta = step.get("text_delta")
                if isinstance(text_delta, str) and text_delta.strip():
                    trace.fallback_texts.append(text_delta)
                if state == "DONE":
                    trace.agent_response_turns += 1
            return

        if event_type == "result":
            result_data = event.get("result")
            if isinstance(result_data, Mapping):
                trace.result_payload = dict(result_data)
                if result_data.get("conversation_id"):
                    trace.conversation_id = str(result_data["conversation_id"])

    def _record_tool_step(
        self,
        workspace: EntryWorkspace,
        step: Mapping[str, Any],
        trace: _AgyStreamTrace,
    ) -> None:
        raw_step_idx = int(step.get("step_index", len(trace.tool_calls_by_step)))
        tool_info = step.get("tool_info")
        info_dict = tool_info if isinstance(tool_info, Mapping) else {}
        tool_name = str(step.get("tool_name") or info_dict.get("name") or "")
        if not tool_name:
            return

        parameters = info_dict.get("parameters")
        already_recorded = raw_step_idx in trace.tool_calls_by_step
        sequential_index = (
            trace.tool_calls_by_step[raw_step_idx].step_index
            if already_recorded
            else len(trace.tool_calls_by_step)
        )
        event = build_tool_call_event(
            step_index=sequential_index,
            tool_use_id=f"agy_step_{raw_step_idx}",
            tool_name=tool_name,
            tool_input=parameters if isinstance(parameters, Mapping) else {},
        )
        trace.tool_calls_by_step[raw_step_idx] = event
        if not already_recorded:
            logger.info(
                "[%s] step %d: %s",
                workspace.entry.cve_id,
                event.step_index + 1,
                summarize_tool_call(event),
            )

    async def _collect_stream(
        self,
        workspace: EntryWorkspace,
        command: Sequence[str],
    ) -> _AgyStreamTrace:
        trace = _AgyStreamTrace(observed_model=self.config.model)
        try:
            async for line in self._stream_fn(
                command, workspace.worktree_path, self.config.env or None
            ):
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    logger.debug("[%s] Ignoring non-JSON agy line: %s", workspace.entry.cve_id, line[:120])
                    continue
                if isinstance(event, Mapping):
                    self._consume_event(workspace, event, trace)
        except Exception as exc:
            trace.error_message = str(exc)
            logger.exception(
                "[%s] Antigravity execution raised an exception",
                workspace.entry.cve_id,
            )
        return trace

    def _build_prediction(
        self,
        *,
        workspace: EntryWorkspace,
        run_id: str,
        trace: _AgyStreamTrace,
        elapsed_ms: int,
    ) -> ExperimentPrediction:
        result = trace.result_payload
        fallback_candidates: list[str] = []
        if result is not None and isinstance(result.get("response"), str):
            fallback_candidates.append(result["response"])
        fallback_candidates.extend(reversed(trace.fallback_texts))

        raw_commits, reasoning = extract_structured_payload(
            result.get("structured_output") if result is not None else None,
            fallback_candidates,
        )
        normalized_commits = normalize_predicted_commits(
            workspace, raw_commits, self._git
        )

        error_msg = trace.error_message
        is_error = error_msg is not None
        result_subtype: str | None = None
        duration_ms = elapsed_ms
        usage: dict[str, Any] = {}
        num_turns = trace.agent_response_turns

        if result is not None:
            raw_status = str(result.get("status", "")).upper()
            result_subtype = raw_status.lower() if raw_status else None
            if result.get("duration_seconds") is not None:
                duration_ms = int(float(result["duration_seconds"]) * 1000) or elapsed_ms
            raw_usage = result.get("usage")
            if isinstance(raw_usage, Mapping):
                usage = dict(raw_usage)
            if num_turns == 0 and result.get("num_turns") is not None:
                num_turns = int(result["num_turns"])

            if raw_status and raw_status != "SUCCESS":
                is_error = True
                if not error_msg:
                    err_detail = result.get("error") or result.get("message")
                    error_msg = (
                        str(err_detail)
                        if err_detail
                        else f"Antigravity CLI returned status: {raw_status}"
                    )
        elif not is_error:
            is_error = True
            error_msg = "Antigravity CLI stream terminated without a result event."

        return ExperimentPrediction(
            run_id=run_id,
            method_name=self.method_name,
            model=trace.observed_model,
            prompt_version=self._prompt_strategy.version,
            source_dataset=workspace.entry.source_dataset,
            cve_id=workspace.entry.cve_id,
            project_name=workspace.entry.project_name,
            repository_url=workspace.repository_url,
            cwes=workspace.entry.cwes,
            fixing_commits=workspace.entry.fixing_commits,
            resolved_commit=workspace.resolved_commit,
            ground_truth_inducing_commits=workspace.entry.inducing_commits,
            predicted_commits=normalized_commits,
            predicted_commits_raw=raw_commits,
            reasoning=reasoning,
            status="error" if is_error else "success",
            result_subtype=result_subtype,
            error=error_msg,
            session_id=trace.conversation_id,
            num_turns=num_turns,
            duration_ms=duration_ms,
            duration_api_ms=0,
            total_cost_usd=None,
            usage=usage,
            tool_calls=trace.ordered_tool_calls,
        )

    async def run(
        self,
        workspace: EntryWorkspace,
        *,
        run_id: str,
    ) -> ExperimentPrediction:
        """Execute Antigravity CLI on `workspace` and capture predictions and tool trajectory."""
        prompt = self._prompt_strategy.render(workspace)
        command = self.build_command(prompt)
        started = time.perf_counter()

        logger.info(
            "[%s] Starting %s on %s (%s) @ %s",
            workspace.entry.cve_id,
            self.method_name,
            workspace.entry.project_name,
            workspace.entry.source_dataset,
            workspace.resolved_commit[:10],
        )

        trace = await self._collect_stream(workspace, command)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        prediction = self._build_prediction(
            workspace=workspace,
            run_id=run_id,
            trace=trace,
            elapsed_ms=elapsed_ms,
        )
        log_prediction_outcome(logger, workspace, prediction)
        return prediction
