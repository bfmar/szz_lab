"""Claude Code SZZ runner built on top of Anthropic's official `claude-agent-sdk`."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
import json
import logging
import re
import time
from typing import Any, Literal

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
    query,
)
from git import BadName, BadObject, GitCommandError

from datasets.base import dedupe_preserve_order
from experiments.models import ExperimentPrediction, ToolCallEvent
from experiments.prompts import PROMPT_VERSION, SZZ_OUTPUT_SCHEMA, build_szz_prompt
from workspace import EntryWorkspace


PermissionMode = Literal[
    "default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto"
]

DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = ("Bash", "Read", "Grep", "Glob")
DEFAULT_DISALLOWED_TOOLS: tuple[str, ...] = (
    "WebSearch",
    "WebFetch",
    "Write",
    "Edit",
    "NotebookEdit",
)

_HEX_SHA_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")

logger = logging.getLogger(__name__)


def _summarize_tool_call(event: ToolCallEvent) -> str:
    """Build a short single-line summary of a tool call for progress logs."""
    if event.tool_name.lower() == "bash":
        cmd = str(event.tool_input.get("command", "")).strip().replace("\n", " ; ")
        if len(cmd) > 100:
            cmd = f"{cmd[:97]}..."
        return f"Bash({cmd})"
    for key in ("file_path", "path", "pattern"):
        val = event.tool_input.get(key)
        if val:
            return f"{event.tool_name}({val})"
    return event.tool_name


@dataclass(frozen=True, slots=True)
class ClaudeRunnerConfig:
    """Configuration for running Claude Code through `claude-agent-sdk`."""

    model: str | None = None
    max_turns: int = 30
    max_budget_usd: float = 1.0
    permission_mode: PermissionMode = "bypassPermissions"
    allowed_tools: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS
    disallowed_tools: tuple[str, ...] = DEFAULT_DISALLOWED_TOOLS
    effort: Literal["low", "medium", "high", "xhigh", "max"] | None = None
    prompt_version: str = PROMPT_VERSION
    method_name: str = "claude_code"
    cli_path: str | None = None
    env: dict[str, str] = field(default_factory=dict)


class SzzAgentRunner(ABC):
    """Abstract asynchronous runner that predicts inducing commits for one workspace."""

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Short identifier for the evaluated agent/method."""

    @abstractmethod
    async def run(
        self,
        workspace: EntryWorkspace,
        *,
        run_id: str,
    ) -> ExperimentPrediction:
        """Execute the agent against `workspace` and return a structured prediction."""


def _extract_structured_payload(
    result_message: ResultMessage | None,
    fallback_texts: list[str],
) -> tuple[tuple[str, ...], str]:
    """Extract `(raw_commits, reasoning)` from `ResultMessage.structured_output` or fallback text."""
    if result_message is not None and isinstance(result_message.structured_output, dict):
        data = result_message.structured_output
        commits = dedupe_preserve_order(
            str(item) for item in (data.get("inducing_commits") or ()) if item
        )
        reasoning = str(data.get("reasoning", "")).strip()
        return commits, reasoning

    # Fallback: attempt to parse JSON from `ResultMessage.result` or the last assistant text block.
    candidates: list[str] = []
    if result_message is not None and isinstance(result_message.result, str):
        candidates.append(result_message.result)
    candidates.extend(reversed(fallback_texts))

    for text in candidates:
        cleaned = text.strip()
        if not cleaned:
            continue
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and "inducing_commits" in parsed:
            commits = dedupe_preserve_order(
                str(item) for item in (parsed.get("inducing_commits") or ()) if item
            )
            reasoning = str(parsed.get("reasoning", "")).strip()
            return commits, reasoning

    return (), ""


def _normalize_predicted_commits(
    workspace: EntryWorkspace,
    raw_commits: tuple[str, ...],
) -> tuple[str, ...]:
    """Resolve abbreviated commit SHAs against the worktree repo when possible."""
    if not raw_commits:
        return ()

    resolved: list[str] = []
    with workspace.open_repo() as repo:
        for raw in raw_commits:
            candidate = raw.strip()
            if not candidate:
                continue
            match = _HEX_SHA_RE.search(candidate)
            token = match.group(0) if match else candidate
            try:
                full_sha = repo.git.rev_parse("--verify", f"{token}^{{commit}}").strip()
                resolved.append(full_sha)
            except (BadName, BadObject, ValueError, GitCommandError):
                resolved.append(token.lower())

    return dedupe_preserve_order(resolved)


QueryFn = Callable[..., AsyncIterator[Any]]


class ClaudeCodeRunner(SzzAgentRunner):
    """Runs Claude Code inside an `EntryWorkspace` using `claude-agent-sdk`."""

    def __init__(
        self,
        config: ClaudeRunnerConfig | None = None,
        *,
        query_fn: QueryFn | None = None,
        prompt_builder: Callable[[EntryWorkspace], str] = build_szz_prompt,
    ) -> None:
        self.config = config or ClaudeRunnerConfig()
        self._query_fn: QueryFn = query_fn or query
        self._prompt_builder = prompt_builder

    @property
    def method_name(self) -> str:
        return self.config.method_name

    def build_options(self, workspace: EntryWorkspace) -> ClaudeAgentOptions:
        """Create `ClaudeAgentOptions` scoped to `workspace.worktree_path`."""
        return ClaudeAgentOptions(
            cwd=workspace.worktree_path,
            model=self.config.model,
            max_turns=self.config.max_turns,
            max_budget_usd=self.config.max_budget_usd,
            permission_mode=self.config.permission_mode,
            allowed_tools=list(self.config.allowed_tools),
            disallowed_tools=list(self.config.disallowed_tools),
            effort=self.config.effort,
            cli_path=self.config.cli_path,
            env=dict(self.config.env),
            setting_sources=[],
            output_format={
                "type": "json_schema",
                "schema": SZZ_OUTPUT_SCHEMA,
            },
        )

    async def run(
        self,
        workspace: EntryWorkspace,
        *,
        run_id: str,
    ) -> ExperimentPrediction:
        """Execute Claude Code on `workspace` and capture predictions, tool calls, and cost."""
        prompt = self._prompt_builder(workspace)
        options = self.build_options(workspace)
        started = time.perf_counter()

        logger.info(
            "[%s] Starting %s on %s (%s) @ %s",
            workspace.entry.cve_id,
            self.method_name,
            workspace.entry.project_name,
            workspace.entry.source_dataset,
            workspace.resolved_commit[:10],
        )

        tool_calls: list[ToolCallEvent] = []
        fallback_texts: list[str] = []
        observed_model: str | None = self.config.model
        result_message: ResultMessage | None = None
        error_msg: str | None = None

        try:
            async for message in self._query_fn(prompt=prompt, options=options):
                if isinstance(message, AssistantMessage):
                    if message.model:
                        observed_model = message.model
                    for block in message.content:
                        if isinstance(block, ToolUseBlock):
                            event = ToolCallEvent.from_tool_use(
                                step_index=len(tool_calls),
                                tool_use_id=block.id,
                                tool_name=block.name,
                                tool_input=block.input,
                            )
                            tool_calls.append(event)
                            logger.info(
                                "[%s] step %d: %s",
                                workspace.entry.cve_id,
                                event.step_index + 1,
                                _summarize_tool_call(event),
                            )
                        elif isinstance(block, TextBlock) and block.text:
                            fallback_texts.append(block.text)
                elif isinstance(message, ResultMessage):
                    result_message = message
        except Exception as exc:
            error_msg = str(exc)
            logger.exception("[%s] Agent execution raised an exception", workspace.entry.cve_id)

        elapsed_ms = int((time.perf_counter() - started) * 1000)

        raw_commits, reasoning = _extract_structured_payload(
            result_message, fallback_texts
        )
        normalized_commits = _normalize_predicted_commits(workspace, raw_commits)

        is_error = error_msg is not None
        result_subtype: str | None = None
        session_id: str | None = None
        num_turns = 0
        duration_ms = elapsed_ms
        duration_api_ms = 0
        total_cost_usd: float | None = None
        usage: dict[str, Any] = {}

        if result_message is not None:
            result_subtype = result_message.subtype
            session_id = result_message.session_id
            num_turns = result_message.num_turns
            duration_ms = result_message.duration_ms or elapsed_ms
            duration_api_ms = result_message.duration_api_ms
            total_cost_usd = result_message.total_cost_usd
            usage = dict(result_message.usage or {})
            if result_message.is_error:
                is_error = True
                if not error_msg:
                    errors = result_message.errors or []
                    error_msg = (
                        "; ".join(errors)
                        if errors
                        else f"Claude Code returned error subtype: {result_message.subtype}"
                    )
        elif not is_error:
            is_error = True
            error_msg = "Claude Code stream terminated without a ResultMessage."

        prediction = ExperimentPrediction(
            run_id=run_id,
            method_name=self.method_name,
            model=observed_model,
            prompt_version=self.config.prompt_version,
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
            session_id=session_id,
            num_turns=num_turns,
            duration_ms=duration_ms,
            duration_api_ms=duration_api_ms,
            total_cost_usd=total_cost_usd,
            usage=usage,
            tool_calls=tuple(tool_calls),
        )

        hit = bool(set(prediction.predicted_commits) & set(prediction.ground_truth_inducing_commits))
        outcome_tag = "HIT" if hit else ("ERR" if prediction.status == "error" else "MISS")
        cost_str = f"${total_cost_usd:.4f}" if total_cost_usd is not None else "n/a"
        logger.info(
            "[%s] Finished (%s): predicted=%s | turns=%d tools=%d cost=%s time=%.1fs",
            workspace.entry.cve_id,
            outcome_tag,
            [c[:10] for c in prediction.predicted_commits],
            num_turns,
            len(tool_calls),
            cost_str,
            duration_ms / 1000.0,
        )
        return prediction
