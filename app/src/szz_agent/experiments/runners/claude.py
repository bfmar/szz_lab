"""Claude Code runner adapter built on Anthropic's `claude-agent-sdk`."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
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
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from szz_agent.domain.models import EntryWorkspace
from szz_agent.domain.prediction import (
    ExperimentPrediction,
    SzzStructuredOutput,
    ToolCallEvent,
)
from szz_agent.domain.types import dedupe_preserve_order
from szz_agent.experiments.prompts import DEFAULT_PROMPT_REGISTRY, PROMPT_VERSION
from szz_agent.experiments.shell_parser import (
    build_tool_call_event,
    summarize_tool_call,
)
from szz_agent.git.client import GitPythonClient
from szz_agent.ports.interfaces import AgentRunner, GitClient, PromptStrategy

PermissionMode = Literal[
    "default", "acceptEdits", "plan", "bypassPermissions", "dontAsk", "auto"
]
EffortLevel = Literal["low", "medium", "high", "xhigh", "max"]

DEFAULT_ALLOWED_TOOLS: tuple[str, ...] = ("Bash", "Read", "Grep", "Glob")
DEFAULT_DISALLOWED_TOOLS: tuple[str, ...] = (
    "WebSearch",
    "WebFetch",
    "Write",
    "Edit",
    "NotebookEdit",
)

QueryFn = Callable[..., AsyncIterator[Any]]

_HEX_SHA_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")
logger = logging.getLogger(__name__)


class ClaudeRunnerConfig(BaseModel):
    """Validated configuration for running Claude Code through `claude-agent-sdk`."""

    model_config = ConfigDict(frozen=True)

    model: str | None = None
    max_turns: int = Field(default=30, ge=1)
    max_budget_usd: float = Field(default=1.0, gt=0.0)
    permission_mode: PermissionMode = "bypassPermissions"
    allowed_tools: tuple[str, ...] = DEFAULT_ALLOWED_TOOLS
    disallowed_tools: tuple[str, ...] = DEFAULT_DISALLOWED_TOOLS
    effort: EffortLevel | None = None
    prompt_version: str = PROMPT_VERSION
    method_name: str = "claude_code"
    cli_path: str | None = None
    env: dict[str, str] = Field(default_factory=dict)


@dataclass(slots=True)
class _StreamTrace:
    """Internal accumulator collected while streaming messages from the SDK."""

    tool_calls: list[ToolCallEvent]
    fallback_texts: list[str]
    observed_model: str | None
    result_message: ResultMessage | None = None
    error_message: str | None = None


def _extract_structured_payload(
    result_message: ResultMessage | None,
    fallback_texts: list[str],
) -> tuple[tuple[str, ...], str]:
    """Validate and extract `(raw_commits, reasoning)` via `SzzStructuredOutput`."""
    if result_message is not None and result_message.structured_output is not None:
        try:
            parsed = SzzStructuredOutput.model_validate(
                result_message.structured_output
            )
            return (
                dedupe_preserve_order(parsed.inducing_commits),
                parsed.reasoning.strip(),
            )
        except ValidationError:
            pass

    candidates: list[str] = []
    if result_message is not None and isinstance(result_message.result, str):
        candidates.append(result_message.result)
    candidates.extend(reversed(fallback_texts))

    for text in candidates:
        cleaned = text.strip()
        if not cleaned:
            continue
        try:
            parsed = SzzStructuredOutput.model_validate_json(cleaned)
            return (
                dedupe_preserve_order(parsed.inducing_commits),
                parsed.reasoning.strip(),
            )
        except ValidationError:
            continue

    return (), ""


def _normalize_predicted_commits(
    workspace: EntryWorkspace,
    raw_commits: tuple[str, ...],
    git_client: GitClient,
) -> tuple[str, ...]:
    """Resolve abbreviated commit SHAs against the worktree repo when possible."""
    if not raw_commits:
        return ()

    resolved: list[str] = []
    for raw in raw_commits:
        candidate = raw.strip()
        if not candidate:
            continue
        match = _HEX_SHA_RE.search(candidate)
        token = match.group(0) if match else candidate
        full_sha = git_client.resolve_commit(workspace.worktree_path, token)
        resolved.append(full_sha if full_sha is not None else token.lower())

    return dedupe_preserve_order(resolved)


class ClaudeCodeRunner(AgentRunner):
    """Adapter executing Claude Code inside an `EntryWorkspace` via `claude-agent-sdk`."""

    def __init__(
        self,
        config: ClaudeRunnerConfig | None = None,
        *,
        query_fn: QueryFn | None = None,
        prompt_strategy: PromptStrategy | None = None,
        git_client: GitClient | None = None,
    ) -> None:
        self.config = config or ClaudeRunnerConfig()
        self._query_fn: QueryFn = query_fn or query
        self._prompt_strategy: PromptStrategy = (
            prompt_strategy
            or DEFAULT_PROMPT_REGISTRY.get(self.config.prompt_version)
        )
        self._git: GitClient = git_client or GitPythonClient()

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
                "schema": self._prompt_strategy.output_schema,
            },
        )

    async def _collect_stream(
        self,
        workspace: EntryWorkspace,
        prompt: str,
        options: ClaudeAgentOptions,
    ) -> _StreamTrace:
        trace = _StreamTrace(
            tool_calls=[],
            fallback_texts=[],
            observed_model=self.config.model,
        )
        try:
            async for message in self._query_fn(prompt=prompt, options=options):
                if isinstance(message, AssistantMessage):
                    if message.model:
                        trace.observed_model = message.model
                    self._handle_assistant_message(workspace, message, trace)
                elif isinstance(message, ResultMessage):
                    trace.result_message = message
        except Exception as exc:
            trace.error_message = str(exc)
            logger.exception(
                "[%s] Agent execution raised an exception", workspace.entry.cve_id
            )
        return trace

    def _handle_assistant_message(
        self,
        workspace: EntryWorkspace,
        message: AssistantMessage,
        trace: _StreamTrace,
    ) -> None:
        for block in message.content:
            if isinstance(block, ToolUseBlock):
                event = build_tool_call_event(
                    step_index=len(trace.tool_calls),
                    tool_use_id=block.id,
                    tool_name=block.name,
                    tool_input=block.input,
                )
                trace.tool_calls.append(event)
                logger.info(
                    "[%s] step %d: %s",
                    workspace.entry.cve_id,
                    event.step_index + 1,
                    summarize_tool_call(event),
                )
            elif isinstance(block, TextBlock) and block.text:
                trace.fallback_texts.append(block.text)

    def _build_prediction(
        self,
        *,
        workspace: EntryWorkspace,
        run_id: str,
        trace: _StreamTrace,
        elapsed_ms: int,
    ) -> ExperimentPrediction:
        raw_commits, reasoning = _extract_structured_payload(
            trace.result_message, trace.fallback_texts
        )
        normalized_commits = _normalize_predicted_commits(
            workspace, raw_commits, self._git
        )

        error_msg = trace.error_message
        is_error = error_msg is not None
        result_msg = trace.result_message

        result_subtype: str | None = None
        session_id: str | None = None
        num_turns = 0
        duration_ms = elapsed_ms
        duration_api_ms = 0
        total_cost_usd: float | None = None
        usage: dict[str, Any] = {}

        if result_msg is not None:
            result_subtype = result_msg.subtype
            session_id = result_msg.session_id
            num_turns = result_msg.num_turns
            duration_ms = result_msg.duration_ms or elapsed_ms
            duration_api_ms = result_msg.duration_api_ms
            total_cost_usd = result_msg.total_cost_usd
            usage = dict(result_msg.usage or {})
            if result_msg.is_error:
                is_error = True
                if not error_msg:
                    errors = result_msg.errors or []
                    error_msg = (
                        "; ".join(errors)
                        if errors
                        else f"Claude Code returned error subtype: {result_msg.subtype}"
                    )
        elif not is_error:
            is_error = True
            error_msg = "Claude Code stream terminated without a ResultMessage."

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
            session_id=session_id,
            num_turns=num_turns,
            duration_ms=duration_ms,
            duration_api_ms=duration_api_ms,
            total_cost_usd=total_cost_usd,
            usage=usage,
            tool_calls=tuple(trace.tool_calls),
        )

    async def run(
        self,
        workspace: EntryWorkspace,
        *,
        run_id: str,
    ) -> ExperimentPrediction:
        """Execute Claude Code on `workspace` and capture predictions, tool calls, and cost."""
        prompt = self._prompt_strategy.render(workspace)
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

        trace = await self._collect_stream(workspace, prompt, options)
        elapsed_ms = int((time.perf_counter() - started) * 1000)
        prediction = self._build_prediction(
            workspace=workspace,
            run_id=run_id,
            trace=trace,
            elapsed_ms=elapsed_ms,
        )

        cost_str = (
            f"${prediction.total_cost_usd:.4f}"
            if prediction.total_cost_usd is not None
            else "n/a"
        )
        logger.info(
            "[%s] Finished (%s): predicted=%s | turns=%d tools=%d cost=%s time=%.1fs",
            workspace.entry.cve_id,
            prediction.outcome_label,
            [c[:10] for c in prediction.predicted_commits],
            prediction.num_turns,
            len(prediction.tool_calls),
            cost_str,
            prediction.duration_ms / 1000.0,
        )
        return prediction
