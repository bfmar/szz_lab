"""Typed models for SZZ agent experiment execution, tool trajectories, and predictions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
from typing import Any, Literal, Self

from datasets.base import dedupe_preserve_order


PredictionStatus = Literal["success", "error"]

_GIT_OPTIONS_WITH_ARG = {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}


def extract_git_subcommands(command: str) -> tuple[str, ...]:
    """Extract Git subcommands (e.g., `log`, `show`, `blame`, `diff`) from a shell command."""
    if not command or "git" not in command:
        return ()

    # Split compound shell expressions (`&&`, `||`, `;`, `|`, newlines) before tokenizing.
    segments = re.split(r"(?:&&|\|\||[;|\n])", command)
    subcommands: list[str] = []

    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        try:
            tokens = shlex.split(segment)
        except ValueError:
            tokens = segment.split()
        if not tokens:
            continue

        idx = 0
        while idx < len(tokens):
            token = tokens[idx]
            if token == "git" or token.endswith("/git"):
                j = idx + 1
                while j < len(tokens):
                    arg = tokens[j]
                    if arg in _GIT_OPTIONS_WITH_ARG:
                        j += 2
                        continue
                    if arg.startswith("-"):
                        j += 1
                        continue
                    subcommands.append(arg.lower())
                    break
                idx = j + 1
            else:
                idx += 1

    return tuple(subcommands)


@dataclass(frozen=True, slots=True)
class ToolCallEvent:
    """Single tool invocation captured from an agent run."""

    step_index: int
    tool_use_id: str
    tool_name: str
    tool_input: dict[str, Any] = field(default_factory=dict)
    git_subcommands: tuple[str, ...] = ()

    @classmethod
    def from_tool_use(
        cls,
        *,
        step_index: int,
        tool_use_id: str,
        tool_name: str,
        tool_input: Mapping[str, Any] | None,
    ) -> Self:
        input_dict = dict(tool_input) if isinstance(tool_input, Mapping) else {}
        git_subs: tuple[str, ...] = ()
        if tool_name.lower() == "bash":
            raw_cmd = input_dict.get("command", "")
            if isinstance(raw_cmd, str):
                git_subs = extract_git_subcommands(raw_cmd)
        return cls(
            step_index=step_index,
            tool_use_id=tool_use_id,
            tool_name=tool_name,
            tool_input=input_dict,
            git_subcommands=git_subs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "tool_use_id": self.tool_use_id,
            "tool_name": self.tool_name,
            "tool_input": self.tool_input,
            "git_subcommands": list(self.git_subcommands),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            step_index=int(data["step_index"]),
            tool_use_id=str(data.get("tool_use_id", "")),
            tool_name=str(data["tool_name"]),
            tool_input=dict(data.get("tool_input") or {}),
            git_subcommands=tuple(str(s) for s in (data.get("git_subcommands") or ())),
        )


@dataclass(frozen=True, slots=True)
class ExperimentPrediction:
    """Complete record of one agent execution against one dataset entry."""

    run_id: str
    method_name: str
    model: str | None
    prompt_version: str
    source_dataset: str
    cve_id: str
    project_name: str
    repository_url: str
    cwes: tuple[str, ...]
    fixing_commits: tuple[str, ...]
    resolved_commit: str
    ground_truth_inducing_commits: tuple[str, ...]
    predicted_commits: tuple[str, ...] = ()
    predicted_commits_raw: tuple[str, ...] = ()
    reasoning: str = ""
    status: PredictionStatus = "success"
    result_subtype: str | None = None
    error: str | None = None
    session_id: str | None = None
    num_turns: int = 0
    duration_ms: int = 0
    duration_api_ms: int = 0
    total_cost_usd: float | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    tool_calls: tuple[ToolCallEvent, ...] = ()
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "method_name": self.method_name,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "source_dataset": self.source_dataset,
            "cve_id": self.cve_id,
            "project_name": self.project_name,
            "repository_url": self.repository_url,
            "cwes": list(self.cwes),
            "fixing_commits": list(self.fixing_commits),
            "resolved_commit": self.resolved_commit,
            "ground_truth_inducing_commits": list(self.ground_truth_inducing_commits),
            "predicted_commits": list(self.predicted_commits),
            "predicted_commits_raw": list(self.predicted_commits_raw),
            "reasoning": self.reasoning,
            "status": self.status,
            "result_subtype": self.result_subtype,
            "error": self.error,
            "session_id": self.session_id,
            "num_turns": self.num_turns,
            "duration_ms": self.duration_ms,
            "duration_api_ms": self.duration_api_ms,
            "total_cost_usd": self.total_cost_usd,
            "usage": self.usage,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "created_at_utc": self.created_at_utc,
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls(
            run_id=str(data["run_id"]),
            method_name=str(data["method_name"]),
            model=data.get("model"),
            prompt_version=str(data.get("prompt_version", "")),
            source_dataset=str(data["source_dataset"]),
            cve_id=str(data["cve_id"]),
            project_name=str(data["project_name"]),
            repository_url=str(data.get("repository_url", "")),
            cwes=dedupe_preserve_order(str(x) for x in (data.get("cwes") or ())),
            fixing_commits=dedupe_preserve_order(
                str(x) for x in (data.get("fixing_commits") or ())
            ),
            resolved_commit=str(data.get("resolved_commit", "")),
            ground_truth_inducing_commits=dedupe_preserve_order(
                str(x) for x in (data.get("ground_truth_inducing_commits") or ())
            ),
            predicted_commits=dedupe_preserve_order(
                str(x) for x in (data.get("predicted_commits") or ())
            ),
            predicted_commits_raw=dedupe_preserve_order(
                str(x) for x in (data.get("predicted_commits_raw") or ())
            ),
            reasoning=str(data.get("reasoning", "")),
            status="success" if data.get("status") == "success" else "error",
            result_subtype=data.get("result_subtype"),
            error=data.get("error"),
            session_id=data.get("session_id"),
            num_turns=int(data.get("num_turns", 0)),
            duration_ms=int(data.get("duration_ms", 0)),
            duration_api_ms=int(data.get("duration_api_ms", 0)),
            total_cost_usd=(
                float(data["total_cost_usd"])
                if data.get("total_cost_usd") is not None
                else None
            ),
            usage=dict(data.get("usage") or {}),
            tool_calls=tuple(
                ToolCallEvent.from_dict(tc) for tc in (data.get("tool_calls") or ())
            ),
            created_at_utc=str(data.get("created_at_utc", "")),
        )

    @classmethod
    def load_json(cls, path: Path) -> Self:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
