"""Typed Pydantic models for SZZ evaluation records, per-entry scores, and aggregates."""

from __future__ import annotations

from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _normalize_sha_tuple(value: Any) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(str(c).strip() for c in value if str(c).strip())


class ToolCallRecord(BaseModel):
    """Normalized representation of a single agent tool call inside a prediction log."""

    model_config = ConfigDict(frozen=True, extra="allow")

    tool_name: str = ""
    tool_input: dict[str, Any] = Field(default_factory=dict)
    git_subcommands: tuple[str, ...] = ()

    @field_validator("tool_input", mode="before")
    @classmethod
    def _coerce_tool_input(cls, value: Any) -> dict[str, Any]:
        return dict(value) if isinstance(value, dict) else {}

    @field_validator("git_subcommands", mode="before")
    @classmethod
    def _coerce_subcommands(cls, value: Any) -> tuple[str, ...]:
        if not value:
            return ()
        return tuple(str(sub).strip().lower() for sub in value if str(sub).strip())


class PredictionRecord(BaseModel):
    """Validated prediction record loaded from an experiment JSON file."""

    model_config = ConfigDict(frozen=True, extra="allow")

    run_id: str | None = None
    method_name: str | None = None
    model: str | None = None
    source_dataset: str = ""
    cve_id: str = ""
    project_name: str = ""
    cwes: tuple[str, ...] = ()
    status: str = "error"
    predicted_commits: tuple[str, ...] = ()
    ground_truth_inducing_commits: tuple[str, ...] = ()
    reasoning: str = ""
    error: str | None = None
    num_turns: int = 0
    duration_ms: int = 0
    total_cost_usd: float | None = None
    tool_calls: tuple[ToolCallRecord, ...] = ()

    @field_validator("predicted_commits", "ground_truth_inducing_commits", mode="before")
    @classmethod
    def _coerce_commits(cls, value: Any) -> tuple[str, ...]:
        return _normalize_sha_tuple(value)

    @field_validator("cwes", mode="before")
    @classmethod
    def _coerce_cwes(cls, value: Any) -> tuple[str, ...]:
        return _normalize_sha_tuple(value)

    @field_validator("tool_calls", mode="before")
    @classmethod
    def _coerce_tool_calls(cls, value: Any) -> Any:
        return value or ()

    @property
    def predicted_set(self) -> frozenset[str]:
        return frozenset(c.lower() for c in self.predicted_commits)

    @property
    def ground_truth_set(self) -> frozenset[str]:
        return frozenset(c.lower() for c in self.ground_truth_inducing_commits)


class EntryScore(BaseModel):
    """Per-entry classification metrics comparing predicted vs. ground-truth inducing commits."""

    model_config = ConfigDict(frozen=True)

    cve_id: str
    source_dataset: str
    project_name: str
    status: str
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None
    exact_match: bool
    any_match: bool
    has_ground_truth: bool
    num_predicted: int
    num_ground_truth: int
    num_turns: int
    num_tool_calls: int
    duration_ms: int
    total_cost_usd: float | None


class AggregateMetrics(BaseModel):
    """Aggregated RQ1 accuracy, latency, and cost metrics across a set of scored entries."""

    model_config = ConfigDict(frozen=True)

    entries: int = 0
    with_ground_truth: int = 0
    micro_precision: float = 0.0
    micro_recall: float = 0.0
    micro_f1: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    exact_match_rate: float = 0.0
    any_match_rate: float = 0.0
    total_cost_usd: float = 0.0
    mean_cost_usd: float = 0.0
    mean_duration_s: float = 0.0
    mean_turns: float = 0.0

    @classmethod
    def empty(cls) -> Self:
        return cls()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump()
