"""Domain models for SZZ agent structured outputs, tool trajectories, and experiment runs."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

from szz_agent.domain.models import PipelineFailure
from szz_agent.domain.types import DeduplicatedStrTuple

PredictionStatus = Literal["success", "error"]


class SzzStructuredOutput(BaseModel):
    """Schema enforced on SZZ agents' structured JSON responses.

    Using Pydantic as the single source of truth lets us both generate the JSON
    Schema (`SzzStructuredOutput.model_json_schema()`) and validate/parse raw
    structured or text-fallback outputs uniformly.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    inducing_commits: list[str] = Field(
        default_factory=list,
        description=(
            "Full 40-character Git commit SHA(s) that introduced the bug or "
            "vulnerability fixed by the given fixing commit(s)."
        ),
    )
    reasoning: str = Field(
        default="",
        description=(
            "Concise explanation of the evidence and steps used to identify "
            "the inducing commit(s)."
        ),
    )


class ToolCallEvent(BaseModel):
    """Single tool invocation captured from an agent trajectory."""

    model_config = ConfigDict(frozen=True)

    step_index: int
    tool_use_id: str = ""
    tool_name: str
    tool_input: dict[str, Any] = Field(default_factory=dict)
    git_subcommands: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls.model_validate(data)


class ExperimentPrediction(BaseModel):
    """Complete record of one agent execution against one dataset entry."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    method_name: str
    model: str | None = None
    prompt_version: str = ""
    source_dataset: str
    cve_id: str
    project_name: str
    repository_url: str = ""
    cwes: DeduplicatedStrTuple = ()
    fixing_commits: DeduplicatedStrTuple = ()
    resolved_commit: str = ""
    ground_truth_inducing_commits: DeduplicatedStrTuple = ()
    predicted_commits: DeduplicatedStrTuple = ()
    predicted_commits_raw: DeduplicatedStrTuple = ()
    reasoning: str = ""
    status: PredictionStatus = "success"
    result_subtype: str | None = None
    error: str | None = None
    session_id: str | None = None
    num_turns: int = 0
    duration_ms: int = 0
    duration_api_ms: int = 0
    total_cost_usd: float | None = None
    usage: dict[str, Any] = Field(default_factory=dict)
    tool_calls: tuple[ToolCallEvent, ...] = ()
    created_at_utc: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    @property
    def is_hit(self) -> bool:
        """Return True if at least one predicted commit matches ground truth."""
        return bool(
            set(self.predicted_commits) & set(self.ground_truth_inducing_commits)
        )

    @property
    def outcome_label(self) -> Literal["HIT", "ERR", "MISS"]:
        """Concise classification tag for logging and CLI summaries."""
        if self.is_hit:
            return "HIT"
        return "ERR" if self.status == "error" else "MISS"

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Self:
        return cls.model_validate(data)

    @classmethod
    def load_json(cls, path: Path) -> Self:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))


class ExperimentRunSummary(BaseModel):
    """Aggregated outcome of running an experiment over a batch of dataset entries."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    run_id: str
    method_name: str
    results_dir: Path
    predictions: list[ExperimentPrediction] = Field(default_factory=list)
    skipped_existing: list[ExperimentPrediction] = Field(default_factory=list)
    preparation_failures: list[PipelineFailure] = Field(default_factory=list)

    @property
    def all_predictions(self) -> list[ExperimentPrediction]:
        return [*self.skipped_existing, *self.predictions]

    @property
    def succeeded(self) -> int:
        return sum(1 for p in self.all_predictions if p.status == "success")

    @property
    def errored(self) -> int:
        return sum(1 for p in self.all_predictions if p.status == "error")

    @property
    def total_cost_usd(self) -> float:
        return sum(
            p.total_cost_usd
            for p in self.all_predictions
            if p.total_cost_usd is not None
        )

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "method_name": self.method_name,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "total_predictions": len(self.all_predictions),
            "executed_now": len(self.predictions),
            "resumed_from_disk": len(self.skipped_existing),
            "succeeded": self.succeeded,
            "errored": self.errored,
            "preparation_failures": [
                failure.to_summary_dict() for failure in self.preparation_failures
            ],
            "total_cost_usd": round(self.total_cost_usd, 6),
        }
