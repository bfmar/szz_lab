"""Shared output parsing, SHA normalization, and logging helpers for SZZ runners."""

from __future__ import annotations

from collections.abc import Sequence
import logging
import re
from typing import Any

from pydantic import ValidationError

from szz_agent.domain.models import EntryWorkspace
from szz_agent.domain.prediction import ExperimentPrediction, SzzStructuredOutput
from szz_agent.domain.types import dedupe_preserve_order
from szz_agent.ports.interfaces import GitClient

_HEX_SHA_RE = re.compile(r"\b[0-9a-fA-F]{7,40}\b")
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_json_fences(text: str) -> str:
    cleaned = text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    return match.group(1).strip() if match else cleaned


def extract_structured_payload(
    structured_output: Any,
    fallback_texts: Sequence[str],
) -> tuple[tuple[str, ...], str]:
    """Validate and extract `(raw_commits, reasoning)` via `SzzStructuredOutput`."""
    if structured_output is not None:
        try:
            parsed = SzzStructuredOutput.model_validate(structured_output)
            return (
                dedupe_preserve_order(parsed.inducing_commits),
                parsed.reasoning.strip(),
            )
        except ValidationError:
            pass

    for text in fallback_texts:
        cleaned = _strip_json_fences(text)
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


def normalize_predicted_commits(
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


def log_prediction_outcome(
    logger: logging.Logger,
    workspace: EntryWorkspace,
    prediction: ExperimentPrediction,
) -> None:
    """Emit a uniform single-line summary log when an agent finishes an entry."""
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
