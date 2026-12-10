"""Runner Registry / Factory for instantiating SZZ agent backends by name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from szz_agent.experiments.runners.antigravity import (
    AntigravityRunner,
    AntigravityRunnerConfig,
)
from szz_agent.experiments.runners.claude import ClaudeCodeRunner, ClaudeRunnerConfig
from szz_agent.ports.interfaces import AgentRunner

RunnerFactory = Callable[..., AgentRunner]


class RunnerRegistry:
    """Registry / Factory allowing pluggable SZZ agent implementations."""

    def __init__(self) -> None:
        self._factories: dict[str, RunnerFactory] = {}

    def register(self, name: str, factory: RunnerFactory) -> None:
        self._factories[name] = factory

    def names(self) -> tuple[str, ...]:
        return tuple(self._factories.keys())

    def create(self, name: str, **kwargs: Any) -> AgentRunner:
        if name not in self._factories:
            available = ", ".join(self._factories)
            raise KeyError(
                f"Unknown runner '{name}'. Available runners: {available}"
            )
        return self._factories[name](**kwargs)


def _create_claude_runner(
    *,
    model: str | None = None,
    max_turns: int = 30,
    max_budget_usd: float = 1.0,
    effort: str | None = None,
    prompt_version: str | None = None,
    timeout_seconds: int | None = None,
    **extra: Any,
) -> AgentRunner:
    # `timeout_seconds` is ignored by Claude Code SDK (bounded by max_turns / max_budget_usd).
    del timeout_seconds
    cfg_kwargs: dict[str, Any] = {
        "model": model,
        "max_turns": max_turns,
        "max_budget_usd": max_budget_usd,
    }
    if effort is not None and effort != "none":
        cfg_kwargs["effort"] = effort
    if prompt_version is not None:
        cfg_kwargs["prompt_version"] = prompt_version
    return ClaudeCodeRunner(ClaudeRunnerConfig(**cfg_kwargs), **extra)


def _create_antigravity_runner(
    *,
    model: str | None = None,
    max_turns: int = 30,
    max_budget_usd: float = 1.0,
    effort: str | None = None,
    prompt_version: str | None = None,
    timeout_seconds: int | None = 600,
    **extra: Any,
) -> AgentRunner:
    # `max_turns` and `max_budget_usd` are Claude-specific CLI parameters; `agy` bounds runs via `timeout_seconds`.
    del max_turns, max_budget_usd
    cfg_kwargs: dict[str, Any] = {
        "model": model,
        "timeout_seconds": timeout_seconds,
    }
    if effort is not None:
        cfg_kwargs["effort"] = effort
    if prompt_version is not None:
        cfg_kwargs["prompt_version"] = prompt_version
    return AntigravityRunner(AntigravityRunnerConfig(**cfg_kwargs), **extra)


def build_default_runner_registry() -> RunnerRegistry:
    registry = RunnerRegistry()
    registry.register("claude_code", _create_claude_runner)
    registry.register("antigravity", _create_antigravity_runner)
    return registry


DEFAULT_RUNNER_REGISTRY = build_default_runner_registry()
