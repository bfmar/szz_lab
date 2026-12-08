"""Runner Registry / Factory for instantiating SZZ agent backends by name."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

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
    prompt_version: str | None = None,
    **extra: Any,
) -> AgentRunner:
    cfg_kwargs: dict[str, Any] = {
        "model": model,
        "max_turns": max_turns,
        "max_budget_usd": max_budget_usd,
    }
    if prompt_version is not None:
        cfg_kwargs["prompt_version"] = prompt_version
    return ClaudeCodeRunner(ClaudeRunnerConfig(**cfg_kwargs), **extra)


def build_default_runner_registry() -> RunnerRegistry:
    registry = RunnerRegistry()
    registry.register("claude_code", _create_claude_runner)
    return registry


DEFAULT_RUNNER_REGISTRY = build_default_runner_registry()
