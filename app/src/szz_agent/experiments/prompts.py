"""Prompt strategies, Jinja2 templates, Pydantic JSON schema, and prompt registry."""

from __future__ import annotations

from typing import Any

from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

from szz_agent.domain.models import EntryWorkspace
from szz_agent.domain.prediction import SzzStructuredOutput
from szz_agent.ports.interfaces import PromptStrategy

PROMPT_VERSION = "v1-hash-only"

# Single source of truth generated directly from the Pydantic output model.
SZZ_OUTPUT_SCHEMA: dict[str, Any] = SzzStructuredOutput.model_json_schema()

_JINJA_ENV = Environment(
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
    undefined=StrictUndefined,
)

_V1_HASH_ONLY_TEMPLATE = """\
You are investigating a Git repository to identify the bug-inducing commit(s) (BICs) responsible for introducing the defect fixed by the commit below.

{% if fixing_hashes | length == 1 -%}
Bug-fixing commit: `{{ fixing_hashes[0] }}`
{%- else -%}
Bug-fixing commits: {{ fixing_hashes | map('format_code') | join(', ') }} (checked out at `{{ resolved_commit }}`)
{%- endif %}

Instructions:
- Work strictly within the current repository directory using local Git and file-inspection tools.
- Do not modify repository files, branches, or commits.
- Choose whatever investigation strategy you consider most effective.
- Return the full 40-character SHA hash(es) of the bug-inducing commit(s) along with a concise explanation in the required JSON output."""

_JINJA_ENV.filters["format_code"] = lambda value: f"`{value}`"


class JinjaPromptStrategy:
    """PromptStrategy backed by a Jinja2 template and a Pydantic output schema."""

    def __init__(
        self,
        *,
        version: str,
        template_source: str,
        description: str = "",
        output_model: type[BaseModel] = SzzStructuredOutput,
    ) -> None:
        self._version = version
        self._description = description
        self._template = _JINJA_ENV.from_string(template_source)
        self._output_schema = output_model.model_json_schema()

    @property
    def version(self) -> str:
        return self._version

    @property
    def description(self) -> str:
        return self._description

    @property
    def output_schema(self) -> dict[str, Any]:
        return self._output_schema

    def render(self, workspace: EntryWorkspace) -> str:
        """Render the prompt template for `workspace`."""
        fixing_hashes = workspace.entry.fixing_commits or (workspace.resolved_commit,)
        return self._template.render(
            fixing_hashes=fixing_hashes,
            resolved_commit=workspace.resolved_commit,
            workspace=workspace,
        )


class PromptRegistry:
    """Registry / Factory for versioned SZZ prompt strategies."""

    def __init__(self) -> None:
        self._strategies: dict[str, PromptStrategy] = {}

    def register(self, strategy: PromptStrategy) -> None:
        self._strategies[strategy.version] = strategy

    def get(self, version: str) -> PromptStrategy:
        if version not in self._strategies:
            available = ", ".join(self._strategies)
            raise KeyError(
                f"Unknown prompt version '{version}'. Available versions: {available}"
            )
        return self._strategies[version]

    def versions(self) -> tuple[str, ...]:
        return tuple(self._strategies.keys())

    def list_strategies(self) -> tuple[PromptStrategy, ...]:
        return tuple(self._strategies.values())


def build_default_prompt_registry() -> PromptRegistry:
    """Build the default prompt registry pre-loaded with built-in prompt versions."""
    registry = PromptRegistry()
    registry.register(
        JinjaPromptStrategy(
            version=PROMPT_VERSION,
            template_source=_V1_HASH_ONLY_TEMPLATE,
            description=(
                "Minimal, non-prescriptive prompt providing only the bug-fixing "
                "commit hash(es) without CVE/CWE or ground-truth metadata."
            ),
        )
    )
    return registry


DEFAULT_PROMPT_REGISTRY = build_default_prompt_registry()


def build_szz_prompt(
    workspace: EntryWorkspace,
    *,
    version: str = PROMPT_VERSION,
) -> str:
    """Convenience facade rendering a registered prompt version for `workspace`."""
    return DEFAULT_PROMPT_REGISTRY.get(version).render(workspace)
