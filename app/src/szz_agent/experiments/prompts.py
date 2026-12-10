"""Prompt strategies, Jinja2 templates, Pydantic JSON schema, and prompt registry."""

from __future__ import annotations

from typing import Any

from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel

from szz_agent.domain.models import EntryWorkspace
from szz_agent.domain.prediction import SzzStructuredOutput
from szz_agent.ports.interfaces import PromptStrategy

PROMPT_VERSION = "v1-hash-only"
PROMPT_V2_BOUNDARY = "v2-boundary-verified"
PROMPT_V3_BLAME_FIRST = "v3-blame-first"
PROMPT_V3_HISTORY_FIRST = "v3-history-first"

# Single source of truth generated directly from the Pydantic output model.
SZZ_OUTPUT_SCHEMA: dict[str, Any] = SzzStructuredOutput.model_json_schema()

_JINJA_ENV = Environment(
    autoescape=False,
    trim_blocks=True,
    lstrip_blocks=True,
    undefined=StrictUndefined,
)

_FIX_HEADER = """\
You are investigating a Git repository to identify the bug-inducing commit(s) (BICs) responsible for introducing the defect fixed by the commit below.

{% if fixing_hashes | length == 1 -%}
Bug-fixing commit: `{{ fixing_hashes[0] }}`
{%- else -%}
Bug-fixing commits: {{ fixing_hashes | map('format_code') | join(', ') }} (checked out at `{{ resolved_commit }}`)
{%- endif %}"""

_V1_HASH_ONLY_TEMPLATE = (
    _FIX_HEADER
    + """

Instructions:
- Work strictly within the current repository directory using local Git and file-inspection tools.
- Do not modify repository files, branches, or commits.
- Choose whatever investigation strategy you consider most effective.
- Return the full 40-character SHA hash(es) of the bug-inducing commit(s) along with a concise explanation in the required JSON output."""
)

_V2_BOUNDARY_VERIFIED_TEMPLATE = (
    _FIX_HEADER
    + """

Instructions:
- Work strictly within the current repository directory using local Git and file-inspection tools. Do not modify repository files, branches, or commits.
- Inspect the fixing commit(s) carefully to understand the exact defective logic being repaired (not just test additions or surrounding context).
- Look past cosmetic or structural edits: if a candidate commit only refactored, reformatted, renamed, or moved already-vulnerable code, keep tracing earlier in history (e.g., with `git blame -w -C -C` or `git log --follow -L`).
- Verify the exact introduction boundary (`C~1 -> C`): before selecting a candidate commit `C`, inspect `git show C` and confirm that the vulnerable behavior was absent in `C~1` and introduced in `C`. Do not default to the file-creation commit unless the vulnerable logic was genuinely introduced there.
- Return only the minimal set of root-cause inducing commit(s) (typically a single commit, unless distinct parts of the vulnerability were genuinely introduced by separate commits).
- Before outputting any commit hash, run `git rev-parse <sha>` and copy the exact 40-character SHA from stdout. Never guess or manually extend an abbreviated hash.
- Return the full 40-character SHA hash(es) along with a concise explanation of your boundary verification in the required JSON output."""
)

_V3_BLAME_FIRST_TEMPLATE = (
    _FIX_HEADER
    + """

Instructions:
- Work strictly within the current repository directory using local Git and file-inspection tools. Do not modify repository files, branches, or commits.
- Search strategy (code-tracing first):
  1. Inspect the fixing commit diff with `git show <fix>` to pinpoint the exact vulnerable lines or constructs.
  2. Immediately trace those lines backward with `git blame -w -C -C <fix>~1 -- <file>` (line-level attribution) before running broad repository history queries.
  3. If a blamed commit only refactored, moved, or reformatted already-vulnerable code, recursively re-run `git blame -w -C -C <candidate>~1 -- <file>` until you reach the commit that originally introduced the defective logic.
- Verify the exact introduction boundary (`C~1 -> C`) with `git show C`: confirm the vulnerable behavior was absent in `C~1` and introduced in `C` (do not default to file creation unless the defect began there).
- Return only the minimal set of root-cause inducing commit(s) (typically 1).
- Before outputting any commit hash, run `git rev-parse <sha>` and copy the exact 40-character SHA from stdout. Never guess or manually extend an abbreviated hash.
- Return the full 40-character SHA hash(es) along with a concise explanation in the required JSON output."""
)

_V3_HISTORY_FIRST_TEMPLATE = (
    _FIX_HEADER
    + """

Instructions:
- Work strictly within the current repository directory using local Git and file-inspection tools. Do not modify repository files, branches, or commits.
- Search strategy (history first):
  1. Inspect the fixing commit diff with `git show <fix>` to understand the vulnerable symbol, method, or behavior being fixed.
  2. Immediately inspect the commit history of the affected file(s) and symbols using `git log --follow --oneline <fix>~1 -- <file>` and pickaxe/evolution queries (`git log -S`, `git log -G`, or `git log -L`) to locate candidate commits before falling back to `git blame`.
  3. Skip commits that only refactored, moved, or reformatted already-vulnerable code, and trace back to the commit where the defective logic first appeared.
- Verify the exact introduction boundary (`C~1 -> C`) with `git show C`: confirm the vulnerable behavior was absent in `C~1` and introduced in `C` (do not default to file creation unless the defect began there).
- Return only the minimal set of root-cause inducing commit(s) (typically 1).
- Before outputting any commit hash, run `git rev-parse <sha>` and copy the exact 40-character SHA from stdout. Never guess or manually extend an abbreviated hash.
- Return the full 40-character SHA hash(es) along with a concise explanation in the required JSON output."""
)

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
    registry.register(
        JinjaPromptStrategy(
            version=PROMPT_V2_BOUNDARY,
            template_source=_V2_BOUNDARY_VERIFIED_TEMPLATE,
            description=(
                "Methodological guardrails: trace past refactorings, verify the "
                "C~1 -> C introduction boundary, return minimal BIC set, and "
                "resolve 40-char SHAs via git rev-parse."
            ),
        )
    )
    registry.register(
        JinjaPromptStrategy(
            version=PROMPT_V3_BLAME_FIRST,
            template_source=_V3_BLAME_FIRST_TEMPLATE,
            description=(
                "Controlled RQ2 ablation: code-tracing-first (git blame -w -C -C) "
                "paired with v2 boundary and SHA verification guardrails."
            ),
        )
    )
    registry.register(
        JinjaPromptStrategy(
            version=PROMPT_V3_HISTORY_FIRST,
            template_source=_V3_HISTORY_FIRST_TEMPLATE,
            description=(
                "Controlled RQ2 ablation: history-first (git log --follow / -S / -L) "
                "paired with v2 boundary and SHA verification guardrails."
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
