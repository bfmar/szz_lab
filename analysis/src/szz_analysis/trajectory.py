"""RQ2 search-strategy classification and tool/Git command trajectory analysis."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict

from szz_analysis.models import ToolCallRecord

SearchStrategy = Literal[
    "history_first",
    "code_tracing_first",
    "file_search_first",
    "other",
    "no_tools",
]

HISTORY_SUBCOMMANDS = frozenset({"log", "rev-list", "shortlog", "whatchanged"})
BLAME_SUBCOMMANDS = frozenset({"blame", "annotate"})
CODE_TRACING_SUBCOMMANDS = frozenset({"blame", "annotate", "diff", "show"})
FILE_SEARCH_TOOLS = frozenset(
    {
        "Read",
        "Grep",
        "Glob",
        "view_file",
        "read_file",
        "grep_search",
        "find_by_name",
        "list_dir",
    }
)
SHELL_TOOLS = frozenset({"Bash", "run_command", "shell", "execute_command"})
READ_TOOLS = frozenset({"Read", "view_file", "read_file"})
GREP_TOOLS = frozenset({"Grep", "grep_search"})
GLOB_TOOLS = frozenset({"Glob", "find_by_name", "list_dir"})


class CommandTaxonomy(BaseModel):
    """Configurable taxonomy mapping Git subcommands and tools to SZZ search strategies."""

    model_config = ConfigDict(frozen=True)

    history_subcommands: frozenset[str] = HISTORY_SUBCOMMANDS
    blame_subcommands: frozenset[str] = BLAME_SUBCOMMANDS
    code_tracing_subcommands: frozenset[str] = CODE_TRACING_SUBCOMMANDS
    file_search_tools: frozenset[str] = FILE_SEARCH_TOOLS
    initial_inspection_subcommand: str = "show"


_FILE_PATH_KEYS = ("Path", "file_path", "AbsolutePath", "path")


def _is_git_metadata_read(tc: ToolCallRecord) -> bool:
    """Return True if a read tool call only inspects the `.git` worktree pointer/metadata."""
    if tc.tool_name not in READ_TOOLS:
        return False
    for key in _FILE_PATH_KEYS:
        raw = tc.tool_input.get(key)
        if isinstance(raw, str) and raw.strip():
            normalized = raw.strip().replace("\\", "/").rstrip("/")
            if normalized == ".git" or normalized.endswith("/.git") or "/.git/" in normalized:
                return True
    return False


def _normalize_tool_calls(
    tool_calls: Iterable[ToolCallRecord | Mapping[str, Any]],
) -> list[ToolCallRecord]:
    return [
        tc if isinstance(tc, ToolCallRecord) else ToolCallRecord.model_validate(tc)
        for tc in tool_calls
    ]


def _iter_git_subcommands(calls: Iterable[ToolCallRecord]) -> list[str]:
    return [sub for tc in calls for sub in tc.git_subcommands]


class SearchStrategyClassifier:
    """Configurable Strategy classifier for RQ2 agent investigation trajectories.

    Following *Rethinking SZZ Search Strategies*:
    - `history_first`: inspects commit history (`git log`/`rev-list`) before `git blame`
      (after optionally viewing the fixing commit itself with `git show`).
    - `code_tracing_first`: invokes `git blame`/`annotate` (or `git diff` tracing) before
      reviewing commit history.
    - `file_search_first`: begins with repository file inspection (`Read`/`Grep`/`Glob`)
      without preceding Git history or blame commands.
    """

    def __init__(self, taxonomy: CommandTaxonomy | None = None) -> None:
        self.taxonomy = taxonomy or CommandTaxonomy()

    def classify_initial(
        self, tool_calls: Iterable[ToolCallRecord | Mapping[str, Any]]
    ) -> SearchStrategy:
        calls = _normalize_tool_calls(tool_calls)
        if not calls:
            return "no_tools"

        seen_initial_show = False
        tax = self.taxonomy

        for tc in calls:
            for sub in tc.git_subcommands:
                if sub in tax.history_subcommands:
                    return "history_first"
                if sub in tax.blame_subcommands:
                    return "code_tracing_first"
                if sub == tax.initial_inspection_subcommand and not seen_initial_show:
                    # Inspecting the fixing commit itself is expected across strategies;
                    # classify based on what the agent chooses next.
                    seen_initial_show = True
                    continue
                if sub in tax.code_tracing_subcommands:
                    return "code_tracing_first"

            if not tc.git_subcommands and tc.tool_name in tax.file_search_tools:
                if _is_git_metadata_read(tc):
                    continue
                return "file_search_first"

        return "code_tracing_first" if seen_initial_show else "other"

    def used_history_before_blame(
        self, tool_calls: Iterable[ToolCallRecord | Mapping[str, Any]]
    ) -> bool:
        """Return True if commit history (`git log`/`rev-list`) appeared before any `git blame`."""
        tax = self.taxonomy
        for sub in _iter_git_subcommands(_normalize_tool_calls(tool_calls)):
            if sub in tax.history_subcommands:
                return True
            if sub in tax.blame_subcommands:
                return False
        return False


DEFAULT_STRATEGY_CLASSIFIER = SearchStrategyClassifier()


def classify_initial_strategy(
    tool_calls: Iterable[ToolCallRecord | Mapping[str, Any]],
    *,
    classifier: SearchStrategyClassifier = DEFAULT_STRATEGY_CLASSIFIER,
) -> SearchStrategy:
    """Classify the agent's initial SZZ investigation strategy from its tool trajectory."""
    return classifier.classify_initial(tool_calls)


def used_history_before_blame(
    tool_calls: Iterable[ToolCallRecord | Mapping[str, Any]],
    *,
    classifier: SearchStrategyClassifier = DEFAULT_STRATEGY_CLASSIFIER,
) -> bool:
    """Return True if commit history (`git log`/`rev-list`) appeared before any `git blame`."""
    return classifier.used_history_before_blame(tool_calls)


def build_trajectory_dataframe(
    records: Iterable[Mapping[str, Any]],
    *,
    classifier: SearchStrategyClassifier = DEFAULT_STRATEGY_CLASSIFIER,
) -> pd.DataFrame:
    """Build a per-entry RQ2 trajectory summary table."""
    rows: list[dict[str, Any]] = []
    for rec in records:
        calls = _normalize_tool_calls(rec.get("tool_calls") or ())
        git_subs = _iter_git_subcommands(calls)
        sub_counts = Counter(git_subs)
        tool_counts = Counter(tc.tool_name for tc in calls)
        source_read_calls = sum(
            1
            for tc in calls
            if tc.tool_name in READ_TOOLS and not _is_git_metadata_read(tc)
        )
        rows.append(
            {
                "source_dataset": rec.get("source_dataset"),
                "cve_id": rec.get("cve_id"),
                "initial_strategy": classifier.classify_initial(calls),
                "history_before_blame": classifier.used_history_before_blame(calls),
                "used_git_log": sub_counts["log"] + sub_counts["rev-list"] > 0,
                "used_git_blame": sub_counts["blame"] + sub_counts["annotate"] > 0,
                "git_log_calls": sub_counts["log"] + sub_counts["rev-list"],
                "git_show_calls": sub_counts["show"],
                "git_blame_calls": sub_counts["blame"] + sub_counts["annotate"],
                "git_diff_calls": sub_counts["diff"],
                "total_git_commands": len(git_subs),
                "total_tool_calls": len(calls),
                "bash_calls": sum(tool_counts[t] for t in SHELL_TOOLS),
                "read_calls": source_read_calls,
                "grep_calls": sum(tool_counts[t] for t in GREP_TOOLS),
                "glob_calls": sum(tool_counts[t] for t in GLOB_TOOLS),
            }
        )
    return pd.DataFrame(rows)


def count_git_subcommands(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate frequency of every Git subcommand across all experiment runs."""
    counter: Counter[str] = Counter()
    for rec in records:
        calls = _normalize_tool_calls(rec.get("tool_calls") or ())
        counter.update(_iter_git_subcommands(calls))
    if not counter:
        return pd.DataFrame(columns=["git_subcommand", "count"])
    return pd.DataFrame(counter.most_common(), columns=["git_subcommand", "count"])
