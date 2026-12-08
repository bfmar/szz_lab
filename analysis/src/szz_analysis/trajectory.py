"""RQ2 search-strategy classification and tool/Git command trajectory analysis."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Literal

import pandas as pd


SearchStrategy = Literal[
    "history_first",
    "code_tracing_first",
    "file_search_first",
    "other",
    "no_tools",
]

HISTORY_SUBCOMMANDS = frozenset({"log", "rev-list", "shortlog", "whatchanged"})
CODE_TRACING_SUBCOMMANDS = frozenset({"blame", "annotate", "diff", "show"})
FILE_SEARCH_TOOLS = frozenset({"Read", "Grep", "Glob"})


def _iter_git_subcommands(tool_calls: Iterable[Mapping[str, Any]]) -> list[str]:
    result: list[str] = []
    for tc in tool_calls:
        for sub in tc.get("git_subcommands") or ():
            result.append(str(sub).lower())
    return result


def classify_initial_strategy(
    tool_calls: Iterable[Mapping[str, Any]],
) -> SearchStrategy:
    """Classify the agent's initial SZZ investigation strategy from its tool trajectory.

    Following *Rethinking SZZ Search Strategies*:
    - `history_first`: inspects commit history (`git log`/`rev-list`) before `git blame`
      (after optionally viewing the fixing commit itself with `git show`).
    - `code_tracing_first`: invokes `git blame`/`annotate` (or `git diff` tracing) before
      reviewing commit history.
    - `file_search_first`: begins with repository file inspection (`Read`/`Grep`/`Glob`)
      without preceding Git history or blame commands.
    """
    calls = list(tool_calls)
    if not calls:
        return "no_tools"

    seen_initial_show = False
    for tc in calls:
        tool_name = str(tc.get("tool_name", ""))
        git_subs = [str(s).lower() for s in (tc.get("git_subcommands") or ())]

        for sub in git_subs:
            if sub in HISTORY_SUBCOMMANDS:
                return "history_first"
            if sub in {"blame", "annotate"}:
                return "code_tracing_first"
            if sub == "show" and not seen_initial_show:
                # Inspecting the fixing commit itself is expected in all strategies;
                # look at what the agent chooses next to distinguish search strategy.
                seen_initial_show = True
                continue
            if sub in CODE_TRACING_SUBCOMMANDS:
                return "code_tracing_first"

        if not git_subs and tool_name in FILE_SEARCH_TOOLS:
            return "file_search_first"

    return "code_tracing_first" if seen_initial_show else "other"


def used_history_before_blame(tool_calls: Iterable[Mapping[str, Any]]) -> bool:
    """Return True if commit history (`git log`/`rev-list`) appeared before any `git blame`."""
    git_subs = _iter_git_subcommands(tool_calls)
    for sub in git_subs:
        if sub in HISTORY_SUBCOMMANDS:
            return True
        if sub in {"blame", "annotate"}:
            return False
    return False


def build_trajectory_dataframe(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Build a per-entry RQ2 trajectory summary table."""
    rows = []
    for rec in records:
        calls = list(rec.get("tool_calls") or ())
        git_subs = _iter_git_subcommands(calls)
        sub_counts = Counter(git_subs)
        tool_counts = Counter(str(tc.get("tool_name", "")) for tc in calls)
        rows.append(
            {
                "source_dataset": rec.get("source_dataset"),
                "cve_id": rec.get("cve_id"),
                "initial_strategy": classify_initial_strategy(calls),
                "history_before_blame": used_history_before_blame(calls),
                "used_git_log": sub_counts["log"] + sub_counts["rev-list"] > 0,
                "used_git_blame": sub_counts["blame"] + sub_counts["annotate"] > 0,
                "git_log_calls": sub_counts["log"] + sub_counts["rev-list"],
                "git_show_calls": sub_counts["show"],
                "git_blame_calls": sub_counts["blame"] + sub_counts["annotate"],
                "git_diff_calls": sub_counts["diff"],
                "total_git_commands": len(git_subs),
                "total_tool_calls": len(calls),
                "bash_calls": tool_counts["Bash"],
                "read_calls": tool_counts["Read"],
                "grep_calls": tool_counts["Grep"],
                "glob_calls": tool_counts["Glob"],
            }
        )
    return pd.DataFrame(rows)


def count_git_subcommands(records: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Aggregate frequency of every Git subcommand across all experiment runs."""
    counter: Counter[str] = Counter()
    for rec in records:
        counter.update(_iter_git_subcommands(rec.get("tool_calls") or ()))
    if not counter:
        return pd.DataFrame(columns=["git_subcommand", "count"])
    return pd.DataFrame(
        counter.most_common(), columns=["git_subcommand", "count"]
    )
