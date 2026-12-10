"""Shell command parsing utilities for extracting Git subcommand trajectories."""

from __future__ import annotations

from collections.abc import Mapping
import re
import shlex
from typing import Any

from szz_agent.domain.prediction import ToolCallEvent

_GIT_OPTIONS_WITH_ARG = frozenset(
    {"-C", "-c", "--git-dir", "--work-tree", "--namespace"}
)
_SHELL_SEGMENT_RE = re.compile(r"(?:&&|\|\||[;|\n])")

# Supported shell tool names and parameter keys across agent backends
# (e.g., Claude Code's `Bash(command=...)` and Antigravity's `run_command(CommandLine=...)`).
SHELL_TOOL_NAMES = frozenset({"bash", "run_command", "shell", "execute_command"})
_SHELL_COMMAND_KEYS = ("command", "CommandLine", "cmd", "command_line")
_SUMMARY_ARG_KEYS = (
    "file_path",
    "AbsolutePath",
    "Path",
    "path",
    "DirectoryPath",
    "SearchPath",
    "SearchDirectory",
    "Query",
    "Pattern",
    "pattern",
)


def extract_git_subcommands(command: str) -> tuple[str, ...]:
    """Extract Git subcommands (e.g., `log`, `show`, `blame`, `diff`) from a shell command."""
    if not command or "git" not in command:
        return ()

    subcommands: list[str] = []
    for segment in _SHELL_SEGMENT_RE.split(command):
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
                next_idx = _find_subcommand_index(tokens, idx + 1)
                if next_idx is not None:
                    subcommands.append(tokens[next_idx].lower())
                    idx = next_idx + 1
                else:
                    break
            else:
                idx += 1

    return tuple(subcommands)


def _find_subcommand_index(tokens: list[str], start: int) -> int | None:
    """Skip leading git global flags to find the subcommand token index."""
    idx = start
    while idx < len(tokens):
        arg = tokens[idx]
        if arg in _GIT_OPTIONS_WITH_ARG:
            idx += 2
            continue
        if arg.startswith("-"):
            idx += 1
            continue
        return idx
    return None


def extract_shell_command_text(tool_input: Mapping[str, Any]) -> str:
    """Return the shell command string from a tool input dict across runner conventions."""
    for key in _SHELL_COMMAND_KEYS:
        raw_cmd = tool_input.get(key)
        if isinstance(raw_cmd, str) and raw_cmd.strip():
            return raw_cmd
    return ""


def build_tool_call_event(
    *,
    step_index: int,
    tool_use_id: str,
    tool_name: str,
    tool_input: Mapping[str, Any] | None,
) -> ToolCallEvent:
    """Create a `ToolCallEvent` enriched with extracted Git subcommands when applicable."""
    input_dict = dict(tool_input) if isinstance(tool_input, Mapping) else {}
    git_subs: tuple[str, ...] = ()
    if tool_name.lower() in SHELL_TOOL_NAMES:
        raw_cmd = extract_shell_command_text(input_dict)
        if raw_cmd:
            git_subs = extract_git_subcommands(raw_cmd)

    return ToolCallEvent(
        step_index=step_index,
        tool_use_id=tool_use_id,
        tool_name=tool_name,
        tool_input=input_dict,
        git_subcommands=git_subs,
    )


def summarize_tool_call(event: ToolCallEvent, *, max_cmd_length: int = 100) -> str:
    """Build a short single-line summary of a tool call for progress logs."""
    if event.tool_name.lower() in SHELL_TOOL_NAMES:
        cmd = extract_shell_command_text(event.tool_input).strip().replace("\n", " ; ")
        if len(cmd) > max_cmd_length:
            cmd = f"{cmd[: max_cmd_length - 3]}..."
        return f"{event.tool_name}({cmd})"
    for key in _SUMMARY_ARG_KEYS:
        val = event.tool_input.get(key)
        if val:
            return f"{event.tool_name}({val})"
    return event.tool_name
