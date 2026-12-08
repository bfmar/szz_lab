"""Prompt templates and structured JSON output schema for SZZ agent runs."""

from __future__ import annotations

from typing import Any

from workspace import EntryWorkspace


PROMPT_VERSION = "v1-hash-only"

SZZ_OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "inducing_commits": {
            "type": "array",
            "items": {"type": "string"},
            "description": (
                "Full 40-character Git commit SHA(s) that introduced the bug or "
                "vulnerability fixed by the given fixing commit(s)."
            ),
        },
        "reasoning": {
            "type": "string",
            "description": (
                "Concise explanation of the evidence and steps used to identify "
                "the inducing commit(s)."
            ),
        },
    },
    "required": ["inducing_commits", "reasoning"],
    "additionalProperties": False,
}


def build_szz_prompt(workspace: EntryWorkspace) -> str:
    """Build a minimal, non-prescriptive prompt passing only the fixing commit hash(es)."""
    fixing_hashes = workspace.entry.fixing_commits or (workspace.resolved_commit,)
    if len(fixing_hashes) == 1:
        fix_line = f"Bug-fixing commit: `{fixing_hashes[0]}`"
    else:
        formatted = ", ".join(f"`{commit}`" for commit in fixing_hashes)
        fix_line = (
            f"Bug-fixing commits: {formatted} "
            f"(checked out at `{workspace.resolved_commit}`)"
        )

    return (
        "You are investigating a Git repository to identify the bug-inducing "
        "commit(s) (BICs) responsible for introducing the defect fixed by the "
        "commit below.\n\n"
        f"{fix_line}\n\n"
        "Instructions:\n"
        "- Work strictly within the current repository directory using local Git "
        "and file-inspection tools.\n"
        "- Do not modify repository files, branches, or commits.\n"
        "- Choose whatever investigation strategy you consider most effective.\n"
        "- Return the full 40-character SHA hash(es) of the bug-inducing "
        "commit(s) along with a concise explanation in the required JSON output."
    )
