# Project Instructions for LLMs (`szz_lab`)

## Code Style & Documentation
- **Comments in English**: All source code comments, inline explanations, TODOs, and docstrings across Python modules, tests, scripts, and Jupyter Notebook code cells **must be written in English**.
- Keep docstrings and comments concise, focusing on intent and non-obvious invariants rather than restating code literally.

## Workspace Layout
- This repository is a `uv` workspace with two packages:
  - `analysis/` (`szz-analysis`): evaluation metrics (RQ1/RQ2/RQ3), Git error analysis, Org-mode report export, and Jupyter notebooks (`analysis/notebooks/`).
  - `app/` (`szz-agent`): dataset loaders, bare-clone/worktree pipeline, and Claude Code agent experiment runner (`claude-agent-sdk`).
- Shared data directories at the repository root: `dataset/`, `repository/` (gitignored), and `results/` (gitignored).

## Verification
- Run unit tests before finalizing code changes:
  - `.venv/bin/python -m unittest discover -s analysis/tests -v`
  - `.venv/bin/python -m unittest discover -s app/tests -v`
