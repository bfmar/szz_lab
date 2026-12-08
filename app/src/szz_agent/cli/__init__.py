"""CLI package for `szz-agent`."""

from szz_agent.cli.app import build_cli, cli, configure_logging, find_repo_root, main
from szz_agent.cli.renderers import (
    JsonOutputRenderer,
    TextOutputRenderer,
    get_renderer,
)

__all__ = [
    "JsonOutputRenderer",
    "TextOutputRenderer",
    "build_cli",
    "cli",
    "configure_logging",
    "find_repo_root",
    "get_renderer",
    "main",
]
