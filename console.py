"""Minimal ANSI terminal styling for the demo CLI, standard library only.

Colors are disabled automatically when stdout is not a TTY (e.g. output is
piped/redirected into a file) or when the NO_COLOR env var is set, per the
https://no-color.org convention -- so piped/CI output stays clean.
"""

from __future__ import annotations

import os
import sys

_ENABLED = sys.stdout.isatty() and not os.getenv("NO_COLOR")

_CODES = {
    "reset": "0",
    "bold": "1",
    "dim": "2",
    "red": "31",
    "green": "32",
    "yellow": "33",
    "blue": "34",
    "magenta": "35",
    "cyan": "36",
}


def _wrap(text: str, *styles: str) -> str:
    if not _ENABLED:
        return text
    codes = ";".join(_CODES[s] for s in styles)
    return f"\033[{codes}m{text}\033[0m"


def banner(text: str) -> str:
    return _wrap(text, "bold", "cyan")


def tenant(text: str) -> str:
    return _wrap(text, "bold", "magenta")


def label(text: str) -> str:
    return _wrap(text, "bold", "blue")


def query(text: str) -> str:
    return _wrap(text, "yellow")


def dim(text: str) -> str:
    return _wrap(text, "dim")


def success(text: str) -> str:
    return _wrap(text, "green")


def warn(text: str) -> str:
    return _wrap(text, "red")


def rule(char: str = "=", width: int = 88) -> str:
    return _wrap(char * width, "dim")
