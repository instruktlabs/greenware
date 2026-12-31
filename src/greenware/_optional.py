"""Packages that only some helpers need. A plain install does without them until such a helper is called."""
from __future__ import annotations

import sys
from importlib import import_module

from greenware.errors import GreenwareError

# What installs each package, and Greenware's own extra that brings it.
PACKAGES = {"scipy": ("SciPy", "scipy>=1.17", "runner"), "igl": ("libigl", "libigl>=2.6", "skin")}


def optional(module: str, helper: str):
    """`module`, or a refusal that names the helper asking for it and the command that installs it here."""
    try:
        return import_module(module)
    except ModuleNotFoundError:  # a package that is there and fails to load says so itself
        name, package, extra = PACKAGES[module.split(".")[0]]
        raise GreenwareError(
            "MISSING_PACKAGE",
            f"{helper} needs {name} (Greenware's optional extra '{extra}'), which is not installed here.",
            f'Run uv pip install --python "{sys.executable}" "{package}" and try again.') from None
