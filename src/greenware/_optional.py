"""Packages that only some helpers need. A plain install does without them until such a helper is called."""
from __future__ import annotations

import sys
from contextlib import contextmanager

from greenware.errors import GreenwareError

# What installs each package, and Greenware's own extra that brings it.
PACKAGES = {"scipy": ("SciPy", "scipy>=1.17", "runner"), "igl": ("libigl", "libigl>=2.6", "skin")}


@contextmanager
def needed_by(helper: str):
    """Put a helper's own import statements inside. A missing package is then refused with the name of the helper and
    the command that installs it here."""
    try:
        yield
    except ModuleNotFoundError as missing:
        known = PACKAGES.get((missing.name or "").split(".")[0])
        if known is None:  # a package that is there and fails to load says so itself
            raise
        name, package, extra = known
        raise GreenwareError(
            "MISSING_PACKAGE",
            f"{helper} needs {name} (Greenware's optional extra '{extra}'), which is not installed here.",
            f'Run uv pip install --python "{sys.executable}" "{package}" and try again.') from None
