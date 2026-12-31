"""Tell a plain local path from one that goes through a filesystem link."""
from __future__ import annotations

from pathlib import Path


def follows_link(path: Path) -> bool:
    r"""Whether an absolute path goes through a link. The path need not exist yet.

    On Windows, resolve() can return the same folder spelled \\?\C:\... if another program makes one of its
    parents while it looks, as two first saves do. That spelling is not a link.
    """
    found = path.resolve()
    if found == path:
        return False
    text = str(found)
    if text.startswith("\\\\?\\UNC\\"):
        text = "\\\\" + text[8:]
    elif text.startswith("\\\\?\\"):
        text = text[4:]
    return Path(text) != path
