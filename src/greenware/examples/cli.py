"""The owner's examples command. Only the read-only discover route is offered to MCP."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from greenware.errors import GreenwareError
from greenware.examples import copy as copy_workshop, find


class ExampleResult(BaseModel):
    entries: list[dict[str, Any]] = Field(default_factory=list)
    program: str | None = None
    note: str | None = Field(default=None, exclude_if=lambda value: value is None,
                             description="which entries hold the words searched for, and which are only close in meaning")
    filtered: bool = Field(default=False, exclude=True)

    def text(self) -> str:
        if self.program is not None:
            return f'Copied {self.program}\nReview the sources, then build with greenware build --program "{self.program}"'
        if not self.entries:
            return "No matching examples. Run greenware examples to list the library."
        lines = [self.note] if self.note else []
        full = {row["purpose"] for row in self.entries} == {"showcase", "technique", "component"}
        omitted = 0
        for row in self.entries:
            if full and row["purpose"] == "component" and not self.filtered:
                omitted += 1
                continue
            needs = f" (needs {', '.join(row['requires'])})" if row["requires"] else ""
            title = row["purpose"].capitalize()
            close = {"related": " (related)", "meaning": " (close in meaning)"}.get(row.get("match"), "")
            lines.append(f"{title:<10} {row['id']:<32} {row['title']}{needs}{close}")
            lines.append(f"  {row['description']}")
        if omitted:
            lines.append(f"Find {omitted} reusable parts with greenware examples --tag component")
        lines.append(f"Copy a workshop with greenware examples --copy {self.entries[0]['id']} --out programs")
        return "\n".join(lines)


def examples(*, query: str | None = None, tag: str | None = None,
             copy: str | None = None, out: str | None = None) -> ExampleResult:
    """List editable examples or copy a workshop with its local Python helpers.

    Try greenware examples lion or greenware examples --copy example:gallery/lion --out programs.

    Args:
        query: what you are looking for, in plain words. Examples that hold the words come first, then the closest in meaning.
        tag: an exact classification such as showcase, technique, component, animation or starter.
        copy: the exact example ID to copy. This requires --out.
        out: parent for the new workshop. Existing workshops are left untouched.
    """
    if copy is not None:
        if not out or query is not None or tag is not None:
            raise GreenwareError("BAD_ARGUMENT", "Copying needs --copy and --out together, without search filters.",
                                  "Try greenware examples --copy example:trailstop/bench --out programs.")
        return ExampleResult(program=copy_workshop(copy, out=out).as_posix())
    if out is not None:
        raise GreenwareError("BAD_ARGUMENT", "--out needs --copy.",
                              "Use greenware examples to find an example ID.")
    entries, note = find(query or "", tag=tag)
    return ExampleResult(entries=entries, note=note, filtered=bool(query or tag))
