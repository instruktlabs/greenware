"""The grammar card: one page an author reads before writing a program. Everything on it is generated from what
`discover` answers and from the code's own signatures, so it cannot drift from either. Each entry carries its limits
and one example line, read from the same catalogue entry `discover(ids=[...])` gives in full."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

# Allow about 10,000 tokens for the initial grammar card.
CARD_CHARS = 40_000

# The entries an author uses while writing a program, under the heading each is printed beneath. Entries that are
# operations come from the operations table, and the part kinds and geom helpers from their own lists.
_METHODS = "Asset methods"
_MOTION = "Motion, far levels and seeds (imported from greenware)"


def _bare(fn, shown_as: str) -> str:
    """A signature with its argument names and defaults, and no types: `discover(ids=[...])` gives those."""
    import inspect

    parts, starred = [], False
    for name, param in inspect.signature(fn).parameters.items():
        if name == "self":
            continue
        if param.kind is param.VAR_POSITIONAL:
            starred, name = True, f"*{name}"
        elif param.kind is param.VAR_KEYWORD:
            name = f"**{name}"
        elif param.kind is param.KEYWORD_ONLY and not starred:
            starred = True
            parts.append("*")
        parts.append(name if param.default is param.empty else f"{name}={param.default!r}")
    return f"{shown_as}({', '.join(parts)})"


def _line(shown: str, about: str) -> str:
    return f"- `{shown}`: {about}"


def _one_line(example: str) -> str:
    """An example on one line: its statements joined by "; ". An example with a block (`for ...:`) cannot be one
    line of Python: its entry gives the card's line as example_line, and the card test refuses one that does not."""
    return "; ".join(r.strip() for r in example.splitlines() if r.strip())


def _extras(entry: dict[str, Any]) -> list[str]:
    """An entry's limits and its example, each on a line of its own under the entry's signatures."""
    out = []
    if entry.get("limits"):
        out.append(f"  limits: {entry['limits']}")
    if entry.get("example"):
        out.append(f"  example: `{entry.get('example_line') or _one_line(entry['example'])}`")
    return out


def _first_sentence(text: str) -> str:
    text = " ".join(text.split())
    for end in (". ", "; "):
        if end in text:
            text = text.split(end)[0]
    return text.rstrip(".")


def _own_words(fn, entry: dict[str, Any], alone: bool) -> str:
    """What one callable is for: its entry's summary, or its own docstring where the entry covers several."""
    return _first_sentence(entry["summary"] if alone else (fn.__doc__ or entry["summary"]))


@lru_cache(maxsize=1)
def card_text() -> str:
    import greenware
    from greenware import __version__
    from greenware.guide.catalog import GEOM_HELPERS, STARTER_SNIPPET, _live_callables, entries_by_id
    from greenware.guide.words import GAPS
    from greenware.measure.report import REPORT_CHARS
    from greenware.record.limits import LIMITS
    from greenware.ops.table import load_all

    live, entries = _live_callables(), entries_by_id()
    # An entry's own argument names may not take a function's name, so `drop` is only here.
    live["api:levels"].append(("drop", greenware.drop))
    ops = load_all(collection=True)

    def rows(eids, keep=lambda shown: True) -> list[str]:
        """Each entry's signatures that `keep` takes, and under them the entry's limits and example, given where
        its first signature is."""
        out = []
        for eid in eids:
            alone = len(live[eid]) == 1
            shown = [(name, fn) for name, fn in live[eid] if keep(name)]
            out += [_line(_bare(fn, name), _own_words(fn, entries[eid], alone)) for name, fn in shown]
            if shown and shown[0] == live[eid][0]:
                out += _extras(entries[eid])
        return out

    def split(eids, methods: bool) -> list[str]:
        return rows(eids, lambda shown: shown.startswith(("asset.", "Asset", "GreenwareError")) == methods)

    kinds = [e for e in live if e.startswith("kind:")]
    geom = list(GEOM_HELPERS)
    motion = ["api:moves", "api:streams"]
    readback = ["api:draw", "api:read"]
    asset = [e for e in live if e.startswith("api:") and e not in motion + readback and e.split(":", 1)[1] not in ops
             and e not in ("api:scene", "api:params")]
    lines = [
        "# Greenware grammar card",
        "",
        f"Greenware {__version__}. Generated from the code. Each entry's limits and an example are below it; "
        "`discover(ids=['kind:loft'])` gives an entry's types and its whole contract. A build report holds up to "
        f"{REPORT_CHARS:,} characters and source a whole program up to {LIMITS['source_chars']:,}. "
        "A harness may cap a tool result below these sizes: if an answer comes back cut short, read the program with source's find or line, and ask measure one question at a time, such as a gap.",
        "",
        "**Frame:** metres, right-handed, +Z up, front -Y, degrees. Rest a grounded asset on Z = 0.",
        "",
        "**A program** is `programs/<name>.gw.py`: `PARAMS`, and `build(p)` returning `Asset(\"<name>\")`. "
        "The names must match.",
        "",
        "```python",
        STARTER_SNIPPET.strip(),
        "```",
        "",
        "## Shapes (from greenware)",
        "",
        *rows(kinds),
        "",
        f"## {_METHODS}",
        "",
        *split(asset, True),
        "",
        f"## {_MOTION}",
        "",
        *rows(motion),
        *split(asset, False),
        "",
        "## Parameters that declare their range, in `PARAMS` (`from greenware import declare`)",
        "",
        "A plain value still works. A value outside a declaration is refused at build, never clamped. "
        "`source(program, params=True)` shows a built bundle's. `build(program, extremes=12)` builds the defaults "
        "and each declared value at its ends and its suggested ends, one row each and one sheet, in "
        "`out/<name>.extremes/`.",
        "",
        *rows(["api:params"]),
        "",
        "## Scenes: `<name>.scene.gw.py`, whose `build(p)` returns `Scene(\"<name>\")`",
        "",
        "`build` makes each asset's bundle once, then one GLB whose placements share meshes. A missed scene target fails the build; warn= keeps it a warning.",
        "",
        *rows(["api:scene"]),
        "",
        "## Exact edges (install the solids extra)",
        "",
        *rows(["technique:exact-edges"]),
        "",
        "## Terrain (from greenware import terrain)",
        "",
        *rows(["technique:terrain"]),
        "",
        "## What is drawn, as NumPy arrays (from greenware; SDK only)",
        "",
        *rows(readback),
        "",
        "## Helpers (`from greenware import geom`)",
        "",
        *rows(geom),
        "",
        "## Operations: `greenware <name>`, `greenware.<name>()`, and the MCP tools your harness lists",
        "",
        *[row for name, op in sorted(ops.items()) for row in [
            _line(_bare(op.fn, name), _first_sentence((op.fn.__doc__ or "").split("Args:")[0])),
            *_extras(entries[f"api:{name}"])]],
        "",
        "## Not offered",
        "",
        *[f"- {_first_sentence(gap['answer'])}." for gap in GAPS
          if not gap["id"].endswith("-not-built") and gap["id"] != "soft-forms"],
    ]
    return "\n".join(lines) + "\n"
