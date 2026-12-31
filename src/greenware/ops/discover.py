"""`discover`: live orientation, search, exact contracts, and runtime capabilities for agents."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from greenware.errors import GreenwareError
from greenware.ops.brief import Brief, discovery
from greenware.ops.table import operation


WEAK_ANSWER = ("Greenware may not offer this, or may call it by another name: these are the nearest entries, found "
               "only by part of a word or a word of a summary.")
EXAMPLE_ANSWER = ("No part kind or function goes by that name. The example: entries are editable programs that match: "
                  "read one's code with source(program=ID), or copy its workshop with greenware examples --copy ID --out programs.")
EMPTY_QUERY = ("The query is empty, so these are the entries an author starts from, in the order they are needed; "
               "search with the name of what you want, or call discover() with no arguments for the overview.")


class DiscoverResult(BaseModel):
    mode: str = Field(description="overview, search, detail, or capabilities")
    overview: dict[str, Any] | None = None
    card: str | None = Field(default=None, exclude_if=lambda value: value is None,
                             description="the grammar card: the frame, a program, every signature, the operations, "
                                         "and what Greenware does not offer")
    matches: list[dict[str, Any]] = Field(default_factory=list)
    entries: list[dict[str, Any]] = Field(default_factory=list)
    unknown: list[dict[str, Any]] = Field(default_factory=list)
    omitted_ids: list[str] = Field(default_factory=list)
    capabilities: dict[str, Any] | None = None
    next: str | None = Field(default=None, exclude_if=lambda value: value is None,
                             description="what to try, when a search matched nothing; or, when every match is weak, "
                                         "that Greenware may not offer what was asked and these are the nearest "
                                         "entries; or, for an empty query, that these are the entries to start "
                                         "from")
    notes: list[str] = Field(default_factory=list, exclude_if=lambda value: not value,
                             description="what the search asked for that Greenware does not offer yet, and what to "
                                         "use in its place")

    def text(self) -> str:
        if self.mode == "overview" and self.overview:
            ov = self.overview
            lines = [
                self.card or "",
                f"techniques {', '.join(ov['techniques'])}",
                f"skills     {', '.join(s['name'] for s in ov['skills']) or 'none'} (in .agents/skills/ when initialized with greenware init --skills)",
                f"examples   {ov['examples']}",
                "next: greenware discover --query hinge   or   greenware discover --ids kind:cut api:material   or   "
                "greenware discover --capabilities",
                "      (SDK and MCP: discover(query='hinge'), discover(ids=['kind:cut', 'api:material']), "
                "discover(capabilities=True))",
            ]
            return "\n".join(lines)
        if self.mode == "search":
            notes = [f"Base install without the solids extension — {n}" if n.startswith("Greenware has no exact fillet")
                     else f"note: {n}" for n in self.notes]
            if not self.matches:
                # A note is the answer. Without one, show where to look next.
                more = [] if notes else [
                    "on the command line: greenware discover   or   greenware discover --kind technique"]
                return "\n".join([*notes, self.next or "no entry matches", *more])
            lines = [
                f"{m['id']:<34} " + (f"[{m['purpose']}] " if "purpose" in m else "") + m["summary"]
                for m in self.matches
            ]
            weak = [self.next] if self.next else []  # every match is weak: say so before the list
            return "\n".join([*notes, *weak, *lines,"next: greenware discover --ids " + " ".join(m["id"] for m in self.matches[:3])])
        if self.mode == "detail":
            lines = []
            for e in self.entries:
                lines.append(f"[{e['id']}] {e['name']}: {e['summary']}")
                if e.get("opened_for"):
                    lines.append(f"  opened for: {', '.join(e['opened_for'])}")
                if e.get("signature"):
                    lines.append(f"  signature: {e['signature']}")
                if e.get("arguments"):
                    lines.append(f"  arguments: {', '.join(e['arguments'])}")
                if e.get("contract"):
                    lines.append("  contract:")
                    for ck, cv in e["contract"].items():
                        rendered = cv if isinstance(cv, str) else json.dumps(cv, ensure_ascii=False)
                        lines.append(f"    {ck}: {rendered}")
                if e.get("limits"):
                    lines.append(f"  limits:    {e['limits']}")
                if e.get("example"):
                    lines.append(f"  example:   {e['example']}")
                if e.get("limitations"):
                    lines.append("  limitations:")
                    for lim in e["limitations"]:
                        lines.append(f"    - {lim}")
            for u in self.unknown:
                sug = ", ".join(u["suggestions"]) or "none"
                lines.append(f"unknown {u['requested']!r} (suggestions: {sug})")
            if self.omitted_ids:
                lines.append(f"not shown, ask for these next: {', '.join(self.omitted_ids)}")
            return "\n".join(lines) or "no entries found"
        if self.mode == "capabilities" and self.capabilities:
            c = self.capabilities
            ws = c.get("workspace") or {}
            native = c["native"]
            if native["active"]:
                native_status = f"compiled   {', '.join(native['functions'])}"
            elif native["available"]:
                native_status = "Python (compiled module disabled)"
            elif native.get("load_error"):
                native_status = "compiled module could not load"
            else:
                native_status = "Python (compiled module unavailable)"
            return "\n".join([
                f"greenware {c['greenware']}   python {c['python']}",
                f"workspace  {ws['root']}" if ws.get("root") else f"workspace  none   ({ws.get('note', '')}; "
                                                                  f"folder {ws.get('folder')})",
                f"targets    {c['targets']['note']}",
                f"ops        {', '.join(c['operations'])}",
                f"examples   {c['examples']}",
                f"collection {c['collection']['mcp_command']} adds {', '.join(c['collection']['mcp_tools'])}",
                f"SDK or CLI {', '.join(c['collection']['sdk_cli_only'])}",
                f"kinds      {', '.join(c['part_kinds'])}",
                f"geom       {', '.join(c['geom_helpers'])}",
                f"native     {native_status}",
                f"roles      {', '.join(c['builtin_material_roles'])}",
                f"skills     {', '.join(s['name'] for s in c['skills'])} "
                + ("(in .agents/skills/)" if ws.get("root") and (Path(ws["root"]) / ".agents" / "skills").is_dir()
                   else "(in .agents/skills/ when initialized with greenware init --skills)"),
                "engines    " + ", ".join(f"{e} {'set up' if found else 'not set up'}" for e, found in c["engines"].items())
                + ("" if c["importers"] else "   (importers not found: matrix cannot run)"),
                "runnable   " + (", ".join(c["targets"]["runnable"]) or "none")
                + "   (program and importer found. Verify with matrix or roblox --run for Studio.)",
                "limits",
                *(f"  {words}" for words in c.get("author_limits", {}).values()),
            ])
        return self.model_dump_json()


@operation("discover")
def discover(
    query: str | None = None,
    ids: list[str] | None = None,
    kind: str | None = None,
    tag: str | None = None,
    capabilities: bool = False,
    limit: int = 12,
    brief: bool = False,
) -> DiscoverResult | Brief:
    """Discover part kinds, Asset APIs, greenware.geom helpers, construction techniques, and runtime capabilities.

    Choose one mode: omit all flags for the grammar card; pass query (or kind/tag) to search; pass ids for
    exact contracts; or pass capabilities=True for live environment facts. The capabilities answer names the
    installed version and the workspace root this Greenware works in (null outside any workspace), so an agent can
    see that the server answering is this workspace's own.

    In Python use result.capabilities["workspace"]["root"]. SDK results have named fields.
    Try greenware.picture.result_fields() before calling it, or result.model_dump()
    for a dictionary after a call.

    Greenware is open source. For changes see CONTRIBUTING.md at https://github.com/instruktlabs/greenware.
    Search https://github.com/instruktlabs/greenware/issues for bugs. Ask the user before posting.

    Args:
        query: keywords to search across part kinds, APIs, geom helpers, techniques, guides and example names.
        ids: exact entry IDs or names (e.g. ['kind:cut', 'api:material']), or a function's name such as
            'geom:remesh', which opens the entry that describes it. The first 20 are answered in full; any
            more are named in omitted_ids, to ask for next.
        kind: kind, api, geom, technique, guide, or example. Use kind='example' to find editable programs
            and ids=['example:gallery/lion'] for their files and copy instructions. source(program=ID) reads the code.
        tag: filter search results to entries carrying this tag (e.g. boolean, joints, skeleton, texture).
        capabilities: return live runtime facts, the version and workspace root, limits, available packages, and
            skills.
        limit: maximum search matches to return (1 to 12; 12 when not given).
        brief: return a compact index with counts and whole samples, omitting detailed contracts.
    """
    result = _discover(query, ids, kind, tag, capabilities, limit)
    return discovery(result) if brief else result


def _discover(query, ids, kind, tag, capabilities, limit) -> DiscoverResult:
    from greenware.guide.catalog import (
        ENTRY_KINDS,
        MAX_DETAIL_IDS,
        MAX_SEARCH_LIMIT,
        capabilities_report,
        overview_report,
        resolve_ids,
        search,
    )

    modes = sum([
        bool(capabilities),
        ids is not None,
        any(x is not None for x in (query, kind, tag)),
    ])
    if modes > 1:
        raise GreenwareError(
            "BAD_ARGUMENT",
            "choose one discovery mode at a time: overview, search (query/kind/tag), ids, or capabilities",
            "give one mode only, such as discover(query='hinge') or discover(capabilities=True); on the command "
            "line, greenware discover --query hinge or greenware discover --capabilities",
        )
    if kind is not None and kind not in ENTRY_KINDS:
        raise GreenwareError(
            "BAD_ARGUMENT",
            f"unknown discovery kind {kind!r}",
            f"choose one of: {', '.join(ENTRY_KINDS)}",
        )
    if isinstance(limit, bool) or not 1 <= limit <= MAX_SEARCH_LIMIT:
        raise GreenwareError(
            "BAD_ARGUMENT",
            f"limit must be from 1 to {MAX_SEARCH_LIMIT}",
            f"pass a limit between 1 and {MAX_SEARCH_LIMIT}",
        )
    if capabilities:
        return DiscoverResult(mode="capabilities", capabilities=capabilities_report())
    if ids is not None:
        if not ids:
            raise GreenwareError(
                "BAD_ARGUMENT",
                "ids takes one or more entry IDs or names",
                "for example ids=['kind:loft', 'api:material'], or on the command line --ids kind:loft api:material",
            )
        # More than the limit is not an error: answer the first ones and name the rest, so nothing is lost.
        wanted = list(dict.fromkeys(i.strip() for i in ids))
        found, unknown, omitted = resolve_ids(wanted[:MAX_DETAIL_IDS])
        return DiscoverResult(mode="detail", entries=found, unknown=unknown,
                              omitted_ids=omitted + wanted[MAX_DETAIL_IDS:])
    if query is not None or kind is not None or tag is not None:
        from greenware.guide.words import gap_notes, only_filler, stem, tokens

        if kind == "example":
            from greenware.examples import find
            from greenware.guide.catalog import example_row

            # Guesses stay few unless a longer list was asked for. The default limit suits the exact contracts.
            found, advice = find(query or "", tag=tag, limit=5 if limit == 12 else limit)
            matches = [example_row(r) for r in found[:limit]]
            if not matches:
                advice = "No matching examples. Try a broader query or list all with greenware examples."
            return DiscoverResult(mode="search", matches=matches, next=advice)
        matches, weak = search(query or "", kind=kind, tag=tag, limit=limit)
        notes = gap_notes(query or "")
        if kind is None and not notes and (query or "").strip():
            programs = search(query, kind="example", tag=tag, limit=limit)[0]
            if programs and (weak or not matches):
                # No API entry goes by that name. An editable example may: "lion", "spaceship".
                return DiscoverResult(mode="search", matches=(programs + matches)[:limit], next=EXAMPLE_ANSWER)
            # API answers come first. An example with every word in its own name follows them.
            wanted = {stem(t) for t in tokens(query.lower())}
            named = [m for m in programs if wanted <= {stem(t) for t in tokens(m["name"].lower())}][:min(3, limit - 1)]
            matches = matches[:limit - len(named)] + named
        if not matches:
            asked = " ".join(f"{k} {v!r}" for k, v in (("query", query), ("kind", kind), ("tag", tag)) if v is not None)
            if notes:
                # The note is the answer: sending the author to search again would undo it.
                advice = "The note says what Greenware does not offer, and what to use in its place."
            elif only_filler(query or ""):
                advice = ("The search holds only filler words: search with the name of the thing you want, or call "
                          "discover() with no arguments for the overview of what Greenware offers.")
            else:
                advice = ("Greenware may not offer this, or may call it by another name. `greenware discover "
                          "--capabilities` (SDK and MCP: discover(capabilities=True)) lists what it does offer, and "
                          "discover() with no arguments gives the overview.")
            if kind is not None or tag is not None:
                advice += " The kind or tag filter may be hiding it: drop the filter to search everything."
            return DiscoverResult(mode="search", notes=notes, next=f"no entry matches {asked}. {advice}")
        if weak and not notes:
            # Nothing asked for is a name, a tag or a word Greenware is known by: say so before the nearest entries.
            return DiscoverResult(mode="search", matches=matches, next=WEAK_ANSWER)
        if not (query or "").strip() and kind is None and tag is None:
            return DiscoverResult(mode="search", matches=matches, next=EMPTY_QUERY)
        return DiscoverResult(mode="search", matches=matches, notes=notes)
    from greenware.guide.card import card_text

    return DiscoverResult(mode="overview", overview=overview_report(), card=card_text())
