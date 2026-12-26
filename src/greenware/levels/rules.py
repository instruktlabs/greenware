"""keep, thin and drop, applied to the parts record level by level (proposals where marked).

- keep: every level draws the group, coarser further out (the drawers' segments and round sides).
- thin: each level keeps every other part the level before kept, in part order, starting from the first
  at odd levels and the second at even ones, so the survivors spread along the group; each WIDEN^k wider.
- fold(into): each part goes where the parts of group `into` it is tied to go (a proposal, M1-13). A part is tied
  to the parts of `into` that grow on it, at any depth, or, when none do, to the nearest one it grows on. It is drawn
  while any part it is tied to is drawn, at its own width; a part tied to none is kept. So a stalk is left out with
  the last of its leaves, and the widening of the leaves that remain is what covers what the stalks covered.
- drop(from_level=n): the group is left out from level n on.
- show_from(n, until=m): the group is drawn from level n, and left out again from level m when that is given.
- Calibration (levels/calibrate.py): when the program sets a hard cover target, the build chooses which parts a thinned
  group keeps and how wide each is, by measuring, and stores both in the record's `levels.calibrated`; the levels
  stop at the first that cannot hold. With no target or only a warning, the rules above apply as written.
A bevel has one strip fewer at each level, then none (M2-03).
A part whose parent is left out is left out too, so nothing floats.

The switch: a level shows until its detail would draw thinner than the sidecar's 1.5 pixels. As in the A Sầu
Valley lab, a level's detail is the area-weighted mean width of its thinned parts, or the widest part the next
level drops, whichever is larger; kept groups do not set it, but for the strips of a bevel that loses one. Each level's detail is at least 1/0.98 of the one
before, so every engine switches in order.
"""
from __future__ import annotations

import math

import numpy as np

from greenware.record.schema import BlockRecord, DropRecord, FoldRecord, PartsRecord, ShowFromRecord, SimplifyRecord

WIDEN = math.sqrt(2.0)  # thin: each level's survivors are this much wider than the last level's (a proposal)
IN_ORDER = 0.98  # each level's detail is at least 1/0.98 of the level before it
DETAIL_DIGITS = 6  # details are stored to the micrometre


def rule(record: PartsRecord, group: str) -> str | int | BlockRecord | ShowFromRecord | FoldRecord | SimplifyRecord:
    """Return the group's rule, using an integer for the level it drops from."""
    if record.levels is None:
        return "keep"
    r = record.levels.rules.get(group)
    if r is None:
        # If another group explicitly replaces `group` starting at level k, drop `group` at k automatically.
        starts = [other.show_from for other in record.levels.rules.values()
                  if isinstance(other, ShowFromRecord) and other.replaces == group]
        return min(starts) if starts else "keep"
    return r.drop if isinstance(r, DropRecord) else r


def replacement_pairs(record: PartsRecord, level: int) -> list[tuple[str, str]]:
    """Every (replaced_group, standin_group) pair where `standin_group` replaces `replaced_group` starting at `level`."""
    if record.levels is None or level < 1:
        return []
    return [
        (r.replaces, group)
        for group, r in record.levels.rules.items()
        if isinstance(r, ShowFromRecord) and r.replaces is not None and r.show_from == level
    ]


def block_leads(record: PartsRecord, level: int) -> dict[str, int]:
    """The first source part owns each active proxy and gives it a stable part ID."""
    if level == 0 or record.levels is None:
        return {}
    need = {group for group, r in record.levels.rules.items() if isinstance(r, BlockRecord) and level >= r.block}
    leads = {}
    if need:
        for part in record.parts:
            if part.group in need:
                leads.setdefault(part.group, part.id)
    return leads


def calibrated(record: PartsRecord) -> dict[int, dict[int, float]] | None:
    """Each far level the build's calibration kept: its surviving thinned parts and their widths, as multiples of
    their own; None when the record was not calibrated."""
    found = record.levels.calibrated if record.levels is not None else None
    if found is None:
        return None
    return {k + 1: {int(pid): f for pid, f in widths.items()} for k, widths in enumerate(found.widths)}


def present(record: PartsRecord, level: int) -> list[bool]:
    """Which parts a level draws, counting an active box as its group's first part."""
    keep = [True] * len(record.parts)
    if record.levels is None:
        return keep
    grouped: dict[str, list[int]] = {}
    for part in record.parts:
        grouped.setdefault(part.group, []).append(part.id)
    settled = calibrated(record)
    if level and settled is not None:
        chosen = settled.get(level, {})
        thinned = {g: {i for i in ids if i in chosen} for g, ids in grouped.items() if rule(record, g) == "thin"}
    else:
        thinned = {g: thin_survivors(ids, level) for g, ids in grouped.items() if level and rule(record, g) == "thin"}
    blocks = block_leads(record, level)
    folded = []
    for p in record.parts:
        r = rule(record, p.group)
        if isinstance(r, int):
            keep[p.id] = level < r
        elif isinstance(r, ShowFromRecord):
            keep[p.id] = level >= r.show_from and (r.until is None or level < r.until)
        elif p.group in blocks:
            keep[p.id] = p.id == blocks[p.group]
        elif p.group in thinned:
            keep[p.id] = p.id in thinned[p.group]
        elif isinstance(r, FoldRecord) and level:
            folded.append(p.id)
    if folded:
        ties = fold_ties(record)
        for pid in sorted(folded, key=lambda i: _fold_depth(record, record.parts[i].group)):
            if ties[pid]:
                keep[pid] = any(keep[t] for t in ties[pid])
    for p in record.parts:
        if p.on is not None and not keep[p.on]:
            keep[p.id] = False
    return keep


def all_lost_with_parent(record: PartsRecord, level: int) -> list[tuple[str, str]]:
    """Every distinct (child_group, ancestor_group) pair whose own rule would draw at `level` but that hangs from
    an ancestor left out at `level`, in part order."""
    def out(part) -> bool:
        r = rule(record, part.group)
        if isinstance(r, int):
            return level >= r
        return isinstance(r, ShowFromRecord) and not (level >= r.show_from and (r.until is None or level < r.until))

    found: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for part in record.parts:
        if isinstance(rule(record, part.group), FoldRecord):
            continue  # it goes with the group it folds into, whatever it is on
        if out(part):
            continue
        above = part
        while above.on is not None:
            above = record.parts[above.on]
            if out(above):
                pair = (part.group, above.group)
                if pair not in seen:
                    seen.add(pair)
                    found.append(pair)
                break
    return found


def lost_with_parent(record: PartsRecord, level: int) -> tuple[str, str] | None:
    """The first group its own rule would draw at this level but that hangs from one left out: both their names."""
    lost = all_lost_with_parent(record, level)
    return lost[0] if lost else None


def _fold_depth(record: PartsRecord, group: str) -> int:
    """How many folds lead from a group to one that does not fold (the record refuses loops)."""
    depth = 0
    while isinstance(r := rule(record, group), FoldRecord):
        group, depth = r.fold, depth + 1
    return depth  # a fold into a folded group is settled after that group


def fold_ties(record: PartsRecord) -> dict[int, list[int]]:
    """Each part of a folded group, and the parts of the group it folds into that it is tied to: those that grow on
    it, at any depth, or else the nearest it grows on. A part tied to none has an empty list, and is kept."""
    children: dict[int, list[int]] = {}
    for p in record.parts:
        if p.on is not None:
            children.setdefault(p.on, []).append(p.id)
    ties: dict[int, list[int]] = {}
    for p in record.parts:
        r = rule(record, p.group)
        if not isinstance(r, FoldRecord):
            continue
        below, stack = [], list(children.get(p.id, ()))
        while stack:
            i = stack.pop()
            if record.parts[i].group == r.fold:
                below.append(i)
            stack.extend(children.get(i, ()))
        if not below:
            up = p.on
            while up is not None and record.parts[up].group != r.fold:
                up = record.parts[up].on
            below = [] if up is None else [up]
        ties[p.id] = sorted(below)
    return ties


def thin_survivors(ids: list[int], level: int) -> set[int]:
    """The parts of a thinned group that level `level` keeps: each level keeps every other one the level before
    kept, from the first at odd levels and from the second at even ones (a proposal), and always one."""
    for k in range(1, level + 1):
        if len(ids) > 1:
            ids = ids[(k + 1) % 2::2]
    return set(ids)


def level_count(record: PartsRecord) -> int:
    """How many levels the bundle holds: up to the program's count, stopping once a level would thin and drop
    nothing more than the one before it, and no bevel would lose a strip."""
    if record.levels is None:
        return 1
    settled = calibrated(record)
    card = int(record.levels.card is not None)
    if settled is not None:  # the build's calibration settled how many hold
        return 1 + len(settled) + card
    if record.bones:
        # Round limbs alone may become coarser, with no dropped groups. Inspect the
        # resulting triangle counts in draw_asset before accepting a skinned chain.
        return record.levels.count
    n = 1
    before = present(record, 0), set()
    while n < record.levels.count - card:
        drawn = present(record, n)
        proxies = {lead for lead in block_leads(record, n).values() if drawn[lead]}
        reducing = any(isinstance(record.levels.rules.get(p.group), SimplifyRecord)
                       for p in record.parts if drawn[p.id])
        if (drawn, proxies) == before and not bevel_strips(record, n - 1) and not reducing:
            break
        before = drawn, proxies
        n += 1
    return n + card


def bevel_strips(record: PartsRecord, level: int) -> list[float]:
    """How wide a strip is, in metres, on each bevel that the next level draws with one strip fewer."""
    from greenware.draw.bevel import segments_at

    found = {p.id: strips for p in record.parts if (strips := [
        s.params["width"] / segments for s in _bevels(p.shape) if (segments := (
            _exact_detail(p.shape, level) if "exact" in s.params else segments_at(s.params, level)))])}
    if not found:
        return []
    here, after, boxed = present(record, level), present(record, level + 1), block_leads(record, level + 1)
    return [strip for i, strips in found.items() if here[i] and after[i] and record.parts[i].group not in boxed
            for strip in strips]


def _exact_detail(shape, level):
    """Two changes of tessellation. A chamfer on flat faces remains flat at every distance."""
    def curved(s):
        return (s.kind in ("cylinder", "sphere", "capsule") or s.params.get("exact") == "fillet"
                or any(curved(child) for child in s.operands or ()))

    return (4 >> level) if level < 2 and curved(shape) else 0


def _bevels(shape):
    if shape.kind == "bevel":
        yield shape
    for inner in shape.operands or ():
        yield from _bevels(inner)


def levels_of_bevels(record: PartsRecord) -> dict[int, list[int]]:
    """Each part with a bevel, and the levels that draw its own shape."""
    found = [p for p in record.parts if any(_bevels(p.shape))]
    if not found:
        return {}
    levels = range(level_count(record))
    shown, boxed = [present(record, k) for k in levels], [block_leads(record, k) for k in levels]
    return {p.id: [k for k in levels if shown[k][p.id] and p.group not in boxed[k]] for p in found}


def widening(record: PartsRecord, pid: int, level: int) -> float | None:
    """How much wider than its own a part is drawn at `level`: WIDEN^level for a thinned part, or what calibration
    settled on; None for a part that is drawn at its own width."""
    if level == 0 or rule(record, record.parts[pid].group) != "thin":
        return None
    settled = calibrated(record)
    if settled is None:
        return WIDEN ** level
    return settled.get(level, {}).get(pid, WIDEN ** level)


def widened(shape: dict, factor: float | None) -> dict:
    """A part's shape with its ribbon width or stalk radius `factor` times its own (unchanged for None)."""
    if factor is None:
        return shape
    f = factor
    params = dict(shape["params"])
    if shape["kind"] == "ribbon":
        params["width"] = float(params["width"]) * f
    else:
        r = params["radius"]
        params["radius"] = [float(x) * f for x in r] if isinstance(r, (list, tuple)) else float(r) * f
    return {**shape, "params": params}


def width(shape: dict, local_positions: np.ndarray) -> float:
    """A part's narrow size, the width a switch is measured by: a ribbon's widest point across, a stalk's
    widest diameter, and for a made part the smallest side of its own bounds."""
    params = shape["params"]
    if shape["kind"] == "ribbon":
        from greenware.draw.growing import DEFAULT_PROFILE

        return float(params["width"]) * max(params.get("profile") or DEFAULT_PROFILE)
    if shape["kind"] in ("stem", "tube"):
        r = params["radius"]
        return 2.0 * max(float(x) for x in (r if isinstance(r, (list, tuple)) else [r]))
    return float(np.min(local_positions.max(axis=0) - local_positions.min(axis=0)))


def area(positions: np.ndarray, indices: np.ndarray) -> float:
    tri = positions[np.asarray(indices, dtype=np.int64)]
    return float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum() / 2.0)


def details(record: PartsRecord, sizes: list[dict[int, tuple[float, float]]], reductions=None,
            replacements=None) -> list[float]:
    """Each level's detail but the last's, in metres. `sizes[k]` gives each part level k draws as (width,
    area)."""
    out: list[float] = []
    before = 0.0
    for k in range(len(sizes) - 1):
        here, after = present(record, k), present(record, k + 1)
        pairs = replacement_pairs(record, k + 1)
        paired_old = {old for old, _ in pairs}
        paired_new = {new for _, new in pairs}
        thinned = [(w, a) for pid, (w, a) in sizes[k].items() if rule(record, record.parts[pid].group) == "thin"]
        total = math.fsum(a for _, a in thinned)  # fsum: exact, so alike on every Python (sum() is not)
        leaves = math.fsum(w * a for w, a in thinned) / total if total > 0 else 0.0
        dropped = [sizes[k][p.id][0] for p in record.parts
                   if here[p.id] and not after[p.id] and rule(record, p.group) != "thin"
                   and p.group not in paired_old]
        blocks = block_leads(record, k + 1)
        replaced = [w for pid, (w, _) in sizes[k].items()
                    if record.parts[pid].group in blocks and k < rule(record, record.parts[pid].group).block]
        added = [w for pid, (w, _) in sizes[k + 1].items()
                 if not here[pid] and after[pid] and record.parts[pid].group not in paired_new]
        curved = 0.
        if record.bones:
            # Chord deviation grows approximately as the inverse square of the number of sides.
            from greenware.draw.growing import FEWER
            from greenware.draw.kinds import CHORD_M

            curved = CHORD_M / FEWER ** (2 * (k + 1))
        reduction = reductions[k + 1] if reductions else 0.
        standin = replacements[k + 1] if replacements else 0.
        d = max([leaves, *dropped, *replaced, *added, *bevel_strips(record, k), before / IN_ORDER, curved, reduction, standin])
        d = round(d, DETAIL_DIGITS)
        if (reduction or standin) and d <= before:
            d = round(before + 10 ** -DETAIL_DIGITS, DETAIL_DIGITS)
        out.append(d)
        before = d
    return out
