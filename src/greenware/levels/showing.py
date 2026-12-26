"""When a far level switches in so far off that the asset will hardly show (a proposal, 12 December 2026).

Greenware, not the author, sets where each level switches in: where the detail it changes would draw 1.5 pixels
(levels/rules.py). A level that leaves out a wide part therefore switches in far off. The measure is the asset's
largest side in pixels at that distance, at the reference view every engine's switch is compared at (1080 lines, a
60-degree view); under SMALLEST_PX the build says so, names what set the distance and gives the step that brings
it nearer. It is a warning, never a refusal. Nothing here changes the rules; it only reads them.
"""
from __future__ import annotations

import math

import numpy as np

# The asset's largest side, in pixels at the reference view (1080 lines, a 60-degree view), under which a far level
# switching in will hardly show. The threshold is 13 pixels.
SMALLEST_PX = 13


def _cause(record, sizes, k: int) -> tuple[float, str, str | None]:
    """What sets the hand-over from level k to k + 1 by itself, as (width in metres, kind, group): the widest part
    left out, a group's box, a stand-in added, a bevel's strip, or the thinned parts' mean width."""
    from greenware.levels.rules import bevel_strips, block_leads, present, replacement_pairs, rule

    here, after = present(record, k), present(record, k + 1)
    pairs = replacement_pairs(record, k + 1)
    paired_old = {old for old, _ in pairs}
    paired_new = {new for _, new in pairs}
    found: list[tuple[float, str, str | None]] = []
    thinned = [(w, a) for pid, (w, a) in sizes[k].items() if rule(record, record.parts[pid].group) == "thin"]
    total = math.fsum(a for _, a in thinned)
    if total > 0:
        found.append((math.fsum(w * a for w, a in thinned) / total, "thin", None))
    for p in record.parts:
        if (here[p.id] and not after[p.id] and rule(record, p.group) != "thin"
                and p.id in sizes[k] and p.group not in paired_old):
            found.append((sizes[k][p.id][0], "drop", _dropped_group(record, p)))
    boxed = block_leads(record, k + 1)
    for pid, (w, _) in sizes[k].items():
        group = record.parts[pid].group
        r = rule(record, group)
        if group in boxed and not isinstance(r, (str, int)) and k < r.block:
            found.append((w, "block", group))
    for pid, (w, _) in sizes[k + 1].items():
        if not here[pid] and after[pid] and record.parts[pid].group not in paired_new:
            found.append((w, "added", record.parts[pid].group))
    found += [(w, "bevel", None) for w in bevel_strips(record, k)]
    return max(found, key=lambda f: f[0], default=(0.0, "none", None))


def _dropped_group(record, part) -> str | None:
    """The group whose drop() leaves this part out: its own, or the nearest parent's that is dropped."""
    from greenware.levels.rules import rule

    while part is not None:
        if isinstance(rule(record, part.group), int):
            return part.group
        part = record.parts[part.on] if part.on is not None else None
    return None


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def _metres(d: float) -> str:
    return f"{d:.3g} m" if d < 1000 else f"{d:,.0f} m"


def far_level_notes(record, sizes: list[dict], sidecar: dict, largest_m: float) -> list[str]:
    """The note for the first far level that switches in with the asset under SMALLEST_PX, or none. `sizes[k]` is
    each part level k draws, as (width, area); `largest_m` is the asset's largest side at full detail."""
    from greenware.matrix.compare import VIEW, switch_distances

    switches = switch_distances(sidecar)
    if not switches or largest_m <= 0:
        return []
    focal = VIEW["lines"] / 2 / np.tan(np.radians(VIEW["fov_deg"] / 2))
    shown = [largest_m * focal / d for d in switches]
    small = [k for k, px in enumerate(shown) if px < SMALLEST_PX]
    if not small:
        return []
    first = small[0]
    details = [lv["detail_m"] for lv in sidecar["levels"][:-1]]
    # A level's detail is at least 1/0.98 of the one before; walk back to the hand-over that set it by itself.
    at = first
    width, kind, group = _cause(record, sizes, at)
    while at > 0 and width < details[at] * 0.999:
        at -= 1
        width, kind, group = _cause(record, sizes, at)
    level = first + 1
    note = (f"far level {level} switches in at {_metres(switches[first])}, where {record.asset}, "
            f"{largest_m:.3g} m at its largest, is {shown[first]:.1f} pixels across on a 1080-line screen with a "
            f"60-degree view, so it will hardly show")
    later = [k + 1 for k in small[1:]]
    if later:
        far = [_metres(switches[k - 1]).removesuffix(" m") for k in later]
        note += (f"; level{'s' if len(later) > 1 else ''} {_and(list(map(str, later)))} "
                 f"follow{'' if len(later) > 1 else 's'} at {_and(far)} m")
    why = ". Greenware switches a level in only where what it changes draws under 1.5 pixels"
    if kind == "drop" and group is not None:
        from greenware.levels.rules import present

        before, after = present(record, at), present(record, at + 1)
        added = sorted({p.group for p in record.parts if not before[p.id] and after[p.id]})
        if added:
            # Do not assume a pairing. Adding the old group back can
            # overlap its replacement and cannot remove the incoming cost.
            return [note + why + f". Level {at + 1} removes {group} and adds {_and(added)}. "
                    "The switch counts each part's full width at its narrowest, even for a similar shape. "
                    "For a replacement, keep both rules together to avoid overlap. "
                    "For an earlier switch, consider simplifying the original instead of adding a stand-in."]
    if kind in ("drop", "block") and group is not None:
        step = _keep_step(record, group)
        if step is not None:
            return [note + (f". Level {at + 1} {'leaves out' if kind == 'drop' else 'replaces by a box'} {group}, "
                            f"{width * 100:.3g} cm across at its narrowest, and Greenware switches a level in only "
                            f"where what it changes draws under 1.5 pixels. {step}")]
    stand_ins = [g for g, r in _rules(record).items() if _start(r) is not None and _name(r) == "show_from"]
    if first == 0:  # no fewer far levels can be asked for: levels(count=) is 2 or more
        also = (f" and every part of {_and(stand_ins)}, which show{'s' if len(stand_ins) == 1 else ''} only at far "
                "levels") if stand_ins else ""
        return [note + why + f". No far level would show: leave levels() out, removing the asset.levels(...) call{also}"]
    return [note + why + ". To make only the levels that show, " + _fewer_step(record, level)]


def _rules(record) -> dict:
    return dict(record.levels.rules) if record.levels is not None else {}


def _start(r) -> int | None:
    from greenware.record.schema import BlockRecord, DropRecord, ShowFromRecord

    return next(iter(r.model_dump().values())) if isinstance(r, (DropRecord, ShowFromRecord, BlockRecord)) else None


def _name(r) -> str:
    return next(iter(r.model_dump()))


def _spelt(group: str, r) -> str:
    """A rule as a program most likely writes it, as the catalogue's examples do: kerb=drop(1), leaf='thin'."""
    from greenware.author.levels import rule_argument

    until = getattr(r, "until", None)
    ends = f", until={until}" if until is not None else ""
    return rule_argument(group, repr(r) if isinstance(r, str) else f"{_name(r)}({_start(r)}{ends})")


def _valid(record, rules: dict, count: int | None = None) -> bool:
    """Whether the parts record, with these rules (and count), passes its own checks, as the next build's would."""
    from pydantic import ValidationError

    raw = record.model_dump(mode="json")
    raw["levels"] = {"count": count or record.levels.count,
                     "rules": {g: (r if isinstance(r, str) else r.model_dump()) for g, r in rules.items()}}
    try:
        type(record).model_validate(raw)
    except (ValidationError, ValueError):
        return False
    return True


def _keep_step(record, group: str) -> str | None:
    """Keep the group at every level. Where that leaves a level drawing what the one before draws, the later rules move
    down to fill it, so the program still builds; None when no such step builds."""
    from greenware.levels.rules import bevel_strips, block_leads, present

    rules = _rules(record)
    old = rules[group]
    rules[group] = "keep"
    kept = record.model_copy(update={"levels": record.levels.model_copy(update={"rules": rules})})
    # Number the levels again, counting only those that differ from the one before, as levels() stops at an unchanged one.
    index, before = [0], (present(kept, 0), set())
    for k in range(1, record.levels.count):
        drawn = present(kept, k)
        here = (drawn, {lead for lead in block_leads(kept, k).values() if drawn[lead]})
        index.append(index[-1] + (here != before or bool(bevel_strips(kept, k - 1))))
        before = here
    moved = {}
    for g, r in rules.items():
        s = _start(r)
        if s is not None and index[s] != s:
            if index[s] == 0:
                return None
            until = getattr(r, "until", None)
            if until is not None and index[until] <= index[s]:
                return None
            moved[g] = type(r)(**{_name(r): index[s]}, **({} if until is None else {"until": index[until]}))
    if index[-1] == 0 or not _valid(record, {**rules, **moved}):
        return None
    pairs = [f"{_spelt(group, 'keep')} in place of {_spelt(group, old)}"]
    pairs += [f"{_spelt(g, r)} in place of {_spelt(g, rules[g])}" for g, r in moved.items()]
    lead = f"keep {group} at every level" + (", and move the later rules down a level to fill the one it leaves "
                                              "unchanged" if moved else "")
    return f"To bring it nearer, {lead}: in asset.levels(...), write {_and(pairs)}"


def _fewer_step(record, level: int) -> str:
    """Ask for `level` levels; take out the rules that start at it or later, which would then be past the last."""
    rules = _rules(record)
    late = {g: r for g, r in rules.items() if (s := _start(r)) is not None and s >= level}
    step = f"ask for fewer: asset.levels(count={level}, ...)"
    if late:
        drops = [_spelt(g, r) for g, r in late.items() if _name(r) != "show_from"]
        shows = [g for g, r in late.items() if _name(r) == "show_from"]
        step += ", taking out " + _and(drops + [f"{_spelt(g, late[g])} and every part of {g}" for g in shows])
    ending = {g: r for g, r in rules.items() if g not in late and (getattr(r, "until", None) or 0) >= level}
    if ending:
        step += ", and " + _and([f"write {_spelt(g, type(r)(show_from=r.show_from))} in place of {_spelt(g, r)}"
                                 for g, r in ending.items()])
    return step
