"""Far-level rules, as a program gives them to `asset.levels(...)`: "keep", "thin", fold(into), drop(from_level=n),
show_from(n), show_from(n, until=m) and block(n)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

RULES = ("keep", "thin")
LATER = ("simplify",)
COUNT = (2, 6)  # levels() asks for at most this many levels, level 0 included


@dataclass(frozen=True)
class Card:
    pixels: int


def card(*, pixels: int = 256) -> Card:
    """Use last=card() in levels to replace a distant tree by two views baked from its full geometry."""
    if type(pixels) is not int or not 32 <= pixels <= 1024:
        raise ValueError("card(pixels=) takes the whole width of each view in pixels, from 32 to 1024")
    return Card(pixels)


@dataclass(frozen=True)
class Drop:
    """drop(from_level=n): the group is left out from level n on."""

    from_level: int

    def to_record(self) -> dict[str, int]:
        return {"drop": self.from_level}


def drop(from_level: int) -> Drop:
    """A far-level rule: leave the group out from `from_level` on (1 or more), as for small detail."""
    if isinstance(from_level, bool) or not isinstance(from_level, int) or from_level < 1:
        raise ValueError("drop(from_level=) takes a whole number of 1 or more: level 0 is full detail")
    return Drop(from_level)


@dataclass(frozen=True)
class ShowFrom:
    """Draw this group from the given far level onward, or until another; optionally replacing another group."""

    from_level: int
    until: int | None = None
    replaces: str | None = None

    def to_record(self) -> dict[str, int | str]:
        out: dict[str, int | str] = {"show_from": self.from_level}
        if self.until is not None:
            out["until"] = self.until
        if self.replaces is not None:
            out["replaces"] = self.replaces
        return out


@dataclass(frozen=True)
class Block:
    """Replace this group by one box from the given far level onward."""

    from_level: int

    def to_record(self) -> dict[str, int]:
        return {"block": self.from_level}


@dataclass(frozen=True)
class Fold:
    """fold(into): the group goes where the parts of group `into` it is tied to go."""

    into: str

    def to_record(self) -> dict[str, str]:
        return {"fold": self.into}


def fold(into: str) -> Fold:
    """A far-level rule: the group's parts go where the parts of group `into` they are tied to go, as stalks go
    with their leaves. A part is tied to the parts of `into` that grow on it, or else to the one it grows on; it is
    drawn while any of them is, at its own width. A part tied to none is kept."""
    if not isinstance(into, str) or not into:
        raise ValueError("fold(into=) takes the name of another group, as in stalk=fold(\"leaf\")")
    return Fold(into)


def _far_level(name: str, from_level: int) -> int:
    if isinstance(from_level, bool) or not isinstance(from_level, int) or from_level < 1:
        raise ValueError(f"{name}(from_level=) takes a whole number of 1 or more: level 0 is full detail")
    return from_level


def show_from(from_level: int, *, until: int | None = None, replaces: str | None = None) -> ShowFrom:
    """Draw the group only from this far level on. Use it for a stand-in you author. With `until`, it leaves again
    at that level: show_from(1, until=2) draws it at level 1 alone. Give `replaces` (or use replaces()) to pair
    the stand-in with the group it replaces so the switch distance comes from their surface difference."""
    start = _far_level("show_from", from_level)
    if until is not None and (isinstance(until, bool) or not isinstance(until, int) or until <= start):
        raise ValueError(f"show_from({start}, until=) takes a whole number above {start}: the level the group leaves at")
    if replaces is not None and (not isinstance(replaces, str) or not replaces):
        raise ValueError("show_from(replaces=) takes the name of the group this stand-in replaces")
    return ShowFrom(start, until, replaces)


def replaces(group: str, from_level: int = 1, *, until: int | None = None) -> ShowFrom:
    """Draw this stand-in group from `from_level` onward in place of `group`, measuring the switch distance from
    how far the two surfaces lie apart instead of their full width. Automatically drops `group` at `from_level`
    unless another compatible rule is already set on it."""
    if not isinstance(group, str) or not group:
        raise ValueError("replaces(group, from_level=1) takes the name of the group this stand-in replaces")
    start = _far_level("replaces", from_level)
    if until is not None and (isinstance(until, bool) or not isinstance(until, int) or until <= start):
        raise ValueError(f"replaces({group!r}, {start}, until=) takes a whole number above {start}")
    return ShowFrom(start, until, replaces=group)


def block(from_level: int) -> Block:
    """Replace a group that fills at least 85% of its box by that box at this far level and beyond."""
    return Block(_far_level("block", from_level))


@dataclass(frozen=True)
class Simplify:
    fraction: float
    error: float

    def to_record(self) -> dict[str, float]:
        return {"simplify": self.fraction, "error": self.error}


def simplify(fraction: float = .5, *, error: float = .03) -> Simplify:
    """Aim for this fraction of triangles per step, with a relative meshoptimizer error ceiling."""
    for name, value in (("fraction", fraction), ("error", error)):
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not 0 < value < 1 or not math.isfinite(value)):
            raise ValueError(f"simplify({name}=) needs a number between zero and one, excluding both ends")
    return Simplify(float(fraction), float(error))


def rule_argument(group: str, expression: str) -> str:
    """Some legal group names require a dict when passed as keywords."""
    import keyword

    if group.isidentifier() and not keyword.iskeyword(group):
        return f"{group}={expression}"
    return f"**{{{group!r}: {expression}}}"


def rule_record(group: str, rule: Any) -> str | dict:
    """A rule as the parts record stores it."""
    if isinstance(rule, (Drop, ShowFrom, Block, Fold, Simplify)):
        return rule.to_record()
    if rule in RULES:
        return rule
    if rule == "card":
        raise ValueError(f"{group}: the per-group rule 'card' is not built yet. For two crossed views of "
                         "the whole tree, use from greenware import card and asset.levels(2, last=card()).")
    if rule in LATER:
        raise ValueError(f"{group}: the bare string {rule!r} is not built yet as a rule. Import simplify and use "
                         f"levels(2, {rule_argument(group, 'simplify(.5)')}) to reduce a hard surface. Other choices are "
                         "'keep' (drawn at every level), 'thin' (about half the parts each level), "
                         "fold(into) (with another group's parts) and drop(from_level=n) (left out from level n on), "
                         "as well as show_from(n) for a stand-in and block(from_level=n) for a dense group")
    if rule == "fold":
        raise ValueError(f"{group}: fold needs the group it folds into, as in {group}=fold(\"leaf\")")
    raise ValueError(f"{group}: use 'keep', 'thin' or drop(from_level=n), fold(into) to go with another group, or "
                     f"choose show_from(n) or block(from_level=n) for a far stand-in. {rule!r} is not a rule")
