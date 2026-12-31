"""Asset: what a program builds and returns. It records parts; it draws nothing."""
from __future__ import annotations

from io import BytesIO
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from greenware.author.bones import ROLES
from greenware.author.kinds import Shape, _vec
from greenware.author.levels import COUNT, Card, card, rule_record
from greenware.author.moves import Moves
from greenware.record.binary import BinaryStore
from greenware.record.limits import LIMITS

NAME = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
# Greenware works these out itself; a program may set `dry` (and its own names), never these.
COMPUTED_VALUES = ("phase", "kind", "part", "slide")


def _plain(v: Any) -> Any:
    """A number, or nested lists of numbers, from a NumPy array or a Python sequence."""
    if hasattr(v, "tolist"):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    return v


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _turn(turn: Any) -> list[float]:
    """A turn: degrees about the parent's axis (one number), or (x, y, z) degrees."""
    turn = _plain(turn)
    return [0.0, 0.0, float(turn)] if _is_number(turn) else _vec(turn)


FLOAT32_MAX = 3.4028234663852886e38  # the largest finite 32-bit float: named values are stored as float32


def _function(fn: Any, what: str) -> Any:
    """A function for a part's colours or a named value (M2-06): something Greenware can call with two arrays,
    positions and normals."""
    import inspect

    from greenware.errors import Fault

    try:
        inspect.signature(fn).bind(None, None)
    except TypeError:
        raise Fault(f"{what}: its function must take two arguments, positions and normals",
                    "write it as def f(positions, normals): ..., each an (n, 3) array in the part's frame") from None
    except ValueError:
        pass  # a callable Python cannot read the arguments of: it is called, and any failure reported then
    return fn


def _values(values: Any, functions: dict[str, Any] | None = None, who: str = "") -> dict[str, float]:
    """The part's numbers, by name. A function in place of a number (M2-06) goes into `functions` instead."""
    if not isinstance(values, dict):
        raise ValueError("values= is a dict of names to numbers, such as {'dry': 0.1}")
    out = {}
    for name, value in values.items():
        _name("value", name)
        if name in COMPUTED_VALUES:
            raise ValueError(f"{name} is a value Greenware works out itself; name the program's own value "
                             f"something else")
        if callable(value) and functions is not None:
            functions[name] = _function(value, f"{who}value {name}")
            continue
        value = _plain(value)
        if not _is_number(value) or not math.isfinite(value):
            raise ValueError(f"value {name} must be one finite number per part, or a function of positions and "
                             f"normals, not {value!r}")
        if abs(float(value)) > FLOAT32_MAX:
            raise ValueError(f"value {name} is {value!r}, beyond what the bundle stores: a 32-bit float holds at "
                             f"most about 3.4e38 either way")
        out[name] = float(value)
    return out


def _name(kind: str, value: str) -> str:
    if not isinstance(value, str) or not NAME.match(value):
        raise ValueError(
            f"{kind} name {value!r} must start with a letter and use only letters, digits, - and _, "
            "at most 64 characters"
        )
    return value


class _Choose:
    """A default that is none: the author chooses one of these words, and the signature shows them."""

    def __init__(self, *words: str):
        self.words = words

    def __repr__(self) -> str:
        return " | ".join(map(repr, self.words))


FITS = _Choose("worn", "set", "held")


@dataclass(frozen=True)
class PartRef:
    """A handle to a part already added, for on=. It belongs to the asset that made it: another asset refuses it,
    even one of the same name."""

    id: int
    group: str
    asset: str = ""  # the name of the asset that made it, for messages
    _owner: object = field(default=None, repr=False)  # that asset's own token: twin assets' handles differ


@dataclass(frozen=True)
class BoneRef:
    """A handle to a bone already added, for a bone's or a part's on=. It belongs to the asset that made it."""

    name: str
    asset: str = ""
    _owner: object = field(default=None, repr=False)


def _finite3(kind: str, v: Any) -> list[float]:
    out = _vec(v)
    if not all(math.isfinite(c) for c in out):
        raise ValueError(f"{kind} must be three finite numbers")
    return out


def _not_a_shape(given: Any) -> str:
    """What part() was handed instead of one shape, with the likely slip in the program."""
    said = "part() takes one shape such as box(...); it was given "
    if given is None:
        return said + "None. Does the helper that makes the shape return it?"
    if isinstance(given, (list, tuple)):
        return said + f"a {type(given).__name__} of {len(given)}. Call part() once for each shape, or join() them"
    if isinstance(given, type) or callable(given):
        return said + f"{getattr(given, '__name__', 'a function')} itself. Call it, as in box(1, 1, 1)"
    return said + f"a {type(given).__name__}"


class Asset:
    """An asset as parts. `build(p)` returns one of these."""

    def __init__(self, name: str) -> None:
        self.name = _name("asset", name)
        self._parts: list[dict[str, Any]] = []
        self._attachments: list[dict[str, Any]] = []
        self._levels: dict[str, Any] | None = None
        self._collision: list[dict[str, Any]] = []
        self._colliders: list[dict[str, Any]] = []
        self._inside: list[dict[str, Any]] = []
        self._skin: list[dict[str, Any]] = []
        self._gameplay: dict[str, Any] | None = None
        self._bones: list[dict[str, Any]] = []
        self._clips: list[dict[str, Any]] = []
        self._slots: list[dict[str, Any]] = []
        self._materials: dict[str, dict[str, Any]] = {}
        self._palette: dict[str, dict[str, Any]] | None = None
        self._binary = BinaryStore()
        self._targets: dict | None = None
        self._behaviours: dict[str, dict] = {}
        self._unwrap: list[dict[str, Any]] = []
        self._token = object()  # a handle's mark that this asset made it
        # Each part's functions for its colours and values (M2-06), by part id; called when the record is made.
        self._functions: dict[int, dict[str, Any]] = {}

    def _own_bone(self, on: Any) -> str:
        """The name of `on`, a handle this asset made to a bone it holds."""
        if on._owner is not self._token:
            raise ValueError(f"on= must be a bone of {self.name!r}: {on.name!r} is a bone of another asset "
                             f"{on.asset!r}, and a bone's handle works only in the asset that made it")
        if not any(b["name"] == on.name for b in self._bones):
            raise ValueError("on= must be a bone already added to this asset")
        return on.name

    def clip(self, name: str, *, times: Any, rotations=None, translations=None) -> None:
        """Store a named performance for the skeleton at every level.

        Give increasing times in seconds starting at zero. Map bone names
        or handles to one xyzw quaternion and/or xyz shift in metres per
        time. These are relative turns and shifts in the asset's rest
        axes, inherited by children, as for greenware.motion.Skeleton.
        Unkeyed channels stay at rest. The diagnostic clip stays separate.
        """
        from greenware.record.clips import check_name, record_clip

        check_name(name, {c["name"].casefold() for c in self._clips})

        def resolve(key):
            return self._own_bone(key) if isinstance(key, BoneRef) else key

        self._clips.append(record_clip(name, times, rotations, translations, [b["name"] for b in self._bones],
                                       resolve, self._binary))

    def bone(self, name: str, *, on: BoneRef | None = None, at: Any = None, toward: Any = None,
             length: Any = 0.0, role: str | None = None) -> BoneRef:
        """Add a bone, for anything that bends: a named frame with a parent, a length and, if it has one, a
        humanoid role (Unity's HumanBodyBones in snake_case, such as "hips" or "left_upper_leg"; each once).
        `at` is its head and `toward` its direction, both in its parent bone's frame; without `at` it starts at
        its parent's tail, without `toward` it carries straight on. Its own +Z runs along it, so a tube on it
        grows along it. The first bone, with no on=, is the root, placed in the asset's frame. Parts placed
        on=bone are skinned to it, with weights blended across each joint."""
        name = _name("bone", name)
        if name.casefold() == self.name.casefold():
            raise ValueError(f"bone {name!r} has the asset's own name; the asset's root node has that name")
        if any(b["name"].casefold() == name.casefold() for b in self._bones):
            raise ValueError(f"a bone is already named {name} (names differ by more than case, as in Unreal)")
        rec: dict[str, Any] = {"name": name}
        if on is not None:
            if isinstance(on, PartRef):
                raise ValueError("a bone's on= is its parent bone, not a part")
            if not isinstance(on, BoneRef):
                raise ValueError("on= must be a bone this asset made with bone()")
            rec["on"] = self._own_bone(on)
        elif self._bones:
            raise ValueError(f"bone {name} has no on=, but {self._bones[0]['name']} is already the root; a "
                             f"skeleton has one root")
        if at is not None:
            rec["at"] = _finite3("a bone's at", at)
        if toward is not None:
            rec["toward"] = _finite3("a bone's toward", toward)
            if not any(rec["toward"]):
                raise ValueError("a bone's toward must not be (0, 0, 0)")
        length = _plain(length)
        if not _is_number(length) or not math.isfinite(length) or length < 0:
            raise ValueError(f"a bone's length must be a finite number of metres, 0 or more, not {length!r}")
        rec["length"] = float(length)
        if role is not None:
            if role not in ROLES:
                raise ValueError(f"role {role!r} is not a humanoid role; use one of Unity's HumanBodyBones in "
                                 f"snake_case, such as hips, spine, left_upper_leg, right_hand")
            if any(b.get("role") == role for b in self._bones):
                raise ValueError(f"role {role} is already given to another bone; each role once")
            rec["role"] = role
        self._bones.append(rec)
        return BoneRef(name, self.name, self._token)

    def _own(self, on: Any) -> int:
        """The id of `on`, a handle this asset made to a part it holds."""
        if isinstance(on, PartRef) and on._owner is not self._token and on._owner is not None:
            raise ValueError(f"on= must be a part of {self.name!r}: it is part {on.id} ({on.group}) of another asset "
                             f"{on.asset!r}, and a part's handle works only in the asset that made it")
        if (not isinstance(on, PartRef) or on._owner is None or not isinstance(on.id, int)
                or not 0 <= on.id < len(self._parts) or self._parts[on.id]["group"] != on.group):
            raise ValueError("on= must be a part already added to this asset")
        return on.id

    def part(
        self,
        shape: Shape,
        *,
        group: str,
        material: str,
        region: str | None = None,
        on: PartRef | BoneRef | None = None,
        along: float | None = None,
        at: Any = None,
        turn: Any = None,
        values: dict[str, Any] | None = None,
        colors: Any = None,
        moves: Moves | None = None,
        key: str | None = None,
    ) -> PartRef:
        """Add one part. `on` is the parent part. `along` (0 to 1) starts it that share of the way along a
        growing parent, on its surface, with `turn` in the parent's frame there (tilt about X, then
        around about Z); otherwise `at` and `turn` place it in the parent's frame. A single number for
        `turn` is degrees about the parent's axis. `values` names numbers carried onto every vertex the
        part draws, such as {"dry": 0.1}; a value may instead be a function f(positions, normals) of the
        vertices each level draws, (n, 3) arrays in the part's frame, returning n numbers. `colors` is such a
        function returning (n, 3) or (n, 4) linear colours from 0 to 1. `moves` makes it a moving part, slide(...) or hinge(...): it
        stays its own node, with its pivot at its place, and the parts on it ride with it. `key` names the part
        whatever the order parts are declared in, and names a moving part's node too. `on` may be a bone: the
        part is placed in the bone's frame and skinned to it."""
        if not isinstance(shape, Shape):
            raise TypeError(_not_a_shape(shape))
        rec: dict[str, Any] = {
            "id": len(self._parts),
            "group": _name("group", group),
            "material": _name("material", material),
        }
        if region is not None:
            rec["region"] = _name("atlas region", region)
        if isinstance(on, BoneRef):
            rec["bone"] = self._own_bone(on)
            if along is not None:
                raise ValueError("along= needs a growing parent part; on a bone, place the part with at=")
        elif on is not None:
            rec["on"] = self._own(on)
        if along is not None:
            if on is None:
                raise ValueError("along= needs on=: it is a share of the parent's length")
            if at is not None:
                raise ValueError("give along= or at=, not both")
            if not 0.0 <= float(along) <= 1.0:
                raise ValueError("along must be from 0 to 1")
            rec["along"] = float(along)
        if at is not None:
            rec["at"] = _vec(at)
        if turn is not None:
            rec["turn"] = _turn(turn)
        functions: dict[str, Any] = {}
        if values:
            constants = _values(values, functions, f"part {rec['id']} ({rec['group']}): ")
            if constants:
                rec["values"] = constants
        if colors is not None:
            if not callable(colors):
                from greenware.errors import Fault

                raise Fault(f"part {rec['id']} ({rec['group']}): colors= takes a function of positions and normals, "
                            f"not {_plain(colors)!r}",
                            "for one colour over the whole part, give its material a base_color; for colours that vary, "
                            "write def f(positions, normals): return an (n, 3) array")
            colors = _function(colors, f"part {rec['id']} ({rec['group']}): colours")
        if functions or colors is not None:
            self._check_own_place(shape, set(functions), colors is not None, rec["id"], rec["group"])
        if moves is not None:
            if not isinstance(moves, Moves):
                raise TypeError("moves= takes slide(...) or hinge(...)")
            rec["moves"] = moves.to_record()
        if key is not None:
            key = _name("key", key)
            if key == self.name:
                raise ValueError(f"key {key!r} has the asset's own name; choose another")
            if any(p.get("key") == key for p in self._parts):
                raise ValueError(f"another part already uses key {key!r}; choose another")
            rec["key"] = key
        rec["shape"] = self._binary.record_shape(shape)
        self._parts.append(rec)
        if functions or colors is not None:
            self._functions[rec["id"]] = {"values": functions, "colors": colors}
        return PartRef(rec["id"], rec["group"], self.name, self._token)

    @staticmethod
    def _check_own_place(shape: Shape, names: set[str], colors: bool, pid: int, group: str) -> None:
        """A value or the colours given by a function, and by a mesh inside the shape too, is refused: set it once."""
        def visit(s: Shape) -> tuple[set[str], bool]:
            own = s._binary or {}
            found, coloured = set(own.get("values") or {}), "colors" in own
            for o in s.operands:
                inner, c = visit(o)
                found, coloured = found | inner, coloured or c
            return found, coloured

        carried, coloured = visit(shape)
        both = sorted(names & carried) + (["colours"] if colors and coloured else [])
        if both:
            from greenware.errors import Fault

            raise Fault(f"part {pid} ({group}) gives {', '.join(both)} from a function, and a mesh in its shape already "
                        "carries it at each vertex", "give it in one place: the mesh's or the part's")

    def parts(
        self,
        shape: Shape,
        *,
        group: str,
        material: str,
        region: str | None = None,
        on: Any = None,
        along: Any = None,
        at: Any = None,
        turn: Any = None,
        values: dict[str, Any] | None = None,
        colors: Any = None,
    ) -> list[PartRef]:
        """Add many parts of one shape in one call, from arrays: the same record as calling part() for each.

        Each argument is one for every part or one per part, along its first axis:
        - along: a number, or n numbers;
        - at: one point (x, y, z), or n points (an n x 3 array);
        - turn: a number (degrees about the parent's axis) or n of them; or n turns (x, y, z) as an n x 3
          array, where one turn for every part is written [(x, y, z)];
        - values: for each name, a number or n numbers, or a function of positions and normals for every part;
        - colors: a function of positions and normals for every part, as for part();
        - on: one part, or n parts.
        At least one argument must have one entry per part, and they must agree on n."""
        per_part: dict[str, int] = {}
        a = None if along is None else _plain(along)
        if isinstance(a, list):
            per_part["along"] = len(a)
        p = None if at is None else _plain(at)
        if p is not None:
            if isinstance(p, list) and p and isinstance(p[0], list):
                if any(not isinstance(row, list) or len(row) != 3 for row in p):
                    raise ValueError("at is one point (x, y, z), or one point per part (n x 3)")
                per_part["at"] = len(p)
            elif not isinstance(p, list) or len(p) != 3:
                raise ValueError("at is one point (x, y, z), or one point per part (n x 3)")
        t = None if turn is None else _plain(turn)
        if isinstance(t, list):
            if t and isinstance(t[0], list):
                if any(not isinstance(row, list) or len(row) != 3 for row in t):
                    raise ValueError("turn is n numbers, or n turns (x, y, z) as an n x 3 array")
                if len(t) != 1:
                    per_part["turn"] = len(t)
            else:
                per_part["turn"] = len(t)
        vals = {name: _plain(v) for name, v in (values or {}).items()}
        for name, v in vals.items():
            if isinstance(v, list):
                per_part[f"values[{name!r}]"] = len(v)
        ons = None
        if on is not None and not isinstance(on, (PartRef, BoneRef)):
            ons = list(on)
            per_part["on"] = len(ons)
            # A later entry cannot name a part about to be created by this batch.
            for parent in ons:
                if isinstance(parent, PartRef):
                    self._own(parent)
        if not per_part:
            raise ValueError("parts() needs at least one argument with an entry per part; for one part, "
                             "use part()")
        if len(set(per_part.values())) != 1:
            raise ValueError("parts() arguments disagree on how many parts: "
                             + ", ".join(f"{name} has {n}" for name, n in per_part.items()))
        (n,) = set(per_part.values())

        def pick(v, i, rows=False):
            if v is None or not isinstance(v, list):
                return v
            if rows and not isinstance(v[0], list):
                return v  # one point for every part
            return v[0] if rows and len(v) == 1 else v[i]

        refs, start = [], len(self._parts)
        try:
            for i in range(n):
                refs.append(self.part(
                    shape, group=group, material=material, region=region,
                    on=ons[i] if ons is not None else on,
                    along=pick(a, i),
                    at=pick(p, i, rows=True),
                    turn=pick(t, i, rows=isinstance(t, list) and bool(t) and isinstance(t[0], list)),
                    values={name: pick(v, i) for name, v in vals.items()} or None,
                    colors=colors,
                ))
        except Exception:
            del self._parts[start:]  # all or nothing: a refused call adds no parts
            for pid in [pid for pid in self._functions if pid >= start]:
                del self._functions[pid]
            raise
        return refs

    def attach(self, name: str, *, on: PartRef, at: Any = None, turn: Any = None,
               facing: Any = None, up: Any = None) -> None:
        """Add a named frame on a part, at a position in metres in that part's frame.

        Turn it with degrees about Z or (X, Y, Z), or set its front (-Y) with facing= and an optional
        up= direction (+Z by default). The socket_<name> node moves with its part.
        """
        name = _name("attachment point", name)
        if len(name) > 64 - len("socket_"):
            raise ValueError(f"attachment point name {name!r} is longer than 57 characters: its node is socket_<name>")
        if any(a["name"] == name for a in self._attachments):
            raise ValueError(f"an attachment point is already named {name}")
        rec: dict[str, Any] = {"name": name, "on": self._own(on)}
        if at is not None:
            at = _vec(at)
            if not all(math.isfinite(c) for c in at):
                raise ValueError("at must be three finite numbers")
            rec["at"] = at
        if turn is not None or facing is not None or up is not None:
            from pydantic import ValidationError

            from greenware.record.schema import AttachmentRecord

            turn = _plain(turn)
            options = {
                "turn": (0, 0, turn) if _is_number(turn) else turn,
                "facing": _plain(facing),
                "up": _plain(up),
            }
            try:
                validated = AttachmentRecord.model_validate({**rec, **options})
            except ValidationError as exc:
                message = exc.errors()[0]["msg"].removeprefix("Value error, ")
                raise ValueError(message) from None
            for key in options:
                if (value := getattr(validated, key)) is not None:
                    rec[key] = list(value)
        self._attachments.append(rec)

    def levels(self, count: int = 4, *, shared_images: bool = False, blend: bool = False, **rules: Any) -> None:
        """Far levels, beyond full detail, with a rule per group: leaf="thin", knob=drop(2), and "keep" for any group not named. "keep" draws the group at every level, coarser
        further out (the rule for any group not named); "thin" keeps about half its parts each level, widened
        to cover what the rest covered (with a cover target, set by measuring). stalk=fold("leaf") makes a group go
        where the leaves it carries go. drop(from_level=n) leaves a group out from level n on. show_from(from_level=n)
        shows a group from that level onward, replaces("near", from_level=n) pairs a stand-in with what it replaces,
        and block(from_level=n) replaces a dense group with a box.
        Use last=card() for a pair of crossed views of the entire tree in the last level.
        Use simplify(.5) to halve a hard surface's triangles at each step where its seams allow.
        Set shared_images=True to embed textures in level 0 only so far levels reuse level 0's maps by material name.
        Set blend=True to store what each vertex becomes at the next level, so an engine can slide one level into the
        next before the swap. three.js does with blendLevels(). simplify() then reduces each level from the one before.
        At most `count` levels, level 0 included. They stop at the first unchanged transition."""
        if self._levels is not None:
            raise ValueError("levels() was already given for this asset")
        if not isinstance(shared_images, bool):
            raise ValueError("levels(shared_images=) must be True or False")
        if not isinstance(blend, bool):
            raise ValueError("levels(blend=) must be True or False")
        if count == 1 and not isinstance(count, bool):
            raise ValueError("levels(count=1) asks for full detail only, which every asset already has: leave "
                             f"levels() out. With far levels, count= is {COUNT[0]} to {COUNT[1]}, level 0 included")
        if isinstance(count, bool) or not isinstance(count, int) or not COUNT[0] <= count <= COUNT[1]:
            raise ValueError(f"levels(count=) takes a whole number from {COUNT[0]} to {COUNT[1]}, level 0 included; "
                             "for full detail only, leave levels() out")
        out, bake = {}, None
        for group, rule in rules.items():
            if isinstance(rule, Card):
                if group != "last":
                    raise ValueError("card() depicts the whole asset. Use levels(2, last=card()).")
                bake = card(pixels=rule.pixels).pixels
                continue
            out[_name("group", group)] = rule_record(group, rule)
            if isinstance(out[group], dict) and {"drop", "show_from", "block"}.intersection(out[group]):
                name, start = next(iter(out[group].items()))
                if start >= count:
                    raise ValueError(f"{group}: {name}(from_level={start}) is past the last of {count} levels")
        self._levels = {"count": count, "rules": out}
        if bake is not None:
            self._levels["card"] = bake
        if shared_images:
            self._levels["shared_images"] = True
        if blend:
            self._levels["blend"] = True

    def collider(
        self, shape: Shape, *, name: str, at: Any = None, turn: Any = None, on: PartRef | None = None,
    ) -> None:
        """Add an undrawn sharp box or capsule. Place it in the asset frame or in the frame of on=."""
        from greenware.record.schema import ColliderRecord

        if not isinstance(shape, Shape) or shape.kind not in ("box", "capsule"):
            raise ValueError("collider() takes a sharp box(...) or capsule(...)")
        name = _name("collider", name)
        rec = {"name": name, "shape": shape.to_record()}
        if on is not None:
            rec["on"] = self._own(on)
        if at is not None:
            rec["at"] = _finite3("collider at", at)
        if turn is not None:
            rec["turn"] = _turn(turn)
        ColliderRecord.model_validate(rec)
        self._colliders.append(rec)

    def collision(self, groups: Any, *, shape: str) -> None:
        """Collision: a shape fitted to each group's full-detail vertices, one per group. "box" is the smallest box
        turned with the group's first part; "capsule" lies along that box's longest side; "hull" is the convex
        hull, whose corners are the group's own vertices. A hull of more than 129 corners is reduced to at most
        that many: its corners then stand outside the group, and the build warns by how many millimetres. Each
        shape holds every vertex of its group. On a character, the group's parts share a bone and its shape
        follows that bone. On a rigid assembly, select fixed groups."""
        if isinstance(groups, str) or not isinstance(groups, (list, tuple)) or not groups:
            raise ValueError("collision(groups=) takes a list of group names, such as ['body']")
        groups = [_name("group", g) for g in groups]
        if shape not in ("box", "capsule", "hull"):
            raise ValueError(f"collision shape {shape!r} is not one of box, capsule or hull")
        named = {g for c in self._collision for g in c["groups"]}
        for g in groups:
            if g in named or groups.count(g) > 1:
                raise ValueError(f"collision: {g} is named twice; each group gets one shape")
        self._collision.append({"groups": groups, "shape": shape})

    def slot(self, name: str, *, groups: Any) -> None:
        """A swap slot: the named groups' parts leave as one skinned mesh of their own, a node
        called `name`, on the asset's one skeleton, so a game can show, hide or swap it, such as one of two
        jackets. Several groups may share a slot; a group goes in one slot; a group in none stays in the asset's
        own mesh. Only for an asset with bones."""
        name = _name("slot", name)
        if isinstance(groups, str) or not isinstance(groups, (list, tuple)) or not groups:
            raise ValueError("slot(groups=) takes a list of group names, such as ['jacket']")
        groups = [_name("group", g) for g in groups]
        same = next((s["name"] for s in self._slots if s["name"].casefold() == name.casefold()), None)
        if same is not None:
            raise ValueError(f"slot {name}: a slot is already named {same} (names must differ by more than case)")
        for g in groups:
            if groups.count(g) > 1:
                raise ValueError(f"slot {name}: group {g} is named twice")
            owner = next((s["name"] for s in self._slots if g in s["groups"]), None)
            if owner is not None:
                raise ValueError(f"slot {name}: group {g} is already in slot {owner}; a group goes in one slot")
        self._slots.append({"name": name, "groups": groups})

    def inside(self, inner: Any, outer: Any, *, fit: Any = FITS, margin: Any = 0.002, ends: str = "open") -> None:
        """Say that `inner` stays inside `outer`, by at least `margin` metres, and how it fits there: fit="worn" for
        clothes over a body, "set" for a part set into a solid (a core, a peg, a spring), "held" for a part held in a
        hollow (bottles in a crate, a drawer in a chest). Inner and outer are each a group's name, a part's handle, or
        a list of them. The build warns of each place where inner shows through outer, at rest and in each pose of
        the test clip, or at rest nearer to its surface than the margin. Hinges and slides are checked where they
        rest. What leaves through an opening is not a fault. The flat ends of an outer tube, stem, loft, sweep,
        cylinder or revolve count as openings, like a sleeve's; ends="closed" makes them walls, as on a case."""
        if fit is FITS or fit not in FITS.words:
            raise ValueError(("inside() needs fit=" if fit is FITS else f"inside(fit=) is one of three, not {fit!r}") +
                             ": 'worn' for clothes over a body, 'set' for a part set into a solid (a core, a peg, a "
                             "spring), 'held' for a part held in a hollow (bottles in a crate, a drawer in a chest)")
        margin = _plain(margin)
        if not _is_number(margin) or not math.isfinite(margin) or margin < 0:
            raise ValueError(f"inside(margin=) must be a finite number of metres, 0 or more, not {margin!r}")
        if ends not in ("open", "closed"):
            raise ValueError(f"inside(ends=) is 'open' or 'closed', not {ends!r}")
        rec: dict[str, Any] = {}
        for side, given in (("inner", inner), ("outer", outer)):
            given = list(given) if isinstance(given, (list, tuple)) else [given]
            if not given or not all(isinstance(g, (str, PartRef)) for g in given):
                raise ValueError(f"inside({side}=) takes a group's name, a part's handle, or a list of them")
            if any(isinstance(g, PartRef) and g._owner is not self._token for g in given):
                raise ValueError(f"inside({side}=) must be a part of {self.name!r}: a part's handle works only in the "
                                 "asset that made it")
            rec[side] = [_name("group", g) if isinstance(g, str) else self._own(g) for g in given]
        if len(self._inside) == LIMITS["inside"]:
            raise ValueError(f"inside() was called more than {LIMITS['inside']} times: name several groups in one "
                             "call, as a list")
        self._inside.append({**rec, "fit": fit, "margin": float(margin), "ends": ends})

    def skin(self, groups: Any = None, *, smooth: bool = False, rigid: Any = None, over: Any = None) -> None:
        """How groups of parts on bones are weighted (a proposal). smooth=True: bounded biharmonic weights
        solved along each group's surface, so one mesh can bend across several joints; with no groups, every group
        not named in another skin() call. rigid=bone: every vertex of the groups on that one bone, weight 1, for
        hard gear (a boot, a helmet) that must not bend. over="arms" takes weights from the named body groups under
        the garment, filling gaps along the cloth. Groups named nowhere keep the joint-planes rule. Smooth and
        transfer weights need the extra 'skin': uv pip install --python "<the Python that runs Greenware>"
        "libigl>=2.6"."""
        if over is not None and (groups is None or rigid is not None or smooth is not False):
            raise ValueError("skin(over=) needs a garment group and a body group alone, as "
                             "asset.skin('sleeve', over='arm'). Put rigid or smooth rules on other groups")
        if over is None and (smooth is True) == (rigid is not None):
            raise ValueError("skin() takes smooth=True or rigid=bone, one of them: smooth for what bends, rigid "
                             "for hard gear that stays on one bone")
        if smooth is not True and smooth is not False:
            raise ValueError(f"skin(smooth=) is True or False, not {smooth!r}")
        rec: dict[str, Any] = {"rule": "transfer" if over is not None else "smooth" if smooth else "rigid"}
        if over is not None:
            body = list(over) if isinstance(over, (list, tuple)) else [over]
            if not body or not all(isinstance(g, str) for g in body):
                raise ValueError("skin(over=) takes the name of the body group under the garment, or a list of them")
            rec["over"] = [_name("group", g) for g in body]
        if groups is not None:
            given = list(groups) if isinstance(groups, (list, tuple)) else [groups]
            if not given or not all(isinstance(g, str) for g in given):
                raise ValueError("skin() takes a group's name, or a list of them")
            rec["groups"] = [_name("group", g) for g in given]
        if rigid is not None:
            if isinstance(rigid, BoneRef):
                rec["bone"] = self._own_bone(rigid)
            elif isinstance(rigid, str):
                rec["bone"] = _name("bone", rigid)
            else:
                raise ValueError("skin(rigid=) takes a bone this asset made with bone(), or a bone's name")
        if len(self._skin) == LIMITS["skin"]:
            raise ValueError(f"skin() was called more than {LIMITS['skin']} times: name several groups in one call, "
                             "as a list")
        self._skin.append(rec)

    def gameplay(self, *, surface: Any = None, mass_kg: Any = None, project: Any = None, damage: Any = None) -> None:
        """Gameplay data: a surface name for each group (wood, metal, foliage), for sound and impacts; the asset's
        mass in kilograms; and a project's own data, as {namespace: plain JSON}, carried for the project's own
        tools (Greenware's importers keep it and report it as not read). For a rigid object use
        damage={"intact": ["lid"], "broken": ["splinters"]}. The first state is visible at first.
        Groups outside the lists stay visible, and collision stays shared. Given once."""
        if self._gameplay is not None:
            raise ValueError("gameplay() was already given for this asset")
        out: dict[str, Any] = {}
        if surface is not None:
            if not isinstance(surface, dict) or not surface:
                raise ValueError("gameplay(surface=) is a dict of group names to surface names, such as "
                                 "{'body': 'wood'}")
            out["surface"] = {_name("group", g): s for g, s in surface.items()}
        if mass_kg is not None:
            mass_kg = _plain(mass_kg)
            if not _is_number(mass_kg) or not math.isfinite(mass_kg) or mass_kg <= 0:
                raise ValueError(f"gameplay(mass_kg=) must be a finite number of kilograms above 0, not {mass_kg!r}")
            out["mass_kg"] = float(mass_kg)
        if project is not None:
            if not isinstance(project, dict) or not project:
                raise ValueError("gameplay(project=) is a dict of namespaces to the project's own data, such as "
                                 "{'studio': {'loot': 'crate_small'}}")
            try:
                out["project"] = json.loads(json.dumps(project, allow_nan=False))
            except (TypeError, ValueError) as e:
                raise ValueError(f"gameplay(project=) must be plain JSON: {e}") from None
        if damage is not None:
            if not isinstance(damage, dict) or len(damage) < 2:
                raise ValueError("gameplay(damage=) needs two or more states, such as "
                                 "{'intact': ['lid'], 'broken': ['pieces']}")
            out["damage"] = []
            for state, groups in damage.items():
                if not isinstance(state, str) or not re.fullmatch("[a-z][a-z0-9_]{0,31}", state):
                    raise ValueError(f"damage state {state!r} needs a lowercase letter first, then lowercase letters, "
                                     "digits or underscores, at most 32 characters")
                if not isinstance(groups, (list, tuple)) or not groups:
                    raise ValueError(f"damage state {state} needs a nonempty list of groups")
                out["damage"].append({"name": _name("damage", state),
                                      "groups": [_name("group", g) for g in groups]})
        if not out:
            raise ValueError("gameplay() needs surface=, mass_kg= or project= for metadata, or damage= for states")
        self._gameplay = out

    def behaviour(self, name: str, *, reference_height: float | None = None, root=None, tip=None,
                  root_height: float | None = None) -> None:
        """Declare wind, far-level sliding or a colour multiplier from root to tip.

        Heights are in metres. The ramp starts at root_height (default the bottom
        of level 0) and reaches tip after reference_height (default full height).
        Give both colours as sRGB hex or three linear channels. Alpha is unchanged.
        """
        from greenware.record.schema import RampBehaviour, SlideBehaviour, WindBehaviour

        if name == "colour_ramp":
            if root is None or tip is None:
                raise ValueError("colour_ramp needs both root and tip colours, e.g. root='#603020', tip='#fff8d0'")
            def rgb(value):
                colour = _material_color(value)
                if colour[3] != 1:
                    raise ValueError("colour_ramp keeps material alpha. Give opaque root and tip colours")
                return colour[:3]
            declaration = RampBehaviour(name=name, root=rgb(root), tip=rgb(tip), root_height=root_height,
                                        reference_height=reference_height)
        elif any(value is not None for value in (root, tip, root_height)):
            raise ValueError("root, tip and root_height belong to colour_ramp")
        elif name == "level_slide":
            if reference_height is not None:
                raise ValueError("reference_height belongs to wind or colour_ramp. Use behaviour('level_slide') on its own")
            declaration = SlideBehaviour(name=name)
        else:
            declaration = WindBehaviour(name=name, reference_height=reference_height)
        if name in self._behaviours:
            raise ValueError(f"{name} behaviour already declared")
        self._behaviours[name] = declaration.model_dump(exclude_none=True)

    def targets(self, *, cover_by_band=None, triangles=None, max_gap_m=None, closed=None, palette=None,
                texels_per_metre=None, warn=()) -> None:
        """Set the program's targets. Triangle budgets are indexed by level, gaps are in metres,
        and cover_by_band is the allowed fractional difference from level zero in each 10 cm cover band: one share
        for every far level, or a share by far level, {1: 0.10, 2: 0.30}, judging only the levels it names.
        Give closed a group or list of groups, palette=True to enforce palette(), and texels_per_metre
        the (lowest, highest) acceptable density across all mapped parts. List advisory targets in warn."""
        from greenware.author.targets import target_spec

        added = target_spec(cover_by_band=cover_by_band, triangles=triangles, max_gap_m=max_gap_m,
                            closed=closed, palette=palette, texels_per_metre=texels_per_metre, warn=warn)
        current = self._targets or {}
        duplicates = (current.keys() & added.keys()) - {"warn"}
        if duplicates:
            raise ValueError(f"targets already given: {', '.join(sorted(duplicates))}")
        self._targets = {**current, **added}
        if "warn" in self._targets:
            self._targets["warn"] = [*current.get("warn", []), *added.get("warn", [])]

    def unwrap(self, groups: Any, *, texels_per_metre: Any, size: Any = None, within: Any = 0.1,
               mesh_uvs: str = "keep") -> None:
        """Lay these groups' parts flat into one square image together, so a texture lies on them at
        `texels_per_metre`. Seams fall where the surface creases: a flat face is one piece, laid flat exactly; a
        curved one is cut as little as it can be. `size` is the image's side in texels, a power of two; without it
        Greenware chooses the smallest that holds them. Every level uses the same image. measure reports the density
        each group gets, and warns outside `within`, a share either side. mesh() parts keep their own UVs unless
        mesh_uvs="unwrap". Needs the unwrap extra (xatlas). One UV set: none is made for baked light."""
        if isinstance(groups, str) or not isinstance(groups, (list, tuple)) or not groups:
            raise ValueError("unwrap(groups=) takes a list of group names, such as ['wall', 'roof']")
        groups = [_name("group", g) for g in groups]
        named = {g for u in self._unwrap for g in u["groups"]}
        for g in groups:
            if g in named or groups.count(g) > 1:
                raise ValueError(f"unwrap: {g} is named twice; each group is laid into one image")
        tpm = _plain(texels_per_metre)
        if not _is_number(tpm) or not math.isfinite(tpm) or tpm <= 0:
            raise ValueError(f"unwrap(texels_per_metre=) must be a number above 0, such as 256, not {tpm!r}")
        rec: dict[str, Any] = {"groups": groups, "texels_per_metre": float(tpm)}
        if size is not None:
            size = _plain(size)
            if (isinstance(size, bool) or not isinstance(size, int) or size < 16 or size > LIMITS["texture_dim"]
                    or size & (size - 1)):
                raise ValueError(f"unwrap(size=) is a power of two from 16 to {LIMITS['texture_dim']}, such as 1024, "
                                 f"not {size!r}; leave it out and Greenware chooses one from the density")
            rec["size"] = size
        within = _plain(within)
        if not _is_number(within) or not 0 < within < 1:
            raise ValueError(f"unwrap(within=) is a share above 0 and below 1, such as 0.1 for ten per cent, "
                             f"not {within!r}")
        if within != 0.1:
            rec["within"] = float(within)
        if mesh_uvs not in ("keep", "unwrap"):
            raise ValueError(f"unwrap(mesh_uvs=) is 'keep' or 'unwrap', not {mesh_uvs!r}")
        if mesh_uvs != "keep":
            rec["mesh_uvs"] = mesh_uvs
        self._unwrap.append(rec)

    def palette(self, slots: dict) -> None:
        """Check material and map colours with their finishes. Each slot gives color, roughness and metallic.
        Share the slots in declare.family(). A miss warns unless targets(palette=True) asks for a refusal."""
        from greenware.record.schema import PaletteSlot

        if self._palette is not None:
            raise ValueError("give the asset its palette only once")
        if not isinstance(slots, dict) or not slots:
            raise ValueError("palette needs named slots, each with color, roughness and metallic")
        made = {}
        for name, item in slots.items():
            _name("palette slot", name)
            if not isinstance(item, dict) or set(item) != {"color", "roughness", "metallic"}:
                raise ValueError(f"palette slot {name!r} needs color, roughness and metallic")
            slot = PaletteSlot(color=_material_color(item["color"]), roughness=item["roughness"],
                               metallic=item["metallic"])
            made[name] = slot.model_dump(mode="json")
        self._palette = made

    def atlas(self, name: str, images: dict, *, gutter: int = 4, replace: dict | None = None,
              mr_maps: dict | None = None, normal_maps: dict | None = None, occlusion_maps: dict | None = None,
              normal_scale=None, occlusion_strength=None, metallic=None, roughness=None, double_sided=None,
              alpha_mode=None, alpha_cutoff=None, glow=None, glow_strength=None) -> str:
        """Pack a family's named base images into one material. Choose a region on part() or parts().
        An optional mr_maps gives each region a metallic-roughness map at the same size. replace swaps
        selected base images at their existing size without moving UVs. Give this call in a shared module."""
        from greenware.author.atlas import pack_maps

        plan, base_map, mr_map, normal_map, occlusion_map = pack_maps(
            images, gutter=gutter, replace=replace, mr_maps=mr_maps, normal_maps=normal_maps,
            occlusion_maps=occlusion_maps)

        self.material(name, base_map=base_map, mr_map=mr_map, metallic=metallic, roughness=roughness,
                      normal_map=normal_map, normal_scale=normal_scale, occlusion_map=occlusion_map,
                      occlusion_strength=occlusion_strength, double_sided=double_sided, alpha_mode=alpha_mode,
                      alpha_cutoff=alpha_cutoff,
                      glow=glow, glow_strength=glow_strength)
        self._materials[name]["atlas"] = plan
        return name

    def material(
        self,
        name: str,
        *,
        base_color: Any = None,
        metallic: Any = None,
        roughness: Any = None,
        double_sided: bool | None = None,
        alpha_mode: str | None = None,
        alpha_cutoff: Any = None,
        base_map: Any = None,
        mr_map: Any = None,
        normal_map: Any = None,
        normal_scale: Any = None,
        occlusion_map: Any = None,
        occlusion_strength: Any = None,
        glow: Any = None,
        glow_strength: Any = None,
    ) -> str:
        """Define an authored PBR material for this asset, returning its name.

        - `base_color`: linear RGBA (r, g, b) or (r, g, b, a) in [0, 1], or an sRGB hex string '#RRGGBB' / '#RRGGBBAA'.
        - `metallic`, `roughness`: floats in [0, 1].
        - `glow`: linear RGB in [0, 1] or an sRGB '#RRGGBB'. `glow_strength` scales that light, default 1.
        - `double_sided`: draw both faces when True.
        - `alpha_mode`: 'OPAQUE', 'MASK' or 'BLEND'; `alpha_cutoff` (0..1) applies to 'MASK'.
        - Maps take PNG bytes, a PIL Image or a NumPy image. Supply sRGB colour in base_map and linear data elsewhere.
        - normal_map uses tangent-space RGB, +Y up: green above 128 faces the picture's first row. normal_scale controls X and Y before normalization.
        - occlusion_map reads red. To pack linear occlusion, roughness and metal, reuse the image as mr_map.
          occlusion_strength blends from no effect at 0 to full at 1. Both controls default to 1.
        """
        name = _name("material", name)
        if name in self._materials:
            raise ValueError(f"material {name!r} was already defined for this asset")
        rec: dict[str, Any] = {}
        if base_color is not None:
            rec["base_color"] = _material_color(base_color)
        if glow is not None:
            rgb = _plain(glow)
            if isinstance(rgb, str) and len(rgb) == 7 and rgb.startswith("#"):
                try:
                    rgb = _material_color(rgb)[:3]
                except ValueError:
                    raise ValueError(f"material {name}: glow needs a six-digit hex colour like '#ffc100'") from None
            if not (isinstance(rgb, list) and len(rgb) == 3
                    and all(_is_number(c) and 0. <= c <= 1. for c in rgb)):
                raise ValueError(f"material {name}: glow needs linear RGB in [0, 1] or '#RRGGBB'")
            rec["glow"] = [float(c) for c in rgb]
            s = 1. if glow_strength is None else _plain(glow_strength)
            if not _is_number(s) or not 0. <= s <= float(np.finfo(np.float32).max):
                raise ValueError(f"material {name}: glow_strength must be a finite non-negative float32 number")
            rec["glow_strength"] = float(s)
        elif glow_strength is not None:
            raise ValueError(f"material {name}: give glow=(r, g, b) with glow_strength")
        if metallic is not None:
            m = _plain(metallic)
            if not _is_number(m) or not (math.isfinite(m) and 0.0 <= float(m) <= 1.0):
                raise ValueError(f"material {name}: metallic must be a number in [0, 1]")
            rec["metallic"] = float(m)
        if roughness is not None:
            r = _plain(roughness)
            if not _is_number(r) or not (math.isfinite(r) and 0.0 <= float(r) <= 1.0):
                raise ValueError(f"material {name}: roughness must be a number in [0, 1]")
            rec["roughness"] = float(r)
        if double_sided is not None:
            if not isinstance(double_sided, bool):
                raise ValueError(f"material {name}: double_sided must be true or false")
            rec["double_sided"] = double_sided
        if alpha_cutoff is not None and alpha_mode is None:
            raise ValueError(f"material {name}: alpha_cutoff only applies to a cut-out: add alpha_mode='MASK'")
        if alpha_mode is not None:
            if isinstance(alpha_mode, str):
                alpha_mode = alpha_mode.strip().upper()  # 'blend' and 'Blend' are the same choice
            if alpha_mode not in ("OPAQUE", "MASK", "BLEND"):
                raise ValueError(f"material {name}: alpha_mode is 'OPAQUE', 'MASK' or 'BLEND' (in any case), "
                                 f"not {alpha_mode!r}")
            rec["alpha_mode"] = alpha_mode
        if alpha_cutoff is not None:
            if alpha_mode != "MASK":
                raise ValueError(f"material {name}: alpha_cutoff requires alpha_mode='MASK'")
            c = _plain(alpha_cutoff)
            if not _is_number(c) or not (math.isfinite(c) and 0.0 <= float(c) <= 1.0):
                raise ValueError(f"material {name}: alpha_cutoff must be a number in [0, 1]")
            rec["alpha_cutoff"] = float(c)
        if normal_scale is not None:
            scale = _plain(normal_scale)
            if normal_map is None:
                raise ValueError(f"material {name}: give normal_map with normal_scale")
            if not _is_number(scale) or not 0. <= scale <= float(np.finfo(np.float32).max):
                raise ValueError(f"material {name}: normal_scale must be a finite non-negative float32 number")
            rec["normal_scale"] = float(scale)
        if occlusion_strength is not None:
            strength = _plain(occlusion_strength)
            if occlusion_map is None:
                raise ValueError(f"material {name}: give occlusion_map with occlusion_strength")
            if not _is_number(strength) or not 0. <= strength <= 1.:
                raise ValueError(f"material {name}: occlusion_strength must be a number in [0, 1]")
            rec["occlusion_strength"] = float(strength)
        # Encode once for shared ORM images. Any failure leaves the binary store unchanged.
        maps = {"base_map": base_map, "mr_map": mr_map, "normal_map": normal_map, "occlusion_map": occlusion_map}
        encoded = {}
        start = len(self._binary._buf)
        try:
            for channel, source in maps.items():
                if source is None:
                    continue
                if id(source) not in encoded:
                    encoded[id(source)] = _encode_texture(source, f"material {name} {channel}")
                raw = encoded[id(source)]
                if channel == "normal_map":
                    _require_rgb_normal(source, raw, f"material {name} normal_map")
                rec[channel] = self._binary.add_bytes(raw)
        except Exception:
            del self._binary._buf[start:]
            self._binary._by_key = {k: v for k, v in self._binary._by_key.items() if v[0] < start}
            raise
        self._materials[name] = rec
        return name

    def binary_bytes(self) -> bytes:
        """Raw bytes of <asset>.parts.bin when the asset uses mesh() or embedded textures, else empty."""
        _, blob = self._binary.finish(self.name)
        return blob

    def to_record(self, *, source: str, params: dict[str, Any]) -> dict[str, Any]:
        """The parts record: plain data, written to name.parts.json. Functions given for colours or values are called
        here, on each part's vertices at every level that draws it, and their answers go into the record."""
        binary_meta, _ = self._binary.finish(self.name)
        out: dict[str, Any] = {
            "greenware": "parts-2",
            "asset": self.name,
            "source": source,
            "params": params,
            "frame": {"units": "m", "up": "+z", "front": "-y"},
            "parts": [dict(p) for p in self._parts],
        }
        if binary_meta is not None:
            out["binary"] = binary_meta
        if self._materials:
            out["materials"] = json.loads(json.dumps(self._materials))
        if self._palette:
            out["palette"] = json.loads(json.dumps(self._palette))
        if self._attachments:
            out["attachments"] = [dict(a) for a in self._attachments]
        if self._levels is not None:
            out["levels"] = {**self._levels, "rules": dict(self._levels["rules"])}
        if self._collision:
            out["collision"] = [{"groups": list(c["groups"]), "shape": c["shape"]} for c in self._collision]
        if self._colliders:
            out["colliders"] = json.loads(json.dumps(self._colliders))
        if self._inside:
            out["inside"] = json.loads(json.dumps(self._inside))
        if self._skin:
            out["skin"] = json.loads(json.dumps(self._skin))
        if self._gameplay is not None:
            out["gameplay"] = json.loads(json.dumps(self._gameplay))
        if self._bones:
            out["bones"] = [dict(b) for b in self._bones]
        if self._clips:
            out["clips"] = json.loads(json.dumps(self._clips))
        if self._slots:
            out["slots"] = [{"name": s["name"], "groups": list(s["groups"])} for s in self._slots]
        if self._behaviours:
            out["behaviours"] = [dict(b) for b in self._behaviours.values()]
        if self._targets is not None:
            out["targets"] = json.loads(json.dumps(self._targets))
        if self._unwrap:
            out["unwrap"] = json.loads(json.dumps(self._unwrap))
        if self._functions:
            # A function cannot go into a record: what each gave, at each level that draws its part, does (M2-06).
            # This draws those parts, so it runs only where the program runs (run/child.py), after build(p).
            from greenware.draw.functions import evaluate

            evaluate(self, out, self._functions)
        return out

    def _has_functions(self) -> bool:
        """Whether a part's colours or a named value come from a function, called when the record is made."""
        return bool(self._functions)


def _material_color(value: Any) -> list[float]:
    if isinstance(value, str):
        from greenware.geom.ops import srgb_hex

        return list(srgb_hex(value))
    vals = _plain(value)
    if not isinstance(vals, list) or len(vals) not in (3, 4) or not all(_is_number(c) for c in vals):
        raise ValueError("base_color must be (r, g, b), (r, g, b, a) in [0, 1], or '#RRGGBB'")
    rgba = [float(c) for c in vals] + ([1.0] if len(vals) == 3 else [])
    if not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in rgba):
        raise ValueError("base_color channels must be finite numbers in [0, 1]")
    return rgba


def _require_rgb_normal(source, raw: bytes, label: str) -> None:
    from PIL import Image

    if not isinstance(source, (bytes, bytearray, memoryview, Image.Image)) and np.asarray(source).ndim != 3:
        raise ValueError(f"{label} requires an RGB or RGBA tangent-space image")
    with Image.open(BytesIO(raw)) as image:
        if image.mode not in ("RGB", "RGBA") or (isinstance(source, Image.Image) and source.mode not in ("RGB", "RGBA")):
            raise ValueError(f"{label} requires an RGB or RGBA tangent-space image")


def _encode_texture(source: Any, label: str) -> bytes:
    from PIL import Image

    max_dim = LIMITS["texture_dim"]
    if isinstance(source, (bytes, bytearray, memoryview)):
        raw = bytes(source)
        try:
            with Image.open(BytesIO(raw)) as img:
                if img.format != "PNG":
                    raise ValueError(f"{label} bytes must be PNG format")
                w, h = img.size
                if img.is_animated:
                    raise ValueError(f"{label} requires a single PNG frame")
                img.verify()
            # CRC checks alone do not verify the pixel stream.
            if 1 <= w <= max_dim and 1 <= h <= max_dim:
                with Image.open(BytesIO(raw), formats=("PNG",)) as img:
                    img.load()
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"{label} is not a valid PNG image: {exc}") from None
        if not (1 <= w <= max_dim and 1 <= h <= max_dim):
            raise ValueError(f"{label} dimensions {w}x{h} exceed the {max_dim}x{max_dim} limit")
        return raw

    if isinstance(source, Image.Image):
        img = source
    else:
        arr = np.asarray(source)
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"{label} array must have shape (H, W), (H, W, 3) or (H, W, 4)")
        if np.issubdtype(arr.dtype, np.floating):
            if not np.all(np.isfinite(arr)) or float(arr.min()) < 0.0 or float(arr.max()) > 1.0:
                raise ValueError(f"{label} float array values must be finite numbers in [0, 1]")
            arr = np.rint(arr * 255.0).astype(np.uint8)
        elif arr.dtype != np.uint8:
            raise ValueError(f"{label} array must be uint8 or floating-point in [0, 1]")
        mode = "RGBA" if arr.shape[2] == 4 else "RGB"
        img = Image.fromarray(np.ascontiguousarray(arr), mode=mode)

    w, h = img.size
    if not (1 <= w <= max_dim and 1 <= h <= max_dim):
        raise ValueError(f"{label} dimensions {w}x{h} exceed the {max_dim}x{max_dim} limit")
    buf = BytesIO()
    img.convert("RGBA" if "A" in img.getbands() else "RGB").save(buf, format="PNG", compress_level=6)
    return buf.getvalue()
