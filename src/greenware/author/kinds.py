"""Part kinds: plain descriptions that Greenware's drawers turn into triangles.

A shape is data only. Sizes are metres, angles degrees, in the program's frame (Z up, front -Y).
"""
from __future__ import annotations

import math
import re
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from greenware.record.edges import EDGE_TURN_DEG
from greenware.record.limits import LIMITS

_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
_COMPUTED_VALUES = ("phase", "kind", "part", "slide")


def _vec(v: Any, n: int = 3) -> list[float] | None:
    if v is None:
        return None
    out = [float(x) for x in (v.tolist() if hasattr(v, "tolist") else v)]
    if len(out) != n:
        raise ValueError(f"expected {n} numbers, got {len(out)}")
    return out


@dataclass(frozen=True)
class Shape:
    """One part's shape: a kind, its settings, and an optional place within the part."""

    kind: str
    params: dict[str, Any]
    at: list[float] | None = None
    turn: list[float] | None = None
    operands: tuple["Shape", ...] = field(default_factory=tuple)
    _binary: dict[str, Any] | None = field(default=None, repr=False, compare=False)

    def to_record(self, store: Any = None) -> dict[str, Any]:
        # A record may be edited and reused independently of its source.
        # Mesh arrays stay in the binary store, outside these settings.
        params = deepcopy(self.params)
        if self._binary is not None:
            if store is None:
                raise ValueError("mesh() shapes carry binary buffers and must be added to an Asset")
            for key, spec in self._binary.items():
                if key == "values":
                    params["values"] = {
                        vname: store.add_array(arr, dtype="f4") for vname, arr in spec.items()
                    }
                else:
                    arr, dtype = spec
                    params[key] = store.add_array(arr, dtype=dtype)
        rec: dict[str, Any] = {"kind": self.kind, "params": params}
        if self.at is not None:
            rec["at"] = self.at.copy()
        if self.turn is not None:
            rec["turn"] = self.turn.copy()
        if self.operands:
            rec["operands"] = [o.to_record(store=store) for o in self.operands]
        return rec


def box(x: float, y: float, z: float, *, radius: float = 0.0, at: Any = None, turn: Any = None) -> Shape:
    """A centred box of overall size x by y by z metres, with an optional radius on all its edges and corners."""
    for name, v in (("x", x), ("y", y), ("z", z)):
        if not float(v) > 0:
            raise ValueError(f"box {name} must be greater than 0")
    size = [float(x), float(y), float(z)]
    if (isinstance(radius, (bool, np.bool_)) or not isinstance(radius, (int, float, np.integer, np.floating))
            or not math.isfinite(radius) or not 0 <= radius <= min(size) / 2):
        raise ValueError("box radius must be from 0 to half its shortest side")
    params = {"size": size}
    if radius:
        params["radius"] = float(radius)
    return Shape("box", params, _vec(at), _vec(turn))


AXES = ("+x", "-x", "+y", "-y", "+z", "-z")


def _axis(axis: str) -> str:
    if axis not in AXES:
        raise ValueError(f"axis must be one of {', '.join(AXES)}, not {axis!r}")
    return axis


def _positive(kind: str, **values: float) -> None:
    for name, v in values.items():
        if not float(v) > 0:
            raise ValueError(f"{kind} {name} must be greater than 0")


def cylinder(radius: float, length: float, *, axis: str = "+z", sides: int | None = None, at: Any = None,
             turn: Any = None) -> Shape:
    """A round bar from its foot, at its place, to its tip, `length` metres along `axis`. Unless `sides`
    is given, the sides follow the radius: no side strays more than 0.5 mm from the true circle, up to a radius of
    about 6.6 m. A wider one is drawn with 256 sides, and the build warns how far it strays."""
    _positive("cylinder", radius=radius, length=length)
    params: dict[str, Any] = {"radius": float(radius), "length": float(length), "axis": _axis(axis)}
    if sides is not None:
        params["sides"] = _count("cylinder", "sides", sides, 3)
    return Shape("cylinder", params, _vec(at), _vec(turn))


def _outline(o: Any, kind: str = "loft") -> list:
    o = o.tolist() if hasattr(o, "tolist") else list(o)
    if len(o) == 2 and all(isinstance(x, (int, float)) for x in o):
        _positive(f"{kind} outline", width=o[0], height=o[1])
        return [float(o[0]), float(o[1])]
    points = [[float(x), float(y)] for x, y in o]
    if len(points) < 3:
        raise ValueError(f"a {kind} outline needs 3 or more points")
    if len(points) > LIMITS["outline_points"]:
        raise ValueError(f"a {kind} outline has {len(points)} points; at most {LIMITS['outline_points']}")
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])) / 2
    if not area > 0:
        raise ValueError(f"a {kind} outline's points must run counter-clockwise")
    return points


def _corners(outline: list) -> int:
    return 4 if isinstance(outline[0], float) else len(outline)


def _crease(kind: str, angle: float) -> float:
    if (isinstance(angle, (bool, np.bool_)) or not isinstance(angle, (int, float, np.integer, np.floating))
            or not 0 <= angle <= 180):
        raise ValueError(f"{kind} crease_deg must be degrees from 0 to 180")
    return float(angle)


def _up_vec(kind: str, up: Any) -> list[float]:
    v = _vec(up)
    assert v is not None
    if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] <= 1e-18:
        raise ValueError(f"{kind} up must be a non-zero 3D direction")
    return v


def panel(outline: Any, *, axis: str = "+z", at: Any = None, turn: Any = None) -> Shape:
    """A single one-sided flat face filling a 2D outline, facing `axis`.

    `outline` is a (width, height) rectangle or counter-clockwise polygon, as in `loft`.
    An n-corner outline draws n - 2 triangles with no back face or rim."""
    return Shape("panel", {"outline": _outline(outline, "panel"), "axis": _axis(axis)}, _vec(at), _vec(turn))


def loft(outlines: Any, length: float | None = None, *, axis: str = "+z", path: Any = None,
         up: Any = None, crease_deg: float | None = None, at: Any = None, turn: Any = None) -> Shape:
    """A solid through cross-sections along a straight length or at specified 3D path points.

    Use `length` with `axis` for evenly spaced outlines; one outline makes a straight bar. Or use `path`
    with one point per outline: the section turns with the path, like a sweep. Where it starts level,
    the outline's y is up (+Z); where it starts straight up or down, it is +Y. Give `up` as a 3D direction
    to set the outline's starting y explicitly without any jump near upright.
    Each outline is a centred (width, height) rectangle or a counter-clockwise polygon. All must have
    the same number of corners. `crease_deg` smooths faces joined at angles up to that threshold (0 to 180).
    Omitting it keeps the outline edges sharp."""
    if (path is None) == (length is None):
        raise ValueError("give loft either length or path")
    shapes = [_outline(o) for o in outlines]
    if not shapes:
        raise ValueError("a loft needs at least one outline")
    if len({_corners(s) for s in shapes}) != 1:
        raise ValueError("every loft outline needs the same number of corners")
    if path is None:
        if up is not None:
            raise ValueError("loft with length uses axis; leave out up")
        _positive("loft", length=length)
        params = {"outlines": shapes if len(shapes) > 1 else shapes * 2, "length": float(length), "axis": _axis(axis)}
    else:
        if axis != "+z":
            raise ValueError("loft with path follows the path's directions; leave out axis")
        points = _points("loft", "path", path, 3)
        if len(points) != len(shapes) or len(points) < 2:
            raise ValueError("loft needs one path point per outline, and at least two outlines")
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        if steps.min() <= 1e-9:
            raise ValueError(f"loft path points {int(steps.argmin())} and {int(steps.argmin()) + 1} are in the same place")
        params = {"outlines": shapes, "path": points}
        if up is not None:
            params["up"] = _up_vec("loft", up)
    if crease_deg is not None:
        params["crease_deg"] = _crease("loft", crease_deg)
    return Shape("loft", params, _vec(at), _vec(turn))


# Round parts, sweeps and revolved profiles (M1-02), taken with credit from Antigravity's bad70d8.

def _count(kind: str, name: str, value: Any, minimum: int) -> int:
    """A whole number of sides, rings or segments, from `minimum` to the limit."""
    most = LIMITS["round_sides"]
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer)) or int(value) != value \
            or not minimum <= int(value) <= most:
        raise ValueError(f"{kind} {name} must be a whole number from {minimum} to {most}")
    return int(value)


def _points(kind: str, what: str, points: Any, size: int) -> list[list[float]]:
    raw = points.tolist() if hasattr(points, "tolist") else list(points)
    out = []
    for p in raw:
        p = p.tolist() if hasattr(p, "tolist") else list(p)
        if len(p) != size or not all(isinstance(c, (int, float)) and math.isfinite(c) for c in p):
            raise ValueError(f"each {kind} {what} point must be {size} finite numbers")
        out.append([float(c) for c in p])
    if len(out) > LIMITS["outline_points"]:
        raise ValueError(f"a {kind} {what} has {len(out)} points; at most {LIMITS['outline_points']}")
    return out


def _sized(shape: Shape) -> Shape:
    """The shape, if its drawer would make no more triangles than one part may have."""
    from greenware.draw.curved import triangles

    n, most = triangles(shape.kind, shape.params), LIMITS["part_triangles"]
    if n > most:
        raise ValueError(f"this {shape.kind} would be drawn with about {n:,} triangles, past the {most:,} one "
                         "part may have; use fewer points, sides or rings, or less twist")
    return shape


def sphere(radius: float, *, rings: int | None = None, segments: int | None = None, at: Any = None,
           turn: Any = None) -> Shape:
    """A ball of `radius` metres, centred on its place. Unless `segments` (around) and `rings` (pole to pole)
    are given, they follow the radius as a cylinder's sides do."""
    _positive("sphere", radius=radius)
    return ellipsoid(radius, radius, radius, rings=rings, segments=segments, at=at, turn=turn)


def ellipsoid(rx: float, ry: float, rz: float, *, rings: int | None = None, segments: int | None = None,
              at: Any = None, turn: Any = None) -> Shape:
    """A rounded solid reaching `rx`, `ry` and `rz` metres from its place along X, Y and Z. Its poles are on Z."""
    _positive("ellipsoid", rx=rx, ry=ry, rz=rz)
    params: dict[str, Any] = {"radii": [float(rx), float(ry), float(rz)]}
    if rings is not None:
        params["rings"] = _count("sphere", "rings", rings, 2)
    if segments is not None:
        params["segments"] = _count("sphere", "segments", segments, 3)
    return _sized(Shape("sphere", params, _vec(at), _vec(turn)))


def capsule(radius: float, length: float, *, axis: str = "+z", sides: int | None = None, rings: int | None = None,
            at: Any = None, turn: Any = None) -> Shape:
    """A bar with round ends, from the tip of one end, at its place, to the tip of the other, `length` metres
    along `axis`; `length` is at least 2 * radius. `rings` counts each end's rings, from pole to equator."""
    _positive("capsule", radius=radius, length=length)
    if float(length) < 2 * float(radius):
        raise ValueError(f"a capsule's length ({float(length):g} m) must be at least 2 * radius "
                         f"({2 * float(radius):g} m): it runs from tip to tip")
    params: dict[str, Any] = {"radius": float(radius), "length": float(length), "axis": _axis(axis)}
    if sides is not None:
        params["sides"] = _count("capsule", "sides", sides, 3)
    if rings is not None:
        params["rings"] = _count("capsule", "rings", rings, 1)
    return _sized(Shape("capsule", params, _vec(at), _vec(turn)))


def sweep(outline: Any, path: Any, *, twist: Any = 0.0, scale: Any = None, closed: bool = False,
          up: Any = None, crease_deg: float | None = None, round_ends: Any = 0.0, fold: bool = False, at: Any = None,
          turn: Any = None) -> Shape:
    """A solid made by carrying `outline` along `path`, a line through points in the part's own frame.

    `outline` is a (width, height) rectangle centred on the path, or points running counter-clockwise. Where the
    path starts level, the outline's y is up (+Z); where it starts straight up or down, it is +Y, as a loft's.
    It may also be a list of outlines, one for each path point: each a list of points, all with as many points.
    A scalar `twist` is a total angle spread along the path. A list gives the absolute twist in degrees at each
    path point, interpolated along the segments. `scale` sizes the outline by one number, or by
    one entry per path point: a number, or a (width, depth) pair that sizes the outline's x and y apart.
    A `closed` path joins its last point back to its first. The closing segment holds the last angle, or you can
    repeat the first point with a final angle to turn again along that segment. The total angle relative to the
    first must turn the outline onto itself, such as 90 degrees for a square, so the ends meet.
    `crease_deg` smooths faces joined at angles up to that threshold, from 0 to 180. The default keeps the
    outline's edges sharp. `round_ends` rounds both open ends, reaching that many metres past the path's ends; a
    (start, end) pair rounds each by its own length, and 0 keeps an end flat. At each corner of the path the
    outline is mitred, so it keeps its width. A path that bends more tightly than the outline is wide is refused
    when the part is drawn, unless `fold` lets the inside of the bend meet in a crease, as a knee's does."""
    if not isinstance(closed, bool):
        raise ValueError("sweep closed must be True or False")
    listed = outline.tolist() if hasattr(outline, "tolist") else list(outline)
    outlines = [_outline(o, "sweep") for o in listed] if listed and np.ndim(listed[0]) == 2 else None
    points = _points("sweep", "path", path, 3)
    repeated = closed and len(points) > 3 and np.allclose(points[0], points[-1], rtol=0, atol=1e-12)
    if repeated:
        points = points[:-1]  # the first point repeated at the end: the loop closes itself
    least = 3 if closed else 2
    if len(points) < least:
        raise ValueError(f"a {'closed ' if closed else ''}sweep path needs {least} or more points")
    steps = np.linalg.norm(np.diff(np.array(points + (points[:1] if closed else [])), axis=0), axis=1)
    if not steps.min() > 1e-9:
        raise ValueError(f"sweep path points {int(steps.argmin())} and {(int(steps.argmin()) + 1) % len(points)} "
                         "are in the same place")
    if outlines is None:
        params: dict[str, Any] = {"outline": _outline(outline, "sweep"), "path": points}
    else:
        if len(outlines) != len(points) or len({len(o) for o in outlines}) != 1:
            raise ValueError(f"sweep outlines must be one for each of the {len(points)} path points, all with the "
                             "same number of corners")
        if scale is not None:
            raise ValueError("sweep takes scale or an outline for each path point, not both: size the outlines "
                             "themselves")
        params = {"outlines": outlines, "path": points}
    angles = twist.tolist() if hasattr(twist, "tolist") else twist
    if isinstance(angles, (list, tuple)):
        if len(angles) not in ({len(points), len(points) + 1} if repeated else {len(points)}) or not all(
                isinstance(a, (int, float)) and not isinstance(a, bool) and math.isfinite(a) for a in angles):
            raise ValueError(f"sweep twist must give one finite angle in degrees at each of the {len(points)} "
                             "path points, with a final angle allowed if the first point is repeated")
        params["twist"] = [float(angle) for angle in angles]
    elif angles:
        if not math.isfinite(float(angles)):
            raise ValueError("sweep twist must be a finite number of degrees")
        params["twist"] = float(angles)
    if crease_deg is not None:
        params["crease_deg"] = _crease("sweep", crease_deg)
    if up is not None:
        params["up"] = _up_vec("sweep", up)
    if scale is not None:
        s = scale.tolist() if hasattr(scale, "tolist") else scale
        if isinstance(s, (list, tuple)):
            values = [v.tolist() if hasattr(v, "tolist") else v for v in s]
            pairs = any(isinstance(v, (list, tuple)) for v in values)
            if pairs:
                values = [list(v) if isinstance(v, (list, tuple)) else [v, v] for v in values]
            values = [[float(x) for x in v] if pairs else float(v) for v in values]
            flat = [x for v in values for x in v] if pairs else values
            if (len(values) != len(points) or pairs and any(len(v) != 2 for v in values)
                    or not all(math.isfinite(v) and v > 0 for v in flat)):
                raise ValueError(f"sweep scale must be one number greater than 0, or one (width, depth) pair, for each "
                                 f"of the {len(points)} path points")
            params["scale"] = values
        else:
            if not (math.isfinite(float(s)) and float(s) > 0):
                raise ValueError("sweep scale must be a number greater than 0")
            params["scale"] = float(s)
    if closed:
        params["closed"] = True
    ends = round_ends.tolist() if hasattr(round_ends, "tolist") else round_ends
    ends = list(ends) if isinstance(ends, (list, tuple)) else [ends, ends]
    if ends != [0, 0]:
        from greenware.record.schema import check_round_ends

        check_round_ends(ends, closed)
        params["round_ends"] = [float(v) for v in ends]
    if not isinstance(fold, bool):
        raise ValueError("sweep fold must be True or False")
    if fold:
        params["fold"] = True
    return _sized(Shape("sweep", params, _vec(at), _vec(turn)))


def revolve(profile: Any, *, axis: str = "+z", angle: float = 360.0, sides: int | None = None,
            crease_deg: float | None = None, at: Any = None, turn: Any = None) -> Shape:
    """A solid made by turning a profile about `axis`, from its place. Each profile point is (r, z): r metres
    out from the axis, 0 or more, and z metres along it. Points on the axis close the solid there; a whole
    turn closes each end that is off the axis with a flat cap. A profile whose two ends lie off the axis at one
    height closes straight from its last point to its first, so it turns into a ring. A part turn runs `angle`
    degrees counter-clockwise about the axis, starting where a loft's outline x points (+X about Z), and is
    closed with flat faces at both sides. `sides` counts the sides of a whole turn; a part turn has its share,
    rounded up. `crease_deg` smooths faces joined at angles up to that threshold (0 to 180); omitting it keeps
    round circumferential shading (and 45-degree profile smoothing). Use `crease_deg=0` for flat faceted sides.
    A profile that, closed through the axis, crosses itself is refused when the part is drawn."""
    points = _points("revolve", "profile", profile, 2)
    if len(points) < 2 or any(p[0] < 0 for p in points):
        raise ValueError("a revolve profile needs 2 or more (r, z) points, each with r of 0 or more")
    if not float(angle) > 0 or float(angle) > 360:
        raise ValueError("revolve angle must be degrees, above 0 and at most 360")
    if _profile_area(points) <= 1e-12:
        raise ValueError("a revolve profile must enclose an area with the axis: its points cannot all lie on "
                         "the axis or on one line through it")
    params: dict[str, Any] = {"profile": points, "axis": _axis(axis)}
    if float(angle) != 360:
        params["angle"] = float(angle)
    if sides is not None:
        params["sides"] = _count("revolve", "sides", sides, 3)
    if crease_deg is not None:
        params["crease_deg"] = _crease("revolve", crease_deg)
    return _sized(Shape("revolve", params, _vec(at), _vec(turn)))


def _profile_area(points: list[list[float]]) -> float:
    """The area a profile encloses with the axis, closed through the axis at its ends."""
    loop = list(points)
    if not np.allclose(loop[0], loop[-1]):
        loop = [[0.0, loop[0][1]]] + loop + [[0.0, loop[-1][1]]]
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(loop, loop[1:] + loop[:1]))) / 2


def _bounded(shape: Shape) -> Shape:
    """The Boolean, if it holds closed shapes only, no more of them, nested no deeper, than one part may."""
    from greenware.record.schema import check_boolean

    check_boolean(shape)
    return shape


def cut(base: Shape, *tools: Shape, at: Any = None, turn: Any = None) -> Shape:
    """`base` with each of `tools` taken away, as closed meshes through manifold3d. Each shape keeps its
    own place; `at` and `turn` then place the result."""
    for t in (base, *tools):
        if not isinstance(t, Shape):
            raise TypeError("cut() takes shapes such as box(...)")
    if not tools:
        raise ValueError("cut needs at least one shape to take away")
    return _bounded(Shape("cut", {}, _vec(at), _vec(turn), (base, *tools)))


def join(base: Shape, *others: Shape, at: Any = None, turn: Any = None) -> Shape:
    """One solid made of `base` and each of `others`, as closed meshes through manifold3d. Each shape keeps its
    own place; `at` and `turn` then place the result. Shapes that do not touch stay separate pieces of one part.
    Each face keeps its own shape's named values and vertex colours."""
    # From M1-03, taken from Antigravity's bad70d8.
    for s in (base, *others):
        if not isinstance(s, Shape):
            raise TypeError("join() takes shapes such as box(...)")
    if not others:
        raise ValueError("join needs at least two shapes")
    return _bounded(Shape("join", {}, _vec(at), _vec(turn), (base, *others)))


def intersect(base: Shape, *others: Shape, at: Any = None, turn: Any = None) -> Shape:
    """The solid that `base` and every one of `others` share, as closed meshes through manifold3d. Each shape
    keeps its own place; `at` and `turn` then place the result. Shapes that share nothing are refused when the
    part is drawn."""
    # From M1-03, taken from Antigravity's bad70d8.
    for s in (base, *others):
        if not isinstance(s, Shape):
            raise TypeError("intersect() takes shapes such as box(...)")
    if not others:
        raise ValueError("intersect needs at least two shapes")
    return _bounded(Shape("intersect", {}, _vec(at), _vec(turn), (base, *others)))


def bevel(shape: Shape, width: float, *, edges: str = "all", angle: float = EDGE_TURN_DEG, segments: int = 2,
          at: Any = None, turn: Any = None) -> Shape:
    """`shape` with its outward edges cut back by `width` metres along each face, in one to three `segments`.

    It takes a box, cylinder, sweep, loft, closed mesh, or what a cut, join or intersect leaves. `edges` is "top",
    "bottom", "sides" or "all", as the shape is made, before any turn: a cylinder, loft or sweep runs from its bottom to
    its top, and the top of a mesh, or of what a Boolean leaves, is what faces up (+Z). Of those, the edges cut are the
    ones drawn sharp whose faces turn by `angle` degrees or more; a mesh's go by the angle alone. An inward corner stays
    sharp. Each far level has one segment fewer, then no bevel; over a Boolean it narrows, or goes, where it is too wide
    for that level. A width too large is refused when the part is drawn, with the largest that fits."""
    from greenware.record.schema import check_bevel

    if not isinstance(shape, Shape):
        raise TypeError("bevel() takes a shape such as box(...)")
    for name, value in (("width", width), ("angle", angle)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"bevel {name} must be a number")
    if isinstance(segments, np.integer):
        segments = int(segments)
    out = Shape("bevel", {"width": float(width), "edges": edges, "angle": float(angle), "segments": segments},
                _vec(at), _vec(turn), (shape,))
    check_bevel(out)
    return out


def fillet(shape: Shape, radius: float, *, edges: str = "all", angle: float = EDGE_TURN_DEG,
           at: Any = None, turn: Any = None) -> Shape:
    """Round selected edges of an exact solid. The radius is in metres. Requires the solids extra at draw time."""
    return _exact("fillet", shape, radius, edges, angle, at, turn)


def chamfer(shape: Shape, width: float, *, edges: str = "all", angle: float = EDGE_TURN_DEG,
            at: Any = None, turn: Any = None) -> Shape:
    """Trim both faces of each selected edge by width metres using an exact solid."""
    return _exact("chamfer", shape, width, edges, angle, at, turn)


def _exact(operation, shape, width, edges, angle, at, turn):
    from greenware.record.schema import check_bevel

    if not isinstance(shape, Shape):
        raise TypeError(f"{operation}() takes a shape such as box(...)")
    for name, value in (("radius" if operation == "fillet" else "width", width), ("angle", angle)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{operation} {name} must be a number")
    out = Shape("bevel", {"exact": operation, "width": float(width), "edges": edges, "angle": float(angle)},
                _vec(at), _vec(turn), (shape,))
    check_bevel(out)
    return out


def _bend_value(bend: float) -> float:
    if not abs(float(bend)) <= 360:
        raise ValueError("bend is degrees, from -360 to 360")
    return float(bend)


def _radius(kind: str, radius: Any) -> Any:
    if isinstance(radius, (list, tuple)) or hasattr(radius, "tolist"):
        foot, tip = (float(x) for x in (radius.tolist() if hasattr(radius, "tolist") else radius))
        if not (foot > 0 and tip >= 0):
            raise ValueError(f"{kind} radius (foot, tip) needs the foot greater than 0 and the tip 0 or more")
        return [foot, tip]
    _positive(kind, radius=radius)
    return float(radius)


def ribbon(length: float, width: float, *, profile: Any = None, bend: float = 0.0, at: Any = None,
           turn: Any = None) -> Shape:
    """A blade, such as a leaf: `width` across, growing `length` along its curve, facing its own -Y.
    `profile` gives its width as shares of `width` at even steps from foot to tip (a leaf by default; a
    0 at the tip makes a point). `bend` curls it in degrees over its length, positive toward local -Y."""
    _positive("ribbon", length=length, width=width)
    params: dict[str, Any] = {"length": float(length), "width": float(width)}
    if profile is not None:
        widths = [float(x) for x in (profile.tolist() if hasattr(profile, "tolist") else profile)]
        if len(widths) < 2 or min(widths) < 0 or max(widths) <= 0:
            raise ValueError("ribbon profile needs two or more widths of 0 or more, not all 0")
        params["profile"] = widths
    if bend:
        params["bend"] = _bend_value(bend)
    return Shape("ribbon", params, _vec(at), _vec(turn))


def stem(length: float, radius: Any, *, sides: Any = 3, bend: float = 0.0, at: Any = None,
         turn: Any = None) -> Shape:
    """A stalk growing `length` along its curve: three-sided by default, or `sides="round"`. `radius` is
    one number, or (foot, tip) to taper. A tip of 0 is a point. Positive `bend` curls it toward local -Y."""
    _positive("stem", length=length)
    params: dict[str, Any] = {"length": float(length), "radius": _radius("stem", radius)}
    if sides != 3:
        params["sides"] = sides if sides == "round" else _count("stem", "sides", sides, 3)
    if bend:
        params["bend"] = _bend_value(bend)
    return Shape("stem", params, _vec(at), _vec(turn))


def tube(length: float, radius: Any, *, bend: float = 0.0, at: Any = None, turn: Any = None) -> Shape:
    """A round tube growing `length` along its curve, closed at both ends: a limb, a pipe, a pot. `radius`
    is one number, or (foot, tip). Its sides follow the radius, as a cylinder's do. Positive `bend`
    curls it toward local -Y."""
    _positive("tube", length=length)
    params: dict[str, Any] = {"length": float(length), "radius": _radius("tube", radius)}
    if bend:
        params["bend"] = _bend_value(bend)
    return Shape("tube", params, _vec(at), _vec(turn))


def mesh(
    positions: Any,
    indices: Any,
    *,
    normals: Any = None,
    uv0: Any = None,
    colors: Any = None,
    values: dict[str, Any] | None = None,
    weights: dict[str, Any] | None = None,
    weight_bits: int = 8,
    crease_deg: float | None = None,
    two_sided: bool = False,
    orient: str | None = None,
    at: Any = None,
    turn: Any = None,
) -> Shape:
    """Free-form indexed triangle mesh backed by binary buffers (<asset>.parts.bin).

    - `positions`: (N, 3) finite float positions in metres (Z up, front -Y).
    - `indices`: (M, 3) integer triangle indices, CCW seen from outside.
    - `normals`: optional (N, 3) unit normals; if omitted, computed smoothly (or split at `crease_deg`).
    - `uv0`: optional (N, 2) texture coordinates; if omitted, triplanar box-projected.
    - `colors`: optional (N, 3) RGB or (N, 4) RGBA float vertex colors in [0, 1] (written to COLOR_0).
    - `values`: optional dict of name -> (N,) per-vertex float32 values packed into sidecar channels.
    - `weights`: optional bone name -> (N,) vertex shares. Give each vertex up to four summing to one.
      Place the part on a bone as usual. Omit skin() for this group.
    - `weight_bits`: store explicit shares in 8 bits by default, or 16 for tighter clearances.
      Give both sides of a shared edge the same shares and precision.
    - `orient="outward"`: turn each closed piece's triangles to face outward. Supplied normals stay as authored.
      Open surfaces must omit this option.
    """
    pos = np.asarray(positions, dtype=np.float32)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"mesh positions must have shape (n, 3), got {pos.shape}")
    n_verts = int(pos.shape[0])
    if not (3 <= n_verts <= LIMITS["mesh_vertices"]):
        raise ValueError(f"mesh vertices must be between 3 and {LIMITS['mesh_vertices']:,}")
    if not np.all(np.isfinite(pos)):
        raise ValueError("mesh positions must be finite float32 numbers")

    idx_raw = np.asarray(indices)
    if idx_raw.ndim != 2 or idx_raw.shape[1] != 3 or not np.issubdtype(idx_raw.dtype, np.integer):
        raise ValueError(f"mesh indices must be an integer array of shape (m, 3), got {idx_raw.shape} {idx_raw.dtype}")
    n_tris = int(idx_raw.shape[0])
    if not (1 <= n_tris <= LIMITS["mesh_triangles"]):
        raise ValueError(f"mesh triangles must be between 1 and {LIMITS['mesh_triangles']:,}")
    if int(idx_raw.min()) < 0 or int(idx_raw.max()) >= n_verts:
        raise ValueError(f"mesh indices must lie in 0..{n_verts - 1}")
    idx = np.ascontiguousarray(idx_raw, dtype=np.uint32)

    binary: dict[str, Any] = {
        "positions": (np.ascontiguousarray(pos, dtype="<f4"), "f4"),
        "indices": (np.ascontiguousarray(idx, dtype="<u4"), "u4"),
    }
    params: dict[str, Any] = {}

    if normals is not None:
        nrm = np.asarray(normals, dtype=np.float32)
        if nrm.shape != (n_verts, 3) or not np.all(np.isfinite(nrm)):
            raise ValueError(f"mesh normals must be finite with shape ({n_verts}, 3)")
        norms = np.linalg.norm(nrm.astype(np.float64), axis=1)
        if np.any(norms <= 1e-12):
            raise ValueError("mesh normals must have non-zero length")
        binary["normals"] = (np.ascontiguousarray(nrm, dtype="<f4"), "f4")

    if uv0 is not None:
        uv = np.asarray(uv0, dtype=np.float32)
        if uv.shape != (n_verts, 2) or not np.all(np.isfinite(uv)):
            raise ValueError(f"mesh uv0 must be finite with shape ({n_verts}, 2)")
        binary["uv0"] = (np.ascontiguousarray(uv, dtype="<f4"), "f4")

    if colors is not None:
        col = np.asarray(colors, dtype=np.float32)
        if col.ndim != 2 or col.shape[0] != n_verts or col.shape[1] not in (3, 4):
            raise ValueError(f"mesh colors must have shape ({n_verts}, 3) or ({n_verts}, 4)")
        if not np.all(np.isfinite(col)) or float(col.min()) < 0.0 or float(col.max()) > 1.0:
            raise ValueError("mesh colors must be finite numbers in [0, 1]")
        if col.shape[1] == 3:
            col = np.column_stack([col, np.ones((n_verts, 1), dtype=np.float32)])
        binary["colors"] = (np.ascontiguousarray(col, dtype="<f4"), "f4")

    if values is not None:
        if not isinstance(values, dict):
            raise ValueError("mesh values must be a dict of names to 1D per-vertex arrays")
        val_arrays: dict[str, np.ndarray] = {}
        for vname, arr_in in values.items():
            if not isinstance(vname, str) or not _NAME_RE.match(vname):
                raise ValueError(f"mesh value name {vname!r} is invalid")
            if vname in _COMPUTED_VALUES:
                raise ValueError(f"{vname} is a value Greenware works out itself")
            arr = np.asarray(arr_in, dtype=np.float32)
            if arr.shape != (n_verts,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"mesh value {vname!r} must be a finite 1D array of length {n_verts}")
            val_arrays[vname] = np.ascontiguousarray(arr, dtype="<f4")
        if val_arrays:
            binary["values"] = val_arrays

    if not isinstance(weight_bits, (int, np.integer)) or weight_bits not in (8, 16):
        raise ValueError("mesh weight_bits must be 8 or 16")
    if weight_bits == 16:
        if weights is None:
            raise ValueError("mesh weight_bits=16 needs explicit weights")
        params["weight_bits"] = 16
    if weights is not None:
        from greenware.record.weights import pack

        params["weight_bones"], packed = pack(weights, n_verts, _NAME_RE, bits=int(weight_bits))
        binary["weights"] = (packed, "u4")

    if crease_deg is not None:
        if isinstance(crease_deg, (bool, np.bool_)):
            raise ValueError("mesh crease_deg must be degrees from 0 to 180, not true or false")
        c = float(crease_deg)
        if not (math.isfinite(c) and 0.0 <= c <= 180.0):
            raise ValueError("mesh crease_deg must be degrees from 0 to 180")
        params["crease_deg"] = c

    if orient is not None:
        if not isinstance(orient, str) or orient != "outward":
            raise ValueError("mesh orient must be 'outward' or omitted")
        params["orient"] = orient

    if not isinstance(two_sided, bool):
        raise ValueError("mesh two_sided must be true or false")
    if two_sided:
        params["two_sided"] = True

    return Shape("mesh", params, _vec(at), _vec(turn), _binary=binary)
