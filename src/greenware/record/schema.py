"""The parts record's schema. A record is checked against it before anything is drawn."""
from __future__ import annotations

import json
import math
import re
from sys import float_info
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from greenware.author.bones import ROLES
from greenware.errors import Fault
from greenware.record.edges import BEVELLED, EDGE_SETS
from greenware.record.frames import facing_basis
from greenware.record.limits import LIMITS

Vec3 = tuple[float, float, float]
NamePattern = r"^[A-Za-z][A-Za-z0-9_-]{0,63}$"

KINDS = ("box", "cylinder", "loft", "panel", "cut", "join", "intersect", "ribbon", "stem", "tube", "mesh", "sphere", "capsule", "sweep", "revolve", "bevel")
BOOLEANS = ("cut", "join", "intersect")
GROWING = ("ribbon", "stem", "tube")


_SHA256_RE = r"^[0-9a-f]{64}$"


def _int_ge(v: Any, minimum: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= minimum


def _array_desc(desc: Any, label: str, dtype: str, expected_cols: int | None = None,
                expected_rows: int | None = None) -> list[int]:
    if not isinstance(desc, dict) or set(desc) != {"offset", "bytes", "dtype", "shape"}:
        raise ValueError(f"{label} must be a binary descriptor with offset, bytes, dtype and shape")
    if desc["dtype"] != dtype:
        raise ValueError(f"{label} must have dtype {dtype!r}")
    offset, nbytes, shape = desc["offset"], desc["bytes"], desc["shape"]
    if not _int_ge(offset, 0) or offset % 4 != 0:
        raise ValueError(f"{label} offset must be a non-negative multiple of 4")
    if not _int_ge(nbytes, 0):
        raise ValueError(f"{label} bytes must be a non-negative integer")
    if not isinstance(shape, list) or not shape or not all(_int_ge(d, 0) for d in shape):
        raise ValueError(f"{label} shape must be a list of non-negative integers")
    itemsize = 4
    if math.prod(shape) * itemsize != nbytes:
        raise ValueError(f"{label} bytes ({nbytes}) does not match shape {shape}")
    if expected_cols is not None:
        if len(shape) != 2 or shape[1] != expected_cols:
            raise ValueError(f"{label} shape must be [n, {expected_cols}]")
    elif len(shape) != 1:
        raise ValueError(f"{label} shape must be [n]")
    if expected_rows is not None and shape[0] != expected_rows:
        raise ValueError(f"{label} must have {expected_rows} rows, got {shape[0]}")
    return shape


class ShapeRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: str
    params: dict[str, Any]
    at: Vec3 | None = None
    turn: Vec3 | None = None
    operands: list["ShapeRecord"] | None = None

    @field_validator("kind")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in KINDS:
            raise ValueError(f"unknown part kind {v!r}; known kinds: {', '.join(KINDS)}")
        return v

    @model_validator(mode="after")
    def _params(self) -> "ShapeRecord":
        if self.operands is not None and self.kind not in (*BOOLEANS, "bevel"):
            raise ValueError(f"{self.kind} takes no shapes inside it")
        if self.kind == "box":
            size = self.params.get("size")
            if (not isinstance(size, list) or len(size) != 3
                    or not all(isinstance(s, (int, float)) and s > 0 for s in size)):
                raise ValueError("box needs size: three numbers greater than 0")
            _only(self.params, "box", {"size"}, {"radius"})
            radius = self.params.get("radius", 0.0)
            if not (_number(radius) and 0 <= radius <= min(size) / 2):
                raise ValueError("box radius must be from 0 to half its shortest side")
        elif self.kind == "cylinder":
            _only(self.params, "cylinder", {"radius", "length", "axis"}, {"sides"})
            _positive(self.params, "cylinder", "radius", "length")
            _axis(self.params, "cylinder")
            _count(self.params, "cylinder", "sides", 3)
        elif self.kind in BOOLEANS:
            if self.params:
                raise ValueError(f"{self.kind} takes no settings, only shapes")
            if not self.operands or len(self.operands) < 2:
                raise ValueError("cut needs a shape and at least one shape to take away" if self.kind == "cut"
                                 else f"{self.kind} needs at least two shapes")
            check_boolean(self)
        elif self.kind == "bevel":
            method = "exact" if "exact" in self.params else "segments"
            _only(self.params, "bevel", {"width", "edges", "angle", method}, set())
            check_bevel(self)
        elif self.kind == "ribbon":
            _only(self.params, "ribbon", {"length", "width"}, {"profile", "bend"})
            _positive(self.params, "ribbon", "length", "width")
            _bend(self.params, "ribbon")
            profile = self.params.get("profile")
            if profile is not None and not (
                    isinstance(profile, list) and len(profile) >= 2
                    and all(_number(x) and x >= 0 for x in profile) and any(x > 0 for x in profile)):
                raise ValueError("ribbon profile must be two or more widths of 0 or more, not all 0")
        elif self.kind in ("stem", "tube"):
            optional = {"sides", "bend"} if self.kind == "stem" else {"bend"}
            _only(self.params, self.kind, {"length", "radius"}, optional)
            _positive(self.params, self.kind, "length")
            _bend(self.params, self.kind)
            r = self.params["radius"]
            pair = isinstance(r, list) and len(r) == 2 and all(_number(x) for x in r)
            if not ((_number(r) and r > 0) or (pair and r[0] > 0 and r[1] >= 0)):
                raise ValueError(f"{self.kind} radius must be a number greater than 0, or [foot, tip] with "
                                 "the foot greater than 0")
            if self.params.get("sides") != "round":
                _count(self.params, "stem", "sides", 3)
        elif self.kind == "panel":
            _only(self.params, "panel", {"outline", "axis"}, set())
            _loft_corners(self.params["outline"], "panel")
            _axis(self.params, "panel")
        elif self.kind == "loft":
            if "path" in self.params:
                _only(self.params, "loft", {"outlines", "path"}, {"crease_deg", "up"})
                path = _point_list(self.params["path"], "loft path", 3, 2)
                if "up" in self.params:
                    up = self.params["up"]
                    if not (isinstance(up, list) and len(up) == 3 and all(_number(c) for c in up)
                            and sum(c * c for c in up) > 1e-18):
                        raise ValueError("loft up must be a non-zero 3D direction")
            else:
                _only(self.params, "loft", {"outlines", "length", "axis"}, {"crease_deg"})
                _positive(self.params, "loft", "length")
                _axis(self.params, "loft")
                path = None
            outlines = self.params["outlines"]
            if not isinstance(outlines, list) or len(outlines) < 2:
                raise ValueError("loft needs outlines: two or more")
            if path is not None and len(path) != len(outlines):
                raise ValueError("loft needs one path point per outline")
            corners = {_loft_corners(o) for o in outlines}
            if len(corners) != 1:
                raise ValueError("every loft outline needs the same number of corners")
            if "crease_deg" in self.params:
                crease = self.params["crease_deg"]
                if not (_number(crease) and 0 <= crease <= 180):
                    raise ValueError("loft crease_deg must be degrees from 0 to 180")
        elif self.kind == "sphere":
            _only(self.params, "sphere", {"radii"}, {"rings", "segments"})
            radii = self.params["radii"]
            if not (isinstance(radii, list) and len(radii) == 3 and all(_number(r) and r > 0 for r in radii)):
                raise ValueError("sphere needs radii: three numbers greater than 0")
            _count(self.params, "sphere", "rings", 2)
            _count(self.params, "sphere", "segments", 3)
        elif self.kind == "capsule":
            _only(self.params, "capsule", {"radius", "length", "axis"}, {"sides", "rings"})
            _positive(self.params, "capsule", "radius", "length")
            _axis(self.params, "capsule")
            if self.params["length"] < 2 * self.params["radius"]:
                raise ValueError("a capsule's length must be at least 2 * radius")
            _count(self.params, "capsule", "sides", 3)
            _count(self.params, "capsule", "rings", 1)
        elif self.kind == "sweep":
            several = "outlines" in self.params
            _only(self.params, "sweep", {"outlines" if several else "outline", "path"},
                  {"twist", "closed", "up", "crease_deg", "round_ends", "fold"} | (set() if several else {"scale"}))
            if "up" in self.params:
                up = self.params["up"]
                if not (isinstance(up, list) and len(up) == 3 and all(_number(c) for c in up)
                        and sum(c * c for c in up) > 1e-18):
                    raise ValueError("sweep up must be a non-zero 3D direction")
            closed = self.params.get("closed", False)
            if not isinstance(closed, bool):
                raise ValueError("sweep closed must be true or false")
            path = _point_list(self.params["path"], "sweep path", 3, 3 if closed else 2)
            outlines = self.params["outlines"] if several else [self.params["outline"]]
            if several and (not isinstance(outlines, list) or len(outlines) != len(path)):
                raise ValueError("sweep needs one outline for each path point")
            if len({_loft_corners(o, "sweep") for o in outlines}) != 1:
                raise ValueError("every sweep outline needs the same number of corners")
            twist = self.params.get("twist", 0.0)
            counts = {len(path), len(path) + 1} if closed else {len(path)}
            if not (_number(twist) or (isinstance(twist, list) and len(twist) in counts
                                      and all(_number(angle) for angle in twist))):
                raise ValueError("sweep twist must give finite degrees as one number or one angle per path point")
            if "crease_deg" in self.params:
                crease = self.params["crease_deg"]
                if not (_number(crease) and 0 <= crease <= 180):
                    raise ValueError("sweep crease_deg must be degrees from 0 to 180")
            scale = self.params.get("scale")
            if scale is not None and not ((_number(scale) and scale > 0) or (
                    isinstance(scale, list) and len(scale) == len(path)
                    and (all(_number(s) and s > 0 for s in scale) or all(
                        isinstance(s, list) and len(s) == 2 and all(_number(x) and x > 0 for x in s) for s in scale)))):
                raise ValueError("sweep scale must be a number greater than 0, or a number or a (width, depth) pair for "
                                 "each path point")
            if "round_ends" in self.params:
                check_round_ends(self.params["round_ends"], closed)
            if not isinstance(self.params.get("fold", False), bool):
                raise ValueError("sweep fold must be true or false")
        elif self.kind == "revolve":
            _only(self.params, "revolve", {"profile", "axis"}, {"angle", "sides", "crease_deg"})
            _axis(self.params, "revolve")
            profile = _point_list(self.params["profile"], "revolve profile", 2, 2)
            if any(p[0] < 0 for p in profile) or not any(p[0] > 0 for p in profile):
                raise ValueError("a revolve profile's points need r of 0 or more, and not all 0")
            angle = self.params.get("angle", 360)
            if not (_number(angle) and 0 < angle <= 360):
                raise ValueError("revolve angle must be degrees, above 0 and at most 360")
            _count(self.params, "revolve", "sides", 3)
            if "crease_deg" in self.params:
                crease = self.params["crease_deg"]
                if not (_number(crease) and 0 <= crease <= 180):
                    raise ValueError("revolve crease_deg must be degrees from 0 to 180")
        if self.kind in ("sphere", "capsule", "sweep", "revolve"):
            from greenware.draw.curved import triangles

            n, most = triangles(self.kind, self.params), LIMITS["part_triangles"]
            if n > most:
                raise ValueError(f"this {self.kind} would be drawn with about {n:,} triangles, past the {most:,} "
                                 "one part may have")
        elif self.kind == "mesh":
            _only(self.params, "mesh", {"positions", "indices"},
                  {"normals", "uv0", "colors", "values", "crease_deg", "two_sided", "orient",
                   "weight_bones", "weights", "weight_bits"})
            if "orient" in self.params and self.params["orient"] != "outward":
                raise ValueError("mesh orient must be 'outward' or omitted")
            pos_shape = _array_desc(self.params["positions"], "mesh positions", "f4", expected_cols=3)
            n_verts = pos_shape[0]
            if not (3 <= n_verts <= LIMITS["mesh_vertices"]):
                raise ValueError(f"mesh vertices must be between 3 and {LIMITS['mesh_vertices']:,}")
            idx_shape = _array_desc(self.params["indices"], "mesh indices", "u4", expected_cols=3)
            if not (1 <= idx_shape[0] <= LIMITS["mesh_triangles"]):
                raise ValueError(f"mesh triangles must be between 1 and {LIMITS['mesh_triangles']:,}")
            if "normals" in self.params:
                _array_desc(self.params["normals"], "mesh normals", "f4", expected_cols=3, expected_rows=n_verts)
            if "uv0" in self.params:
                _array_desc(self.params["uv0"], "mesh uv0", "f4", expected_cols=2, expected_rows=n_verts)
            if "weights" in self.params or "weight_bones" in self.params or "weight_bits" in self.params:
                bits = self.params.get("weight_bits", 8)
                if not isinstance(bits, int) or bits not in (8, 16):
                    raise ValueError("mesh weight_bits must be 8 or 16")
                names = self.params.get("weight_bones")
                if (not isinstance(names, list) or not 1 <= len(names) <= LIMITS["bones"]
                        or not all(isinstance(k, str) and re.fullmatch(NamePattern, k) for k in names)
                        or names != sorted(set(names))):
                    raise ValueError("mesh weights need a sorted list of distinct bone names in weight_bones")
                _array_desc(self.params.get("weights"), "mesh weights", "u4", expected_cols=1 + bits // 8,
                            expected_rows=n_verts)
            if "colors" in self.params:
                _array_desc(self.params["colors"], "mesh colors", "f4", expected_cols=4, expected_rows=n_verts)
            if "values" in self.params:
                vals = self.params["values"]
                if not isinstance(vals, dict):
                    raise ValueError("mesh values must be a mapping of names to binary descriptors")
                for vname, vdesc in vals.items():
                    if not isinstance(vname, str) or not re.match(NamePattern, vname):
                        raise ValueError(f"mesh value name {vname!r} is invalid")
                    if vname in ("phase", "kind", "part", "slide"):
                        raise ValueError(f"{vname} is a value Greenware works out itself")
                    _array_desc(vdesc, f"mesh values[{vname!r}]", "f4", expected_rows=n_verts)
            if "crease_deg" in self.params:
                c = self.params["crease_deg"]
                if not (_number(c) and 0.0 <= c <= 180.0):
                    raise ValueError("mesh crease_deg must be degrees, from 0 to 180")
            if "two_sided" in self.params and not isinstance(self.params["two_sided"], bool):
                raise ValueError("mesh two_sided must be true or false")
        return self


AXES = ("+x", "-x", "+y", "-y", "+z", "-z")


def boolean_size(shape) -> tuple[int, int]:
    """(shapes, depth) of a shape's cuts, joins and intersects: every shape that holds no other counts, and depth
    is how many of them nest. Takes a record's shape or an author function's."""
    if not shape.operands:
        return 1, 0
    sizes = [boolean_size(o) for o in shape.operands]
    return sum(s for s, _ in sizes), (shape.kind in BOOLEANS) + max(d for _, d in sizes)


def check_boolean(shape) -> None:
    """A cut, join or intersect holds closed kinds only, and not too many. Takes a record's shape or an author
    function's."""
    from greenware.guide.catalog import closed_kinds

    for inner in shape.operands:
        if inner.kind not in closed_kinds():
            closed = _closed_instead(inner)
            raise Fault(f"{shape.kind} takes closed shapes only, and a {inner.kind} is an open sheet",
                        (f"write {closed} in place of that {inner.kind}, the same blade as a thin closed loft"
                         if closed else f"leave that {inner.kind} out of the {shape.kind}") + "; then build again")
    shapes, depth = boolean_size(shape)
    if shapes > LIMITS["boolean_shapes"]:
        raise ValueError(f"this {shape.kind} holds {shapes} shapes, nested ones counted, past the "
                         f"{LIMITS['boolean_shapes']} one part may hold")
    if depth > LIMITS["boolean_depth"]:
        raise ValueError(f"cut, join and intersect are nested {depth} deep here, past {LIMITS['boolean_depth']}")


def _closed_instead(shape) -> str:
    """The closed shape to write in place of an open one, or "" where none is like it."""
    if shape.kind != "ribbon":
        return ""
    import numpy as np

    from greenware.draw.growing import DEFAULT_PROFILE, curve

    def few(*numbers) -> str:
        return "(" + ", ".join(f"{round(float(x), 9) + 0.0:.9g}" for x in numbers) + ")"

    p = shape.params
    thick = min(p["width"], p["length"]) / 40
    widths = [max(share * p["width"], thick) for share in p.get("profile") or DEFAULT_PROFILE]
    outlines = ", ".join(few(w, thick) for w in widths)
    if p.get("bend"):
        places, _ = curve(p["length"], p["bend"], np.linspace(0.0, p["length"], len(widths)))
        along = f"path=[{', '.join(few(*place) for place in places)}]"
    else:
        along = f"{p['length']:.9g}"
    placed = "".join(f", {name}={few(*v)}" for name, v in (("at", shape.at), ("turn", shape.turn)) if v is not None)
    return f"loft([{outlines}], {along}{placed})"


def check_bevel(shape) -> None:
    """Takes a record's shape or an author function's."""
    width, edges, angle = (shape.params[k] for k in ("width", "edges", "angle"))
    if "exact" in shape.params:
        name = shape.params["exact"]
        if name not in ("fillet", "chamfer"):
            raise ValueError("exact edge treatment must be fillet or chamfer")
        if not (_number(width) and width >= LIMITS["bevel_least_m"]):
            what = "radius" if name == "fillet" else "width"
            raise ValueError(f"{name} {what} must be at least {LIMITS['bevel_least_m']:g} metres")
        if edges not in EDGE_SETS:
            raise ValueError(f"{name} edges must be one of {', '.join(EDGE_SETS)}")
        if not (_number(angle) and 1 <= angle < 180):
            raise ValueError(f"{name} angle must be degrees from 1 to below 180")
        if len(shape.operands or ()) != 1:
            raise ValueError(f"{name} takes one solid")
        check_exact(shape)
        return
    segments = shape.params["segments"]
    if not (_number(width) and width >= LIMITS["bevel_least_m"]):
        raise ValueError(f"bevel width must be metres, {LIMITS['bevel_least_m']} or more")
    if edges not in EDGE_SETS:
        raise ValueError(f"bevel edges must be one of {', '.join(EDGE_SETS)}, not {edges!r}")
    if not (_number(angle) and 1 <= angle < 180):
        raise ValueError("bevel angle must be degrees, from 1 to below 180")
    if not (_int_ge(segments, 1) and segments <= LIMITS["bevel_segments"]):
        raise ValueError(f"bevel segments must be a whole number from 1 to {LIMITS['bevel_segments']}")
    if len(shape.operands or ()) != 1:
        raise ValueError("bevel takes one shape")
    inner = shape.operands[0]
    taken = (*BEVELLED, *BOOLEANS)
    if inner.kind not in taken:
        raise ValueError(f"bevel takes a {', '.join(taken[:-1])} or {taken[-1]}, not a {inner.kind}: "
                         f"leave bevel out around this {inner.kind}")
    if inner.params.get("radius") and inner.kind == "box":
        raise ValueError("a box with a radius has no edges left to bevel: leave out its radius, or the bevel")
    if inner.params.get("two_sided"):
        raise ValueError("bevel takes a closed solid, which two_sided does not suit: leave two_sided out of the mesh, "
                         "or the bevel")


def check_round_ends(ends, closed: bool) -> None:
    """Takes a record's pair or an author function's."""
    least = LIMITS["round_end_least_m"]
    if not (isinstance(ends, list) and len(ends) == 2 and all(_number(v) and (v == 0 or v >= least) for v in ends)):
        raise ValueError(f"sweep round_ends must be metres, or (start, end) metres, each 0 or at least {least:g}")
    if closed:
        raise ValueError("a closed sweep has no ends to round: leave round_ends out")


def _only(params: dict, kind: str, required: set, optional: set) -> None:
    missing = required - set(params)
    if missing:
        raise ValueError(f"{kind} needs {', '.join(sorted(missing))}")
    extra = set(params) - required - optional
    if extra:
        raise ValueError(f"{kind} does not take {', '.join(sorted(extra))}")


def check_exact(shape, depth=0) -> None:
    """An exact Boolean must not silently switch to facets anywhere in its tree."""
    values = [*(shape.at or ()), *(shape.turn or ())]
    for key in ("size", "radii", "radius", "length", "width"):
        value = shape.params.get(key)
        if value is not None:
            values.extend(value if isinstance(value, (list, tuple)) else [value])
    # The exact drawer uses millimetres internally. Reject out-of-range
    # dimensions before any conversion or call into the optional library.
    if any(not _number(v) or abs(v) > 3.4028234663852886e38 for v in values):
        raise ValueError(f"exact {shape.kind} needs finite dimensions and placement that fit the GLB")
    if depth > LIMITS["boolean_depth"]:
        raise ValueError(f"exact edge treatments and Booleans may nest {LIMITS['boolean_depth']} deep")
    if shape.kind in BOOLEANS or (shape.kind == "bevel" and "exact" in shape.params):
        for child in shape.operands:
            check_exact(child, depth + 1)
    elif (shape.kind == "box" and not shape.params.get("radius")) or shape.kind in ("cylinder", "capsule"):
        return
    elif shape.kind == "sphere" and len(set(shape.params["radii"])) == 1:
        return
    else:
        raise ValueError(f"exact edge treatment cannot use this {shape.kind}. Use a plain box, cylinder, "
                         "sphere or capsule, or cut, join and intersect those. Use bevel for a mesh.")


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf")


def _positive(params: dict, kind: str, *names: str) -> None:
    for n in names:
        if not (_number(params[n]) and params[n] > 0):
            raise ValueError(f"{kind} {n} must be a number greater than 0")


def _bend(params: dict, kind: str) -> None:
    bend = params.get("bend", 0.0)
    if not (_number(bend) and abs(bend) <= 360):
        raise ValueError(f"{kind} bend must be degrees, from -360 to 360")


def _axis(params: dict, kind: str) -> None:
    if params["axis"] not in AXES:
        raise ValueError(f"{kind} axis must be one of {', '.join(AXES)}")


def _loft_corners(o, kind: str = "loft") -> int:
    if isinstance(o, list) and len(o) == 2 and all(_number(x) for x in o):
        if not all(x > 0 for x in o):
            raise ValueError(f"a {kind} rectangle's width and height must be greater than 0")
        return 4
    if not (isinstance(o, list) and 3 <= len(o) <= LIMITS["outline_points"]
            and all(isinstance(p, list) and len(p) == 2 and all(_number(x) for x in p) for p in o)):
        raise ValueError(f"a {kind} outline is [width, height] or 3 to {LIMITS['outline_points']} [x, y] points")
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(o, o[1:] + o[:1])) / 2
    if not area > 0:
        raise ValueError(f"a {kind} outline's points must run counter-clockwise")
    return len(o)


def _point_list(points, label: str, size: int, least: int) -> list:
    if not (isinstance(points, list) and least <= len(points) <= LIMITS["outline_points"]
            and all(isinstance(p, list) and len(p) == size and all(_number(c) for c in p) for p in points)):
        raise ValueError(f"{label} needs {least} to {LIMITS['outline_points']} points of {size} numbers")
    return points


def _count(params: dict, kind: str, name: str, least: int) -> None:
    n = params.get(name)
    if n is not None and not (_int_ge(n, least) and n <= LIMITS["round_sides"]):
        raise ValueError(f"{kind} {name} must be a whole number from {least} to {LIMITS['round_sides']}")


class MovesRecord(BaseModel):
    """A moving part's joint: a slide (metres) or a hinge (degrees) about a unit axis in the part's frame."""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["slide", "hinge"]
    axis: Vec3
    limits: tuple[float, float]

    @field_validator("axis")
    @classmethod
    def _unit(cls, v: Vec3) -> Vec3:
        if not all(_number(c) for c in v) or abs(sum(c * c for c in v) - 1.0) > 1e-6:
            raise ValueError("a joint's axis must be a unit vector")
        return v

    @field_validator("limits")
    @classmethod
    def _holds_rest(cls, v: tuple[float, float]) -> tuple[float, float]:
        if not (_number(v[0]) and _number(v[1]) and v[0] < v[1] and v[0] <= 0.0 <= v[1]):
            raise ValueError("a joint's limits are (low, high), low below high, holding 0")
        return v


SOCKET = "socket_"  # an attachment point's node in the GLB is socket_<name>


class AttachmentRecord(BaseModel):
    """A named frame placed and oriented relative to its part."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NamePattern, max_length=64 - len(SOCKET))
    on: int = Field(ge=0)
    at: Vec3 = (0.0, 0.0, 0.0)

    turn: Vec3 | None = None
    facing: Vec3 | None = None
    up: Vec3 | None = None

    @field_validator("turn", "facing", "up", mode="before")
    @classmethod
    def _finite_orientation(cls, value, info):
        if value is not None and (
            not isinstance(value, (tuple, list)) or len(value) != 3
            or not all(_number(c) and abs(c) <= float_info.max for c in value)
        ):
            raise ValueError(f"{info.field_name}= must be three finite numbers"
                             + (" or one finite number about Z in attach()" if info.field_name == "turn" else ""))
        return value

    @model_validator(mode="after")
    def _orientation(self):
        if self.facing is not None:
            if self.turn is not None:
                raise ValueError("choose either turn= or facing= for an attachment point")
            facing_basis(self.facing, self.up)
        elif self.up is not None:
            raise ValueError("up= requires facing= for an attachment point")
        return self

    @field_validator("at")
    @classmethod
    def _finite(cls, v: Vec3) -> Vec3:
        if not all(_number(c) for c in v):
            raise ValueError("an attachment point's at must be three finite numbers")
        return v


class FunctionRecord(BaseModel):
    """A function of the program's that gave a part's colours or a named value at each vertex (M2-06): its name, and
    the file and line it is defined at when Python knows them. Its answers are in the parts' `per_vertex`."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=200)
    file: str | None = Field(default=None, max_length=200)
    line: int | None = Field(default=None, ge=0)


class PerVertexLevel(BaseModel):
    """What a part's functions gave at one level: one number per vertex for each value, and RGBA colours, in the
    order the level draws the part's vertices. `points` is the SHA-256 of those vertices' positions in the part's
    frame, as 32-bit floats, so a build that would draw other vertices refuses rather than misplace them. The record
    lists each answer once, in its `answers`, and copies of one shape that were given the same name it by its place."""
    model_config = ConfigDict(extra="forbid")
    level: int = Field(ge=0)
    points: str = Field(pattern=r"^[0-9a-f]{64}$")
    values: dict[str, dict[str, Any]] = Field(default_factory=dict)
    colors: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _arrays(self) -> "PerVertexLevel":
        rows = None
        for name, desc in self.values.items():
            rows = _array_desc(desc, f"an answer at level {self.level}, value {name}", "f4", expected_rows=rows)[0]
        if self.colors is not None:
            _array_desc(self.colors, f"an answer at level {self.level}, colours", "f4", expected_cols=4,
                        expected_rows=rows)
        if not self.values and self.colors is None:
            raise ValueError(f"an answer at level {self.level} holds no value and no colours")
        return self


class PerVertexRecord(BaseModel):
    """A part's colours or named values that come from functions (M2-06): which function gives each, by its place in
    the record's `functions`, and what they gave at each level that draws the part, by place in the record's
    `answers`."""
    model_config = ConfigDict(extra="forbid")
    values: dict[str, int] = Field(default_factory=dict)
    colors: int | None = Field(default=None, ge=0)
    levels: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _sound(self) -> "PerVertexRecord":
        import re

        if not self.values and self.colors is None:
            raise ValueError("per_vertex names no value and no colours")
        for name, index in self.values.items():
            if not re.match(NamePattern, name):
                raise ValueError(f"value name {name!r} must start with a letter and use only letters, digits, - and _")
            if name in ("phase", "kind", "part", "slide"):
                raise ValueError(f"{name} is a value Greenware works out itself")
            if index < 0:
                raise ValueError(f"value {name}'s function must be one of the record's functions")
        if any(i < 0 for i in self.levels):
            raise ValueError("per_vertex levels name answers by their place in the record's answers")
        return self


class PartRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: int = Field(ge=0)
    shape: ShapeRecord
    group: str = Field(pattern=NamePattern)
    material: str = Field(pattern=NamePattern)
    region: str | None = Field(default=None, pattern=NamePattern)
    on: int | None = Field(default=None, ge=0)
    along: float | None = Field(default=None, ge=0, le=1)
    at: Vec3 | None = None
    turn: Vec3 | None = None
    values: dict[str, float] | None = None
    per_vertex: PerVertexRecord | None = None  # colours and values from the program's functions (M2-06)
    moves: MovesRecord | None = None
    key: str | None = Field(default=None, pattern=NamePattern)
    bone: str | None = Field(default=None, pattern=NamePattern)  # the bone it sits on, skinned to it (M0-20)

    @model_validator(mode="after")
    def _one_place_for_each_value(self) -> "PartRecord":
        both = sorted(set(self.values or {}) & set(self.per_vertex.values if self.per_vertex is not None else {}))
        if both:
            raise ValueError(f"part {self.id} gives {', '.join(both)} both as a number and from a function")
        return self

    @field_validator("values")
    @classmethod
    def _named_values(cls, v: dict[str, float] | None) -> dict[str, float] | None:
        import math
        import re

        for name, value in (v or {}).items():
            if not re.match(NamePattern, name):
                raise ValueError(f"value name {name!r} must start with a letter and use only letters, digits, "
                                 "- and _")
            if name in ("phase", "kind", "part", "slide"):
                raise ValueError(f"{name} is a value Greenware works out itself")
            if not math.isfinite(value):
                raise ValueError(f"value {name} must be a finite number")
            if abs(value) > 3.4028234663852886e38:  # the largest finite float32: values are stored as float32
                raise ValueError(f"value {name} is beyond what a 32-bit float holds (about 3.4e38)")
        return v


class ClipRecord(BaseModel):
    """A shared clock and its sampled turns and shifts in the program's rest axes."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NamePattern)
    rotations: list[str]
    translations: list[str]
    samples: dict[str, Any]

    @model_validator(mode="after")
    def _samples(self):
        width = 1 + 4*len(self.rotations) + 3*len(self.translations)
        if width == 1 or _array_desc(self.samples, self.name, "f4", expected_cols=width)[0] < 2:
            raise ValueError("a clip needs a track with at least two samples")
        return self


class BoneRecord(BaseModel):
    """A bone (M0-20): a named frame with its parent bone, its head (`at`) and direction (`toward`) in that
    bone's frame, its length and, if it has one, a humanoid role. The root bone has no parent."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NamePattern)
    on: str | None = Field(default=None, pattern=NamePattern)
    at: Vec3 | None = None
    toward: Vec3 | None = None
    length: float = Field(default=0.0, ge=0)
    role: str | None = None

    @model_validator(mode="after")
    def _sound(self) -> "BoneRecord":
        for kind, v in (("at", self.at), ("toward", self.toward)):
            if v is not None and not all(_number(c) for c in v):
                raise ValueError(f"bone {self.name}'s {kind} must be three finite numbers")
        if self.toward is not None and not any(self.toward):
            raise ValueError(f"bone {self.name}'s toward must not be (0, 0, 0)")
        if not math.isfinite(self.length):
            raise ValueError(f"bone {self.name}'s length must be a finite number")
        if self.role is not None and self.role not in ROLES:
            raise ValueError(f"bone {self.name}'s role {self.role!r} is not a humanoid role (Unity's HumanBodyBones "
                             f"in snake_case)")
        return self


class Frame(BaseModel):
    model_config = ConfigDict(extra="forbid")
    units: Literal["m"] = "m"
    up: Literal["+z"] = "+z"
    front: Literal["-y"] = "-y"


class DropRecord(BaseModel):
    """drop(from_level=n): the group is left out from level n on."""
    model_config = ConfigDict(extra="forbid")
    drop: int = Field(ge=1)


class ShowFromRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    show_from: int = Field(ge=1, strict=True)
    until: int | None = Field(default=None, ge=2, strict=True)
    replaces: str | None = Field(default=None, pattern=NamePattern)

    @model_validator(mode="after")
    def _ends_later(self) -> "ShowFromRecord":
        if self.until is not None and self.until <= self.show_from:
            raise ValueError("show_from(n, until=m) needs m above n: the group leaves at level m")
        return self


class BlockRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    block: int = Field(ge=1, strict=True)


class SimplifyRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    simplify: float = Field(gt=0, lt=1, strict=True)
    error: float = Field(gt=0, lt=1, strict=True)


class FoldRecord(BaseModel):
    """fold(into): the group's parts go where the parts of group `into` they are tied to go (levels/rules.py)."""
    model_config = ConfigDict(extra="forbid")
    fold: str = Field(pattern=NamePattern)


class CalibratedRecord(BaseModel):
    """What the build's calibration settled on (levels/calibrate.py), written by the build and never by a program.
    `widths` holds one entry per far level that held: each surviving thinned part's ribbon width or stalk radius, as a
    multiple of its own. `stopped` says which level could not hold, and why. `changes` gives each kept far level's
    worst band, as the cover target judges it, by today's measure."""
    model_config = ConfigDict(extra="forbid")
    widths: list[dict[str, float]] = Field(default_factory=list, max_length=5)
    stopped: str | None = None
    changes: list[float] | None = None


class LevelsRecord(BaseModel):
    """Far levels: at most `count` levels, level 0 included, and a rule per group ("keep" for any not named)."""
    model_config = ConfigDict(extra="forbid")
    count: int = Field(ge=2, le=6)
    card: int | None = Field(default=None, ge=32, le=1024, strict=True)
    shared_images: bool | None = None
    blend: bool | None = None
    rules: dict[str, Literal["keep", "thin"] | DropRecord | ShowFromRecord | BlockRecord | FoldRecord | SimplifyRecord] = Field(
        default_factory=dict)
    calibrated: CalibratedRecord | None = None  # written only by a build whose program sets a cover target


SHAPES = ("box", "capsule", "hull")
SurfacePattern = r"^[a-z][a-z0-9_]{0,31}$"


class CollisionRecord(BaseModel):
    """collision(groups=, shape=): one shape of this kind fitted to each group's level-0 vertices."""
    model_config = ConfigDict(extra="forbid")
    groups: list[str] = Field(min_length=1)
    shape: Literal["box", "capsule", "hull"]


class SlotRecord(BaseModel):
    """slot(name, groups=) (M1-51, a proposal): the groups whose parts leave as their own skinned mesh, named for the
    slot, on the asset's one skeleton, so a game can show, hide or swap them."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NamePattern)
    groups: list[str] = Field(min_length=1)


class ColliderRecord(BaseModel):
    """An explicitly placed collision shape, independent of the drawn parts."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=NamePattern)
    shape: ShapeRecord
    on: int | None = Field(default=None, ge=0)
    at: Vec3 | None = None
    turn: Vec3 | None = None

    @model_validator(mode="after")
    def _valid_proxy(self) -> "ColliderRecord":
        shape = self.shape
        if shape.kind not in ("box", "capsule") or (shape.kind == "box" and shape.params.get("radius", 0)):
            raise ValueError("collider() takes a sharp box(...) or capsule(...); omit a box's radius")
        dimensions = (shape.params["size"] if shape.kind == "box"
                      else (2 * shape.params["radius"], shape.params["length"]))
        if any(not math.isfinite(n) or n < 0.001 for n in dimensions):
            raise ValueError("collider dimensions must be finite and at least 1 mm; increase the smallest size")
        if any(not math.isfinite(n) for v in (self.at, self.turn, shape.at, shape.turn) if v is not None for n in v):
            raise ValueError("collider at and turn must contain finite numbers")
        return self


class InsideRecord(BaseModel):
    """inside(inner, outer, fit=): parts that should stay inside others, and how they fit there. Each names a group, or
    one part by its number."""
    model_config = ConfigDict(extra="forbid")
    inner: list[str | int] = Field(min_length=1)
    outer: list[str | int] = Field(min_length=1)
    fit: Literal["worn", "set", "held"]
    margin: float = Field(ge=0, allow_inf_nan=False)
    ends: Literal["open", "closed"] = "open"


class SkinRecord(BaseModel):
    """skin(groups, smooth= or rigid=) (M2-01, a proposal): how the named groups' vertices are weighted to the bones.
    Smooth: bounded biharmonic weights, solved along the surface (`groups` None: every group not named in another
    skin() call). Rigid: every vertex on one bone, with weight 1."""
    model_config = ConfigDict(extra="forbid")
    groups: list[str] | None = Field(default=None, min_length=1)
    rule: Literal["smooth", "rigid", "transfer"]
    bone: str | None = None
    over: list[str] | None = Field(default=None, min_length=1, exclude_if=lambda value: value is None)


class DamageState(BaseModel):
    """One visible configuration, stored in declaration order to preserve the initial state."""
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=SurfacePattern)
    groups: list[str] = Field(min_length=1)

    @property
    def node(self):
        return "damage_" + self.name


class GameplayRecord(BaseModel):
    """gameplay(surface=, mass_kg=, project=): a surface name per group, the asset's mass, and a project's own data
    under its own namespace, which Greenware's importers carry without reading."""
    model_config = ConfigDict(extra="forbid")
    surface: dict[str, str] | None = None
    mass_kg: float | None = None
    damage: list[DamageState] | None = Field(default=None, min_length=2)
    project: dict[str, Any] | None = None

    @field_validator("surface")
    @classmethod
    def _surfaces(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        for group, name in (v or {}).items():
            if not re.match(SurfacePattern, name):
                raise ValueError(f"{group}'s surface {name!r} must be a lower-case name: a letter, then letters, "
                                 f"digits and _, at most 32 characters, such as wood or sheet_metal")
        return v

    @field_validator("mass_kg")
    @classmethod
    def _mass(cls, v: float | None) -> float | None:
        if v is not None and not (math.isfinite(v) and 0 < v <= LIMITS["mass_kg"]):
            raise ValueError(f"mass_kg must be a finite number above 0, at most {LIMITS['mass_kg']:g}, not {v!r}")
        return v

    @field_validator("project")
    @classmethod
    def _project(cls, v: dict[str, Any] | None) -> dict[str, Any] | None:
        for namespace in v or {}:
            if not re.match(NamePattern, namespace):
                raise ValueError(f"project namespace {namespace!r} must start with a letter and use only letters, "
                                 "digits, - and _, at most 64 characters")
        if v is not None:
            try:
                text = json.dumps(v, allow_nan=False)
            except (TypeError, ValueError) as e:
                raise ValueError(f"project data must be plain JSON (objects, lists, strings, finite numbers, true, "
                                 f"false, null): {e}") from None
            if len(text.encode("utf-8")) > LIMITS["project_bytes"]:
                raise ValueError(f"project data is more than {LIMITS['project_bytes']} bytes as JSON")
        return v


class WindBehaviour(BaseModel):
    """The reference wind uses height for weight and the packed phase channel for its beat."""

    model_config = ConfigDict(extra="forbid")
    name: Literal["wind"]
    beat: Literal["phase"] = "phase"
    # The shader divides by this float32 uniform. Subnormals can flush to zero on the GPU.
    reference_height: float | None = Field(default=None, strict=True, ge=1.1754943508222875e-38,
                                           le=3.4028234663852886e38, allow_inf_nan=False)


class SlideBehaviour(BaseModel):
    """A displacement in the mesh node's author axes, before the node is posed."""

    model_config = ConfigDict(extra="forbid")
    name: Literal["level_slide"]
    space: Literal["node"] = "node"
    units: Literal["m"] = "m"
    x: Literal["slide.x"] = "slide.x"
    y: Literal["slide.y"] = "slide.y"
    z: Literal["slide.z"] = "slide.z"


class RampBehaviour(BaseModel):
    """Multiply the surface colour in linear light along the vertical axis of the rest asset."""

    model_config = ConfigDict(extra="forbid")
    name: Literal["colour_ramp"]
    root: Vec3
    tip: Vec3
    root_height: float | None = Field(default=None, strict=True, ge=-3.4e38, le=3.4e38, allow_inf_nan=False)
    reference_height: float | None = Field(default=None, strict=True, ge=1.1754943508222875e-38,
                                           le=3.4028234663852886e38, allow_inf_nan=False)

    @field_validator("root", "tip", mode="before")
    @classmethod
    def _rgb(cls, v):
        if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(
                type(c) in (float, int) and 0 <= c <= 1 for c in v):
            raise ValueError("give three linear colour channels in [0, 1]")
        return v


class BinaryRecord(BaseModel):
    """Reference to the sibling binary sidecar (<asset>.parts.bin)."""

    model_config = ConfigDict(extra="forbid")
    file: str
    sha256: str = Field(pattern=_SHA256_RE)
    bytes: int = Field(gt=0, le=LIMITS["binary_bytes"])


class TextureRef(BaseModel):
    """Reference to an embedded PNG texture stored inside <asset>.parts.bin."""

    model_config = ConfigDict(extra="forbid")
    offset: int = Field(ge=0)
    bytes: int = Field(gt=0, le=LIMITS["texture_bytes"])
    sha256: str = Field(pattern=_SHA256_RE)
    mime: Literal["image/png"] = "image/png"

    @field_validator("offset")
    @classmethod
    def _aligned(cls, v: int) -> int:
        if isinstance(v, bool) or v % 4 != 0:
            raise ValueError("texture offset must be a multiple of 4")
        return v


class UnwrapRecord(BaseModel):
    """unwrap(groups=, texels_per_metre=): these groups' parts laid flat into one square image together (a proposal).
    `size` is the image's side in texels, chosen from the density when not given; `within` is the share either side of
    the density asked for that measure accepts; mesh() parts keep their own UVs unless `mesh_uvs` is "unwrap"."""
    model_config = ConfigDict(extra="forbid")
    groups: list[str] = Field(min_length=1)
    texels_per_metre: float = Field(gt=0.0, le=LIMITS["texture_dim"] * 1000.0)
    size: int | None = Field(default=None, ge=16, le=LIMITS["texture_dim"])
    within: float = Field(default=0.1, gt=0.0, lt=1.0)
    mesh_uvs: Literal["keep", "unwrap"] = "keep"

    @field_validator("size")
    @classmethod
    def _power_of_two(cls, value):
        if value is not None and value & (value - 1):
            raise ValueError(f"an unwrapped image's size is a power of two, such as 512 or 1024, not {value}")
        return value


class AtlasRecord(BaseModel):
    """A reproducible pixel layout, including space around each tile for a repeating border."""

    model_config = ConfigDict(extra="forbid")
    size: list[int] = Field(min_length=2, max_length=2)
    regions: dict[str, list[int]] = Field(min_length=1)
    gutter: int = Field(strict=True, gt=0, le=LIMITS["texture_dim"])

    @model_validator(mode="after")
    def _layout(self):
        from greenware.author.atlas import layout

        sizes = {}
        for name, rect in self.regions.items():
            if not re.fullmatch(NamePattern, name) or len(rect) != 4 or min(rect[2:]) < 1:
                raise ValueError(f"bad atlas region {name!r}. Use a name and x, y, width, height in pixels")
            sizes[name] = (rect[2], rect[3])
        if layout(sizes, self.gutter) != self.model_dump():
            raise ValueError("atlas layout disagrees with its regions or gutters. Pack the atlas again")
        return self


class PaletteSlot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    color: tuple[float, float, float, float]
    roughness: float = Field(ge=0., le=1., strict=True)
    metallic: float = Field(ge=0., le=1., strict=True)

    @field_validator("color")
    @classmethod
    def _color(cls, value):
        if not all(0 <= v <= 1 for v in value):
            raise ValueError("palette color needs four finite numbers in [0, 1]")
        return value


class MaterialRecord(BaseModel):
    """An authored PBR material definition."""

    model_config = ConfigDict(extra="forbid")
    base_color: tuple[float, float, float, float] | None = None
    glow: tuple[float, float, float] | None = None
    glow_strength: float | None = Field(default=None, strict=True, ge=0., le=3.4028234663852886e38)
    metallic: float | None = Field(default=None, ge=0.0, le=1.0)
    roughness: float | None = Field(default=None, ge=0.0, le=1.0)
    double_sided: bool | None = None
    alpha_mode: Literal["OPAQUE", "MASK", "BLEND"] | None = None
    alpha_cutoff: float | None = Field(default=None, ge=0.0, le=1.0)
    base_map: TextureRef | None = None
    mr_map: TextureRef | None = None
    normal_map: TextureRef | None = None
    occlusion_map: TextureRef | None = None
    normal_scale: float | None = Field(default=None, strict=True, ge=0., le=3.4028234663852886e38)
    occlusion_strength: float | None = Field(default=None, strict=True, ge=0., le=1.)
    atlas: AtlasRecord | None = None

    @field_validator("glow", mode="before")
    @classmethod
    def _emissive(cls, v):
        if v is not None and not (isinstance(v, (list, tuple)) and len(v) == 3
                                  and all(_number(c) and 0. <= c <= 1. for c in v)):
            raise ValueError("material glow needs three finite numbers between 0 and 1")
        return v

    @field_validator("base_color")
    @classmethod
    def _color_range(cls, v: tuple[float, float, float, float] | None):
        if v is not None and not all(_number(c) and 0.0 <= c <= 1.0 for c in v):
            raise ValueError("material base_color must be four finite numbers between 0 and 1")
        return v

    @field_validator("metallic", "roughness", "alpha_cutoff", mode="before")
    @classmethod
    def _unit_scalar(cls, v):
        if v is not None and not (_number(v) and 0.0 <= float(v) <= 1.0):
            raise ValueError("material scalar must be a finite number between 0 and 1")
        return v

    @model_validator(mode="after")
    def _alpha_consistent(self) -> "MaterialRecord":
        if self.normal_scale is not None and self.normal_map is None:
            raise ValueError("material normal_scale requires normal_map")
        if self.occlusion_strength is not None and self.occlusion_map is None:
            raise ValueError("material occlusion_strength requires occlusion_map")
        if self.glow_strength is not None and self.glow is None:
            raise ValueError("material glow_strength requires glow")
        if self.atlas is not None and self.base_map is None:
            raise ValueError("an atlas needs a base map")
        if self.alpha_cutoff is not None and self.alpha_mode != "MASK":
            raise ValueError("material alpha_cutoff requires alpha_mode='MASK'")
        return self


class PartsRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    greenware: Literal["parts-2"]
    asset: str = Field(pattern=NamePattern)
    source: str
    params: dict[str, Any]
    frame: Frame
    parts: list[PartRecord]
    binary: BinaryRecord | None = None
    materials: dict[str, MaterialRecord] | None = None  # written only when materials are authored
    palette: dict[str, PaletteSlot] | None = Field(default=None, min_length=1)
    attachments: list[AttachmentRecord] | None = None  # written only when there are any
    levels: LevelsRecord | None = None  # written only when the program asks for far levels
    collision: list[CollisionRecord] | None = None  # written only when the program fits collision shapes
    colliders: list[ColliderRecord] | None = None
    inside: list[InsideRecord] | None = Field(default=None, max_length=LIMITS["inside"])  # written only when given
    skin: list[SkinRecord] | None = Field(default=None, max_length=LIMITS["skin"])  # written only when given (M2-01)
    gameplay: GameplayRecord | None = None  # written only when the program gives gameplay data
    clips: list[ClipRecord] | None = Field(default=None, min_length=1)
    bones: list[BoneRecord] | None = None  # written only when the asset has a skeleton (M0-20)
    slots: list[SlotRecord] | None = None  # written only when the program names swap slots (M1-51)
    targets: dict[str, Any] | None = None
    behaviours: list[WindBehaviour | SlideBehaviour | RampBehaviour] | None = Field(default=None, max_length=3)
    functions: list[FunctionRecord] | None = None  # written only when a part's colours or values come from one
    answers: list[PerVertexLevel] | None = None  # what those functions gave, each once (M2-06)
    unwrap: list[UnwrapRecord] | None = None  # written only when the program asks for unwrapped UVs

    def answers_of(self, part: "PartRecord") -> list[PerVertexLevel]:
        """What a part's functions gave, at each level that draws it, in order."""
        return [] if part.per_vertex is None else [(self.answers or [])[i] for i in part.per_vertex.levels]

    @field_validator("targets")
    @classmethod
    def _targets(cls, value):
        from greenware.author.targets import target_spec

        if value is None:
            return None
        try:
            return target_spec(**value)
        except TypeError as exc:
            raise ValueError("unknown program target") from exc

    @model_validator(mode="after")
    def _structure(self) -> "PartsRecord":
        if not self.parts:
            raise ValueError("the asset has no parts")
        self._check_binary()
        self._check_gameplay()
        for name in self.palette or {}:
            if not re.fullmatch(NamePattern, name):
                raise ValueError(f"invalid palette slot name {name!r}")
        if (self.targets or {}).get("palette") and not self.palette:
            raise ValueError("targets(palette=True) needs palette() with at least one slot")
        seen: set[str] = set()
        for a in self.attachments or []:
            if a.on >= len(self.parts):
                raise ValueError(f"attachment point {a.name} is on part {a.on}, which the asset does not have")
            if a.name in seen:
                raise ValueError(f"two attachment points are named {a.name}")
            seen.add(a.name)
        if len(self.parts) > LIMITS["parts"]:
            raise ValueError(f"more than {LIMITS['parts']} parts")
        for i, p in enumerate(self.parts):
            mat = (self.materials or {}).get(p.material)
            atlas = mat.atlas if mat else None
            if atlas and p.region not in atlas.regions:
                raise ValueError(f"part {i} ({p.group}) needs a region= of atlas {p.material}. "
                                 f"Choose from {list(atlas.regions)[:12]}")
            if not atlas and p.region is not None:
                raise ValueError(f"part {i} ({p.group}) selects region {p.region!r} on {p.material}, "
                                 "which has no atlas. Give its material an atlas or remove region=")
            if p.id != i:
                raise ValueError(f"part ids must run 0, 1, 2, ...; part {i} has id {p.id}")
            if p.on is not None and p.on >= i:
                raise ValueError(f"part {i} is on part {p.on}, which must come before it")
            if p.along is not None:
                if p.on is None:
                    raise ValueError(f"part {i} has along= but no on=: along is a share of its parent's length")
                if p.at is not None:
                    raise ValueError(f"part {i} has both along= and at=; give one")
                parent = self.parts[p.on].shape.kind
                if parent not in GROWING:
                    raise ValueError(f"part {i} is along part {p.on}, a {parent}; along= needs a growing "
                                     f"parent: {', '.join(GROWING)}")
        self._check_keys()
        if self.levels is not None:
            self._check_levels(self.levels)
        names = [b.name for b in self.behaviours or []]
        if len(names) != len(set(names)):
            raise ValueError("declare each behaviour only once")
        if "level_slide" in names and self.levels is None:
            raise ValueError("level_slide needs far levels. Use levels() with a group to thin or drop, "
                             "or leave out behaviour('level_slide')")
        self._check_bones()
        self._check_slots()
        self._check_colliders()
        self._check_damage()
        self._check_inside()
        self._check_skin()
        self._check_unwrap()
        return self

    def damage_states(self):
        return (self.gameplay.damage or []) if self.gameplay else []

    def damage_nodes(self):
        return {g: state.node for state in self.damage_states() for g in state.groups}

    def _check_damage(self):
        if not self.damage_states():
            return
        if self.bones or (self.levels and self.levels.card):
            raise ValueError("damage needs rigid mesh pieces. Use a separate rigid asset without bones or cards")
        from greenware.draw.nodes import node_names

        taken = {self.asset.casefold(), *(n.casefold() for n in node_names(self).values())}
        groups = {p.group for p in self.parts}
        moving = self.moving_groups()
        owners = set()
        for state in self.damage_states():
            if state.node.casefold() in taken:
                raise ValueError(f"damage node {state.node} repeats an existing name. Rename that state")
            taken.add(state.node.casefold())
            for group in state.groups:
                if group not in groups:
                    raise ValueError(f"damage state {state.name} has no group {group}. Name a group in this asset")
                if group in owners:
                    raise ValueError(f"damage group {group} is listed more than once or in more than one state. "
                                     "Leave shared groups out of the lists")
                if group in moving:
                    raise ValueError(f"damage group {group} moves on a joint. Put the switchable pieces on the base")
                owners.add(group)
        if (any(g in owners for c in self.collision or [] for g in c.groups)
                or any(c.on is not None and self.parts[c.on].group in owners for c in self.colliders or [])
                or any(a.on < len(self.parts) and self.parts[a.on].group in owners for a in self.attachments or [])):
            raise ValueError("collision and sockets stay shared across damage states. Attach them to the frame")

    def slot_of_groups(self) -> dict[str, str]:
        """Each slotted group's slot (M1-51); a group in none is drawn with the asset's own mesh."""
        return {group: s.name for s in self.slots or [] for group in s.groups}

    def _check_slots(self) -> None:
        """Swap slots (M1-51): on an asset with bones, each naming groups it has, each group in one slot, and each
        slot's name apart (even by case) from the asset's, its bones', its attachment points' nodes and the other
        slots', since each slot is a node of that name in the GLB."""
        if not self.slots:
            return
        if not self.bones:
            raise ValueError("slot: swap slots are for an asset with bones; add a skeleton with bone(), or leave "
                             "slot() out")
        taken = {self.asset.casefold(): "the asset's own name"}
        taken.update({b.name.casefold(): f"bone {b.name}" for b in self.bones})
        taken.update({f"socket_{a.name}".casefold(): f"attachment point {a.name}'s node"
                      for a in self.attachments or []})
        groups = {p.group for p in self.parts}
        owner: dict[str, str] = {}
        for s in self.slots:
            clash = taken.get(s.name.casefold())
            if clash is not None:
                raise ValueError(f"slot {s.name}: the name is already used by {clash} (names must differ by more "
                                 "than case)")
            taken[s.name.casefold()] = f"slot {s.name}"
            for group in s.groups:
                if group not in groups:
                    have = sorted(groups)
                    more = f" and {len(have) - 12} more" if len(have) > 12 else ""
                    raise ValueError(f"slot {s.name}: the asset has no group {group}. Name one it has: "
                                     f"{', '.join(have[:12])}{more}")
                if group in owner:
                    raise ValueError(f"slot {s.name}: group {group} is already in slot {owner[group]}; a group "
                                     "goes in one slot")
                owner[group] = s.name

    def _check_unwrap(self) -> None:
        """Each group unwrapped is a group the asset has, in one image only."""
        groups = {p.group for p in self.parts}
        seen: set[str] = set()
        for u in self.unwrap or []:
            for g in u.groups:
                if g not in groups:
                    raise ValueError(f"unwrap() names group {g}, which no part has")
                if g in seen:
                    raise ValueError(f"unwrap() names group {g} twice: each group is laid into one image")
                seen.add(g)

    def _check_binary(self) -> None:
        descriptors: list[tuple[str, int, int]] = []

        def visit(shape: ShapeRecord, operand: bool = False) -> None:
            if shape.kind == "mesh":
                if operand and "weights" in shape.params:
                    raise ValueError("mesh weights require an independent mesh part. Finish the Boolean or bevel "
                                     "before assigning weights to its final vertices")
                for key in ("positions", "indices", "normals", "uv0", "colors", "weights"):
                    if key in shape.params:
                        d = shape.params[key]
                        descriptors.append((f"mesh.{key}", d["offset"], d["bytes"]))
                for vname, d in shape.params.get("values", {}).items():
                    descriptors.append((f"mesh.values.{vname}", d["offset"], d["bytes"]))
            for child in shape.operands or ():
                visit(child, operand=True)

        for p in self.parts:
            visit(p.shape)
            if p.per_vertex is not None:
                used = [*p.per_vertex.values.values(), *([] if p.per_vertex.colors is None else [p.per_vertex.colors])]
                if any(i >= len(self.functions or ()) for i in used):
                    raise ValueError(f"part {p.id}'s per_vertex names a function the record's functions do not hold")
                if any(i >= len(self.answers or ()) for i in p.per_vertex.levels):
                    raise ValueError(f"part {p.id}'s per_vertex names an answer the record's answers do not hold")
                levels = [entry.level for entry in self.answers_of(p)]
                if levels != sorted(set(levels)):
                    raise ValueError(f"part {p.id}'s per_vertex levels must be given once each, in order")
                for entry in self.answers_of(p):
                    if (set(entry.values) != set(p.per_vertex.values)
                            or (entry.colors is None) != (p.per_vertex.colors is None)):
                        raise ValueError(f"part {p.id}'s answer at level {entry.level} must hold every value and "
                                         "colour its functions give")
        for i, entry in enumerate(self.answers or ()):
            for vname, d in entry.values.items():
                descriptors.append((f"answer {i} value {vname}", d["offset"], d["bytes"]))
            if entry.colors is not None:
                descriptors.append((f"answer {i} colours", entry.colors["offset"], entry.colors["bytes"]))

        if self.materials is not None:
            for name, mat in self.materials.items():
                if not re.match(NamePattern, name):
                    raise ValueError(f"material name {name!r} is invalid")
                for channel in ("base_map", "mr_map", "normal_map", "occlusion_map"):
                    ref = getattr(mat, channel)
                    if ref is not None:
                        descriptors.append((f"material.{name}.{channel}", ref.offset, ref.bytes))

        if self.clips:
            from greenware.record.clips import check_name

            existing = set()
            names = [b.name for b in self.bones or ()]
            for clip in self.clips:
                check_name(clip.name, existing)
                existing.add(clip.name.casefold())
                for keys in (clip.rotations, clip.translations):
                    wanted = set(keys)
                    if keys != [n for n in names if n in wanted]:
                        raise ValueError(f"clip {clip.name} needs distinct bones in skeleton order")
                descriptors.append((f"clip {clip.name}", clip.samples["offset"], clip.samples["bytes"]))

        if descriptors:
            if self.binary is None:
                raise ValueError("record references binary data but has no binary sidecar metadata")
        if self.binary is not None:
            expected_file = f"{self.asset}.parts.bin"
            if self.binary.file != expected_file:
                raise ValueError(f"binary sidecar file must be {expected_file!r}, not {self.binary.file!r}")
            for label, offset, nbytes in descriptors:
                if offset + nbytes > self.binary.bytes:
                    raise ValueError(f"{label} slice ({offset}+{nbytes}) exceeds binary file size ({self.binary.bytes})")

    def _check_keys(self) -> None:
        owner: dict[str, int] = {}
        for p in self.parts:
            if p.key is not None and (first := owner.setdefault(p.key, p.id)) != p.id:
                raise ValueError(f"parts {first} and {p.id} both have key={p.key!r}; give one of them another key")

    def bone_of_parts(self) -> list[str | None]:
        """The bone each part is skinned to: its own, or the one its parent part sits on."""
        out: list[str | None] = []
        for p in self.parts:
            out.append(p.bone if p.bone is not None else (out[p.on] if p.on is not None else None))
        return out

    def _check_bones(self) -> None:
        """A skeleton: one root, each bone after its parent, names apart (even by case) and not the asset's, each
        role once, and every part on a bone."""
        bones = self.bones or []
        names = {b.name for b in bones}
        for p in self.parts:
            if p.shape.kind == "mesh" and "weights" in p.shape.params:
                for name in p.shape.params["weight_bones"]:
                    if name not in names:
                        raise ValueError(f"part {p.id} ({p.group}) has weights for unknown bone {name}. "
                                         "Define it with asset.bone() or use an existing bone name")
        if not bones:
            for p in self.parts:
                if p.bone is not None:
                    raise ValueError(f"part {p.id} is on bone {p.bone}, but the asset has no bones")
            return
        if len(bones) > LIMITS["bones"]:
            raise ValueError(f"more than {LIMITS['bones']} bones")
        seen: dict[str, str] = {}
        roles: set[str] = set()
        for i, b in enumerate(bones):
            if b.name.casefold() == self.asset.casefold():
                raise ValueError(f"bone {b.name} has the asset's own name")
            if b.name.casefold() in seen:
                raise ValueError(f"two bones are named {b.name} (names must differ by more than case)")
            if (b.on is None) != (i == 0):
                raise ValueError(f"bone {b.name}: the first bone is the root, with no on=, and every other bone "
                                 f"is on an earlier bone")
            if b.on is not None and b.on not in seen.values():
                raise ValueError(f"bone {b.name} is on {b.on}, which is not a bone declared before it")
            if b.role is not None:
                if b.role in roles:
                    raise ValueError(f"role {b.role} is given to two bones")
                roles.add(b.role)
            seen[b.name.casefold()] = b.name
        for p, bone in zip(self.parts, self.bone_of_parts()):
            if p.bone is not None and p.on is not None:
                raise ValueError(f"part {p.id} is on both a bone and a part; give one")
            if p.bone is not None and p.bone not in names:
                raise ValueError(f"part {p.id} is on bone {p.bone}, which the asset does not have")
            if bone is None:
                raise ValueError(f"part {p.id} ({p.group}) is on no bone: in an asset with bones, every part sits "
                                 f"on a bone, or on a part that does")
        later = "not built yet"
        if self.levels is not None:
            show_groups = {g for g, r in self.levels.rules.items() if isinstance(r, ShowFromRecord)}
            for p in self.parts:
                if p.group in show_groups and not (p.shape.kind == "mesh" and "weight_bones" in p.shape.params):
                    raise ValueError(
                        f"levels: part {p.id} ({p.group}) uses show_from and has no full-detail surface to copy bone "
                        "weights from. Give its mesh(..., weights=...), or keep it from level zero."
                    )
        if any(p.moves is not None for p in self.parts):
            raise ValueError(f"moves: moving parts in an asset with bones are {later}")
        owners: dict[str, set[str | None]] = {}
        for part, bone in zip(self.parts, self.bone_of_parts()):
            owners.setdefault(part.group, set()).add(bone)
        for request in self.collision or []:
            for group in request.groups:
                if len(owners.get(group, ())) > 1:
                    raise ValueError(f"collision: {group} spans several bones; use a separate group on each bone")

    def moving_groups(self) -> set[str]:
        """Groups with a part that moves or rides on one that does."""
        moving: list[bool] = []
        for p in self.parts:
            moving.append(p.moves is not None or (p.on is not None and moving[p.on]))
        return {p.group for p, m in zip(self.parts, moving) if m}

    def _check_gameplay(self) -> None:
        groups = {p.group for p in self.parts}
        moving = self.moving_groups()
        seen: set[str] = set()
        for c in self.collision or []:
            for group in c.groups:
                if group not in groups:
                    raise ValueError(f"collision: the asset has no group {group}")
                if group in moving:
                    raise ValueError(f"collision: {group} moves with a joint; an asset-frame proxy needs a fixed group")
                if group in seen:
                    raise ValueError(f"collision: {group} is named twice; each group gets one shape")
                seen.add(group)
        for group in (self.gameplay.surface or {}) if self.gameplay else {}:
            if group not in groups:
                raise ValueError(f"gameplay: surface names {group}, a group the asset does not have")

    def _check_colliders(self) -> None:
        seen = {group.casefold() for request in self.collision or [] for group in request.groups}
        for collider in self.colliders or []:
            name = collider.name.casefold()
            if name in seen:
                raise ValueError(f"collider {collider.name} is named twice; give it a unique collision name")
            seen.add(name)
            if collider.on is not None and collider.on >= len(self.parts):
                raise ValueError(f"collider {collider.name} is on part {collider.on}, which the asset does not have")

    def _check_fold(self, levels: LevelsRecord, group: str) -> None:
        """A fold names another group the asset has, and following folds from it never comes back to it."""
        groups = sorted({p.group for p in self.parts})
        into = levels.rules[group].fold
        if into == group:
            others = ", ".join(g for g in groups if g != group) or "another group"
            raise ValueError(f"levels: {group} folds into itself; fold it into the group that carries it or that it "
                             f"carries, one of: {others}")
        if into not in groups:
            raise ValueError(f"levels: {group} folds into {into}, a group the asset does not have; fold it into one "
                             f"of: {', '.join(g for g in groups if g != group)}")
        seen = [group]
        while isinstance(rule := levels.rules.get(into), FoldRecord):
            seen.append(into)
            if rule.fold in seen:
                raise ValueError(f"levels: the folds go round in a loop ({' into '.join(seen + [rule.fold])}); give "
                                 f"one of them its own rule, such as {into}=\"thin\" or {into}=\"keep\"")
            into = rule.fold

    def skin_rules(self) -> dict[str, tuple[str, str | None]]:
        """Each group's weight rule, and the bone for a rigid group. Transfer sources live on the request."""
        out = {p.group: ("joint-planes", None) for p in self.parts}
        whole = any(r.groups is None for r in self.skin or [])
        named = {g for r in self.skin or [] if r.groups for g in r.groups}
        for g in out:
            if whole and g not in named:
                out[g] = ("smooth", None)
        for r in self.skin or []:
            for g in r.groups or []:
                out[g] = (r.rule, r.bone)
        return out

    def _check_skin(self) -> None:
        """skin() requests that cannot both hold are refused, each naming the group, the bone and the next step."""
        if not self.skin:
            return
        bones = [b.name for b in self.bones or []]
        if not bones:
            raise ValueError("skin: the asset has no bones, so there is nothing to weight its groups to. Add bones "
                             "with asset.bone() and put the parts on them, or take out the skin() call")
        groups = list(dict.fromkeys(p.group for p in self.parts))
        said: dict[str, SkinRecord] = {}
        whole = 0
        for r in self.skin:
            if r.rule == "transfer":
                if r.bone is not None or not r.groups or not r.over:
                    raise ValueError("skin: name the garment and the body under it, as skin('jacket', over='body')")
                if len(set(r.over)) != len(r.over):
                    raise ValueError("skin: give each body group in over= once")
            elif r.over is not None:
                raise ValueError("skin: over= belongs only to a transfer. Give one rule per group")
            if r.rule == "rigid":
                if r.groups is None:
                    raise ValueError(f"skin: rigid={r.bone} names no group. Name the hard gear's group, as "
                                     f"skin('boot', rigid=foot)")
                if r.bone not in bones:
                    raise ValueError(f"skin: group {r.groups[0]} is rigid on bone {r.bone}, which the asset does not "
                                     f"have. Name one of its bones: {', '.join(bones[:12])}")
            elif r.bone is not None:
                raise ValueError(f"skin: a smooth request names bone {r.bone}; a group is smooth or rigid on a bone, "
                                 "not both. Keep smooth=True or rigid=, not both")
            if r.groups is None:
                whole += 1
                if whole > 1:
                    raise ValueError("skin: smooth weights for the whole asset are asked for twice. Ask once")
                continue
            for g in r.groups:
                if g not in groups:
                    more = f" and {len(groups) - 12} more" if len(groups) > 12 else ""
                    raise ValueError(f"skin: the asset has no group {g!r}. Name one it has: "
                                     f"{', '.join(groups[:12])}{more}")
                before = said.get(g)
                if before is not None:
                    if "transfer" in (before.rule, r.rule):
                        raise ValueError(f"skin: group {g} has two rules. Give it one source with over=, or remove "
                                         "the transfer to keep its own weights")
                    if before.rule == "rigid" and r.rule == "rigid" and before.bone != r.bone:
                        raise ValueError(f"skin: group {g} is rigid on two bones, {before.bone} and {r.bone}. A rigid "
                                         f"group follows one bone: keep one, or split the group in two")
                    if before.rule != r.rule:
                        raise ValueError(f"skin: group {g} is asked to be both rigid on {before.bone or r.bone} and "
                                         "smooth. Choose one: rigid for hard gear, smooth for what bends")
                    raise ValueError(f"skin: group {g} is named in two skin() calls. Name it once")
                said[g] = r
        for p in self.parts:
            if p.shape.kind == "mesh" and "weights" in p.shape.params and (whole or p.group in said):
                raise ValueError(f"skin: part {p.id} ({p.group}) already supplies mesh weights. "
                                 "Name only other groups in skin() or omit weights= from the mesh")
        slots = self.slot_of_groups()
        for r in self.skin:
            for source in r.over or []:
                if source not in groups:
                    raise ValueError(f"skin: over={source!r} names no body group. Name one the garment covers")
                if source in slots:
                    raise ValueError(f"skin: {source} belongs to slot {slots[source]}. Name the body under the slot")
                if source in said and said[source].rule != "smooth":
                    raise ValueError(f"skin: {source} has a {said[source].rule} rule. Use a body group with smooth "
                                     "or joint-plane weights under the garment")

    def _check_inside(self) -> None:
        from greenware.levels.rules import present

        if not self.inside:
            return
        groups = list(dict.fromkeys(p.group for p in self.parts))
        drawn = present(self, 0)
        for rule in self.inside:
            ids = {}
            for side in ("inner", "outer"):
                names = getattr(rule, side)
                for name in names:
                    if isinstance(name, str) and name not in groups:
                        more = f" and {len(groups) - 12} more" if len(groups) > 12 else ""
                        raise ValueError(f"inside: the asset has no group {name!r}. Name one it has: "
                                         f"{', '.join(groups[:12])}{more}")
                    if not isinstance(name, str) and not 0 <= name < len(self.parts):
                        raise ValueError(f"inside: the asset has no part {name}; its parts run from 0 to "
                                         f"{len(self.parts) - 1}")
                ids[side] = {p.id for p in self.parts if p.group in names or p.id in names}
                if not any(drawn[i] for i in ids[side]):
                    raise ValueError(f"inside: {', '.join(map(str, names))} is not drawn at full detail, where the "
                                     "check looks. Name a group that is")
            if both := sorted(ids["inner"] & ids["outer"]):
                raise ValueError(f"inside: part {both[0]} ({self.parts[both[0]].group}) is both inner and outer. "
                                 "Name it on one side only")

    def _check_levels(self, levels: LevelsRecord) -> None:
        groups = {p.group for p in self.parts}
        if levels.card is not None:
            if self.bones or any(p.moves for p in self.parts):
                raise ValueError("Use last=card() on a tree or other fixed asset. Keep real meshes for moving parts.")
            for group, rule in levels.rules.items():
                if isinstance(rule, (DropRecord, ShowFromRecord, BlockRecord)):
                    name, start = next(iter(rule.model_dump().items()))
                    if start >= levels.count - 1:
                        raise ValueError(f"levels: {group} uses {name} at the crossed cards. Change the group sooner.")
                    if (getattr(rule, "until", None) or 0) >= levels.count - 1:
                        raise ValueError(f"levels: {group} uses until={rule.until} at the crossed cards, which replace "
                                         "every group. Leave until out.")
        for group, rule in levels.rules.items():
            if group not in groups:
                raise ValueError(f"levels: the asset has no group {group}")
            if isinstance(rule, SimplifyRecord) and any(
                    p.group == group and p.shape.kind in GROWING for p in self.parts):
                raise ValueError(f"levels: {group} has growing parts. Use 'thin' or 'keep' for them "
                                 "and simplify() for hard surfaces.")
            if rule == "thin":
                made = sorted({p.shape.kind for p in self.parts if p.group == group} - set(GROWING))
                if made:
                    raise ValueError(f"levels: {group} has {', '.join(made)} parts; thin is for growing parts "
                                     f"({', '.join(GROWING)}); give it keep or drop")
            if isinstance(rule, DropRecord) and rule.drop >= levels.count:
                raise ValueError(f"levels: {group} drops from level {rule.drop}, past the last of {levels.count}")
            if isinstance(rule, FoldRecord):
                self._check_fold(levels, group)
            if isinstance(rule, (ShowFromRecord, BlockRecord)):
                name, start = next(iter(rule.model_dump().items()))
                if start >= levels.count:
                    raise ValueError(f"levels: {group} uses {name} from level {start}, past the last of {levels.count}")
                if (getattr(rule, "until", None) or 0) >= levels.count:
                    raise ValueError(f"levels: {group} uses until={rule.until}, past the last of {levels.count}. "
                                     "Leave until out to keep it to the last level")
                if isinstance(rule, ShowFromRecord) and rule.replaces is not None:
                    target = rule.replaces
                    if target not in groups:
                        raise ValueError(f"levels: {group} replaces {target!r}, which the asset does not have")
                    if target == group:
                        raise ValueError(f"levels: {group} cannot replace itself")
                    other = levels.rules.get(target)
                    if other is not None:
                        ok = ((isinstance(other, DropRecord) and other.drop == rule.show_from)
                              or (isinstance(other, ShowFromRecord) and other.until == rule.show_from))
                        if not ok:
                            raise ValueError(
                                f"levels: {group} replaces {target} at level {rule.show_from}, but {target} has a "
                                f"conflicting rule; omit {target}'s rule or drop it at level {rule.show_from}"
                            )
        # Every level must draw something and every drop must be reachable.
        from greenware.levels.rules import level_count, lost_with_parent, present

        count = level_count(self)
        if levels.card is not None:
            if count < levels.count:
                raise ValueError(f"The tree stops changing before the cards. Use levels({count}, last=card()) "
                                 "or thin a group in the intermediate levels.")
            count -= 1
        if not any(present(self, 0)):
            raise ValueError("levels: level 0 would draw nothing; keep at least one group at full detail")
        for k in range(1, count):
            if not any(present(self, k)):
                if lost := lost_with_parent(self, k):
                    raise ValueError(f"levels: level {k} would draw nothing: {lost[0]} would stay, but it is on {lost[1]}, "
                                     f"which is not drawn at level {k}. Keep {lost[1]}, or put {lost[0]} on a part that "
                                     "stays")
                raise ValueError(f"levels: level {k} would draw nothing, since every group is dropped by then; "
                                 f"keep at least one group to the last level")
        # A cover miss can truncate a valid sequence before a planned drop or
        # stand-in. Judge reachability on the author's original sequence. The
        # nonempty checks above still apply to the meshes the build kept.
        if levels.calibrated is not None and levels.calibrated.stopped:
            original = self.model_copy(update={"levels": levels.model_copy(update={"calibrated": None})})
            planned = level_count(original) - int(levels.card is not None)
            if count >= planned:
                raise ValueError("levels: calibration reports a stop without an omitted level")
            count = planned
        for group, rule in levels.rules.items():
            if isinstance(rule, DropRecord) and rule.drop >= count:
                raise ValueError(
                    f"levels: {group} drops from level {rule.drop}, which is never reached: level {count} would "
                    f"draw the same parts as level {count - 1}, so the far levels stop at {count}. Drop it from "
                    f"level {count}, or thin or drop another group sooner")
            if isinstance(rule, (ShowFromRecord, BlockRecord)):
                name, start = next(iter(rule.model_dump().items()))
                if start >= count:
                    raise ValueError(f"levels: {group} uses {name} from level {start}, which is never reached. "
                                     f"Use {name}({count}), or change another group sooner")
                if (getattr(rule, "until", None) or 0) >= count:
                    raise ValueError(f"levels: {group} uses until={rule.until}, which is never reached. The far levels "
                                     f"stop at {count}. Leave until out, or change another group sooner")
