"""Whether a thing fits: its contact shapes what is drawn, a moving part its surroundings, and its mass its material.

Experimental: names and results may change between releases.

All of it reads finished surfaces and changes nothing. Lengths are in metres, as a bundle stores them. Each function but
`joint_clearance` takes arrays, or the parts that `greenware.read` gives. Greenware calls none of this in a build.
"""
from __future__ import annotations

import heapq
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from greenware._arrays import real, reals, triples
from greenware.measure.inside import BLOCK, Near, _components, _curve_order, _dot, _expand, closest

__all__ = ["Clearance", "ColliderFit", "JointClearance", "Mass", "ShapeFit", "asset_mass", "collider_fit",
           "joint_clearance", "part_mass", "travel_clearance"]

TOUCH = 1e-6  # nearer than this is touching: a bundle stores 32-bit places, and its shapes to the micrometre


def _faces(positions, triangles, label="") -> np.ndarray:
    p = reals(positions, f"{label}positions", (None, 3))
    return p[triples(triangles, f"{label}triangles", len(p))]


# Inside or outside ---------------------------------------------------------------------------------------------------

class _Inside:
    """Says which places a surface closes in: those it winds round more than half a turn, by the solid angle it fills.

    So separate parts that overlap count as one solid, and a small hole in one does no harm. From twice a block's own
    reach its triangles count together, as one (Barill and others, Fast winding numbers, 2018)."""

    def __init__(self, faces):
        self.faces = faces[_curve_order(faces.mean(axis=1))]
        self.starts = np.arange(0, len(faces), BLOCK)
        self.ends = np.append(self.starts[1:], len(faces))
        normal = np.cross(self.faces[:, 1] - self.faces[:, 0], self.faces[:, 2] - self.faces[:, 0]) / 2
        area = np.linalg.norm(normal, axis=1) + 1e-300
        whole = np.add.reduceat(area, self.starts)
        self.normal = np.add.reduceat(normal, self.starts, axis=0)
        self.middle = np.add.reduceat(area[:, None] * self.faces.mean(axis=1), self.starts, axis=0) / whole[:, None]
        off = self.faces - np.repeat(self.middle, self.ends - self.starts, axis=0)[:, None]
        self.reach = np.sqrt(np.maximum.reduceat(_dot(off, off).max(axis=1), self.starts))

    def __call__(self, points) -> np.ndarray:
        turns = np.zeros(len(points))
        rows = max(1, 400_000 // len(self.starts))
        for at in range(0, len(points), rows):
            p = points[at:at + rows]
            to = self.middle[None] - p[:, None]
            far = np.sqrt(_dot(to, to))
            near = far <= 2 * self.reach
            angle = np.divide(_dot(to, self.normal[None]), far ** 3, out=np.zeros_like(far), where=~near).sum(axis=1)
            who, block = np.nonzero(near)
            row, tri = _expand(self.starts[block], self.ends[block])
            for k in range(0, len(tri), 100_000):
                i = who[row[k:k + 100_000]]
                angle += np.bincount(i, _solid_angle(self.faces[tri[k:k + 100_000]] - p[i][:, None]), minlength=len(p))
            turns[at:at + rows] = angle
        return turns > 2 * np.pi


def _solid_angle(f) -> np.ndarray:
    """What each triangle fills of the view from the origin (Van Oosterom and Strackee, 1983)."""
    (ax, ay, az), (bx, by, bz), (cx, cy, cz) = (f[:, k].T for k in range(3))
    a, b, c = (np.sqrt(x * x + y * y + z * z) for x, y, z in ((ax, ay, az), (bx, by, bz), (cx, cy, cz)))
    down = (a * b + ax * bx + ay * by + az * bz) * c + (bx * cx + by * cy + bz * cz) * a + (
        cx * ax + cy * ay + cz * az) * b
    return 2 * np.arctan2(ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx), down)


def _distance(near: Near, faces, points) -> np.ndarray:
    row, weight = near(points)
    off = points - np.einsum("ij,ijk->ik", weight, faces[row])
    return np.sqrt(_dot(off, off))


def _hull(points) -> np.ndarray | None:
    """The triangles of the convex hull round these points, or None when they are all in one plane."""
    import manifold3d

    hull = manifold3d.Manifold.hull_points(np.unique(points, axis=0))
    if hull.is_empty() or hull.volume() <= 0:
        return None
    mesh = hull.to_mesh64()
    return np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3][np.asarray(mesh.tri_verts).astype(np.intp)]


class _Convex:
    """A convex hull's inside, from its planes."""

    def __init__(self, faces):
        normal = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        size = np.linalg.norm(normal, axis=1)
        self.normal = normal[size > 0] / size[size > 0, None]
        self.off = _dot(self.normal, faces[size > 0, 0])

    def __call__(self, points) -> np.ndarray:
        return (points @ self.normal.T - self.off).max(axis=1) <= 0


# Contact shapes -------------------------------------------------------------------------------------------------------

class _Shape:
    """One contact shape as a solid: a collider that greenware.read gives, or a piece that asset.collider() takes."""

    def __init__(self, given, number: int):
        if isinstance(given, Mapping) and getattr(given.get("shape"), "kind", None) in ("box", "capsule"):
            self._from_piece(given, number)
        elif getattr(given, "shape", None) in ("box", "capsule", "hull"):
            self.name, self.kind = given.group, given.shape
            self.center, self.axes, self.size = given.center, given.axes, given.size
            self.axis, self.radius, self.length = given.axis, given.radius, given.length
            self.points = given.points
        else:
            raise ValueError(f"colliders row {number} is no contact shape, got {type(given).__name__}. Give what "
                             "greenware.read(bundle).colliders holds, or pieces from fit_capsules(), fit_boxes() or "
                             "fill_outline()")
        if self.kind == "hull":
            self.points = np.asarray(self.points, dtype=np.float64)
            self.faces = _hull(self.points)
            if self.faces is None:
                raise ValueError(f"collider {self.name} is a flat hull, which holds nothing. Use a box or a capsule")
            self.near, self.holds = Near(self.faces), _Convex(self.faces)
            low, high = self.points.min(axis=0), self.points.max(axis=0)
            self.center, self.frame, self.half = (low + high) / 2, np.eye(3), (high - low) / 2
        elif self.kind == "capsule":
            self.axis = np.asarray(self.axis, dtype=np.float64)
            self.frame = _across(self.axis).T
            self.half = np.array([self.radius, self.radius, self.radius + self.length / 2])
        else:
            self.frame, self.half = np.asarray(self.axes, dtype=np.float64), np.asarray(self.size) / 2

    def _from_piece(self, given, number):
        from greenware.draw.kinds import axis_frame
        from greenware.draw.mesh import place

        shape, turn = given["shape"], given.get("turn")
        frame = place(given.get("at"), (0, 0, turn) if turn is not None and np.ndim(turn) == 0 else turn)
        frame = frame @ place(shape.at, shape.turn)
        self.name, self.kind = given.get("name", f"piece {number}"), shape.kind
        self.center, self.axes, self.points = frame[:3, 3], frame[:3, :3].T, None
        if self.kind == "box":
            self.size = np.asarray(shape.params["size"], dtype=np.float64)
        else:  # the program's capsule runs from tip to tip from its place, and a stored one from sphere to sphere
            self.radius, tips = shape.params["radius"], shape.params["length"]
            self.axis = frame[:3, :3] @ axis_frame(shape.params["axis"])[:, 2]
            self.center, self.length = self.center + self.axis * tips / 2, max(0., tips - 2 * self.radius)

    def nearest(self, points) -> np.ndarray:
        """The place in the solid shape nearest to each point: the point itself, where the shape holds it."""
        if self.kind == "hull":
            out, found = np.flatnonzero(~self.holds(points)), points.copy()
            if len(out):
                row, weight = self.near(points[out])
                found[out] = np.einsum("ij,ijk->ik", weight, self.faces[row])
            return found
        local = (points - self.center) @ self.frame.T
        if self.kind == "box":
            return self.center + np.clip(local, -self.half, self.half) @ self.frame
        spine = np.zeros_like(local)
        spine[:, 2] = np.clip(local[:, 2], -self.length / 2, self.length / 2)
        off = local - spine
        size = np.sqrt(_dot(off, off))[:, None]
        return self.center + (spine + off * np.minimum(1, self.radius / np.maximum(size, 1e-300))) @ self.frame

    def corners(self) -> np.ndarray:
        """The places among which the farthest from anything convex must be: a round end is given as 500."""
        if self.kind == "hull":
            return self.points
        if self.kind == "box":
            return self.center + CUBE[np.abs(CUBE).min(axis=1) == 1] * self.half @ self.frame
        z = 1 - (2 * np.arange(500) + 1) / 500
        turn = np.arange(500) * np.pi * (3 - 5 ** .5)  # the golden angle, which spreads them evenly
        ball = np.column_stack((np.sqrt(1 - z * z) * np.cos(turn), np.sqrt(1 - z * z) * np.sin(turn), z)) * self.radius
        ball[:, 2] += np.where(z > 0, 1, -1) * self.length / 2
        return self.center + ball @ self.frame

    def places(self) -> tuple[np.ndarray, float]:
        """Places all through the shape and on its skin, its corners among them, and how far apart they are."""
        step = 2 * float(self.half.max()) / SPACES
        count = np.maximum(np.ceil(2 * self.half / step - 1e-9).astype(int), 2) // 2 * 2 + 1
        rows = np.meshgrid(*(np.linspace(-h, h, n) for h, n in zip(self.half, count)), indexing="ij")
        grid = self.center + np.stack(rows, axis=-1).reshape(-1, 3) @ self.frame
        held = self.nearest(grid)
        held = held[np.linalg.norm(held - grid, axis=1) <= step]
        return (held if self.points is None else np.vstack((held, self.points))), step


SPACES = 12  # spaces looked at along a shape's longest side, before the farthest is looked at closer
CUBE = np.stack(np.meshgrid(*[np.linspace(-1, 1, 5)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
SPOTS = 4096  # places on the drawn surface, each standing for the same area


def _across(axis) -> np.ndarray:
    """Three unit columns, each square to the others: two across the axis, and the axis."""
    u = np.cross(np.eye(3)[np.abs(axis).argmin()], axis)
    u = u / np.linalg.norm(u)
    return np.column_stack((u, np.cross(axis, u), axis))


def _farthest(shape: _Shape, near: Near, faces, holds) -> tuple[float, np.ndarray]:
    """How far the shape stands out of a surface, and where: the farthest of its places the surface does not hold."""

    def look(points):
        far = _distance(near, faces, points)
        order = np.argsort(-far, kind="stable")
        for at in range(0, len(order), 256):
            rows = order[at:at + 256]
            if far[rows[0]] <= TOUCH:
                break
            free = rows[~holds(points[rows])]
            if len(free) and far[free[0]] > TOUCH:
                return float(far[free[0]]), points[free[0]]
        return 0., None

    places, step = shape.places()
    far, place = look(places)
    for _ in range(6 if place is not None else 0):
        found, where = look(shape.nearest(place + step * CUBE))
        if found > far:
            far, place = found, where
        step /= 2
    return far, shape.center + 0. if place is None else place


def _spread(faces) -> np.ndarray:
    """SPOTS places on the surface, each standing for the same area, the same ones every time."""
    a, b, c = faces[:, 0], faces[:, 1], faces[:, 2]
    so_far = np.cumsum(np.linalg.norm(np.cross(b - a, c - a), axis=1))
    i = np.arange(SPOTS) + .5
    row = np.minimum(np.searchsorted(so_far, i / SPOTS * so_far[-1]), len(faces) - 1)
    # The plastic number's two steps fill a square evenly (Roberts, 2018). The far half folds over onto the triangle.
    u, v = i * .7548776662466927 % 1, i * .5698402909980532 % 1
    fold = u + v > 1
    u, v = np.where(fold, 1 - u, u)[:, None], np.where(fold, 1 - v, v)[:, None]
    return a[row] + u * (b - a)[row] + v * (c - a)[row]


@dataclass(frozen=True)
class ShapeFit:
    """One contact shape. `out` is how far it stands out of what is drawn: the distance from `place` to the nearest
    drawn surface, where `place` is the farthest spot in the shape that nothing drawn fills. `beyond` is how far the
    shape passes the convex hull round everything drawn. A shape that only bridges a hollow has an `out` and no
    `beyond`."""

    name: str
    out: float
    place: np.ndarray
    beyond: float


@dataclass(frozen=True)
class ColliderFit:
    """`shapes` has each contact shape, in the order given. `off` is the distance from the drawn surface to the nearest
    contact shape that 97 % of the drawn area keeps within, and `worst` the longest, at `place`, to the shape called
    `nearest`. A drawn spot inside a shape is at no distance."""

    shapes: tuple[ShapeFit, ...]
    off: float
    worst: float
    place: np.ndarray
    nearest: str


def collider_fit(colliders, positions, triangles) -> ColliderFit:
    """Compare contact shapes with the drawn surface, at rest. Nothing is refused for fitting badly: some shapes are
    coarse on purpose.

    `colliders` is `greenware.read(bundle).colliders`, or the pieces that `fit_capsules`, `fit_boxes` and
    `fill_outline` give. Pass the surface those shapes stand for: the whole asset, or one part with its own shapes.
    Each shape is looked at in 12 spaces along its longest side, inside as well as on its skin, and more closely around
    the farthest spot. So a gap narrower than one space can be missed.
    """
    faces = _faces(positions, triangles)
    shapes = [_Shape(given, k) for k, given in enumerate(colliders)]
    if not shapes:
        raise ValueError("there are no contact shapes to compare. Add one with asset.collider() or asset.collision()")
    near, inside = Near(faces), _Inside(faces)
    hull = _hull(faces.reshape(-1, 3))
    around = None if hull is None else (Near(hull), _Convex(hull))
    rows = []
    for shape in shapes:
        out, place = _farthest(shape, near, faces, inside)
        beyond = out  # past a flat surface there is no hollow to bridge
        if around is not None:
            corners = shape.corners()
            corners = corners[~around[1](corners)]
            beyond = float(_distance(around[0], hull, corners).max(initial=0))
        rows.append(ShapeFit(shape.name, out, place, beyond if beyond > TOUCH else 0.))
    spots = np.vstack((_spread(faces), np.unique(faces.reshape(-1, 3), axis=0)))
    far, which = np.full(len(spots), np.inf), np.zeros(len(spots), int)
    for k, shape in enumerate(shapes):
        d = np.linalg.norm(spots - shape.nearest(spots), axis=1)
        which[d < far] = k
        far = np.minimum(far, d)
    far[far <= TOUCH] = 0
    at = int(far.argmax())
    return ColliderFit(tuple(rows), float(np.percentile(far[:SPOTS], 97)), float(far[at]), spots[at],
                       shapes[which[at]].name)


# A moving part --------------------------------------------------------------------------------------------------------

LOOKS = 4000  # positions of the moving part measured at most


@dataclass(frozen=True)
class Clearance:
    """`gap` is the least gap found over the travel, with the moving part at the position `at`: degrees for a hinge,
    metres for a slide. It is 0 where the two touch or pass through each other, and `at` is then where they first
    meet on the way out from rest, to within 1/4096 of the way. `bound` is a distance they are never nearer than, at
    any position, so the true least gap is from `bound` to `gap`.

    `moving_place` and `fixed_place` are the two places that near each other, with the part moved to `at`.
    `moving_triangle` and `fixed_triangle` are the rows they are in, and `looked` is how many positions were
    measured. At 4,000 the search stopped early: then `bound` may be lower than it need be, and an earlier place where
    they meet may be missed."""

    gap: float
    at: float
    bound: float
    moving_place: np.ndarray
    fixed_place: np.ndarray
    moving_triangle: int
    fixed_triangle: int
    looked: int


@dataclass(frozen=True)
class JointClearance(Clearance):
    """A Clearance, and the groups of the two parts that come nearest."""

    moving: str
    fixed: str


def _flat_box(faces, hinge: bool) -> tuple[np.ndarray, np.ndarray]:
    """What the travel leaves alone in each triangle, as a low and a high corner: the distance from a hinge's axis and
    the height along it, or the two directions across a slide."""
    if not hinge:
        return faces[..., :2].min(axis=1), faces[..., :2].max(axis=1)
    flat = faces[..., :2]
    edge = np.roll(flat, -1, axis=1) - flat
    size = (edge ** 2).sum(axis=2)
    t = np.clip(np.divide(-(flat * edge).sum(axis=2), size, out=np.zeros_like(size), where=size > 0), 0, 1)
    low = np.sqrt(((flat + t[..., None] * edge) ** 2).sum(axis=2).min(axis=1))
    side = flat[..., 0] * edge[..., 1] - flat[..., 1] * edge[..., 0]
    low[(side > 0).all(axis=1) | (side < 0).all(axis=1)] = 0  # the axis runs through the triangle
    high = np.sqrt((flat ** 2).sum(axis=2).max(axis=1))
    return (np.column_stack((low, faces[..., 2].min(axis=1))), np.column_stack((high, faces[..., 2].max(axis=1))))


def _gap(lo_a, hi_a, lo_b, hi_b) -> np.ndarray:
    return np.sqrt((np.maximum(0., np.maximum(lo_b - hi_a, lo_a - hi_b)) ** 2).sum(axis=-1))


def _through(x, y) -> np.ndarray:
    """Whether an edge of each triangle in `x` runs through its partner in `y`."""
    edge = np.roll(y, -1, axis=1) - y
    normal = np.cross(edge[:, 0], edge[:, 1])
    side = np.einsum("nkj,nj->nk", x - y[:, :1], normal)
    after = np.roll(side, -1, axis=1)
    cuts = side * after < 0
    share = np.divide(side, side - after, out=np.zeros_like(side), where=cuts)
    hit = x + share[..., None] * (np.roll(x, -1, axis=1) - x)
    left = np.cross(edge[:, None], hit[:, :, None] - y[:, None])
    return (cuts & (np.einsum("nkej,nj->nke", left, normal) >= 0).all(axis=2)).any(axis=1)


def _edges(x, y) -> tuple[np.ndarray, ...]:
    """Where an edge of each triangle and one of its partner's are nearest away from their ends, for the nearest such
    two of the nine: a place on each, and their distance squared. Edges that run side by side are nearest at an end,
    which the corners cover."""
    d, e = (np.roll(x, -1, axis=1) - x)[:, :, None], (np.roll(y, -1, axis=1) - y)[:, None]
    off = y[:, None] - x[:, :, None]
    cross = np.cross(d, e)
    size = _dot(cross, cross)
    apart = size > 1e-12 * _dot(d, d) * _dot(e, e)
    size = np.where(apart, size, 1.)
    s, t = _dot(np.cross(off, e), cross) / size, _dot(np.cross(off, d), cross) / size
    apart &= (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    square = np.where(apart, _dot(off, cross) ** 2 / size, np.inf).reshape(-1, 9)
    k, row = square.argmin(axis=1), np.arange(len(x))
    i, j = k // 3, k % 3
    s, t = s[row, i, j][:, None], t[row, i, j][:, None]
    return x[row, i] + s * d[row, i, 0], y[row, j] + t * e[row, 0, j], square[row, k]


def _apart(x, y) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The gap between each triangle and its partner, and the place on each where they are nearest. Where one passes
    through the other the gap is 0, and the places are only near by."""
    on_x, on_y, best = _edges(x, y)
    for k in range(3):
        for a, b, there, here in ((x, y, on_x, on_y), (y, x, on_y, on_x)):
            place = np.einsum("ij,ijk->ik", closest(a[:, k], b[:, 0], b[:, 1], b[:, 2]), b)
            off = a[:, k] - place
            square = _dot(off, off)
            nearer = square < best
            best[nearer], there[nearer], here[nearer] = square[nearer], a[nearer, k], place[nearer]
    best[_through(x, y) | _through(y, x)] = 0
    return np.sqrt(best), on_x, on_y


def _crossing(x, y) -> np.ndarray | None:
    """A place where one triangle passes through the other, or None when neither does."""
    for a, b in ((x, y), (y, x)):
        if _through(a[None], b[None])[0]:
            side = (a - b[0]) @ np.cross(b[1] - b[0], b[2] - b[0])
            for k, end in ((0, 1), (1, 2), (2, 0)):
                if side[k] * side[end] < 0:
                    hit = a[k] + side[k] / (side[k] - side[end]) * (a[end] - a[k])
                    if _distance(Near(b[None]), b[None], hit[None])[0] < TOUCH:
                        return hit
    return None


class _Travel:
    """A moving and a fixed surface in the joint's own frame, its axis along z. Triangles go in blocks of neighbours, so
    that only pairs of blocks that could come near are opened."""

    def __init__(self, moving, fixed, hinge: bool):
        self.hinge = hinge
        self.rows, self.fixed_rows = _curve_order(moving.mean(axis=1)), _curve_order(fixed.mean(axis=1))
        self.moving, self.fixed = moving[self.rows], fixed[self.fixed_rows]
        self.flat, self.fixed_flat = _flat_box(self.moving, hinge), _flat_box(self.fixed, hinge)
        self.box = self.fixed.min(axis=1), self.fixed.max(axis=1)
        self.starts, self.fixed_starts = (np.arange(0, len(f), max(BLOCK, len(f) // 1000 + 1))
                                          for f in (self.moving, self.fixed))
        self.ends = np.append(self.starts[1:], len(self.moving))
        self.fixed_ends = np.append(self.fixed_starts[1:], len(self.fixed))
        self.box_blocks = self._blocks(self.box, self.fixed_starts)
        flat, fixed_flat = self._blocks(self.flat, self.starts), self._blocks(self.fixed_flat, self.fixed_starts)
        floor = _gap(flat[0][:, None], flat[1][:, None], *fixed_flat)
        self.i, self.j = (v.ravel() for v in np.indices(floor.shape))
        self.floor = floor.ravel()

    @staticmethod
    def _blocks(box, starts):
        return np.minimum.reduceat(box[0], starts, axis=0), np.maximum.reduceat(box[1], starts, axis=0)

    def moved(self, faces, position: float) -> np.ndarray:
        out = faces.copy()
        if self.hinge:
            c, s = math.cos(position), math.sin(position)
            out[..., 0], out[..., 1] = c * faces[..., 0] - s * faces[..., 1], s * faces[..., 0] + c * faces[..., 1]
        else:
            out[..., 2] += position
        return out

    def _closing(self, faces, way, half: float) -> np.ndarray:
        """The most each corner of each triangle moves along its `way` while the part stays within `half` of here."""
        if not self.hinge:
            return np.repeat(np.abs(way[:, 2, None]) * half, 3, axis=1)
        x, y = way[:, 0, None], way[:, 1, None]
        turn, pull = np.abs(faces[..., 1] * x - faces[..., 0] * y), -(faces[..., 0] * x + faces[..., 1] * y)
        return turn * math.sin(min(half, math.pi / 2)) + np.maximum(pull, 0) * (1 - math.cos(min(half, math.pi)))

    def look(self, position: float, half: float, best: float, tolerance: float):
        """The least gap with the part at `position`, where it is under `best`, and its pair of triangles. Then a
        distance that no pair is nearer than while the part stays within `half` of there, up to the least gap known."""
        keep = self.floor < best
        if not keep.all():  # the least gap known only shrinks, so what it rules out stays out
            self.i, self.j, self.floor = self.i[keep], self.j[keep], self.floor[keep]
        faces = self.moved(self.moving, position)
        box = faces.min(axis=1), faces.max(axis=1)
        # No point moves farther than this: on a hinge, the chord of its turn at its own distance from the axis.
        drift = 2 * self.flat[1][:, 0] * math.sin(min(half, math.pi) / 2) if self.hinge else np.full(len(faces), half)
        low, high = self._blocks(box, self.starts)
        apart = _gap(low[self.i], high[self.i], self.box_blocks[0][self.j], self.box_blocks[1][self.j])
        floor = np.maximum(self.floor, apart - np.maximum.reduceat(drift, self.starts)[self.i])
        near = np.flatnonzero(floor < best)
        near = near[np.argsort(floor[near], kind="stable")]
        pair, least, at, size = None, best, 0, 8
        while at < len(near) and floor[near[at]] < best:
            if least < best - tolerance:  # enough is known: this stretch has to be cut in two
                return best, pair, min(least, float(floor[near[at]]))
            some = near[at:at + size]
            at, size = at + size, min(2 * size, 256)
            row, a = _expand(self.starts[self.i[some]], self.ends[self.i[some]])
            again, b = _expand(self.fixed_starts[self.j[some]][row], self.fixed_ends[self.j[some]][row])
            a = a[again]
            flat = _gap(self.flat[0][a], self.flat[1][a], self.fixed_flat[0][b], self.fixed_flat[1][b])
            keep = np.maximum(flat, _gap(box[0][a], box[1][a], self.box[0][b], self.box[1][b]) - drift[a]) < best
            if not keep.any():
                continue
            a, b, flat = a[keep], b[keep], flat[keep]
            gap, here, there = _apart(faces[a], self.fixed[b])
            k = int(gap.argmin())
            if gap[k] < best:
                best, pair = float(gap[k]), (int(a[k]), int(b[k]))
            # The fixed triangle lies wholly behind the plane through its nearest place, square to the gap. Each corner
            # of the moving one has its own way to go to that plane, and what moves along the plane comes no nearer.
            way = np.divide(there - here, gap[:, None], out=np.zeros_like(here), where=gap[:, None] > 0)
            left = np.einsum("ikx,ix->ik", there[:, None] - faces[a], way) - self._closing(faces[a], way, half)
            least = min(least, best, float(np.maximum(flat, np.maximum(gap - drift[a], left.min(axis=1))).min()))
        return best, pair, least

    def first_touch(self, start: float, end: float, looked: int):
        """Where the two first touch on the way from `start` to `end`, with the pair of triangles, or None. It leaves
        out a stretch only when they cannot touch in it, or when it is under 1/4096 of the way. Then how many positions
        have been looked at."""
        found, todo, least = None, [(start, end)] if start != end else [], abs(end - start) / 4096
        while todo and looked < LOOKS:
            a, b = todo.pop()
            middle, looked = (a + b) / 2, looked + 1
            gap, pair, _ = self.look(middle, 0., 2 * TOUCH, TOUCH)
            if gap <= TOUCH:
                found, todo = (middle, pair), [(a, middle)] if abs(b - a) > least else []
            elif abs(b - a) > least and self.look(middle, abs(b - a) / 2, 2 * TOUCH, TOUCH)[2] <= TOUCH:
                todo += [(middle, b), (a, middle)]
        return found, looked

    def buried(self) -> bool:
        """Whether a piece of one lies in the solid of the other. Then it does so all along, or the two would touch."""
        return any(_Inside(b)(_one_of_each(a)).any() for a, b in ((self.moving, self.fixed), (self.fixed, self.moving)))


def _slack(gap: float, tolerance: float) -> float:
    """How far `bound` may end below `gap`. Under half of it, so that two parts that never touch end above 0."""
    return min(tolerance, max(gap, TOUCH) / 2)


def _one_of_each(faces) -> np.ndarray:
    """A corner of each separate piece of a surface."""
    points, rows = np.unique(faces.reshape(-1, 3), axis=0, return_inverse=True)
    rows = rows.reshape(-1, 3)
    piece = _components(len(points), np.vstack((rows[:, :2], rows[:, 1:])))
    return points[np.unique(piece, return_index=True)[1]]


def travel_clearance(moving, fixed, moves, *, pivot=(0, 0, 0), travel=None, tolerance=1e-4) -> Clearance:
    """The least gap between a moving part and what stands still, over the whole travel and not only where it is drawn.

    `moving` and `fixed` are each a (positions, triangles) pair, as drawn. `moves` is the hinge() or slide() that
    asset.part() takes, with its axis in the frame of the positions, and `pivot` is a point on a hinge's axis. `travel`
    looks at a stretch of the movement in place of all of it: give one that leaves out a place where the two are meant
    to touch, such as a lid at rest on its rim.

    No point moves farther between two positions than its distance from the axis allows, and that distance and its
    height along the axis never change. So each stretch of the travel has a gap it cannot go under, and only a stretch
    that could still hold a smaller one is looked at again. It stops when `bound` is within `tolerance` of `gap` and at
    least half of it, so a `bound` above 0 says that the two never touch. After 4,000 positions it stops as it is.
    """
    try:
        given = [_faces(*pair, f"{label} ") for pair, label in ((moving, "moving"), (fixed, "fixed"))]
    except TypeError:
        raise ValueError("moving and fixed are each a pair, (positions, triangles)") from None
    if getattr(moves, "kind", None) not in ("hinge", "slide"):
        raise ValueError(f"moves must be a hinge() or a slide(), got {type(moves).__name__}")
    pivot = reals(pivot, "pivot", (3,))
    tolerance = real(tolerance, "tolerance", above=0)
    low, high = reals(moves.limits if travel is None else travel, "travel", (2,))
    if not low < high:
        raise ValueError(f"travel is (low, high) with low below high, got ({low:g}, {high:g})")
    hinge = moves.kind == "hinge"
    unit = math.pi / 180 if hinge else 1.
    frame = _across(reals(moves.axis, "moves.axis", (3,)))
    joint = _Travel(*((f - pivot) @ frame for f in given), hinge)

    first = np.linspace(low, high, 17)
    first = np.unique(np.append(first, 0.) if low < 0 < high else first) * unit
    best, pair, at, looked = math.inf, (0, 0), float(first[0]), 0
    for position in sorted(first.tolist(), key=lambda v: (abs(v), v)):  # from rest outwards
        gap, found, _ = joint.look(position, 0., best, tolerance)
        looked += 1
        if found is not None:
            best, pair, at = gap, found, position
        if best <= TOUCH:
            break
    todo = [(0., a, b) for a, b in zip(first[:-1].tolist(), first[1:].tolist())] if best > TOUCH else []
    bound = best
    while todo and todo[0][0] < best - _slack(best, tolerance) and looked < LOOKS:
        _, a, b = heapq.heappop(todo)
        middle, half = (a + b) / 2, (b - a) / 2
        gap, found, least = joint.look(middle, half, best, _slack(best, tolerance))
        looked += 1
        if found is not None:
            best, pair, at = gap, found, middle
        if least < best - _slack(best, tolerance):
            heapq.heappush(todo, (least, a, middle))
            heapq.heappush(todo, (least, middle, b))
        else:
            bound = min(bound, least)
    if best <= TOUCH:
        rest = min(max(0., float(first[0])), float(first[-1]))
        for way in (1, -1):  # out from rest to each side, no farther than where they are known to touch
            end = min(max(rest + way * abs(at - rest), float(first[0])), float(first[-1]))
            sooner, looked = joint.first_touch(rest, end, looked)
            if sooner is not None:
                at, pair = sooner
    bound = min(bound, best, todo[0][0] if todo else math.inf)
    if best <= TOUCH or joint.buried():
        best = bound = 0.
    x, y = joint.moved(joint.moving[pair[0]], at), joint.fixed[pair[1]]
    hit = _crossing(x, y)
    places = [v[0] for v in _apart(x[None], y[None])[1:]] if hit is None else [hit, hit]
    return Clearance(best, at / unit + 0., max(0., bound), *(p @ frame.T + pivot for p in places),
                     int(joint.rows[pair[0]]), int(joint.fixed_rows[pair[1]]), looked)


def joint_clearance(bundle, joint: str, *, travel=None, without=(), tolerance=1e-4) -> JointClearance:
    """`travel_clearance` for a moving part of a built asset, against everything in the asset that does not ride on it.

    `joint` is the moving part's node, as the sidecar's joints name it: its key=, or its group. Other joints stay at
    rest. `without` names groups to leave out, such as a hinge pin that is meant to touch both sides.
    """
    from greenware.bundle.frame import TO_GLTF
    from greenware.bundle.read import node_rest, read_bundle
    from greenware.errors import GreenwareError
    from greenware.geom import merge_meshes
    from greenware.matrix.corners import subtree
    from greenware.ops.paths import resolve
    from greenware.readback import read

    built = read(bundle)
    stored = read_bundle(resolve(bundle), looking=True)
    joints = {row["node"]: row for row in stored.sidecar.get("joints", [])}
    if joint not in joints:
        names = ", ".join(joints)
        raise GreenwareError("BAD_ARGUMENT", f"{built.asset} has no joint {joint!r}",
                             f"give one of its joints: {names}" if names else
                             "give a part that moves: make one with asset.part(..., moves=hinge(...))")
    without = {without} if isinstance(without, str) else set(without)
    unknown = sorted(without - {p.group for p in built.parts})
    if unknown:
        raise GreenwareError("BAD_ARGUMENT", f"without= names {unknown[0]!r}, which {built.asset} does not draw",
                             f"give groups it draws: {', '.join(dict.fromkeys(p.group for p in built.parts))}")
    riding = subtree(stored.sidecar, joint)
    parts = [p for p in built.parts if p.group not in without]
    sides = [[p for p in parts if (p.node in riding) is moves] for moves in (True, False)]
    for side, what in zip(sides, ("moves with", "stands still beside")):
        if not side:
            raise GreenwareError("BAD_ARGUMENT", f"nothing {what} {joint}", "name fewer groups in without=")
    rest = TO_GLTF.T @ node_rest(stored.levels[0][0])[joint][:3, :3] @ TO_GLTF
    row = joints[joint]
    pivot = TO_GLTF.T @ node_rest(stored.levels[0][0])[joint][:3, 3]
    moves = _Joint(row["kind"], rest @ np.asarray(row["axis"]), row["limits"])
    got = travel_clearance(*(merge_meshes(*((p.positions, p.indices) for p in side)) for side in sides), moves,
                           pivot=pivot, travel=travel, tolerance=tolerance)
    groups = []
    for side, triangle in zip(sides, (got.moving_triangle, got.fixed_triangle)):
        so_far = np.cumsum([len(p.indices) for p in side])
        groups.append(side[int(np.searchsorted(so_far, triangle, side="right"))].group)
    return JointClearance(**vars(got), moving=groups[0], fixed=groups[1])


@dataclass(frozen=True)
class _Joint:
    kind: str
    axis: np.ndarray
    limits: tuple[float, float]


# Mass -----------------------------------------------------------------------------------------------------------------

def part_mass(positions, triangles, density, *, wall=None) -> float:
    """The mass in kilograms of one closed part: its volume times `density`, in kilograms per cubic metre.

    `wall` is the thickness in metres of a part that is hollow though only its outside is drawn, or of a sheet with no
    thickness drawn. Its volume is then its area times `wall`, and never more than the solid part's. That counts the
    wall's corners twice, so it reads high by about the wall over the radius on a round part. A part drawn with its
    inside needs no `wall`.
    """
    from greenware.measure.proportions import enclosed_volume

    density = real(density, "density", above=0)
    if wall is None:
        return enclosed_volume(positions, triangles) * density
    wall = real(wall, "wall", above=0)
    a, b, c = _faces(positions, triangles).transpose(1, 0, 2)
    sheet = float(np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()) / 2 * wall
    try:
        return min(sheet, enclosed_volume(positions, triangles)) * density
    except ValueError:  # an open sheet holds nothing that could limit it
        return sheet * density


@dataclass(frozen=True)
class Mass:
    """`kg` is the whole mass in kilograms, as gameplay(mass_kg=) takes it, and `groups` each group's share."""

    kg: float
    groups: dict[str, float]


def asset_mass(parts, densities, *, walls=None) -> Mass:
    """The mass of a built asset's parts, from `greenware.read(bundle).parts`.

    `densities` has a density for each material the parts use, by its name in the program, in kilograms per cubic
    metre. You give the numbers: Greenware has none of its own. `walls` has the wall thickness in metres of each group
    that is hollow or a sheet, as `part_mass` takes it. Where two parts overlap, the shared space counts twice.
    """
    parts, walls = list(parts), dict(walls or {})
    if not parts:
        raise ValueError("there are no parts to weigh. Give greenware.read(bundle).parts")
    missing = sorted({p.material for p in parts} - set(densities))
    if missing:
        raise ValueError(f"densities has no number for {', '.join(missing)}. Give each in kilograms per cubic metre")
    unknown = sorted(set(walls) - {p.group for p in parts})
    if unknown:
        raise ValueError(f"walls names {unknown[0]!r}, which is none of the groups: "
                         f"{', '.join(dict.fromkeys(p.group for p in parts))}")
    groups: dict[str, float] = {}
    for p in parts:
        try:
            mass = part_mass(p.positions, p.indices, densities[p.material], wall=walls.get(p.group))
        except ValueError as e:
            raise ValueError(f"part {p.id} ({p.group}): {e}. For a hollow part or a sheet, give its wall thickness in "
                             "walls=") from None
        groups[p.group] = groups.get(p.group, 0.) + mass
    return Mass(math.fsum(groups.values()), groups)
