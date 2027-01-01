"""How much a closed body holds, and how far round it is at one place.

Experimental: names and results may change between releases.

Both read the finished surface, in the units of its vertices, and change nothing. Vertices in exactly the same place
count as one, so a UV seam does not open the surface. Greenware calls none of this in a build.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import reals, triples

__all__ = ["Girth", "enclosed_volume", "girth"]


def _welded(positions, triangles):
    """The distinct places, and the triangles between them. One that welding leaves without three corners is gone."""
    p = reals(positions, "positions", (None, 3)) + 0.0  # so that -0 and 0 are one place
    faces = triples(triangles, "triangles", len(p))
    p, same = np.unique(p, axis=0, return_inverse=True)
    faces = same.reshape(-1)[faces]
    return p, faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]


def _place(xyz) -> str:
    return "(" + ", ".join(f"{x + 0.0:.3g}" for x in xyz) + ")"


def enclosed_volume(positions, triangles) -> float:
    """The space inside a closed surface, in cubic units: cubic metres for a part read from a bundle.

    Separate closed pieces add up, and where two of them overlap the shared space counts twice. So pass the body alone,
    without its clothes. A surface with a hole holds no definite amount and is refused, with the place.
    """
    p, faces = _welded(positions, triangles)
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    low, high = sides.min(axis=1), sides.max(axis=1)
    edges, which = np.unique(low * len(p) + high, return_inverse=True)
    left = np.bincount(which.reshape(-1), np.where(sides[:, 0] == low, 1, -1), minlength=len(edges))
    gaps = np.flatnonzero(left)  # a closed surface runs along each edge as often one way as the other
    if len(gaps):
        middle = p[[edges[gaps[0]] // len(p), edges[gaps[0]] % len(p)]].mean(axis=0)
        raise ValueError(f"the surface does not close: {len(gaps)} open edge{'s' * (len(gaps) > 1)}, the first near "
                         f"{_place(middle)}. Fill the hole, add the part that closes "
                         "it, or turn a triangle that faces the wrong way")
    corners = p[faces] - p.mean(axis=0)
    volume = float(np.einsum("ij,ij->", corners[:, 0], np.cross(corners[:, 1], corners[:, 2])) / 6)
    if volume < 0:
        raise ValueError("the triangles face inwards. Swap two corners of each")
    return volume


@dataclass(frozen=True)
class Girth:
    """One cut through a limb or a trunk. `tape` is what a tape pulled tight round it reads, and `outline` follows
    every hollow. `area` is the area of the cut, `centre` its middle, and `points` the outline in order."""

    tape: float
    outline: float
    area: float
    centre: np.ndarray
    points: np.ndarray


def girth(positions, triangles, *, at, along) -> Girth:
    """Measure round a limb or a trunk, in the plane through `at` that is square to `along`.

    `at` is a point inside it, such as one on its bone, and `along` is the way the limb runs. A plane can cut more than
    one limb, so only the smallest closed outline that goes around `at` is measured. Where an arm runs into the trunk the
    two are one outline, so measure a chest below the armpits. The surface can be open elsewhere.
    """
    p, faces = _welded(positions, triangles)
    at = reals(at, "at", (3,))
    along = reals(along, "along", (3,))
    length = float(np.linalg.norm(along))
    if length == 0:
        raise ValueError("along needs a length: give the direction the limb runs in")
    normal = along / length
    side = np.eye(3)[abs(normal).argmin()]
    across = np.cross(normal, side)
    across /= np.linalg.norm(across)
    flat = np.column_stack((across, np.cross(normal, across)))
    offset = (p - at) @ normal
    above = offset >= 0  # a vertex in the plane counts as above it, so every cut runs through edges
    cut = faces[above[faces].any(axis=1) & ~above[faces].all(axis=1)]
    if not len(cut):
        raise ValueError(f"nothing crosses the plane through {_place(at)}. Give a point inside the limb")
    # Each triangle has one corner apart from the other two. The cut runs between the two edges from it.
    lone = (above[cut] == (above[cut].sum(axis=1) == 1)[:, None]).argmax(axis=1)
    row = np.arange(len(cut))
    a, b, c = (cut[row, (lone + k) % 3] for k in range(3))
    ends = np.sort(np.column_stack((a, b, a, c)).reshape(-1, 2), axis=1)
    edges, which = np.unique(ends @ [len(p), 1], return_inverse=True)
    i, j = edges // len(p), edges % len(p)
    places = p[i] + (offset[i] / (offset[i] - offset[j]))[:, None] * (p[j] - p[i])
    drawn = (places - at) @ flat
    loops, broken = _loops(which.reshape(-1, 2), len(edges))
    around = [(area, loop) for loop in loops if (area := _area_around(drawn[loop])) is not None]
    if not around:
        said = f"no closed outline goes around {_place(at)}"
        if broken:
            gap = places[broken][np.linalg.norm(places[broken] - at, axis=1).argmin()]
            raise ValueError(f"{said}: the surface is open there, near {_place(gap)}")
        near = min((places[loop].mean(axis=0) for loop in loops), key=lambda q: float(np.linalg.norm(q - at)))
        raise ValueError(f"{said}. The nearest is centred on {_place(near)}. Give a point inside the limb")
    area, loop = min(around, key=lambda found: found[0])
    return _measured(places[loop], drawn[loop], area, at, flat)


def _loops(segments, count) -> tuple[list[np.ndarray], list[int]]:
    """The closed outlines that the segments form, each as its points in order, and the points where one breaks off or
    branches."""
    meets: list[list[int]] = [[] for _ in range(count)]
    for a, b in segments.tolist():
        meets[a].append(b)
        meets[b].append(a)
    broken = [k for k, others in enumerate(meets) if len(others) != 2]
    seen = np.zeros(count, bool)
    todo = list(broken)  # nothing joined to a broken point is a closed outline
    while todo:
        k = todo.pop()
        if not seen[k]:
            seen[k] = True
            todo += meets[k]
    loops = []
    for start in range(count):
        if seen[start]:
            continue
        loop, k = [], start
        while not seen[k]:
            seen[k] = True
            loop.append(k)
            k = next((n for n in meets[k] if not seen[n]), start)
        loops.append(np.array(loop))
    return loops, broken


def _area_around(q) -> float | None:
    """The area inside an outline drawn around the origin, or None when it does not go round it."""
    r = np.roll(q, -1, axis=0)
    spans = (q[:, 1] > 0) != (r[:, 1] > 0)
    s, t = q[spans], r[spans]
    if not np.count_nonzero(s[:, 0] - s[:, 1] * (t[:, 0] - s[:, 0]) / (t[:, 1] - s[:, 1]) > 0) % 2:
        return None
    return abs(float((q[:, 0] * r[:, 1] - r[:, 0] * q[:, 1]).sum())) / 2


def _measured(points, drawn, area, at, flat) -> Girth:
    from shapely import LineString, Polygon

    tape = LineString(np.vstack((drawn, drawn[:1]))).convex_hull
    centre = Polygon(drawn).centroid
    outline = float(np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1).sum())
    return Girth(float(tape.length), outline, area, at + flat @ [centre.x, centre.y], points)
