"""Hold lashes, brow hairs and stitches to the triangle under their root, in any pose or shape key of the mesh.

Experimental: names and results may change between releases.

Copied bone weights say nothing about a shape key, and a small thing that hangs over a fold takes some of them from
the wrong side of it. Here each root remembers one triangle, and follows where that triangle goes and how it turns.
Greenware calls none of this in a build. For a named point on a part, such as a grip, use Asset.attach.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import real, reals, triples
from greenware.measure.inside import Near
from greenware.measure.patch import PatchSamples

__all__ = ["SurfaceAttachment", "attach_to_surface"]

_THIN = 1e-12  # of its two sides' product: a triangle with less area than this has no direction
_ON = 1e-9  # a corner's share below this counts as none, so the place is on the opposite edge


def _frames(corners):
    """Each triangle's own axes as rows (along its first side, across it, out of it), the length of that side, how far
    the third corner lies along and across it, and whether the triangle has any area."""
    u, v = (corners[:, 1:] - corners[:, :1]).transpose(1, 0, 2)
    cross = np.cross(u, v)
    size = np.linalg.norm(cross, axis=1)
    side = np.linalg.norm(u, axis=1)
    sound = size > _THIN * side * np.linalg.norm(v, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        x, z = u / side[:, None], cross / size[:, None]
        axes = np.stack((x, np.cross(z, x), z), axis=1)
        return axes, side, (v * x).sum(axis=1), size / side, sound


def _turns(rest, posed):
    """The turn of each triangle from rest, as 3x3 matrices. In its own plane it is the turn that is left when the
    stretch is taken out, which does not depend on the order of the corners."""
    a, a_side, a_along, a_across, _ = rest
    b, b_side, b_along, b_across, _ = posed
    wide, tall = b_side / a_side, b_across / a_across
    sine = (b_side * a_along / a_side - b_along) / a_across
    size = np.hypot(sine, wide + tall)
    s, c = sine / size, (wide + tall) / size
    x = c[:, None] * b[:, 0] + s[:, None] * b[:, 1]
    y = c[:, None] * b[:, 1] - s[:, None] * b[:, 0]
    return np.einsum("nki,nkj->nij", np.stack((x, y, b[:, 2]), axis=1), a)


@dataclass(frozen=True)
class SurfaceAttachment:
    """Where each root sits on a mesh at rest.

    `samples` names the three vertices and the shares of the place under each root: `samples.interpolate` reads bone
    weights or a colour there. `triangle` is the row in the triangles given. `height` is how far the root is from that
    place, below 0 when it is behind the triangle. `rest` holds the roots as given, `corners` the triangle under each at
    rest, and `count` how many vertices the mesh has.
    """

    samples: PatchSamples
    triangle: np.ndarray
    height: np.ndarray
    rest: np.ndarray
    corners: np.ndarray
    count: int

    def pose(self, vertices):
        """The roots in another pose of the same mesh, and each one's turn from rest as a 3x3 matrix.

        `vertices` are all the mesh's vertices in that pose, in the order given at rest. `turn @ direction` is the way
        a hair that grew along `direction` now grows, and its roll turns with it. Where the triangle stretches, the
        root keeps its place on it and its height over it.
        """
        p = reals(vertices, "vertices", (None, 3))
        if len(p) != self.count:
            raise ValueError(f"vertices has {len(p)} rows and the mesh at rest had {self.count}. Give every vertex, in "
                             "the order it had at rest")
        corners = p[self.samples.vertices]
        posed = _frames(corners)
        flat = np.flatnonzero(~posed[-1])
        if len(flat):
            raise ValueError(f"triangle {self.triangle[flat[0]]} has no area in this pose, so root {flat[0]} on it has "
                             "no direction. Mend the pose there, or move the root to a triangle that stays open")
        turn = _turns(_frames(self.corners), posed)
        share = self.samples.weights
        away = self.rest - np.einsum("ij,ijk->ik", share, self.corners)
        return np.einsum("ij,ijk->ik", share, corners) + np.einsum("nij,nj->ni", turn, away), turn

    def carry(self, vertices, points, root):
        """`points` at rest, moved to the pose of `vertices`. `root` says which root each point belongs to.

        All the points of one root move as one stiff piece, so a lash keeps its length, bend and width. Give a mesh of
        lashes its points in the order they have in its file, and take the rest from the answer to get a shape key.
        """
        x = reals(points, "points", (None, 3))
        at = np.asarray(root)
        if at.dtype.kind not in "iu" or at.shape != (len(x),):
            raise ValueError(f"root needs one whole number for each of the {len(x)} points, got shape {at.shape} of "
                             f"{at.dtype}")
        bad = np.flatnonzero((at < 0) | (at >= len(self.rest)))
        if len(bad):
            raise ValueError(f"point {bad[0]} belongs to root {at[bad[0]]}, and there are {len(self.rest)} roots")
        moved, turn = self.pose(vertices)
        return moved[at] + np.einsum("nij,nj->ni", turn[at], x - self.rest[at])


def _labels(value, label, count, of):
    names = np.asarray(value)
    if names.dtype.kind not in "iuU" or names.shape != (count,):
        raise ValueError(f"{label} needs one name or whole number for each of the {count} {of}, got shape "
                         f"{names.shape} of {names.dtype}")
    return names


def _settled(row, share, root, corners, meets, normals):
    """One root's triangle and shares. Over an edge or a corner, every triangle that meets there is as near, and which
    of them the search names hangs on rounding. Of those take the one that faces the root most squarely, which also
    tells the front from the back on a sharp ridge, and of equal ones the first."""
    on = share >= _ON
    share = np.where(on, share, 0.0) / share[on].sum()
    if on.all():
        return row, share
    ends, held = meets[row][on], share[on]
    away = root - held @ corners[row][on]
    tied = np.flatnonzero((meets[:, :, None] == ends).any(axis=1).all(axis=1))
    square = np.abs(normals[tied] @ away)
    row = tied[np.argmax(square >= square.max() - 1e-6 * np.linalg.norm(away))]
    return row, (meets[row][:, None] == ends) @ held


def attach_to_surface(vertices, triangles, roots, *, max_distance, triangle_region=None, root_region=None):
    """Find the triangle under each root on a mesh at rest, as a SurfaceAttachment that follows the mesh's poses.

    `roots` is (n, 3) in the frame of `vertices`. A root further than `max_distance` from the surface is refused, so it
    cannot land on some other part unseen. To keep an upper lash off the lower lid, give `triangle_region` and
    `root_region` together: a name or a whole number for each triangle and each root. A root then finds only triangles
    of its own region. Leave out the lining behind a lid, or give it a region no root has: its back can be nearer.

    A triangle with no area is passed over. Bind after the last edit of the mesh at rest. One binding then serves every
    pose and shape key.
    """
    p = reals(vertices, "vertices", (None, 3))
    f = triples(triangles, "triangles", len(p))
    x = reals(roots, "roots", (None, 3))
    limit = real(max_distance, "max_distance", above=0)
    if (triangle_region is None) != (root_region is None):
        raise ValueError("give triangle_region and root_region together, or neither")
    if triangle_region is None:
        region, wanted = np.zeros(len(f), np.int64), np.zeros(len(x), np.int64)
    else:
        region = _labels(triangle_region, "triangle_region", len(f), "triangles")
        wanted = _labels(root_region, "root_region", len(x), "roots")
        if (region.dtype.kind == "U") != (wanted.dtype.kind == "U"):
            raise ValueError("triangle_region and root_region must both hold names, or both whole numbers")
    sound = _frames(p[f])[-1]
    _, place = np.unique(p + 0.0, axis=0, return_inverse=True)  # copies of a vertex along a seam are one place
    place = place.reshape(-1)
    triangle = np.empty(len(x), np.int64)
    shares = np.empty((len(x), 3))
    for name in np.unique(wanted):
        mine = np.flatnonzero(wanted == name)
        rows = np.flatnonzero((region == name) & sound)
        if not len(rows):
            where = "" if triangle_region is None else f" in region {name.item()!r}, which root {mine[0]} asks for"
            raise ValueError(f"there is no triangle with area{where}")
        corners, meets = p[f[rows]], place[f[rows]]
        normals = _frames(corners)[0][:, 2]
        found, share = Near(corners)(x[mine])
        for i, k in enumerate(mine):
            row, shares[k] = _settled(found[i], share[i], x[k], corners, meets, normals)
            triangle[k] = rows[row]
    corners = p[f[triangle]]
    away = x - np.einsum("ij,ijk->ik", shares, corners)
    gap = np.linalg.norm(away, axis=1)
    far = np.flatnonzero(gap > limit)
    if len(far):
        raise ValueError(f"root {far[0]} is {gap[far[0]]:g} from the surface, more than max_distance={limit:g}. Its "
                         f"nearest triangle is {triangle[far[0]]}. Move the root closer, or check its region")
    front = (away * _frames(corners)[0][:, 2]).sum(axis=1) >= 0
    samples = PatchSamples(f[triangle], shares, np.ones(len(x), bool))
    return SurfaceAttachment(samples, triangle, np.where(front, gap, -gap), x.copy(), corners, len(p))
