"""Pull places on a mesh by small amounts and let the surface around them follow.

Experimental: names and results may change between releases.

Pick the places with pick_surface or nearest_samples, then move them with edit_surface. Both keep the mesh's vertices
and triangles as they are, so its UVs, weights and painted values still fit. Needs libigl and SciPy, which the skin
extra brings.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples
from greenware._optional import optional
from greenware.measure.patch import PatchSamples

__all__ = ["SurfaceEdit", "edit_surface", "nearest_samples"]


@dataclass(frozen=True)
class SurfaceEdit:
    """The new positions, each vertex's own move, and what each handle still lacks, in the mesh's units.

    `residuals` is the move a handle got less the move it was asked for.
    """

    positions: np.ndarray
    displacement: np.ndarray
    residuals: np.ndarray


def _with_area(points, faces):
    """Refuse a triangle without area: the surface's slope there has no answer."""
    corners = points[faces]
    with np.errstate(over="ignore", invalid="ignore"):
        area = np.linalg.norm(np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1)
    bad = np.flatnonzero(~np.isfinite(area) | (area <= 0))
    if len(bad):
        raise ValueError(f"triangle {bad[0]} is degenerate: its area is {area[bad[0]]}. Remove it, or use units in "
                         "which the mesh is neither very small nor very large")


def _handles(samples, faces, count):
    """The vertices and weights of samples that lie on this mesh."""
    if not isinstance(samples, PatchSamples):
        raise TypeError("samples must come from pick_surface, nearest_samples or sample_chart")
    ids = triples(samples.vertices, "samples.vertices", count)
    weights = reals(samples.weights, "samples.weights", (len(ids), 3))
    missed = np.flatnonzero(~flags(samples.covered, "samples.covered", (len(ids),)))
    if len(missed):
        raise ValueError(f"sample {missed[0]} hit nothing. Keep only the covered samples before editing")
    off = np.flatnonzero((weights < -1e-8).any(axis=1) | (abs(weights.sum(axis=1) - 1) > 1e-7))
    if len(off):
        raise ValueError(f"sample {off[0]} has weights {weights[off[0]].tolist()}. They must be 0 or more and sum to 1")
    # A sample may name its triangle's corners in any order, as long as its weights follow them.
    _, row = np.unique(np.sort(np.vstack((faces, ids)), axis=1), axis=0, return_inverse=True)
    row = row.ravel()
    strange = np.flatnonzero(~np.isin(row[len(faces):], row[:len(faces)]))
    if len(strange):
        raise ValueError(f"sample {strange[0]} is on the triangle {ids[strange[0]].tolist()}, "
                         "which is not in this mesh")
    return ids, weights


def nearest_samples(vertices, faces, points, *, max_distance):
    """The nearest place on a mesh to each of `points`, as PatchSamples.

    A point further than `max_distance` from the surface is refused, so it cannot land on some other part unseen.
    The other side of a thin sheet can be nearer than the side meant: pass only the triangles of that side. On an
    edge, either of its triangles may be named.
    """
    p = reals(vertices, "vertices", (None, 3))
    f = triples(faces, "faces", len(p))
    places = reals(points, "points", (None, 3))
    limit = real(max_distance, "max_distance", above=0)
    igl = optional("igl", "nearest_samples")
    _with_area(p, f)
    square, index, closest = igl.point_mesh_squared_distance(places, p, f.astype(np.int64))
    gap = np.sqrt(square)
    far = np.flatnonzero(~(gap <= limit))
    if len(far):
        raise ValueError(f"point {far[0]} is at a distance of {gap[far[0]]:g} from the surface, more than "
                         f"max_distance={limit:g}. Move it closer or leave it out")
    corners = f[index]
    weights = igl.barycentric_coordinates(closest, *p[corners].transpose(1, 0, 2))
    bad = np.flatnonzero(~((weights >= -1e-8).all(axis=1) & (abs(weights.sum(axis=1) - 1) <= 1e-7)))
    if len(bad):
        raise ValueError(f"point {bad[0]} is nearest to triangle {index[bad[0]]}, which is too thin to place it on")
    weights = np.maximum(weights, 0.0)
    return PatchSamples(corners, weights / weights.sum(axis=1, keepdims=True), np.ones(len(weights), bool))


def edit_surface(vertices, faces, samples, offsets, *, radius, strength=256.0, pinned=None, confidence=None,
                 directions=None):
    """Move the surface so that each of `samples` moves by its row of `offsets`, smoothly and as little as it can.

    `samples` are covered places on this mesh, whose `vertices` may be in another pose than the one picked in.
    `offsets` has three numbers per sample. With `directions`, D rows of three numbers per sample (1 to 3 rows), it
    has D numbers instead: the wanted move along each row, as when a camera sees two of three directions. Give the
    rows unit length, so that every offset and residual is a length.

    `radius` is how far along the surface a pull reaches, in the mesh's units. It fades and has no hard end.
    `strength` weighs meeting the offsets against keeping the surface calm, and `confidence` weighs one sample
    against another. `pinned` marks vertices that stay exactly where they are, and a piece without a sample stays
    too. Vertices at a UV seam are separate, so the seam can open: weld it first or check it after.

    Meant for small moves. Normals are not updated, and nothing checks the result against itself.
    """
    p = reals(vertices, "vertices", (None, 3))
    f = triples(faces, "faces", len(p))
    ids, w = _handles(samples, f, len(p))
    k = len(ids)
    radius = real(radius, "radius", above=0)
    strength = real(strength, "strength", above=0)
    fixed = np.zeros(len(p), bool) if pinned is None else flags(pinned, "pinned", (len(p),))
    stuck = np.flatnonzero((fixed[ids] | (w <= 0)).all(axis=1))
    if len(stuck):
        raise ValueError(f"sample {stuck[0]} lies wholly on pinned vertices, so it cannot move")
    trust = np.ones(k) if confidence is None else reals(confidence, "confidence", (k,))
    if (trust <= 0).any():
        raise ValueError("confidence must be above 0 for every sample. Leave out a sample you do not trust")
    dimension = 3
    if directions is not None:
        axes = reals(directions, "directions", (k, None, 3))
        dimension = axes.shape[1]
        if dimension > 3 or not axes.any(axis=2).all():
            raise ValueError("directions needs 1 to 3 rows per sample, none of them all zeros")
    target = reals(offsets, "offsets", (k, dimension))
    igl = optional("igl", "edit_surface")
    sparse, linalg = optional("scipy.sparse", "edit_surface"), optional("scipy.sparse.linalg", "edit_surface")

    # Measured in radii, so the same edit at another scale has the same answer. Offsets stay in the mesh's units.
    used, local = np.unique(f, return_inverse=True)
    local = np.ascontiguousarray(local.reshape(-1, 3), dtype=np.int64)
    with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
        x = (p[used] - p[used[0]]) / radius
    _with_area(x, local)
    mass = igl.massmatrix(x, local, igl.MASSMATRIX_TYPE_BARYCENTRIC).diagonal()
    slope = -igl.cotmatrix(x, local)
    if not np.isfinite(slope.data).all() or not np.isfinite(mass).all() or (mass <= 0).any():
        raise ValueError("a triangle is too thin to edit across. Look for very narrow ones, for example with "
                         "greenware.measure.slivers.condition_slivers")
    # Squared, this weighs the move, its slope and its curvature together. Only the columns of pinned vertices go:
    # their rows still hold the surface level where it meets them.
    calm = sparse.diags(mass) + slope
    free = ~fixed[used]
    calm = calm[:, free].tocsr()
    q = calm.T @ sparse.diags(1.0 / mass) @ calm
    b = sparse.csr_matrix((w.ravel(), (np.arange(k).repeat(3), np.searchsorted(used, ids.ravel()))),
                          shape=(k, len(used)))[:, free]
    if directions is not None:
        # One sample's rows mix x, y and z, so the three can no longer be solved apart.
        rows = sparse.bsr_matrix((axes, np.arange(k), np.arange(k + 1)), shape=(k * dimension, k * 3))
        b = rows.tocsr() @ sparse.kron(b, sparse.eye(3), format="csr")
        q = sparse.kron(q, sparse.eye(3), format="csc")
        target = target.reshape(-1)
        trust = np.repeat(trust, dimension)
    pull = b.T @ sparse.diags(trust * strength)
    system = (q + pull @ b).tocsc()
    if not np.isfinite(system.data).all():
        raise ValueError("strength and confidence are too large to solve with")
    move = linalg.splu(system).solve(pull @ target)
    delta = np.zeros_like(p)
    delta[used[free]] = move.reshape(-1, 3)
    return SurfaceEdit(p + delta, delta, (b @ move - target).reshape(k, dimension))
