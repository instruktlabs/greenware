"""Opt-in reduction of indexed, skinned meshes using example poses.

The caller supplies arrays in a single bind frame, before mesh() or a build.
The regular simplify() rule and its costs remain independent of these guides.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
from numbers import Integral, Real

import numpy as np

from greenware.draw.mesh import Mesh
from greenware.levels import meshopt
from greenware.record.limits import LIMITS


@dataclass(frozen=True)
class GuidedReduction:
    """Gather any vertex array with array[vertex_ids], then draw indices.

    original_indices addresses the caller's unchanged vertex arrays directly.
    fraction is the achieved share of source triangles. error_m is the
    meshoptimizer cost scaled by the longest side of the bind box in metres.
    It includes attributes and motion, so it cannot bound distance in a pose.

    attempts records the result of each try, in order. 'rest', 'uv' and
    'pose N' identify a rejected candidate (pose numbers start at zero).
    'topology' marks a changed component count, membership or genus.
    'unchanged' means the reducer kept the original count. 'accepted' ends
    a successful reduction, 'retained' means the original mesh was returned.
    """
    vertex_ids: np.ndarray
    indices: np.ndarray
    error_m: float
    fraction: float
    attempts: tuple[str, ...]

    @property
    def original_indices(self) -> np.ndarray:
        return self.vertex_ids[self.indices]


@dataclass
class _Source:
    mesh: Mesh
    poses: np.ndarray
    simplify: float
    error: float
    pose_weight: float
    base_channels: int
    check_uv: bool
    local_retries: int
    welded: np.ndarray | None = None
    held: np.ndarray | None = None


def _array(name, value, shape, *, integer=False):
    a = np.asarray(value)
    if a.ndim != len(shape) or any(n is not None and n != k for n, k in zip(shape, a.shape)):
        raise ValueError(f"{name} needs shape {shape}, got {a.shape}")
    if integer:
        if a.dtype.kind not in "iu":
            raise ValueError(f"{name} needs integer indices")
        return a
    if a.dtype.kind not in "fiu" or not np.all(np.isfinite(a)) or np.any(np.abs(a.astype(float)) > np.finfo("f4").max):
        raise ValueError(f"{name} needs finite numbers in the float32 range")
    return np.asarray(a, dtype=float)


def _normals(positions, indices, normals):
    if normals is None:
        a, b, c = positions[indices].transpose(1, 0, 2)
        normals = np.zeros_like(positions)
        np.add.at(normals, indices, np.cross(b - a, c - a)[:, None])
    else:
        normals = _array("normals", normals, positions.shape)
    lengths = np.linalg.norm(normals, axis=1)
    if (lengths[indices] == 0).any():
        raise ValueError("a referenced vertex has no normal, supply nonzero normals at the mesh's splits")
    return normals / np.where(lengths > 0, lengths, 1.)[:, None]


def _source_faces(p, normal, f):
    """Refuse a source with a triangle turned against its own normals. Every candidate is held to the same rule, so
    none could pass. A triangle with no area faces nowhere, and the reducer may drop it."""
    from greenware.draw.kinds import _against_normals, faces_with_their_normals

    rows = _against_normals(p, normal, f)
    if len(rows):
        a, b, c = p[f[rows]].transpose(1, 0, 2)
        if (np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-18).any():
            faces_with_their_normals(p, normal, f, {"kind": "mesh", "params": {"normals": True}})


def _prepare(positions, indices, *, normals=None, uv0=None, joints, weights, poses,
             fraction=.5, error=.03, pose_weight=10., colors=None, values=None, local_retries=0, pinned=None):
    if isinstance(local_retries, bool) or not isinstance(local_retries, Integral) or not 0 <= local_retries <= 8:
        raise ValueError("local_retries must be an integer between zero and eight")
    for name, x in (("fraction", fraction), ("error", error)):
        if not isinstance(x, Real) or not 0 < x < 1:
            raise ValueError(f"{name} must be between zero and one, excluding both ends")
    if (isinstance(pose_weight, bool) or not isinstance(pose_weight, Real)
            or not 0 < pose_weight <= np.finfo("f4").max):
        raise ValueError("pose_weight must be a positive finite float32 number")
    p = _array("positions", positions, (None, 3))
    f = _array("indices", indices, (None, 3), integer=True)
    n = len(p)
    if not 3 <= n <= LIMITS["mesh_vertices"] or not 1 <= len(f) <= LIMITS["mesh_triangles"]:
        raise ValueError("give a nonempty indexed mesh within the mesh() vertex and triangle limits")
    if f.min() < 0 or f.max() >= n:
        raise ValueError("indices must address rows of positions")
    f = f.astype(np.uint32, copy=False)
    normal = _normals(p, f, normals)
    uv = np.zeros((n, 2)) if uv0 is None else _array("uv0", uv0, (n, 2))
    if colors is not None:
        colors = _array("colors", colors, (n, None))
        if colors.shape[1] not in (3, 4):
            raise ValueError("colors needs three or four channels")
    if values is None:
        values = {}
    if not isinstance(values, Mapping) or not all(isinstance(k, str) for k in values):
        raise ValueError("values must map names to one number per vertex")
    _source_faces(p, normal, f)
    base = 5 + (0 if colors is None else colors.shape[1]) + len(values)
    guides = _array("poses", poses, (None, None, None, 4))
    if not len(guides) or guides.shape[2] not in (3, 4) or not guides.shape[1]:
        raise ValueError("poses needs at least one guide of 3x4 or 4x4 matrices, one per bone")
    if base + len(guides)*3 > meshopt.ATTRIBUTE_LIMIT:
        raise ValueError(f"meshoptimizer takes {meshopt.ATTRIBUTE_LIMIT} attribute channels, got {base} for the "
                         f"surface and {3*len(guides)} for poses. Supply fewer guides or fields")
    if guides.shape[2] == 4 and not np.allclose(guides[:, :, 3], [0., 0., 0., 1.], atol=1e-6, rtol=0):
        raise ValueError("each 4x4 pose matrix must end in [0, 0, 0, 1]")
    guides = guides[:, :, :3]
    r = guides[:, :, :, :3]
    if (not np.allclose(r.swapaxes(-2, -1) @ r, np.eye(3), atol=1e-5, rtol=0) or (np.linalg.det(r) <= 0).any()):
        raise ValueError("poses must contain rigid rotations and translations in the mesh's frame")
    j = _array("joints", joints, (n, None), integer=True)
    if not 1 <= j.shape[1] <= 4 or j.min() < 0 or j.max() >= guides.shape[1]:
        raise ValueError("joints needs one to four columns of bone indices in range for every pose")
    w = _array("weights", weights, j.shape)
    if np.any((w < 0) | (w > 1)) or np.any(abs(w.sum(axis=1) - 1.) > 1.e-6):
        raise ValueError("weights must be nonnegative and sum to one per vertex")
    for col in range(1, j.shape[1]):
        if np.any((j[:, col:col+1] == j[:, :col]) & (w[:, col:col+1] > 0) & (w[:, :col] > 0)):
            raise ValueError("joints with nonzero weights must be distinct within each vertex")
    values = {k: _array(f"values[{k!r}]", v, (n,)) for k, v in values.items()}
    mesh = Mesh(p, normal, uv, f, values, j, w, colors)
    source = _Source(mesh, guides, float(fraction), float(error), float(pose_weight), base, uv0 is not None,
                     int(local_retries))
    if pinned is not None:
        # NumPy promotes mixed lists such as [7, True] to integer rows.
        if isinstance(pinned, Sequence) and any(isinstance(i, (bool, np.bool_)) for i in pinned):
            raise ValueError("pinned vertex IDs must be integers, not booleans")
        pins = np.asarray(pinned)
        if pins.ndim != 1 or (pins.size and (pins.dtype.kind not in "iu" or pins.min() < 0 or pins.max() >= n)):
            raise ValueError("pinned needs a list of integer vertex indices in range")
        if pins.size:
            used = np.zeros(n, dtype=bool)
            used[f] = True
            if not used[pins].all():
                raise ValueError("pinned vertices must be used by the original triangles")
            meshopt._protect(source, pins)
    return source


def _skin(mesh, transforms, *, normals=False, vertex_ids=None, dtype=np.float64):
    """Sparse linear blend. Keep the temporary matrix table to one slot in one block."""
    count = len(mesh.positions) if vertex_ids is None else len(vertex_ids)
    transforms = np.asarray(transforms, dtype=dtype)
    p = np.zeros((count, 3), dtype=dtype)
    n = np.zeros_like(p) if normals else None
    for first in range(0, len(p), 65536):
        out = slice(first, first + 65536)
        rows = out if vertex_ids is None else vertex_ids[out]
        points = np.asarray(mesh.positions[rows], dtype=dtype)
        shares = np.asarray(mesh.weights[rows], dtype=dtype)
        if normals:
            directions = np.asarray(mesh.normals[rows], dtype=dtype)
        for ids, w in zip(mesh.joints[rows].T, shares.T):
            m = transforms[ids]
            moved = np.einsum("vij,vj->vi", m[:, :, :3], points) + m[:, :, 3]
            p[out] += w[:, None] * moved
            if normals:
                n[out] += w[:, None] * np.einsum("vij,vj->vi", m[:, :, :3], directions)
    if normals:
        length = np.linalg.norm(n, axis=1, keepdims=True)
        np.divide(n, length, out=n, where=length > 1.e-12)
    return p, n


def _motion(source):
    mesh = source.mesh
    extent = np.ptp(mesh.positions, axis=0).max()
    if extent == 0:
        raise ValueError("positions need a nonzero extent")
    # Subtract one rigid motion before blending. Translating the entire
    # skeleton must not charge every vertex for moving through space.
    anchor = mesh.joints[mesh.weights > 0].min()
    cost = source.pose_weight / math.sqrt(len(source.poses))
    for pose in source.poses:
        delta, _ = _skin(mesh, pose - pose[anchor])
        delta /= extent
        peak = np.abs(delta).max()
        if not math.isfinite(peak) or peak * max(1., cost) > math.sqrt(np.finfo("f4").max):
            raise ValueError("motion cost exceeds float32 range, check pose translations in metres and pose_weight")
        if peak > 0:
            yield delta, cost


def _uv_bits(uv, indices):
    a, b, c = uv[indices].transpose(1, 0, 2)
    x, y = b - a, c - a
    area = x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]
    scale = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    sign = np.where(abs(area) <= 1e-6*scale, 0, np.sign(area)).astype(np.int8)
    return 1 << (1 + sign)


def _pose_errors(mesh, pose, ids, faces):
    from greenware.draw.kinds import _against_normals

    # A thin triangle passing in double precision can flip either on
    # rounding its vertices or when the skinning itself runs in float32.
    # Only skin the rows still used by the candidate.
    try:
        with np.errstate(over="raise", invalid="raise"):
            p, n = _skin(mesh, pose, normals=True, vertex_ids=ids)
            bad = _against_normals(p, n, faces)
            if len(bad):
                return bad
            bad = _against_normals(p.astype("f4"), n.astype("f4"), faces)
            if len(bad):
                return bad
            del p, n
            p, n = _skin(mesh, pose, normals=True, vertex_ids=ids, dtype=np.float32)
            return _against_normals(p, n, faces) if np.isfinite(p).all() else None
    except FloatingPointError:
        return None


def _check(source, ids, faces):
    mesh = source.mesh
    indices = ids[faces]
    status, rows = meshopt._problem(mesh, indices)
    if status:
        return status, rows
    if source.check_uv:
        # Record signs at the original, unwelded vertices. Each side of a
        # seam can be mirrored independently. Do not create a collapsed chart.
        uv = mesh.uv0.astype("f4").astype(float)
        allowed = np.zeros(len(uv), dtype=np.uint8)
        np.bitwise_or.at(allowed, mesh.indices, _uv_bits(uv, mesh.indices)[:, None])
        valid = (allowed[indices] & _uv_bits(uv, indices)[:, None]).all(axis=1)
        if not valid.all():
            return "uv", indices[~valid].ravel()
    for i, pose in enumerate(source.poses):
        bad = _pose_errors(mesh, pose, ids, faces)
        if bad is None or len(bad):
            return f"pose {i}", None if bad is None else indices[bad].ravel()
    return "accepted", None


def _reduce(batch):
    results = [None] * len(batch)
    history = [[] for _ in batch]
    pending = {}
    for i, s in enumerate(batch):
        job = meshopt._open_patch(s, meshopt._job(s.mesh, s, 1, extra=_motion(s)))
        if job is None:
            history[i].append("unchanged")
        else:
            pending[i] = job
    # Only rejected meshes go back to the reducer. Reuse their packed data.
    trial = 0
    while pending:
        replies = meshopt.invoke(list(pending.values()))
        retry = {}
        for (i, job), reply in zip(pending.items(), replies, strict=True):
            s, mesh = batch[i], batch[i].mesh
            ids, indices, error = meshopt._combine(s, reply)
            status, rows = (_check(s, ids, indices) if len(indices) < mesh.triangles else ("unchanged", None))
            history[i].append(status)
            if status == "accepted":
                results[i] = GuidedReduction(ids.copy(), indices, error, len(indices)/mesh.triangles, tuple(history[i]))
            elif trial < s.local_retries and rows is not None and meshopt._protect(s, rows):
                if (next_job := meshopt._open_patch(s, job)) is not None:
                    retry[i] = next_job
            elif s.local_retries:
                continue
            elif trial == 0 and len(job.get("weights", ())) > s.base_channels:
                # Retry at the same count with less pressure on pose details.
                costs = job["weights"].copy()
                costs[s.base_channels:] = [v / 16. for v in costs[s.base_channels:]]
                retry[i] = {**job, "weights": costs}
            elif trial == 1:
                # Restore the original cost and try a gentler reduction.
                count = mesh.triangles if s.held is None else int((~s.held).sum())
                job = {**job, "target": max(1, round(count * math.sqrt(s.simplify))) * 3}
                job["weights"][s.base_channels:] = [v * 16. for v in job["weights"][s.base_channels:]]
                retry[i] = job
        pending = retry
        trial += 1
    for i, s in enumerate(batch):
        if results[i] is None:
            mesh = s.mesh
            results[i] = GuidedReduction(np.arange(len(mesh.positions), dtype=np.uint32),
                                         mesh.indices.copy(), 0., 1., tuple(history[i] + ["retained"]))
    return results


def guided_reduce_many(requests: Iterable[Mapping]) -> list[GuidedReduction]:
    """Reduce several independent parts, in input order, with shared meshoptimizer calls.

    Each mapping holds the arguments of guided_reduce, including positions and indices.
    Each part keeps its own guide transforms, target, borders and vertex numbering.
    """
    results, batch, size = [], [], 0
    for args in requests:
        source = _prepare(**args)
        # Bound the packed working set for collections of small parts. A
        # single large mesh runs alone, up to the normal mesh() size limits.
        channels = 3 + source.base_channels + 3 * len(source.poses)
        estimate = 4 * (channels * len(source.mesh.positions) + source.mesh.indices.size)
        if batch and size + estimate > 24 * 1024**2:
            results.extend(_reduce(batch))
            batch, size = [], 0
        batch.append(source)
        size += estimate
    if batch:
        results.extend(_reduce(batch))
    return results


def guided_reduce(positions, indices, *, normals=None, uv0=None, joints, weights, poses,
                  fraction=.5, error=.03, pose_weight=10., colors=None, values=None,
                  pinned=None, local_retries=0) -> GuidedReduction:
    """Choose triangles for an indexed mesh expected to move in specified poses.

    positions (N,3) are bind points in metres. indices (T,3) are oriented
    triangles. Supply per-vertex normals or use area-weighted face normals.
    joints and weights are (N,K), up to four bone indices and their shares
    summing to one. poses (P,B,4,4) or (P,B,3,4) holds each bone's rigid
    bind-to-posed transform in the same frame, acting on column vectors.
    Translations are in metres. These are skinning matrices, not local turns.

    Each pose adds three relative displacement channels weighted by
    pose_weight / sqrt(P). The 32-channel limit includes normals and UVs
    (five slots, even when omitted), optional RGB or RGBA colors, one per
    entry in values (a name to N numbers), and three per pose.

    fraction is a target. error is a relative meshoptimizer cost limit.
    Both lie strictly between zero and one. A rejected candidate may retry
    with 1/16 pose weight and then with the original weight at sqrt(fraction).
    The error limit stays fixed. Inspect the returned fraction and attempts.
    pinned lists source vertex IDs. Keep their incident triangles on all
    matching seam rows. Apply the fraction to the remaining triangles.
    Set local_retries from one to eight to replace the global retries with
    local ones. Each protects the failing region and keeps the original
    pose weight. Zero uses the default global retries.
    Guards check borders, components and chart signs. They test facing in each guide
    for double precision, rounded vertices and single-precision skinning.
    They cannot check collisions between faces or motion outside the samples.
    Requires the same local Node archive as simplify().
    """
    return guided_reduce_many([dict(positions=positions, indices=indices, normals=normals, uv0=uv0,
                                    joints=joints, weights=weights, poses=poses, fraction=fraction, error=error,
                                    pose_weight=pose_weight, colors=colors, values=values,
                                    pinned=pinned, local_retries=local_retries)])[0]
