"""Use local meshoptimizer 1.1.1 through its portable WebAssembly build. No package manager or network."""
from __future__ import annotations

from base64 import b64decode, b64encode
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import tarfile

import numpy as np

# Load the two modules directly. A bare "from greenware import _native"
# in a fresh interpreter asks the SDK to discover its operations first.
import greenware._native_loops
import greenware._native as _native
from greenware.errors import GreenwareError

# Integrity of the entire upstream .tgz, before any member is opened or executed.
DIGEST = ("a1114d58944303f593ad58fb356bea6b91ea135b7d3180e3d956968ab402cc20"
          "ab01dd861eba91fec41ecc2c625804cf36529371168f4473c9c084683c1029e6")
ENV = "GREENWARE_MESHOPT_ARCHIVE"
PACKAGED = Path(__file__).with_name("meshoptimizer-1.1.1.tgz")
ATTRIBUTE_LIMIT = 32  # simplifyWithAttributes
FIX = ("Put Node on PATH. Use the meshoptimizer archive supplied with Greenware or set "
       "GREENWARE_MESHOPT_ARCHIVE to an existing meshoptimizer-1.1.1.tgz from npm. "
       "To keep full detail only, omit levels(), far-only stand-ins and far-level targets.")


def archive():
    if ENV in os.environ:
        return Path(os.environ[ENV])
    local = os.environ.get("LOCALAPPDATA")
    cache = Path(local) / "npm-cache" if local else Path.home() / ".npm"
    override = os.environ.get("npm_config_cache") or os.environ.get("NPM_CONFIG_CACHE")
    if override and Path(override).is_absolute():
        cache = Path(override)
    elif PACKAGED.is_file():
        return PACKAGED
    return cache / "_cacache/content-v2/sha512" / DIGEST[:2] / DIGEST[2:4] / DIGEST[4:]


@lru_cache(maxsize=1)
def modules(path, names):
    try:
        with path.open("rb") as source:
            payload = source.read(512 * 1024)
        if hashlib.sha512(payload).hexdigest() != DIGEST:
            raise GreenwareError("MISSING_PACKAGE", "The local meshoptimizer archive has the wrong digest.", FIX)
        with tarfile.open(fileobj=BytesIO(payload), mode="r:gz") as package:
            def component(name):
                suffix = "mjs" if name == "decoder" else "js"
                return package.extractfile(f"package/meshopt_{name}.{suffix}").read()

            return {name: b64encode(component(name)).decode("ascii")
                    for name in names}
    except OSError:
        raise GreenwareError("MISSING_PACKAGE", "The local meshoptimizer 1.1.1 archive is unavailable.", FIX) from None


def _node():
    # On Windows shutil.which can silently add the current workspace to its search.
    cwd = Path.cwd().resolve()
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        directory = Path(entry.strip('"'))
        if not directory.is_absolute():
            continue
        candidate = directory / ("node.exe" if os.name == "nt" else "node")
        if candidate.is_file() and os.access(candidate, os.X_OK) and directory.resolve() != cwd:
            return str(candidate)
    raise GreenwareError("MISSING_PACKAGE", "meshoptimizer needs Node to run its WebAssembly.", FIX)


def _runtime(jobs, names=("encoder", "simplifier")):
    payload = {"modules": modules(archive(), names), "jobs": jobs}
    env = {key: os.environ[key] for key in ("SystemRoot", "PATH") if key in os.environ}
    return _node(), json.dumps(payload, allow_nan=False).encode(), env


def invoke(jobs):
    try:
        return json.loads(_native.call("meshopt_run", *_runtime(jobs)).tobytes())
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired):
        raise GreenwareError("BAD_GEOMETRY", "meshoptimizer could not process the selected surfaces.",
                             "Check Node, then try one group at a time. " + FIX) from None


def _pack(values, dtype="<f4"):
    return b64encode(np.asarray(values, dtype=dtype).tobytes()).decode("ascii")


def _job(mesh, rule, level, *, extra=()):
    job = {"indices": _pack(mesh.indices, "<u4"), "limit": rule.error,
           "target": max(1, round(mesh.triangles * rule.simplify ** level)) * 3}
    if job["target"] < mesh.indices.size:
        channels = [mesh.normals, mesh.uv0]
        weights = [.12] * 3 + [.10] * 2
        if mesh.colors is not None:
            channels.append(mesh.colors)
            weights.extend([.15] * mesh.colors.shape[1])
        for name in sorted(mesh.values):
            if len(weights) == ATTRIBUTE_LIMIT:
                break
            data = mesh.values[name].astype(float)
            channels.append((data - data.min()) / max(float(np.ptp(data)), 1.e-12))
            weights.append(.1)
        for data, cost in extra:
            channels.append(data)
            weights.extend([cost] * data.shape[1])
        if len(weights) > ATTRIBUTE_LIMIT:
            raise ValueError(f"meshoptimizer takes at most {ATTRIBUTE_LIMIT} attribute channels")
        job.update(points=_pack(mesh.positions), attrs=_pack(np.column_stack(channels)), weights=weights)
    return job


def _indices(data, n):
    values = np.frombuffer(b64decode(data, validate=True), dtype="<u4").reshape(-1, 3)
    if not len(values) or values.max() >= n:
        raise ValueError("meshoptimizer gave invalid indices")
    return values


def reduce_in_steps(jobs, ids, level, done=None):
    """Reduce each part from the level before it instead of from full detail, for a blend: only then does each
    level's surface close up into the next one's. The same shares of the full triangles are asked for, and the
    errors of the steps add up to at most the rule's own. `ids` names each job's part. `done` keeps the last level's
    result between calls."""
    from types import SimpleNamespace

    done = {} if done is None else done
    for step in range(1, level + 1):
        todo = [(i, mesh, rule) for i, (mesh, rule) in zip(ids, jobs, strict=True) if done.get(i, (0,))[0] < step]
        if not todo:
            continue
        batch = []
        for i, full, rule in todo:
            _, mesh, spent, _ = done.get(i, (0, full, 0., None))
            side = float(np.ptp(full.positions, axis=0).max())
            batch.append((mesh, SimpleNamespace(
                simplify=full.triangles * rule.simplify ** step / mesh.triangles,
                error=max(rule.error - spent / max(side, 1.e-12), 1.e-6))))
        for (i, _, _), (mesh, error, reason) in zip(todo, reduce_with_reasons(batch, 1), strict=True):
            done[i] = step, mesh, done.get(i, (0, None, 0.))[2] + error, reason
    for i in ids:
        yield done[i][1:]


def _gather(mesh, ids, triangles):
    from greenware.draw.mesh import Mesh

    return Mesh(mesh.positions[ids], mesh.normals[ids], mesh.uv0[ids], triangles,
                {k: v[ids] for k, v in mesh.values.items()},
                None if mesh.joints is None else mesh.joints[ids],
                None if mesh.weights is None else mesh.weights[ids],
                None if mesh.colors is None else mesh.colors[ids])


def _border(verts, triangles):
    """Weld hard seams before comparing the coordinates of each undirected boundary edge."""
    edges = np.stack((triangles.ravel(), np.roll(triangles, -1, axis=1).ravel()), axis=1)
    edges.sort(axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    return verts[edges[counts == 1]]


def _components(triangles, n):
    """One label per welded vertex. Join larger roots to smaller neighbours.

    Jump to grandparents to shorten long strips. Once a triangle has only
    one label it needs no more visits. No vertex-by-vertex adjacency table.
    """
    labels = np.arange(n)
    roots = triangles
    while len(roots):
        low = roots.min(axis=1)
        np.minimum.at(labels, roots, low[:, None])
        while not np.array_equal(labels, parent := labels[labels]):
            labels = parent
        roots = labels[roots]
        roots = roots[(roots[:, 0] != roots[:, 1]) | (roots[:, 0] != roots[:, 2])]
    return labels


def _changed_components(mesh, indices, before, after):
    """Source vertices on shells that disappeared, split, merged or changed genus.

    All boundaries already match exactly and each internal edge is used
    twice. Thus 2E = 3F + B, and 2V - F determines the Euler characteristic
    for a component with B fixed boundary edges. Evaluate per shell so two
    changes cannot cancel. Labels refer to positions welded across UV cuts.
    """
    old, new = before[1], after[1]
    n, m = len(before[0]), len(after[0])
    source = _components(old, n)
    reduced = _components(new, m)
    # Each surviving vertex still has an original row. Map result vertices
    # to original shells without searching by position or comparing floats.
    rows = np.full(len(mesh.positions), -1, dtype=np.intp)
    rows[mesh.indices] = source[old]
    incoming = rows[indices]
    if (incoming < 0).any():
        return np.arange(len(rows))  # a row unused by the source
    owner = np.empty(m, dtype=np.intp)
    owner[new] = incoming
    roots = reduced == np.arange(m)
    changed = np.bincount(owner[roots], minlength=n) != (source == np.arange(n))
    merged = owner != owner[reduced]
    if merged.any():
        changed[owner[merged]] = True
        changed[owner[reduced[merged]]] = True

    def characteristic(labels, faces):
        return 2*np.bincount(labels, minlength=n) - np.bincount(labels[faces[:, 0]], minlength=n)

    changed |= characteristic(source, old) != characteristic(owner, new)
    return np.flatnonzero((rows >= 0) & changed[rows])


def _issue(mesh, indices):
    """Return the failing check and offending source rows if local repair is possible."""
    from greenware.draw.kinds import _against_normals
    from greenware.measure.surface import Surface

    points = mesh.positions.astype(np.float32)
    bad = _against_normals(points, mesh.normals, indices)
    if len(bad):
        return "facing", indices[bad].ravel()
    before, after = [Surface(points[i], mesh.uv0[i]).topology for i in (mesh.indices, indices)]
    if after[2]["invalid_edges"]:
        return "edge", None
    if after[2]["degenerate_faces"]:
        return "degenerate", None
    if before[2]["boundary_edges"] != after[2]["boundary_edges"]:
        return "boundary", None
    if before[2]["boundary_edges"] and not np.array_equal(_border(*before[:2]), _border(*after[:2])):
        return "boundary", None
    changed = _changed_components(mesh, indices, before, after)
    if len(changed):
        return "topology", changed
    return None, None


def _problem(mesh, indices):
    """Guided reduction groups bind and border failures under the same retry policy."""
    reason, rows = _issue(mesh, indices)
    return (reason if reason in (None, "topology") else "rest"), rows


def _safe(mesh, indices):
    return _problem(mesh, indices)[0] is None


def _candidate(mesh, result):
    """Recover the selected input rows, compact triangle indices and scaled error."""
    before = _indices(result["before"], len(mesh.positions))
    candidate = _indices(result["order"], len(mesh.positions))
    stream = _native.call("meshopt_order", before, candidate)
    end = 3 + int(stream[2])
    ids, indices = stream[3:end], stream[end:].reshape(-1, 3).astype(mesh.indices.dtype)
    error = float(result["error"]) * float(np.ptp(mesh.positions, axis=0).max())
    return ids, indices, error


def reduce_parts(jobs, level):
    """Return meshes in the same order. Each part keeps its own indices, attributes and seam splits."""
    for mesh, error, _ in reduce_with_reasons(jobs, level):
        yield mesh, error


_REASONS = {
    "facing": "failed the face orientation check against the vertex normals",
    "edge": "contained an invalid edge",
    "degenerate": "contained a degenerate face",
    "boundary": "changed a boundary edge",
    "missing": "lost at least one connected component",
    "topology": "changed a component's connectivity or topology",
}


@dataclass
class _Patch:
    mesh: object
    simplify: float
    welded: np.ndarray | None = None
    held: np.ndarray | None = None


def _protect(source, rows):
    """Hold all incident triangles, including matching rows across UV and normal splits."""
    if source.welded is None:
        positions = source.mesh.positions.astype("f4")
        source.welded = np.unique(positions, axis=0, return_inverse=True)[1].ravel()
    selected = np.zeros(len(source.welded), dtype=bool)
    selected[source.welded[rows]] = True
    incident = selected[source.welded][source.mesh.indices].any(axis=1)
    if source.held is None:
        source.held = incident
        return True
    if not np.any(incident & ~source.held):
        return False
    source.held |= incident
    return True


def _open_patch(source, job):
    # A hole around each pin makes a border the existing simplifier
    # locks. Reassemble before checking to catch a bad join or a lost shell.
    if source.held is None:
        return job
    free = source.mesh.indices[~source.held]
    target = max(1, round(len(free) * source.simplify))
    if target >= len(free):
        return None
    return {**job, "indices": _pack(free, "<u4"), "target": target*3}


def _combine(source, reply):
    ids, faces, error = _candidate(source.mesh, reply)
    if source.held is not None:
        combined = np.concatenate([ids[faces], source.mesh.indices[source.held]])
        ids, faces = np.unique(combined, return_inverse=True)
        faces = faces.reshape(-1, 3).astype(source.mesh.indices.dtype)
    return ids, faces, error


def _fallback_fractions(requested: float, triangles: int) -> list[float]:
    """Candidate keep fractions around `requested`: milder first, interleaved with tighter neighbors."""
    deltas = (0.05, 0.10, -0.05, 0.15, -0.10, 0.20, -0.15, 0.25, -0.20, 0.35, -0.25, 0.45)
    seen_targets = {max(1, round(triangles * requested))}
    out = []
    for d in deltas:
        f = round(requested + d, 4)
        if not (0.05 <= f <= 0.95):
            continue
        target = max(1, round(triangles * f))
        if target >= triangles or target in seen_targets:
            continue
        seen_targets.add(target)
        out.append(f)
    return out


def reduce_with_reasons(jobs, level):
    """Retry local orientation faults in batches, then search neighboring fractions if a part still fails."""
    sources = [_Patch(mesh, rule.simplify ** level) for mesh, rule in jobs]
    base_jobs = {i: _job(mesh, rule, level) for i, (mesh, rule) in enumerate(jobs)}
    pending = dict(base_jobs)
    results = [None] * len(jobs)
    facing_fallback: set[int] = set()
    for attempt in range(3):
        if not pending:
            break
        retry = {}
        replies = invoke(list(pending.values()))
        for (i, job), result in zip(pending.items(), replies, strict=True):
            source = sources[i]
            mesh = source.mesh
            ids, indices, error = _combine(source, result)
            if len(indices) >= mesh.triangles and attempt:
                continue  # Keep the original rejection if the retry saved nothing.
            if len(indices) < mesh.triangles:
                original = ids[indices]
                reason, rows = _issue(mesh, original)
                if reason:
                    if reason == "topology" and not np.isin(rows, original).any():
                        reason = "missing"
                    results[i] = mesh, 0., f"The {len(indices)}-triangle candidate {_REASONS[reason]}."
                    if reason == "facing" and len(rows) < original.size:
                        facing_fallback.add(i)
                        if attempt < 2 and _protect(source, rows):
                            patch = _open_patch(source, job)
                            if patch is not None:
                                retry[i] = patch
                    else:
                        facing_fallback.discard(i)
                    continue
            facing_fallback.discard(i)
            results[i] = _gather(mesh, ids, indices), error, None
        pending = retry

    # Issue #51: when a partial face-orientation fault still fails after local pinning,
    # probe neighboring keep fractions in one batched meshoptimizer call before giving up.
    fallback_batch: list[tuple[int, float, dict]] = []
    for i in sorted(facing_fallback):
        res = results[i]
        if res is not None and res[2] is not None and res[0].triangles == sources[i].mesh.triangles:
            mesh = sources[i].mesh
            base = base_jobs[i]
            if "points" not in base:
                continue
            for frac in _fallback_fractions(sources[i].simplify, mesh.triangles):
                target = max(1, round(mesh.triangles * frac)) * 3
                fallback_batch.append((i, frac, {**base, "target": target}))
    if fallback_batch:
        replies = invoke([job for _, _, job in fallback_batch])
        if len(replies) == len(fallback_batch):
            solved: set[int] = set()
            for (i, frac, _), reply in zip(fallback_batch, replies, strict=True):
                if i in solved:
                    continue
                mesh = sources[i].mesh
                ids, indices, error = _candidate(mesh, reply)
                if len(indices) >= mesh.triangles:
                    continue
                reason, _ = _issue(mesh, ids[indices])
                if reason is None:
                    orig_note = results[i][2]
                    results[i] = (
                        _gather(mesh, ids, indices),
                        error,
                        f"Used {frac:.0%} fallback instead of {sources[i].simplify:.0%} ({orig_note})",
                    )
                    solved.add(i)

    yield from results
