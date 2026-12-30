"""Offline deformation comparisons in a common moving frame (e.g. the rib cage)."""
import numpy as np


def _positions(*samples):
    a, *rest = (np.asarray(points, float) for points in samples)
    if (a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all() or
            any(b.shape != a.shape or not np.isfinite(b).all() for b in rest)):
        raise ValueError("Expected matching finite (vertices,3) positions")
    return (a, *rest)


def _table(keys, offsets):
    x = np.asarray(keys, dtype=float)
    y = np.asarray(offsets, dtype=float)
    if (x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all()
            or np.any(x[1:] <= x[:-1])):
        raise ValueError("Expected at least two finite, strictly increasing driver values")
    if (y.ndim != 3 or y.shape[0] != len(x) or not y.shape[1]
            or y.shape[2] != 3 or not np.isfinite(y).all()):
        raise ValueError("Expected finite (keys, vertices, 3) offsets")
    return x, y


def sample_corrective(driver, keys, offsets):
    """Linearly interpolate a one-dimensional deformation table.

    A scalar returns (vertices, 3). For multiple queries supply a vector.
    Queries outside the calibrated range require a separate fallback.
    """
    x, y = _table(keys, offsets)
    t = np.asarray(driver, dtype=float)
    if (t.ndim > 1 or not np.isfinite(t).all() or np.any(t < x[0]) or np.any(t > x[-1])):
        raise ValueError("Supply finite samples within the calibrated driver range")
    i = np.searchsorted(x, t, side='right').clip(1, len(x)-1)
    blend = ((t-x[i-1])/(x[i]-x[i-1]))[..., None, None]
    return y[i-1]*(1-blend) + y[i]*blend


def reduce_corrective(keys, offsets, *, tolerance):
    """Return indices for a smaller table bounded at the supplied samples.

    Offsets must share vertex correspondence and one coordinate frame. Each
    split retains the largest Euclidean vertex error over the current span.
    Keep the original endpoints. This greedy reduction does not bound errors
    between sampled poses or guarantee the smallest possible table.
    """
    x, y = _table(keys, offsets)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Expected a finite nonnegative tolerance")
    spans = [(0, len(x)-1)]
    retain = np.zeros(len(x), dtype=bool)
    retain[[0, -1]] = True
    while spans:
        first, last = spans.pop()
        if first+1 == last:
            continue
        target = slice(first+1, last)
        phase = ((x[target]-x[first]) / (x[last]-x[first]))[:, None, None]
        flat = y[first]*(1-phase) + y[last]*phase
        peak = np.linalg.norm(flat-y[target], axis=-1).max(axis=1)
        worst = int(peak.argmax())
        if peak[worst] > tolerance:
            split = first+1+worst
            retain[split] = True
            spans.extend(((first, split), (split, last)))
    return np.flatnonzero(retain)


def deformation_error(reference, candidate):
    """Euclidean errors over corresponding frame/vertex samples, in source units."""
    a, b = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
    if (a.shape != b.shape or a.ndim != 3 or not a.size or a.shape[-1] != 3
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected matching finite (frames, vertices, 3) arrays")
    distance = np.linalg.norm(a-b, axis=2)
    frame, vertex = np.unravel_index(distance.argmax(), distance.shape)
    return {
        "rms": float(np.sqrt(np.mean(distance**2))),
        "p95": float(np.percentile(distance, 95)),
        "maximum": float(distance[frame, vertex]),
        "frame": int(frame),
        "vertex": int(vertex),
    }


def _triangles(bind, posed, triangles, minimum_area):
    a, b = _positions(bind, posed)
    faces = np.asarray(triangles)
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype.kind not in 'iu'
            or np.any(faces < 0) or np.any(faces >= len(a))):
        raise ValueError("Expected triangle indices in the supplied mesh")
    if not np.isfinite(minimum_area) or minimum_area < 0:
        raise ValueError("Expected a finite nonnegative minimum area")
    return a, b, faces


def area_change(bind, posed, triangles, *, minimum_area=1e-10):
    """Return posed area divided by rest area for each triangle. Ignore tiny rest faces with NaN.

    Positions in metres. This detects collapse or stretch, not winding or intersection.
    """
    a, b, faces = _triangles(bind, posed, triangles, minimum_area)

    def area(points):
        u, v, w = points[faces].transpose(1, 0, 2)
        return np.linalg.norm(np.cross(v-u, w-u), axis=1) * .5

    base = area(a)
    return np.divide(area(b), base, out=np.full_like(base, np.nan), where=base > minimum_area)


def principal_stretches(bind, posed, triangles, *, minimum_area=1e-10):
    """Smallest and largest in-plane length ratios per triangle, in that order.

    The two ratios expose shear even on faces with constant area. Rigid motion gives
    (1, 1). Tiny bind faces return two NaNs. Positions in metres, area in m².
    """
    a, b, faces = _triangles(bind, posed, triangles, minimum_area)
    i, j, k = faces.T
    u, v = a[j] - a[i], a[k] - a[i]
    double_area = np.linalg.norm(np.cross(u, v), axis=1)
    keep = double_area > 2 * minimum_area
    # Map the two orthogonal unit directions of each bind triangle through
    # its affine deformation. The first lies along u. The second follows v
    # after removal of the component along u.
    e = np.linalg.norm(u[keep], axis=1, keepdims=True)
    projection = np.sum(u[keep] * v[keep], axis=1, keepdims=True) / e
    height = double_area[keep, None] / e
    p, q, r = b[faces[keep]].transpose(1, 0, 2)
    x = (q - p) / e
    y = (r - p - projection * x) / height
    result = np.full((len(faces), 2), np.nan)
    result[keep] = np.linalg.svd(np.stack([x, y], axis=1), compute_uv=False)[:, ::-1]
    return result


def regional_residuals(bind, posed, corrected, centres, *, radius):
    """Summarize paired pose evaluations in spherical regions of the bind mesh.

    Returns (median XYZ displacement, vertex count) per centre as two arrays.
    Provide aligned, same-topology samples and evaluate the same pose twice.
    The mask stays attached to the material across poses. Empty regions have
    NaN displacement. All inputs and output displacements share one unit.
    """
    rest, base, target = _positions(bind, posed, corrected)
    centres, = _positions(centres)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Supply a positive region radius")
    vectors = np.full_like(centres, np.nan)
    counts = np.zeros(len(centres), dtype=np.intp)
    delta = target - base
    for i, centre in enumerate(centres):
        near = np.sum((rest - centre)**2, axis=1) <= radius**2
        counts[i] = np.count_nonzero(near)
        if counts[i]:
            vectors[i] = np.median(delta[near], axis=0)
    return vectors, counts


def signed_volume(positions, triangles):
    """Algebraic volume of a closed, consistently oriented triangle shell.

    Accept a single (N,3) point set or a (frames,N,3) sequence with shared
    indices. The result is positive for outward winding. Check separately
    for self-intersections and overlapping components before interpreting it
    as a physical volume. Open regions and inconsistent edges are rejected.
    """
    points = np.asarray(positions, float)
    single = points.ndim == 2
    if single:
        points = points[None, ...]
    if (points.ndim != 3 or not points.size or points.shape[-1] != 3
            or not np.isfinite(points).all()):
        raise ValueError("Expected finite vertices or frames of vertices")
    _, _, faces = _triangles(points[0], points[0], triangles, 0.)
    directed = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    if not len(faces) or (directed[:, 0] == directed[:, 1]).any():
        raise ValueError("Expected triangles with distinct vertex indices")
    # Each undirected edge must occur twice, in opposite directions.
    order = np.sort(directed, axis=1)
    _, reverse, count = np.unique(order, axis=0, return_inverse=True, return_counts=True)
    sign = np.where(directed[:, 0] < directed[:, 1], 1., -1.)
    if np.any(count != 2) or np.any(np.bincount(reverse.ravel(), weights=sign)):
        raise ValueError("Expected a closed shell with consistently oriented edges")
    result = np.empty(len(points))
    for t, frame in enumerate(points):
        local = frame[faces] - frame[faces[0, 0]]
        a, b, c = local.transpose(1, 0, 2)
        result[t] = np.sum(a * np.cross(b, c)) / 6.
    return float(result[0]) if single else result


def cross_sections(positions, triangles, stations, *, minimum_edges=3):
    """Sample closed contours of a triangle mesh across a local X axis.

    Each X station yields [area, perimeter, compactness, Y width, Z width,
    centroid Y, centroid Z]. Use the largest closed loop enclosing (Y,Z)=(0,0).
    Missing sections produce seven NaNs. Compactness is 4*pi*area/perimeter**2.

    Intersections are linked by mesh edge identity. A gap, a split at a UV
    seam, or a nonmanifold branch invalidates that contour. A vertex exactly
    on a plane belongs to its positive side. Avoid coincident faces. Check
    separately for self-intersection. Nested shells are measured by outer
    outline, without subtracting holes.
    """
    p, _, faces = _triangles(positions, positions, triangles, 0.)
    levels = np.asarray(stations, float)
    if levels.ndim != 1 or not np.isfinite(levels).all():
        raise ValueError("Supply a finite vector of X stations")
    if not isinstance(minimum_edges, (int, np.integer)) or minimum_edges < 3:
        raise ValueError("Expected an integer minimum of three or more edges")
    out = np.full((len(levels), 7), np.nan)
    pairs = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    if np.any(pairs[:, 0] == pairs[:, 1]):
        raise ValueError("Expected triangles with distinct vertex indices")
    edges, ids = np.unique(np.sort(pairs, axis=1), axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    x = p[:, 0]
    for index, level in enumerate(levels):
        above = x >= level
        cut = above[edges[:, 0]] != above[edges[:, 1]]
        # A straddling triangle contributes exactly two intersected edges.
        touched = ids[cut[ids].any(axis=1)]
        graph = {}
        for i, j in touched[cut[touched]].reshape(-1, 2):
            graph.setdefault(i, []).append(j)
            graph.setdefault(j, []).append(i)
        seen = set()
        best = 0.
        for start in graph:
            path = []
            prev, curr = -1, start
            while curr not in seen and len(graph[curr]) == 2:
                seen.add(curr)
                path.append(curr)
                a, b = graph[curr]
                prev, curr = curr, b if prev == a else a
            if curr != start or len(path) < minimum_edges:
                continue
            segment = edges[path]
            a, b = p[segment[:, 0]], p[segment[:, 1]]
            f = (level - a[:, 0]) / (b[:, 0] - a[:, 0])
            v = a[:, 1:] + f[:, None] * (b[:, 1:] - a[:, 1:])
            w = np.roll(v, -1, axis=0)
            det = v[:, 0]*w[:, 1] - v[:, 1]*w[:, 0]
            dot = (v*w).sum(axis=1)
            # Winding distinguishes the central section from a nearby fold.
            if np.any((det == 0) & (dot <= 0)) or abs(np.arctan2(det, dot).sum()) < np.pi:
                continue
            total = det.sum()
            area = .5 * abs(total)
            if area <= best:
                continue
            length = np.linalg.norm(v-w, axis=1).sum()
            centre = ((v+w)*det[:, None]).sum(axis=0) / (3*total)
            out[index] = (area, length, 4*np.pi*area/length**2, *np.ptp(v, axis=0), *centre)
            best = area
    return out


def corrective_weights(pose, examples, *, radius):
    """Smooth compact weights for authored pose residuals. Include a zero-delta neutral example.

    Use unit directions or consistently scaled features in a common frame.
    The nearest exemplar is exact at its centre. Weights fade to zero outside
    the covered region. A missing weight is implicit rest shape.
    """
    x, keys = np.asarray(pose, float), np.asarray(examples, float)
    if (keys.ndim != 2 or not keys.size or x.shape != keys.shape[1:] or
            not np.isfinite(keys).all() or not np.isfinite(x).all()):
        raise ValueError("Expected a feature vector and matching finite pose examples")
    if len(np.unique(keys, axis=0)) != len(keys):
        raise ValueError("Pose examples must be distinct")
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Supply a positive support radius")
    d = np.sum(((keys-x)/radius)**2, axis=1)
    if np.any(d == 0):
        return (d == 0).astype(float)
    influence = np.maximum(0., 1.-d)**3 / d
    return influence / (1. + influence.sum())

def fit_envelope(reference, candidate, *, pinned=None, weights=None,
                 fidelity=.5, smoothness=0.):
    """Fit one bounded blend weight per evenly sampled frame, offline.

    Both inputs are finite (frames, markers, 3) arrays in the same frame.
    The endpoints and any True entries of a boolean pinned mask are locked
    to the reference. Optional nonnegative marker weights scale residuals
    before squaring. Minimize the blended marker acceleration (second
    difference), distance from the candidate scaled by fidelity, and
    first differences of gain scaled by smoothness in position units.
    Always re-evaluate the real rig when applying gains to joint rotations.
    """
    a = np.asarray(reference, dtype=float)
    b = np.asarray(candidate, dtype=float)
    if (a.shape != b.shape or a.ndim != 3 or len(a) < 3 or not a.shape[1]
            or a.shape[2] != 3 or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("Expected equal finite (frames>=3, markers, 3) arrays")
    n = len(a)
    lock = np.zeros(n, bool) if pinned is None else np.array(pinned, copy=True)
    w = np.ones(a.shape[1]) if weights is None else np.asarray(weights, float)
    if lock.shape != (n,) or lock.dtype != np.bool_:
        raise ValueError("Use one boolean per frame for pinned")
    if (w.shape != (a.shape[1],) or not np.isfinite(w).all()
            or np.any(w < 0) or not np.any(w > 0)):
        raise ValueError("Expected finite nonnegative marker weights with positive total")
    if any(not np.isscalar(x) or not np.isfinite(x) or x < 0
           for x in (fidelity, smoothness)):
        raise ValueError("Fidelity and smoothness must be finite and nonnegative")
    lock[[0, -1]] = True
    delta = ((b-a)*w[:, None]).reshape(n, -1)
    accel = (np.diff(a, n=2, axis=0)*w[:, None]).reshape(n-2, -1)
    dot = lambda x, y: np.einsum('ij,ij->i', x, y)
    norm = dot(delta, delta)
    # A second difference only couples each frame to two neighbours on each
    # side. Accumulate the five diagonal bands directly, even for long takes.
    rhs = norm*fidelity**2
    diag = rhs.copy()
    first = np.zeros(n-1)
    second = dot(delta[:-2], delta[2:])
    for j, coeff in enumerate((1., -2., 1.)):
        sl = slice(j, n-2+j)
        rhs[sl] -= coeff*dot(delta[sl], accel)
        diag[sl] += coeff**2*norm[sl]
    adjacent = dot(delta[:-1], delta[1:])
    first[:-1] -= 2*adjacent[:-1]
    first[1:] -= 2*adjacent[1:]
    penalty = smoothness**2
    diag[:-1] += penalty
    diag[1:] += penalty
    first -= penalty
    # Projected coordinate descent. Every third frame is independent,
    # so update all members of each of the three groups simultaneously.
    groups = [np.arange(i, n-1, 3) for i in (1, 2, 3)]
    groups = [i[(~lock[i]) & (diag[i] > 0)] for i in groups]
    second = np.r_[second, 0.]
    gain = np.zeros(n+1)
    for _ in range(4096):
        previous = gain.copy()
        for i in groups:
            if not len(i):
                continue
            residual = (rhs[i] - first[i-1]*gain[i-1] - first[i]*gain[i+1]
                        - second[i-2]*gain[i-2] - second[i]*gain[i+2])
            gain[i] = np.clip(residual/diag[i], 0., 1.)
        if np.max(np.abs(gain-previous)) < 1.e-10:
            return gain[:n]
    raise RuntimeError("Blend fit did not converge. Increase fidelity or split at known anchors.")
