"""What a pose does to a dressed body: the room it loses, where it newly passes through itself, cloth that shows its
inside or leaves the skin, and the bones that pull the skin apart.

Experimental: names and results may change between releases.

Give the same triangles at rest and in the pose, in metres. Nothing is changed, and Greenware calls none of this in a
build. `motion.correctives` measures the stretch, and `retopology.audit_motion` finds triangles that turn over.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from greenware._arrays import flags, real, reals, triples, whole
from greenware.measure.inside import Near, _components, _expand, _unit
from greenware.measure.proportions import enclosed_volume
from greenware.measure.surface import _crossing_tolerance, crossing_pairs

__all__ = ["ClothDrift", "InsideOut", "PosedCrossings", "PosedVolume", "Pull", "cloth_drift", "inside_out",
           "new_crossings", "posed_volume", "pulled_apart"]

PLACES = 1_000_000  # places of a picture held against triangles at once, which bounds the memory
SAMPLES = 4_000_000  # places in one picture


@dataclass(frozen=True)
class PosedVolume:
    """`rest` and `posed` are the volumes in cubic metres, and `kept` is the second over the first.

    `cuts` counts the ends that were closed: two round an elbow, and one for a hand. `cut_change` is how far a vertex of
    such an end moved against the rest of it, at most, as a share of its radius. Above a few hundredths a cut runs
    through the bend or along the limb, and `kept` means little. `seam` is how far two vertices that share a place at
    rest come apart.
    """

    rest: float
    posed: float
    kept: float
    cuts: int
    cut_change: float
    seam: float


def posed_volume(bind, posed, triangles, *, region=None) -> PosedVolume:
    """How much of its volume a closed surface, or the part of a limb round one joint, keeps in a pose.

    A whole body must be closed. For one joint give `region`, True for each vertex all the way round the limb and well
    past the bend on both sides. The triangles between them are taken, and each open end is closed by a fan to the
    middle of its rim, at rest and in the pose. So compare the same region in different poses or with different
    weights, and not one region with another.

    Look at a gain as well as a loss. Where the posed surface passes through itself the shared space counts twice, and
    hides a loss: `new_crossings` finds that. It is one number for the region, and `proportions.girth` shows where.
    """
    rest = reals(bind, "bind", (None, 3))
    now = reals(posed, "posed", rest.shape)
    faces = triples(triangles, "triangles", len(rest), loose=True)
    if region is not None:
        faces = faces[flags(region, "region", (len(rest),))[faces].all(axis=1)]
    _, first, same = np.unique(rest + 0.0, axis=0, return_index=True, return_inverse=True)
    one = first[same.reshape(-1)]  # one vertex for each place at rest, in every pose
    used = np.unique(faces)
    seam = float(np.linalg.norm(now[used] - now[one[used]], axis=1).max(initial=0))
    faces = one[faces]
    faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]
    if not len(faces):
        raise ValueError(f"{'triangles hold' if region is None else 'region holds'} no whole triangle. Select the "
                         "surface all the way round the limb")
    cuts, change = 0, 0.0
    if region is not None:
        faces, rims = _closed(faces, len(rest))
        cuts = len(rims)
        change = max((_bent(rest[rim], now[rim]) for rim in rims), default=0.0)
        rest, now = (np.vstack((p, *(p[rim].mean(axis=0) for rim in rims))) for p in (rest, now))
    try:
        size = _signed(rest, faces)
    except ValueError as exc:
        raise ValueError(f"{exc}. To measure round one joint of an open surface, give region=") from None
    if size <= 1e-9 * float(np.ptp(rest[np.unique(faces)], axis=0).max()) ** 3:
        raise ValueError("the surface holds no volume at rest. Select it all the way round the limb, and check that "
                         "its triangles face outwards")
    left = _signed(now, faces)
    return PosedVolume(size, left, left / size, cuts, change, seam)


def _bent(before, after) -> float:
    """How far points are from having moved as one rigid piece: the most at any of them, as a share of their radius."""
    a, b = before - before.mean(axis=0), after - after.mean(axis=0)
    u, _, v = np.linalg.svd(a.T @ b)
    turn = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ v))]) @ v  # the best turn (Kabsch)
    return float(np.linalg.norm(a @ turn - b, axis=1).max() / np.linalg.norm(a, axis=1).max())


def _signed(points, faces) -> float:
    """enclosed_volume, or less than 0 for a surface turned inside out."""
    try:
        return enclosed_volume(points, faces)
    except ValueError:
        return -enclosed_volume(points, faces[:, ::-1])


def _closed(faces, count):
    """The triangles with a fan over each open end, and the vertices of each rim. The middle of rim k is vertex
    `count` + k."""
    sides = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    up = sides[:, 0] < sides[:, 1]
    edges, which = np.unique(np.sort(sides, axis=1) @ [count, 1], return_inverse=True)
    extra = np.bincount(which.reshape(-1), np.where(up, 1, -1), minlength=len(edges)).astype(int)
    open_ = np.repeat(np.arange(len(edges)), abs(extra))
    a, b = edges[open_] // count, edges[open_] % count
    forward = extra[open_] > 0
    a, b = np.where(forward, b, a), np.where(forward, a, b)  # the fan runs along each open edge the other way
    joined = _components(count, np.column_stack((a, b)))[a]
    names, rim = np.unique(joined, return_inverse=True)
    rims = [np.unique(np.concatenate((a[joined == name], b[joined == name]))) for name in names]
    return np.vstack((faces, np.column_stack((a, b, count + rim.reshape(-1))))), rims


@dataclass(frozen=True)
class PosedCrossings:
    """The pairs of triangles that pass through each other in the pose and did not at rest, one row for each.

    `pairs` are the two triangle rows. `at` is the middle of the line the two share, and `length` how long it is, in
    metres. `seen` is the share of the views from which that middle is in plain view. Over the whole sphere 0 is buried,
    a few hundredths the bottom of a crease, and a quarter or more a place that stands out. `at_rest` counts the pairs
    left out because they cross at rest too.
    """

    pairs: np.ndarray
    at: np.ndarray
    length: np.ndarray
    seen: np.ndarray
    at_rest: int


def new_crossings(bind, posed, triangles, *, views=128) -> PosedCrossings:
    """Where a surface passes through itself in a pose and did not at rest, and how openly that shows.

    Give everything that is drawn there as one mesh, such as a body with its clothes: crossings between two parts count,
    and a sleeve hides what is under it. Two triangles cross when they truly pass through each other. Touching does not
    count, and neither do two that share an edge, however far they are folded.

    The middle of each crossing is looked at from far away in `views` directions, spread evenly over the sphere. 128 of
    them lie about 18 degrees apart, so an opening narrower than that can be missed and a place read as buried. Four
    times as many halve it. Or give the directions toward your cameras, one row for each. Everything hides what is
    behind it, glass and the backs of triangles too, but an open end lets the view in. 0 leaves `seen` at NaN.
    """
    rest = reals(bind, "bind", (None, 3))
    now = reals(posed, "posed", rest.shape)
    faces = triples(triangles, "triangles", len(rest), loose=True)
    ways = _ways(views, 0)
    before, _, _ = _crossings(rest[faces], "at rest")
    pairs, at, length = _crossings(now[faces], "in the pose")
    new = ~np.isin(pairs @ [len(faces), 1], before @ [len(faces), 1])
    pairs, at, length = pairs[new], at[new], length[new]
    seen = _in_view(at, pairs, now[faces], ways) if len(ways) and len(pairs) else np.full(len(pairs), np.nan)
    return PosedCrossings(pairs, at, length, seen, int(np.count_nonzero(~new)))


def _crossings(corners, when):
    """The pairs that cross, lowest rows first, with the middle and the length of the line each shares."""
    pairs, middles, lengths = [np.zeros((0, 2), np.intp)], [np.zeros((0, 3))], [np.zeros(0)]
    slices = crossing_pairs(corners) if len(corners) > 1 else ()
    if slices is None:
        raise ValueError(f"too many triangles lie close together {when} to look for crossings. Pass a smaller area")
    for a, b, _, start, along, a1, b0, b1 in slices:
        low = np.maximum(np.minimum(0.0, a1), np.minimum(b0, b1))
        high = np.minimum(np.maximum(0.0, a1), np.maximum(b0, b1))
        pairs.append(np.column_stack((np.minimum(a, b), np.maximum(a, b))))
        middles.append(start + ((low + high) / 2)[:, None] * along)
        lengths.append(high - low)
    pairs, middles, lengths = (np.concatenate(rows) for rows in (pairs, middles, lengths))
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return pairs[order], middles[order], lengths[order]


@dataclass(frozen=True)
class InsideOut:
    """Cloth seen from its wrong side. `cm2` is how much of it shows in each view, in square centimetres of the picture.
    `triangles` is what each triangle adds to their mean, so the largest say where to look. `ways` are the directions
    toward the eye, one row for each view."""

    cm2: np.ndarray
    triangles: np.ndarray
    ways: np.ndarray


def inside_out(posed, triangles, cloth=None, *, views=24, cell=.003) -> InsideOut:
    """How much cloth shows a camera its inside, with nothing in front of it.

    Give every layer that is drawn there as one mesh, skin and trim too, since each hides what is behind it. `cloth` is
    True for each vertex of the cloth in question, and without it every triangle counts. Triangles must face outwards.
    Cloth with a modelled inside never shows its back, so leave those inner faces out of the mesh.

    Each picture is taken from far away and has one sample every `cell` metres, so a strip narrower than that is caught
    or missed by chance. `views` is how many directions to spread evenly over the sphere, or the directions toward your
    cameras, one row for each. An open hem or cuff that points at the camera shows its inside too, and that is no
    fault, so leave the part near it out of `cloth`.
    """
    now = reals(posed, "posed", (None, 3))
    faces = triples(triangles, "triangles", len(now), loose=True)
    cell = real(cell, "cell", above=0)
    counts = np.ones(len(faces), bool) if cloth is None else flags(cloth, "cloth", (len(now),))[faces].all(axis=1)
    ways = _ways(views)
    cm2, each = np.zeros(len(ways)), np.zeros(len(faces))
    for n, way in enumerate(ways if counts.any() else ()):
        f = (now @ _picture(way))[faces]
        u, v = f[:, 1, :2] - f[:, 0, :2], f[:, 2, :2] - f[:, 0, :2]
        back = counts & (u[:, 0] * v[:, 1] < u[:, 1] * v[:, 0])
        if not back.any():
            continue
        low, top = f[back, :, :2].min(axis=(0, 1)), f[back, :, :2].max(axis=(0, 1))
        wide, tall = np.ceil((top - low) / cell) + 1
        if wide * tall > SAMPLES:
            raise ValueError(f"cell {cell:g} puts {wide * tall:.3g} samples in one picture, and {SAMPLES} is the most. "
                             "Pass a larger cell, or a smaller area")
        x, y = np.meshgrid(low[0] + (np.arange(wide) + .5) * cell, low[1] + (np.arange(tall) + .5) * cell)
        which, _ = _front(f, np.column_stack((x.ravel(), y.ravel())), cell)
        which = which[which >= 0]
        seen = np.bincount(which[back[which]], minlength=len(faces)) * (cell * 100) ** 2
        cm2[n] = seen.sum()
        each += seen / len(ways)
    return InsideOut(cm2, each, ways)


@dataclass(frozen=True)
class ClothDrift:
    """How far cloth has left the skin it lay over, in metres: `distance` for each cloth vertex, `p95` the distance that
    95% of them stay under, `worst` the largest, and the `vertex` that has it, which is `at` in the pose."""

    distance: np.ndarray
    p95: float
    worst: float
    vertex: int
    at: np.ndarray


def cloth_drift(bind, posed, skin_bind, skin_posed, skin_triangles) -> ClothDrift:
    """How far each cloth vertex is from where it would be if it were pinned to the skin.

    Each vertex is tied at rest to the nearest place on the skin, and its offset from there turns with that triangle.
    Cloth that rides on the body drifts 0, however the body moves. Lifting off, sinking in and sliding along it all
    count, so look at the place before you decide which it was. Meant for close-fitting cloth: the offset of a wide
    skirt swings with a triangle far from it.
    """
    rest = reals(bind, "bind", (None, 3))
    now = reals(posed, "posed", rest.shape)
    under = reals(skin_bind, "skin_bind", (None, 3))
    over = reals(skin_posed, "skin_posed", under.shape)
    faces = triples(skin_triangles, "skin_triangles", len(under), loose=True)
    a, b, c = under[faces].transpose(1, 0, 2)
    faces = faces[np.cross(b - a, c - a).any(axis=1)]
    if not len(faces):
        raise ValueError("skin_triangles has no triangle with an area at rest. Give the skin under the cloth")
    which, share = Near(under[faces])(rest)
    offset = rest - np.einsum("nc,ncd->nd", share, under[faces[which]])
    offset = np.einsum("nd,nkd->nk", offset, _turned(under[faces[which]]))
    pinned = np.einsum("nc,ncd->nd", share, over[faces[which]])
    pinned += np.einsum("nk,nkd->nd", offset, _turned(over[faces[which]]))
    distance = np.linalg.norm(now - pinned, axis=1)
    vertex = int(distance.argmax())
    return ClothDrift(distance, float(np.percentile(distance, 95)), float(distance[vertex]), vertex, now[vertex].copy())


def _turned(corners):
    """Each triangle's own axes as rows: along its first side, square to that in its plane, and out of it."""
    along = _unit(corners[:, 1] - corners[:, 0])
    out = _unit(np.cross(along, corners[:, 2] - corners[:, 0]))
    return np.stack((along, np.cross(out, along), out), axis=1)


@dataclass(frozen=True)
class Pull:
    """Edges that two bones stretch too far. `bones` are the two, `edges` how many, `worst` the longest over its length
    at rest, `length` that edge in the pose, in metres, and `at` its middle at rest."""

    bones: tuple
    edges: int
    worst: float
    length: float
    at: np.ndarray


def pulled_apart(bind, posed, triangles, joints, weights, *, names=None, over=2.0, longer=.01) -> tuple[Pull, ...]:
    """Which pairs of bones pull the skin apart in a pose, the pair with the most edges first.

    An edge counts when the pose makes it more than `over` times as long as at rest, and longer than `longer` metres.
    Skinning stretches an edge because its two ends follow different bones, so it is put down to the two whose shares
    differ most between the ends. Spread the change between those two over more of the skin there, or take away the
    share of a bone that does not belong. The bones are rows of the skeleton, or `names` in that order.

    `joints` and `weights` are the rows that `deform` takes. The limits are a place to start, not a standard.
    """
    rest = reals(bind, "bind", (None, 3))
    now = reals(posed, "posed", rest.shape)
    faces = triples(triangles, "triangles", len(rest), loose=True)
    w = reals(weights, "weights", (len(rest), None))
    j = np.asarray(joints)
    if j.dtype.kind not in "iu" or j.shape != w.shape or j.min() < 0:
        raise ValueError(f"joints needs whole bone numbers in the shape of weights, {w.shape}, got shape {j.shape} of "
                         f"{j.dtype}")
    bones = int(j.max()) + 1
    if names is not None:
        names = tuple(names)
        if len(names) < bones:
            raise ValueError(f"joints uses bone {bones - 1}, and there are {len(names)} names. Give one for each bone")
    over, longer = real(over, "over", least=1), real(longer, "longer", least=0)
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    was, length = (np.linalg.norm(p[edges[:, 0]] - p[edges[:, 1]], axis=1) for p in (rest, now))
    bad = (length > over * was) & (length > longer) & (was > 0)
    edges, length, ratio = edges[bad], length[bad], length[bad] / was[bad]
    differ = np.zeros((len(edges), bones))
    for end, sign in ((0, 1), (1, -1)):
        np.add.at(differ, (np.arange(len(edges))[:, None], j[edges[:, end]].astype(np.intp)), sign * w[edges[:, end]])
    pair = np.sort(np.column_stack((differ.argmax(axis=1), differ.argmin(axis=1))), axis=1)
    found = []
    for two in np.unique(pair, axis=0):
        mine = np.flatnonzero((pair == two).all(axis=1))
        k = mine[ratio[mine].argmax()]
        called = tuple(int(b) if names is None else names[b] for b in two)
        found.append(Pull(called, len(mine), float(ratio[k]), float(length[k]), rest[edges[k]].mean(axis=0)))
    return tuple(sorted(found, key=lambda pull: -pull.edges))


def _ways(views, least=1):
    """Directions toward the eye: the rows given, or so many spread evenly. Those climb in even steps, each turned by
    the golden angle, and are the same in every run."""
    if np.ndim(views):
        ways = reals(views, "views", (None, 3))
        size = np.linalg.norm(ways, axis=1, keepdims=True)
        if not size.all():
            raise ValueError(f"views row {np.flatnonzero(size == 0)[0]} has no length. Give the way toward the camera")
        return ways / size
    count = whole(views, "views", least, 65536)
    i = np.arange(count)
    z = 1 - (2 * i + 1) / max(count, 1)
    r, turn = np.sqrt(1 - z * z), i * (np.pi * (3 - np.sqrt(5)))
    return np.column_stack((r * np.cos(turn), r * np.sin(turn), z))


def _picture(way):
    """Axes of a picture taken from far away along `way`, as columns: across, up and toward the eye."""
    side = np.cross(way, np.eye(3)[abs(way).argmin()])
    side /= np.linalg.norm(side)
    return np.column_stack((side, np.cross(way, side), way))


def _front(corners, places, cell, own=None):
    """The triangle in front at each place (x, y) of a picture, and how near the eye it is there: -1 and minus infinity
    where there is none. `corners` are (x, y, toward the eye). Of two equally near, the later row is taken. A triangle
    seen edge on is passed over, and so are the triangles in a place's row of `own`.

    Places are sorted into cells `cell` wide, so each triangle meets only those near it."""
    low, top = places.min(axis=0), places.max(axis=0)
    wide, tall = (np.floor((top - low) / cell).astype(np.int64) + 1).tolist()
    key = np.floor((places - low) / cell).astype(np.int64) @ [1, wide]
    order = np.argsort(key, kind="stable")
    starts = np.concatenate(([0], np.cumsum(np.bincount(key, minlength=wide * tall))))
    a, b, c = corners[:, :, :2].transpose(1, 0, 2)
    lo, hi = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    u, v = b - a, c - a
    area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    faces = np.flatnonzero((area != 0) & (lo <= top).all(axis=1) & (hi >= low).all(axis=1))
    x0, y0 = np.floor((np.maximum(lo[faces], low) - low) / cell).astype(np.int64).T
    x1, y1 = np.floor((np.minimum(hi[faces], top) - low) / cell).astype(np.int64).T
    face, row = _expand(y0, y1 + 1)
    first, last = starts[row * wide + x0[face]], starts[row * wide + x1[face] + 1]
    some = last > first
    face, first, last = faces[face[some]], first[some], last[some]
    block = (np.cumsum(last - first) - 1) // PLACES
    near, which = np.full(len(places), -np.inf), np.full(len(places), -1, dtype=np.int64)
    for part in np.split(np.arange(len(face)), np.flatnonzero(np.diff(block)) + 1):
        k, at = _expand(first[part], last[part])
        k, at = face[part][k], order[at]
        if own is not None:
            keep = (own[at] != k[:, None]).all(axis=1)
            k, at = k[keep], at[keep]
        d = places[at] - a[k]
        s = (d[:, 0] * v[k, 1] - d[:, 1] * v[k, 0]) / area[k]
        t = (u[k, 0] * d[:, 1] - u[k, 1] * d[:, 0]) / area[k]
        keep = (np.minimum(s, t) >= -1e-10) & (s + t <= 1 + 1e-10)
        k, at, s, t = k[keep], at[keep], s[keep], t[keep]
        z = (1 - s - t) * corners[k, 0, 2] + s * corners[k, 1, 2] + t * corners[k, 2, 2]
        np.maximum.at(near, at, z)
        best = z == near[at]
        which[at[best]] = k[best]
    return which, near


def _in_view(points, own, corners, ways):
    """The share of `ways` from which each point is in plain view. The two triangles it is on do not hide it, and
    neither does one nearer than the crossing test can tell from touching."""
    close, _ = _crossing_tolerance(corners)
    seen = np.zeros(len(points))
    for way in ways:
        frame = _picture(way)
        p = points @ frame
        cell = float(np.ptp(p[:, :2], axis=0).max()) / 32 or 1.0
        _, near = _front((corners.reshape(-1, 3) @ frame).reshape(-1, 3, 3), p[:, :2], cell, own)
        seen += near <= p[:, 2] + close
    return seen / len(ways)
