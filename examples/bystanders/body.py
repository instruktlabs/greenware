"""One continuous surface for a clothed person.

The torso, neck and head are a single grid of rows. Each arm starts from the edge of a hole left in that grid and each
leg from half of its lowest row, on the same vertices, so no limb ends in a seam. A new material starts a second row in
the same place: cuffs, collars and hems stay crisp while everything else is smooth.

Metres, +Z up, front -Y. `x` is the person's own left.
"""
import numpy as np

# What a vertex is made of.
SKIN, HAIR, TOP, INNER, BOTTOM, SHOE, TRIM, FEATURE = range(1, 9)
# What moves it. `follow` says how much: 0 stays with the torso, 1 turns fully with the head or the upper arm, and
# from 1 to 2 the turn of the elbow comes in as well.
BODY, HEAD, LEFT, RIGHT = range(4)

# Columns around the torso, columns and rows of an armhole, and how fine a row must be to be drawn, for each level.
DETAIL = ({"around": 16, "hole": 4, "level": 0}, {"around": 12, "hole": 2, "level": 1},
          {"around": 8, "hole": 2, "level": 2})
FIELDS = ("points", "matter", "limb", "follow", "front", "tint")


def unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def ease(x, low, high):
    t = np.clip((np.asarray(x, float) - low) / (high - low), 0, 1)
    return t * t * (3 - 2 * t)


class Surface:
    """Vertices with their labels, and the triangles between them."""

    def __init__(self):
        self.rows = {name: [] for name in FIELDS}
        self.faces = []
        self.count = 0

    def add(self, points, matter, limb=BODY, follow=0., front=0., tint=(1., 1., 1.)):
        points = np.asarray(points, float)
        n = len(points)
        for name, value, width in (("points", points, 3), ("matter", matter, 0), ("limb", limb, 0),
                                   ("follow", follow, 0), ("front", front, 0), ("tint", tint, 3)):
            self.rows[name].append(np.broadcast_to(np.asarray(value, float), (n, width) if width else (n,)))
        self.count += n
        return np.arange(self.count - n, self.count)

    def at(self, ids):
        return np.concatenate(self.rows["points"])[ids]

    def again(self, ids, matter=None, tint=None):
        """The same places once more, so that a crisp edge or another material can start there."""
        kept = {name: np.concatenate(rows)[ids] for name, rows in self.rows.items()}
        return self.add(kept["points"], kept["matter"] if matter is None else matter, kept["limb"], kept["follow"],
                        kept["front"], kept["tint"] if tint is None else tint)

    def bridge(self, low, high, skip=(), closed=True):
        """Join two rows of the same length. The second lies further along, and both run anticlockwise about that way."""
        n = len(low)
        place = self.at(np.concatenate([low, high]))
        for i in range(n if closed else n - 1):
            if i in skip:
                continue
            j = (i + 1) % n
            a, b, c, d = low[i], low[j], high[j], high[i]
            # Cut the four-sided face along its shorter diagonal.
            if np.linalg.norm(place[i] - place[n + j]) <= np.linalg.norm(place[j] - place[n + i]):
                self.faces += [(a, b, c), (a, c, d)]
            else:
                self.faces += [(a, b, d), (b, c, d)]

    def cap(self, ring, push=0., to=None):
        """Close a row with a fan around its middle, `push` metres further on, or around the point `to`."""
        p = self.at(ring)
        way = np.cross(p - p.mean(0), np.roll(p, -1, 0) - p.mean(0)).sum(0)
        kept = {name: np.concatenate(rows)[ring[:1]] for name, rows in self.rows.items() if name != "points"}
        tip = self.add([p.mean(0) + unit(way) * push if to is None else to], **kept)[0]
        self.faces += [(ring[i], ring[(i + 1) % len(ring)], tip) for i in range(len(ring))]

    def arrays(self, weld=False, sharpest=.3):
        """The finished vertices, with one normal each, and the triangles. `weld` makes one of rows that meet."""
        out = {name: np.concatenate(rows) for name, rows in self.rows.items()}
        faces = np.array(self.faces)
        if weld:
            _, first, same = np.unique(np.round(out["points"], 6), axis=0, return_index=True, return_inverse=True)
            faces = first[same.reshape(-1)][faces]
        a, b, c = (out["points"][faces[:, k]] for k in range(3))
        faces = faces[np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-9]
        corners, normals, faces = shaded(out["points"], faces, sharpest)
        out = {name: value[corners] for name, value in out.items()}
        return {**out, "normals": normals, "faces": faces}


def shaded(points, faces, sharpest):
    """Smooth normals, split where the directions of two faces have a dot product under `sharpest`, as at a hem.

    Returns which point each vertex copies, its normal, and the triangles of those vertices.
    """
    a, b, c = (points[faces[:, k]] for k in range(3))
    across = np.cross(b - a, c - a)
    flat = across / np.linalg.norm(across, axis=1, keepdims=True)
    around_point = {}
    for f, k in np.ndindex(faces.shape):
        around_point.setdefault(int(faces[f, k]), []).append((f, k))
    corners, normals, out = [], [], np.zeros_like(faces)
    for point, uses in sorted(around_point.items()):
        left = list(uses)
        while left:
            group = [left.pop(0)]
            for member in group:  # grows as faces that share an edge and nearly a direction join it
                for other in left[:]:
                    shared = set(faces[member[0]]) & set(faces[other[0]])
                    if len(shared) > 1 and flat[member[0]] @ flat[other[0]] > sharpest:
                        group.append(other)
                        left.remove(other)
            total = across[[f for f, _ in group]].sum(0)
            total /= max(np.linalg.norm(total), 1e-12)
            odd = [m for m in group if flat[m[0]] @ total < .08]
            if odd and len(odd) < len(group):  # a face the shared normal would light from behind goes alone
                group = [m for m in group if m not in odd]
                left = odd + left
                total = across[[f for f, _ in group]].sum(0)
                total /= np.linalg.norm(total)
            for f, k in group:
                out[f, k] = len(corners)
            corners.append(point)
            normals.append(total)
    return np.array(corners), np.array(normals), out


def row(z, w, front, back, *, side=0., square=2.2, matter=TOP, new=False, level=2, follow=0., limb=BODY, tint=None,
        name=None):
    """One row of the grid. `z` is a height, or (front, back) for a tilted row. `side` lifts its left and right."""
    low, high = z if isinstance(z, tuple) else (z, z)
    return dict(z=(low, high), w=w, y=(front, back), side=side, square=square, matter=matter, new=new, level=level,
                follow=follow, limb=limb, tint=(1., 1., 1.) if tint is None else tint, name=name)


def around(r, n):
    """The places of a row, from the front round by the person's left."""
    turn = 2 * np.pi * np.arange(n) / n
    s, c = np.sin(turn), np.cos(turn)
    # Take away the last digits, which differ between systems at 0, 90 and 180 degrees.
    s, c = np.round(s, 12), np.round(c, 12)
    power = 2 / r["square"]
    x = r["w"] * np.sign(s) * np.abs(s) ** power
    f, b = r["y"]
    y = (f + b) / 2 - (b - f) / 2 * np.sign(c) * np.abs(c) ** power
    zf, zb = r["z"]
    return np.column_stack([x, y, (zf + zb) / 2 + (zf - zb) / 2 * c + r["side"] * s * s])


class Mold:
    """The smooth shape under a level's rows, for laying hair, lapels, straps and eyes on it."""

    def __init__(self, rows, level, tip=None):
        rows = [r for r in rows if r["level"] >= level]
        self.names = [r["name"] for r in rows]
        self.grid = np.stack([around(r, 72) for r in rows])
        if tip is not None:
            self.grid = np.concatenate([self.grid, np.repeat([[tip]], 72, 1)])

    def at(self, turn, row):
        """The place at an angle from the front, round by the left, and a row number that may lie between rows."""
        turn, row = np.broadcast_arrays(np.asarray(turn, float), np.asarray(row, float))
        column = turn / (2 * np.pi) * 72
        i, k = np.floor(column).astype(int), np.clip(np.floor(row).astype(int), 0, len(self.grid) - 2)
        f, t = (column - i)[..., None], (row - k)[..., None]
        low, high = (self.grid[r, i % 72] * (1 - f) + self.grid[r, (i + 1) % 72] * f for r in (k, k + 1))
        return low * (1 - t) + high * t

    def front(self, x, z, out=0.):
        """The place in front with this `x` and `z`, moved `out` metres towards the viewer."""
        half = self.grid[:, np.arange(-18, 19)]
        found = []
        for a, b in zip(*np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float))):
            y, up = (np.array([np.interp(a, r[:, 0], r[:, k]) for r in half]) for k in (1, 2))
            found.append((a, np.interp(b, up, y) - out, b))
        return np.array(found)

    def heights(self, low, high):
        """`low`, `high` and the height in front of every row between, where a sheet laid on the shape must bend."""
        z = self.grid[:, 0, 2]
        return np.concatenate([[low], z[(z > low + .012) & (z < high - .003)], [high]])


def trunk(surface, rows, detail, shape=None):
    """Draw the grid. Returns the vertex rows by name and the two armhole edges, ready for `limb`."""
    n, wide = detail["around"], detail["hole"]
    rows = [r for r in rows if r["level"] >= detail["level"]]
    names = [r["name"] for r in rows]
    low, high = names.index("armpit"), names.index("shoulder")
    middle = (n // 4, 3 * n // 4)
    gone = {(m + k) % n for m in middle for k in range(-wide // 2, wide // 2)}
    ids, last = {}, None
    grid = []
    for k, r in enumerate(rows):
        points = around(r, n)
        if shape is not None:
            points = shape(points, r, n)
        label = dict(matter=r["matter"], limb=r["limb"], follow=r["follow"], tint=r["tint"])
        if last is not None and r["new"]:
            last = surface.again(last, r["matter"], r["tint"])
        now = surface.add(points, **label)
        if last is not None:
            surface.bridge(last, now, gone if low < k <= high else ())
        grid.append(now)
        ids[r["name"] or k] = now
        last = now
    holes = []
    for m in middle:
        a, b = m - wide // 2, m + wide // 2
        across = [c % n for c in range(a, b + 1)]
        holes.append(np.concatenate([grid[low][across], [grid[k][b % n] for k in range(low + 1, high)],
                                     grid[high][across[::-1]], [grid[k][a % n] for k in range(high - 1, low, -1)]])
                     .astype(int))
    return ids, holes, last


def split(surface, lowest, crotch, depth):
    """Part the lowest row into the starts of the two legs, over a line between them."""
    n = len(lowest)
    half = n // 2
    middle = surface.again(lowest[:1])
    surface.rows["points"][-1] = np.array([[0., crotch[0], crotch[1]]])
    # Each leg runs clockwise from above, because it goes down.
    left = np.concatenate([lowest[:half + 1][::-1], middle])
    right = np.concatenate([[lowest[0]], lowest[half:][::-1], middle])
    return np.roll(left, depth), np.roll(right, depth)


def limb(surface, start, stations, reference, label, level=0, cap=0.):
    """Carry a loop of vertices along `stations`: dicts of centre `at`, half sizes `r`, direction `way`, and labels.
    The first half size lies towards `reference`, or the station's own `toward`. One with `restart` draws nothing: the row before it starts again there with another material."""
    angles, n, last = None, len(start), start
    kept = [s for s in stations if s.get("level", 2) >= level]
    for k, s in enumerate(kept):
        way = unit(s["way"])
        toward = np.asarray(s.get("toward", reference), float)
        u = unit(toward - way * np.dot(toward, way))
        v = np.cross(way, u)
        if angles is None:
            out = surface.at(start) - np.asarray(s["at"], float)
            found = np.arctan2(out @ v / s["r"][1], out @ u / s["r"][0])
            even = 2 * np.pi * np.arange(n) / n
            even = even + np.angle(np.exp(1j * (found - even)).sum())
            found = even + np.angle(np.exp(1j * (found - even)))
            angles = found, even
        share = min(1., (k + 1) / 2)
        a = angles[0] * (1 - share) + angles[1] * share
        points = np.asarray(s["at"], float) + np.outer(np.cos(a) * s["r"][0], u) + np.outer(np.sin(a) * s["r"][1], v)
        matter, tint = s["matter"], s.get("tint", (1., 1., 1.))
        if s.get("restart"):
            last = surface.again(last, matter, tint)
            continue
        now = surface.add(points, matter, label, s.get("follow", 0.), tint=tint)
        surface.bridge(last, now)
        last = now
    if cap is not None:
        surface.cap(last, cap)
    return last
