"""Find which corner of a reduced mesh each corner of its source closes into.

`simplify()` reduces a mesh by sliding one corner after another along an edge into a neighbour. meshoptimizer gives
the triangles that are left, not where each corner went. For a level blend that is the one thing needed: with every
corner at the right one, each source triangle either lies exactly on a reduced triangle or has no area, and the two
levels are the same picture.

Such a map always exists when the reduced mesh came from this source. It is found by a search. Each corner first
takes the nearest surviving corner along the edges. Then the triangles that land on nothing are repaired, one corner
at a time. A last pass keeps that and sees that no vertex lands on both sides of a seam or crease, where the normals
differ. Distances are in whole micrometres and ties go by index, so every computer finds the same map.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import heapq

import numpy as np

TRIES = 60  # most moves, per reduced triangle, before the search gives up
PATIENCE = 4000  # moves without a better map before it gives up


def _weld(positions):
    """The first row of each distinct corner, and every row's corner. Seams and creases repeat a corner."""
    _, first, corner = np.unique(positions.astype(np.float32), axis=0, return_index=True, return_inverse=True)
    return first, corner.ravel()


def _turn(a, b, c):
    """A triangle from its smallest corner, in the same direction round."""
    return (a, b, c) if a < b and a < c else (b, c, a) if b < c else (c, a, b)


def _faces(corner, indices):
    faces = corner[indices]
    whole = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return faces[whole], np.flatnonzero(whole)


class _Search:
    def __init__(self, faces, spots, pins, targets, kept, rows, target_rows):
        """`pins` is the reduced corner each source corner is, or -1. `targets` are the reduced triangles, `kept`
        the source corner behind each reduced one. `rows` and `target_rows` are the vertices at each triangle's
        corners: a corner on a seam has several."""
        self.faces, self.pins, self.spots = faces, pins, spots
        self.kept = kept
        self.next_to = [set() for _ in spots]
        self.around = [[] for _ in spots]
        for k, (a, b, c) in enumerate(faces):
            self.next_to[a] |= {b, c}
            self.next_to[b] |= {a, c}
            self.next_to[c] |= {a, b}
            self.around[a].append(k)
            self.around[b].append(k)
            self.around[c].append(k)
        self.targets = {_turn(*t) for t in targets}
        self.edges = {pair for a, b, c in targets for pair in ((a, b), (b, a), (b, c), (c, b), (c, a), (a, c))}
        self.rows, self.torn, self.tidy = rows, set(), False
        self.faces_of = defaultdict(list)
        for k, row in enumerate(rows):
            for i, v in zip(row, faces[k]):
                self.faces_of[i].append((k, v))
        sides = defaultdict(set)
        for i, places in self.faces_of.items():
            sides[places[0][1]].add(i)
        self.beside = {i: rows - {i} for rows in sides.values() if len(rows) > 1 for i in rows}
        self.row_at = {_turn(*t): dict(zip(t, row)) for t, row in zip(targets, target_rows)}
        self.seed = 1
        self.to = self._nearest()
        self.hits = Counter()
        self.missing = set(self.targets)
        self.wrong, self.place = [], {}
        for k in range(len(faces)):
            landed = self._image(k)
            if not self._fits(*landed):
                self._add_wrong(k)
            elif len(set(landed)) == 3:
                key = _turn(*landed)
                self.hits[key] += 1
                self.missing.discard(key)

    def _nearest(self):
        """The nearest surviving corner along the edges, for every corner."""
        to, best = [-1] * len(self.pins), [float("inf")] * len(self.pins)
        queue = [(0., v, pin) for v, pin in enumerate(self.pins) if pin >= 0]
        heapq.heapify(queue)
        while queue:
            so_far, v, pin = heapq.heappop(queue)
            if to[v] >= 0:
                continue
            to[v] = pin
            x, y, z = self.spots[v]
            for u in self.next_to[v]:
                if to[u] < 0:
                    a, b, c = self.spots[u]
                    away = so_far + ((a - x) ** 2 + (b - y) ** 2 + (c - z) ** 2) ** .5
                    if away <= best[u]:
                        best[u] = away
                        heapq.heappush(queue, (away, u, pin))
        return to

    def _pick(self, n):
        self.seed = (self.seed * 1103515245 + 12345) & 0x7fffffff
        return (self.seed >> 8) % n

    def _add_wrong(self, k):
        if k not in self.place:
            self.place[k] = len(self.wrong)
            self.wrong.append(k)

    def _drop_wrong(self, k):
        at = self.place.pop(k, None)
        if at is not None:
            last = self.wrong.pop()
            if last != k:
                self.wrong[at] = last
                self.place[last] = at

    def _image(self, k):
        a, b, c = self.faces[k]
        return self.to[a], self.to[b], self.to[c]

    def _fits(self, a, b, c):
        """Whether an image is a reduced triangle the same way round, or one of its edges or corners."""
        if a == b:
            return b == c or (b, c) in self.edges
        if b == c or a == c:
            return (a, b) in self.edges
        return _turn(a, b, c) in self.targets

    def _change(self, v, pin):
        """How much worse the map is with corner `v` at `pin`: triangles that land wrong, reduced triangles left
        bare and those hit twice. Also the change in hits."""
        old, wrong, hits = self.to[v], 0, Counter()
        for k in self.around[v]:
            before = self._image(k)
            after = tuple(pin if u == v else p for u, p in zip(self.faces[k], before))
            was, now = self._fits(*before), self._fits(*after)
            wrong += was - now
            if was and len(set(before)) == 3:
                hits[_turn(*before)] -= 1
            if now and len(set(after)) == 3:
                hits[_turn(*after)] += 1
        for key, n in hits.items():
            had = self.hits[key]
            wrong += (had + n == 0) - (had == 0) + max(0, had + n - 1) - max(0, had - 1)
        if self.tidy:
            rows = {i for k in self.around[v] for i in self.rows[k]}
            wrong -= sum(self._tears(i) for i in rows)
            self.to[v] = pin
            wrong += sum(self._tears(i) for i in rows)
            self.to[v] = old
        return wrong, hits

    def _tears(self, i):
        """How many reduced vertices too many vertex `i` would have to be, over the triangles round it. Also counts
        a corner whose two sides of a seam land on one vertex, which pulls the seam off its line."""
        ends = self._ends(i)
        others = set().union(*(self._ends(j) for j in self.beside[i])) if i in self.beside else set()
        return max(0, len(ends) - 1) + len(ends & others)

    def _ends(self, i):
        ends = set()
        for k, v in self.faces_of[i]:
            landed = self._image(k)
            if len(set(landed)) == 3 and _turn(*landed) in self.row_at:
                ends.add(self.row_at[_turn(*landed)][self.to[v]])
        return ends

    def _move(self, v, pin, hits):
        self.to[v] = pin
        for key, n in hits.items():
            self.hits[key] += n
            (self.missing.discard if self.hits[key] else self.missing.add)(key)
        for k in self.around[v]:
            (self._drop_wrong if self._fits(*self._image(k)) else self._add_wrong)(k)
        if self.tidy:
            for i in {i for k in self.around[v] for i in self.rows[k]}:
                (self.torn.add if self._tears(i) else self.torn.discard)(i)

    def _corners_to_try(self):
        if self.wrong:
            corners = set(self.faces[self.wrong[self._pick(len(self.wrong))]])
        elif not self.missing:
            torn = sorted(self.torn)[self._pick(len(self.torn))]
            corners = {v for k, _ in self.faces_of[torn] for v in self.faces[k]}
        else:
            bare = sorted(self.missing)[self._pick(len(self.missing))]
            corners = {v for pin in bare for v in (self.kept[pin], *self.next_to[self.kept[pin]])}
        if self._pick(10) < 3:
            corners |= {u for v in corners for u in self.next_to[v]}
        return corners

    def run(self):
        """Repair the map. True when every triangle fits and every reduced triangle is covered."""
        if not self._repair(PATIENCE):
            return False
        self.tidy, self.torn = True, {i for i in self.faces_of if self._tears(i)}
        self._repair(PATIENCE // 4)
        return True

    def _repair(self, patience):
        best, since, undo = len(self.wrong) + len(self.missing) + len(self.torn), 0, []
        resting = {}  # a move just undone waits, so the search does not go round in circles
        for step in range(TRIES * max(50, len(self.targets))):
            if not self.wrong and not self.missing and not self.torn:
                return True
            if since > patience:
                break
            since += 1
            choice = None
            for v in self._corners_to_try():
                if self.pins[v] >= 0:
                    continue
                for pin in {self.to[u] for u in self.next_to[v]} - {self.to[v]}:
                    if resting.get((v, pin), -1) > step:
                        continue
                    worse, hits = self._change(v, pin)
                    away = sum((a - b) ** 2 for a, b in zip(self.spots[v], self.spots[self.kept[pin]]))
                    if choice is None or (worse, away, v, pin) < choice[0]:
                        choice = (worse, away, v, pin), hits
            if choice is None:
                continue
            (_, _, v, pin), hits = choice
            resting[v, self.to[v]] = step + 8 + self._pick(17)
            undo.append((v, self.to[v]))
            self._move(v, pin, hits)
            now = len(self.wrong) + len(self.missing) + len(self.torn)
            # The last pass may never trade a triangle for a normal.
            if now < best and not (self.tidy and (self.wrong or self.missing)):
                best, since, undo = now, 0, []
        for v, pin in reversed(undo):  # back to the best map seen
            self.to[v] = pin
        return False


def collapse(positions, indices, reduced_positions, reduced_indices):
    """(where each source vertex goes, the reduced mesh's vertex it becomes, whether the map is exact). A vertex whose
    triangles all close up could be any of those at its place, and has -1. None when the reduced mesh has a corner
    the source does not have, or has lost a whole piece of it."""
    first, corner = _weld(positions)
    r_first, r_corner = _weld(reduced_positions)
    known = {tuple(p): k for k, p in enumerate(reduced_positions[r_first].astype(np.float32).tolist())}
    pins = [known.pop(tuple(p), -1) for p in positions[first].astype(np.float32).tolist()]
    if known:
        return None
    faces, rows = _faces(corner, indices)
    targets, r_rows = _faces(r_corner, reduced_indices)
    kept = {pin: v for v, pin in enumerate(pins) if pin >= 0}
    spots = np.rint(positions[first] * 1e6).astype(np.int64).tolist()
    search = _Search(faces.tolist(), spots, pins, targets.tolist(), kept, indices[rows].tolist(),
                     reduced_indices[r_rows].tolist())
    if any(search.to[v] < 0 for v in np.unique(faces)):
        return None
    exact = search.run()

    to = np.array(search.to)
    out = np.full(len(positions), -1, dtype=np.int64)
    where = {_turn(*t): k for k, t in enumerate(targets.tolist())}
    for k, landed in reversed(list(enumerate(to[faces].tolist()))):
        hit = where.get(_turn(*landed)) if len(set(landed)) == 3 else None
        if hit is not None:
            row_of = dict(zip(targets[hit].tolist(), reduced_indices[r_rows[hit]].tolist()))
            out[indices[rows[k]]] = [row_of[pin] for pin in landed]
    return reduced_positions[r_first][np.maximum(to, 0)][corner], out, exact
