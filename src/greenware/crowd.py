"""Look and detail for many instances of a few models: who wears what where, and which level each one shows."""
from __future__ import annotations

from collections import Counter
from random import Random
from typing import Any

import numpy as np

from greenware._arrays import real, reals, whole
from greenware.errors import Fault

__all__ = ["assign", "select_lods"]


def assign(anchors: Any, *, faces: Any, outfits: Any, seed: int = 0, repeat_m: float = 0.) -> dict[str, Any]:
    """Give each place a face, an outfit and a phase, keeping two of the same face at least `repeat_m` metres apart.

    `anchors` are xyz places in metres and `faces` and `outfits` your own identifiers. Earlier places choose first,
    so list the ones nearest the camera first. Each place takes the least used face it may have, then the outfit
    least used with it. The same inputs give the same result.

    Returns `instances` (`xyz`, `face`, `outfit` and a `phase` from 0 to 1 for each place), `combinations` (how many
    pairs were used) and `closest_repeat_m` (the least distance between two of one face, None if none repeats).
    A layout that is refused may still be possible in another order.
    """
    points = reals(anchors, "assign anchors", (None, 3))
    repeat_m = real(repeat_m, "assign repeat_m", least=0)
    faces, outfits = _identifiers(faces, "faces"), _identifiers(outfits, "outfits")
    rng = Random(whole(seed, "assign seed", 0))
    used, pairs = Counter(), Counter()
    wearing = np.zeros(len(points), dtype=int)
    rows, closest = [], float("inf")
    for i, place in enumerate(points):
        distance = np.linalg.norm(points[:i] - place, axis=1)
        if (distance < 1e-6).any():
            raise ValueError(f"assign anchors {int(distance.argmin())} and {i} are the same place")
        gaps = np.full(len(faces), np.inf)  # from here to the nearest place that wears each face
        np.minimum.at(gaps, wearing[:i], distance)
        free = np.flatnonzero(gaps >= repeat_m).tolist()
        if not free:
            raise Fault(f"every face is already within {repeat_m:g} m of anchor {i}",
                        "Add faces, make repeat_m smaller or space the anchors out.")
        face = min(free, key=lambda f: (used[f], -gaps[f], rng.random()))
        outfit = min(range(len(outfits)), key=lambda o: (pairs[face, o], rng.random()))
        rows.append({"xyz": place.tolist(), "face": faces[face], "outfit": outfits[outfit], "phase": rng.random()})
        wearing[i] = face
        used[face] += 1
        pairs[face, outfit] += 1
        closest = min(closest, float(gaps[face]))
    return {"instances": rows, "combinations": len(pairs),
            "closest_repeat_m": None if closest == float("inf") else closest}


def _identifiers(given, name) -> tuple:
    found = tuple(given)
    if not found or any(i in found[:n] for n, i in enumerate(found)):
        raise ValueError(f"assign {name} needs one or more identifiers, each listed once")
    return found


def select_lods(projected_px: Any, thresholds: Any, *, previous: Any = None, hysteresis: float = .1) -> np.ndarray:
    """The level each instance shows, from its height on screen in pixels. Level 0 has the most detail.

    `thresholds` fall from the pixels below which level 1 takes over. Pass the last frame's levels as `previous` and
    an instance changes only once it is past a threshold by the share `hysteresis`, so one that hovers there does not
    flicker. A jump in size can still cross several levels at once.
    """
    sizes, cuts = reals(projected_px, "select_lods projected_px"), reals(thresholds, "select_lods thresholds")
    if sizes.ndim != 1 or sizes.min() < 0:
        raise ValueError("select_lods projected_px needs one height of 0 or more for each instance")
    if cuts.ndim != 1 or cuts.min() <= 0 or (np.diff(cuts) >= 0).any():
        raise ValueError("select_lods thresholds must be above 0 and fall, such as [100, 40]")
    margin = real(hysteresis, "select_lods hysteresis", least=0, below=1)
    if previous is None:
        return (sizes[:, None] < cuts).sum(axis=1)
    old = np.asarray(previous)
    if old.shape != sizes.shape or old.dtype.kind not in "iu" or old.min() < 0 or old.max() > len(cuts):
        raise ValueError(f"select_lods previous needs one level from 0 to {len(cuts)} for each of the "
                         f"{len(sizes)} instances")
    # Leaving a coarse level takes the threshold and the margin. Losing detail takes falling as far below it.
    edge = np.where(np.arange(len(cuts)) < old[:, None], 1 + margin, 1 - margin)
    return (sizes[:, None] < cuts * edge).sum(axis=1)
