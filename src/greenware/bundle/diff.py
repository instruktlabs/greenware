"""What moved between two builds of an asset: each level's rounded values compared one by one, and the
sidecar compared field by field. `check` uses it when a fingerprint differs."""
from __future__ import annotations

import json

import numpy as np

from greenware.bundle.ids import Q_OTHER, Q_POSITION, Q_TURN, canonical_json, rounded

LONG = 200  # sidecar values longer than this, as JSON, are reported by length only


def _named_columns(values: dict) -> dict[str, tuple[int, int]]:
    """value name -> (UV set, column), from the sidecar's layout."""
    return {name: (where["set"], "xy".index(where["channel"])) for name, where in values.items()}


def _fields(p, columns: dict[str, tuple[int, int]], compare_color: bool, compare_tangent: bool = False,
            compare_next_pos: bool = False, compare_next_nrm: bool = False):
    """(value name, whether it is a named value, raw float array as rows, quantum) for one primitive, in a fixed
    order."""
    yield "position", False, np.asarray(p.positions, np.float64), Q_POSITION
    yield "normal", False, np.asarray(p.normals, np.float64), Q_OTHER
    yield "uv0", False, np.asarray(p.uv0, np.float64), Q_OTHER
    if compare_tangent:
        yield "tangent", False, np.asarray(p.tangents, np.float64), Q_OTHER
    if compare_color:
        rgba = getattr(p, "colors", None)
        yield "color0", False, np.asarray(rgba, np.float64) if rgba is not None else np.ones((len(p.positions), 4)), Q_OTHER
    if compare_next_pos:
        yield "next_position", False, np.asarray(p.next_positions, np.float64), Q_POSITION
    if compare_next_nrm:
        yield "next_normal", False, np.asarray(p.next_normals, np.float64), Q_OTHER
    for name, (s, col) in columns.items():
        if s in p.uv_sets:
            yield name, True, np.asarray(p.uv_sets[s], np.float64)[:, col:col + 1], Q_OTHER
    if getattr(p, "joints", None) is not None:  # with bones (M0-20)
        yield "joints", False, np.asarray(p.joints, np.float64), 1.0
        yield "weights", False, np.asarray(p.weights, np.float64), Q_OTHER


def _parts_at(p, rows: np.ndarray, part_where: tuple[int, int] | None) -> list[int]:
    if part_where is None or part_where[0] not in p.uv_sets:
        return []
    ids = np.rint(np.asarray(p.uv_sets[part_where[0]])[rows, part_where[1]]).astype(int)
    return sorted({int(i) for i in ids})


def _by_place(prims) -> dict[tuple, object]:
    """Each primitive by the node that holds it and its material; a second of the same pair, if any, by its
    order among them."""
    out, seen = {}, {}
    for p in prims:
        key = (getattr(p, "swap_slot", None) or p.node, p.material)
        n = seen[key] = seen.get(key, -1) + 1
        out[key if n == 0 else (*key, n)] = p
    return out


def _turned_deg(a, b) -> float:
    """The angle in degrees between two unit quaternions (x, y, z, w)."""
    dot = abs(float(np.dot(np.asarray(a, np.float64), np.asarray(b, np.float64))))
    return float(np.degrees(2.0 * np.arccos(min(1.0, dot))))


def moved_nodes(recorded: list, rebuilt: list) -> list[dict]:
    """Each moving part's or attachment point's node whose place or turn in its parent differs, or that only one
    side has, as glb.GlbNode lists: the place's move in metres and the turn in degrees."""
    a, b = {n.name: n for n in recorded}, {n.name: n for n in rebuilt}
    out: list[dict] = []
    for name in list(a) + [n for n in b if n not in a]:
        if name not in a or name not in b:
            where = "only in the rebuilt asset" if name not in a else "only in the bundle"
            out.append({"level": 0, "node": name, "value": "node", "detail": where})
            continue
        na, nb = a[name], b[name]
        if na.parent != nb.parent:
            out.append({"level": 0, "node": name, "value": "node",
                        "detail": f"on {na.parent or 'the root'} in the bundle, on {nb.parent or 'the root'} rebuilt"})
        if not np.array_equal(rounded(na.translation, Q_POSITION), rounded(nb.translation, Q_POSITION)):
            d = np.asarray(nb.translation, np.float64) - np.asarray(na.translation, np.float64)
            out.append({"level": 0, "node": name, "value": "place", "moved": 1, "of": 1,
                        "largest": float(np.linalg.norm(d))})
        qa, qb = rounded(na.rotation, Q_TURN), rounded(nb.rotation, Q_TURN)
        if np.array_equal(qa, qb):
            pass
        elif np.array_equal(qa, -qb):  # q and -q are one turn: a half turn may be stored either way
            out.append({"level": 0, "node": name, "value": "node",
                        "detail": "the same turn, stored as the opposite quaternion"})
        else:
            out.append({"level": 0, "node": name, "value": "turn", "moved": 1, "of": 1,
                        "largest": _turned_deg(na.rotation, nb.rotation)})
    return out


def moved(recorded: list[list], rebuilt: list[list], values: dict) -> list[dict]:
    """Each value that moved, per level, node and material: how many vertices of how many, the largest move
    (metres for positions; the value's own units otherwise), the first vertex, and the parts it touches. A
    moving part's vertices are in its node's frame, so a node's own move is moved_nodes'.
    `values` is the sidecar's value layout, used to name the UV set columns."""
    columns = _named_columns(values)
    part_where = columns.get("part")
    out: list[dict] = []
    for li in range(max(len(recorded), len(rebuilt))):
        if li >= len(recorded) or li >= len(rebuilt):
            where = "only in the rebuilt asset" if li >= len(recorded) else "only in the bundle"
            out.append({"level": li, "value": "level", "detail": where})
            continue
        a, b = _by_place(recorded[li]), _by_place(rebuilt[li])
        for key in list(a) + [k for k in b if k not in a]:
            node, m = key[0], key[1]
            if key not in a or key not in b:
                where = "only in the rebuilt asset" if key not in a else "only in the bundle"
                out.append({"level": li, "node": node, "material": m, "value": "material", "detail": where})
                continue
            pa, pb = a[key], b[key]
            na, nb = len(pa.positions), len(pb.positions)
            ta, tb = len(np.asarray(pa.indices).reshape(-1, 3)), len(np.asarray(pb.indices).reshape(-1, 3))
            if na != nb or ta != tb:
                out.append({"level": li, "node": node, "material": m, "value": "vertices", "moved": abs(nb - na),
                            "of": na, "detail": f"{na} vertices and {ta} triangles in the bundle, "
                                      f"{nb} and {tb} rebuilt"})
                continue
            ta, tb = getattr(pa, "tangents", None), getattr(pb, "tangents", None)
            compare_tangent = ta is not None and tb is not None
            if (ta is None) != (tb is None):
                where = "only in the rebuilt asset" if ta is None else "only in the bundle"
                out.append({"level": li, "node": node, "material": m, "value": "TANGENT stream", "detail": where})
            compare_color = getattr(pa, "colors", None) is not None or getattr(pb, "colors", None) is not None
            if (getattr(pa, "colors", None) is None) != (getattr(pb, "colors", None) is None):
                where = "only in the rebuilt asset" if getattr(pa, "colors", None) is None else "only in the bundle"
                out.append({"level": li, "node": node, "material": m, "value": "COLOR_0 stream", "detail": where})
            npa, npb = getattr(pa, "next_positions", None), getattr(pb, "next_positions", None)
            compare_next_pos = npa is not None and npb is not None
            if (npa is None) != (npb is None):
                where = "only in the rebuilt asset" if npa is None else "only in the bundle"
                out.append({"level": li, "node": node, "material": m, "value": "_NEXT_POSITION stream", "detail": where})
            nna, nnb = getattr(pa, "next_normals", None), getattr(pb, "next_normals", None)
            compare_next_nrm = nna is not None and nnb is not None
            if (nna is None) != (nnb is None):
                where = "only in the rebuilt asset" if nna is None else "only in the bundle"
                out.append({"level": li, "node": node, "material": m, "value": "_NEXT_NORMAL stream", "detail": where})
            for (name, named, ra, q), (_, _, rb, _) in zip(
                _fields(pa, columns, compare_color, compare_tangent, compare_next_pos, compare_next_nrm),
                _fields(pb, columns, compare_color, compare_tangent, compare_next_pos, compare_next_nrm),
            ):
                rows = np.any(rounded(ra, q) != rounded(rb, q), axis=1)
                if not rows.any():
                    continue
                d = rb[rows] - ra[rows]
                largest = np.linalg.norm(d, axis=1).max() if name in ("position", "next_position") else np.abs(d).max()
                entry = {"level": li, "node": node, "material": m, "value": name, "moved": int(rows.sum()),
                         "of": na, "largest": float(largest), "first": int(np.argmax(rows)),
                         "parts": _parts_at(pb, rows, part_where)}
                if named:
                    entry["named"] = True
                out.append(entry)
            ia = np.asarray(pa.indices).reshape(-1)
            ib = np.asarray(pb.indices).reshape(-1)
            if not np.array_equal(ia, ib):
                diff = ia != ib
                out.append({"level": li, "node": node, "material": m, "value": "index", "moved": int(diff.sum()),
                            "of": len(ia), "first": int(np.argmax(diff)),
                            "detail": "the triangles are listed or wound in another order"})
    return out


def _short(v):
    text = json.dumps(v, ensure_ascii=False, sort_keys=True)
    return v if len(text) <= LONG else f"({len(text)} characters of JSON)"


def sidecar_changes(recorded: dict, rebuilt: dict) -> list[dict]:
    """Report source and semantic fields. Derived identifiers have their own comparisons."""
    out = []
    for k in list(recorded) + [k for k in rebuilt if k not in recorded]:
        if k in {"fingerprint", "output_id"}:
            continue
        a, b = recorded.get(k), rebuilt.get(k)
        if canonical_json(a) != canonical_json(b):
            out.append({"field": k, "bundle": _short(a), "rebuilt": _short(b)})
    return out


def material_changes(recorded: list[list[dict]], rebuilt: list[list[dict]]) -> list[dict]:
    """Compare material definitions independently read from each level's GLB JSON."""
    out = []
    for level in range(max(len(recorded), len(rebuilt))):
        old = {m["name"]: m for m in recorded[level]} if level < len(recorded) else {}
        new = {m["name"]: m for m in rebuilt[level]} if level < len(rebuilt) else {}
        for name in sorted(old.keys() | new.keys()):
            if old.get(name) != new.get(name):
                out.append({"level": level, "material": name, "bundle": old.get(name), "rebuilt": new.get(name)})
    return out
