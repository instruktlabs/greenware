"""Fingerprint, output id and source id. Each has one form; one an older Greenware wrote does not match it.

Fingerprint: each level's values after rounding (positions to 0.1 mm; normals, UVs and named values to
1e-4; the index order as written), then the sidecar's canonical form without its own `fingerprint`
field. Rounding is applied to the float32 values the GLB holds.

First come the skeleton, if there is one (its bones as nodes, the inverse bind matrices to 1e-6, the test clip's
key times to 0.1 ms and turns to 1e-6), and the node tree (each node's name, parent, place to 0.1 mm and turn to
1e-6, as the GLB holds them). Then each primitive gives the node that holds it, if it is not the root, its
vertices in that node's frame, and with bones its joints exactly and its weights to 1e-4.

Source id: the program's text, with line endings made LF and any byte-order mark dropped, its parameters in
canonical JSON, and the digest of each of its local inputs, by name. A scene's covers the same of its own program,
with its assets' programs among the inputs, and each asset's source id, in the order they are first placed.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

Q_POSITION = 1e-4
Q_OTHER = 1e-4


def canonical_json(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def rounded(arr: np.ndarray, q: float) -> np.ndarray:
    return np.rint(np.asarray(arr, dtype=np.float64) / q).astype("<i8")


def level_arrays(prims) -> list[tuple[str, str, np.ndarray]]:
    """(material, field, rounded array) in a fixed order, for hashing and for comparing."""
    out = []
    for p in prims:
        out.append((p.material, "position", rounded(p.positions, Q_POSITION)))
        out.append((p.material, "normal", rounded(p.normals, Q_OTHER)))
        out.append((p.material, "uv0", rounded(p.uv0, Q_OTHER)))
        if getattr(p, "tangents", None) is not None:
            out.append((p.material, "tangent", rounded(p.tangents, Q_OTHER)))
        if getattr(p, "colors", None) is not None:
            out.append((p.material, "color0", rounded(p.colors, Q_OTHER)))
        if getattr(p, "next_positions", None) is not None:
            out.append((p.material, "next_position", rounded(p.next_positions, Q_POSITION)))
        if getattr(p, "next_normals", None) is not None:
            out.append((p.material, "next_normal", rounded(p.next_normals, Q_OTHER)))
        if getattr(p, "next_uv0", None) is not None:
            out.append((p.material, "next_uv0", rounded(p.next_uv0, Q_OTHER)))
        for s in sorted(p.uv_sets):
            out.append((p.material, f"uv{s}", rounded(p.uv_sets[s], Q_OTHER)))
        out.append((p.material, "index", np.asarray(p.indices, dtype="<u4")))
    return out


Q_TURN = 1e-6  # a node's rotation quaternion


def _hash_nodes(h, nodes) -> None:
    """Each node's name, parent, place and turn, rounded."""
    for n in nodes:
        h.update(f"node\0{n.name}\0{n.parent or ''}\0".encode())
        h.update(rounded(n.translation, Q_POSITION).tobytes() + rounded(n.rotation, Q_TURN).tobytes())


Q_TIME = 1e-4  # a clip's key times, in seconds
Q_BIND = 1e-6  # an inverse bind matrix's entries


def _hash_skin(h, skin) -> None:
    """The skeleton: its bones as nodes, their inverse bind matrices and the test clip."""
    _hash_nodes(h, skin.bones)
    h.update(b"bind\0" + rounded(skin.ibm, Q_BIND).tobytes())
    h.update(f"clip\0{skin.clip}\0{skin.rotations.shape}\0".encode())
    h.update(rounded(skin.times, Q_TIME).tobytes() + rounded(skin.rotations, Q_TURN).tobytes())
    for clip in skin.clips:
        h.update(f"action\0{clip.name}\0{len(clip.times)}\0".encode())
        h.update(rounded(clip.times, Q_TIME).tobytes())
        for track in clip.tracks:
            h.update(f"{track.joint}\0{track.path}\0".encode())
            h.update(rounded(track.values, Q_TURN if track.path == "rotation" else Q_POSITION).tobytes())


def _hash_levels(h, levels_prims: list[list]) -> None:
    for li, prims in enumerate(levels_prims):
        h.update(f"level {li}\0".encode())
        for p in prims:
            if getattr(p, "node", None) is not None:
                h.update(f"in\0{p.node}\0".encode())
            if getattr(p, "swap_slot", None) is not None:  # M1-51: the swap slot's own mesh holds it
                h.update(f"slot\0{p.swap_slot}\0".encode())
            arrays = level_arrays([p])
            if getattr(p, "joints", None) is not None:
                arrays += [(p.material, "joints", np.asarray(p.joints, dtype="<u1")),
                           (p.material, "weights", rounded(p.weights, Q_OTHER))]
            for material, field, arr in arrays:
                h.update(f"{material}\0{field}\0{arr.shape}\0".encode())
                h.update(arr.tobytes())


def _hash_asset(mark: bytes, levels_prims: list[list], nodes, skin):
    h = hashlib.sha256(mark)
    if skin is not None:
        _hash_skin(h, skin)
    _hash_nodes(h, nodes)
    _hash_levels(h, levels_prims)
    return h


def fingerprint(levels_prims: list[list], sidecar: dict, *, nodes=(), skin=None) -> str:
    h = _hash_asset(b"greenware-fingerprint-3\0", levels_prims, nodes, skin)
    side = {k: v for k, v in sidecar.items() if k != "fingerprint"}
    h.update(b"sidecar\0" + canonical_json(side))
    return h.hexdigest()


def output_id(levels_prims: list[list], sidecar: dict, materials_by_level: list[list[dict]], *,
              nodes=(), skin=None) -> str:
    """Compare the geometry, emitted glTF materials and sidecar semantics of today's writer.

    File integrity and author provenance have separate identifiers. Extend and version this
    contract when the exporter gains new consumer-visible glTF fields such as animation.
    """
    provenance = {"fingerprint", "source", "recipe", "output_id", "licence", "authors", "remixed_from"}
    consumer_fields = {key: value for key, value in sidecar.items() if key not in provenance}
    h = _hash_asset(b"greenware-output-3\0", levels_prims, nodes, skin)
    h.update(canonical_json({"sidecar": consumer_fields, "materials": materials_by_level}))
    return h.hexdigest()


def normalise_text(text: str) -> str:
    return text.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n")


def source_id(text: str, params: dict, inputs: dict[str, str] | None = None) -> str:
    h = hashlib.sha256(b"greenware-source-2\0")
    h.update(normalise_text(text).encode("utf-8") + b"\0" + canonical_json(params))
    h.update(b"\0" + canonical_json(inputs or {}))
    return h.hexdigest()


def scene_source_id(text: str, params: dict, inputs: dict[str, str], assets: list[str]) -> str:
    h = hashlib.sha256(b"greenware-scene-source-1\0")
    h.update(source_id(text, params, inputs).encode("ascii") + b"\0" + canonical_json(assets))
    return h.hexdigest()
