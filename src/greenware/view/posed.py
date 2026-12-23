"""Turn an asset's moving parts away from rest, for a picture. Only the drawing changes: the bundle keeps its rest pose."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from greenware.bundle.frame import TO_GLTF
from greenware.bundle.read import node_rest
from greenware.errors import GreenwareError


def _refused(message: str, next: str) -> GreenwareError:
    return GreenwareError("BAD_ARGUMENT", message, next)


def checked(joints: list[dict], pose: dict) -> dict[str, float]:
    """The pose by node name, each amount a number inside its joint's limits."""
    table = {j["node"]: j for j in joints}
    if not table:
        raise _refused("pose moves parts declared with moves=, and this asset has none",
                       "leave pose out, or give the part moves=hinge(...) or slide(...) and build again")
    out = {}
    for name, amount in pose.items():
        joint = table.get(name)
        if joint is None:
            raise _refused(f"pose names {name!r}, which is not a moving part",
                           f"give one of this asset's moving parts: {', '.join(table)}")
        unit = "degrees" if joint["kind"] == "hinge" else "metres"
        low, high = joint["limits"]
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not low <= amount <= high:
            raise _refused(f"pose {name} takes {unit} from {low:g} to {high:g}, its joint's limits, and got {amount!r}",
                           f"give {name} a number from {low:g} to {high:g}")
        out[name] = float(amount)
    return out


def _times(a, b) -> list[float]:
    """Two quaternions, x y z w: b first, then a."""
    (ax, ay, az, aw), (bx, by, bz, bw) = a, b
    return [aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz]


def _moved(node: dict, joint: dict, amount: float) -> dict:
    from greenware.bundle.read import _quat_matrix

    axis = TO_GLTF @ np.asarray(joint["axis"], dtype=float)  # the joint's axis is in the part's own frame
    rest = [float(x) for x in node.get("rotation", [0, 0, 0, 1])]
    if joint["kind"] == "slide":
        along = _quat_matrix(rest) @ axis * amount
        return {**node, "translation": [float(a + b) for a, b in zip(node.get("translation", [0, 0, 0]), along)]}
    half = np.radians(amount) / 2
    return {**node, "rotation": [float(x) for x in _times(rest, [*(axis * np.sin(half)), np.cos(half)])]}


def pose_bundle(bundle, places, pose: dict):
    """The bundle as drawn with these joints moved, and where its attachment points then are."""
    joints = {j["node"]: j for j in bundle.sidecar.get("joints") or []}
    amounts = checked(list(joints.values()), pose)
    levels = []
    for doc, primitives in bundle.levels:
        nodes = [_moved(n, joints[n["name"]], amounts[n["name"]]) if n.get("name") in amounts else n
                 for n in doc["nodes"]]
        levels.append(({**doc, "nodes": nodes}, primitives))
    rest, now = node_rest(bundle.levels[0][0]), node_rest(levels[0][0])
    points = dict(places.points)
    for row in bundle.sidecar.get("attachments") or []:
        parent = row["parent"]
        if parent in rest and row["name"] in points:
            at = np.append(TO_GLTF @ points[row["name"]], 1.0)
            points[row["name"]] = TO_GLTF.T @ (now[parent] @ np.linalg.inv(rest[parent]) @ at)[:3]
    return replace(bundle, levels=levels), points


def spelt(pose: dict, joints: list[dict]) -> str:
    kinds = {j["node"]: j["kind"] for j in joints}
    return ", ".join(f"{n} {a:g}" + ("°" if kinds.get(n) == "hinge" else " m") for n, a in pose.items())
