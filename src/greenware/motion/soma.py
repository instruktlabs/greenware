"""Offline SOMA interchange. Requires the optional runner extra (SciPy).

Inputs must use the standard T pose, metres after decoding, Y up, +Z forward.
No provider process, model, sample animation or project joint map is bundled.
"""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.spatial.transform import Rotation

from .bind import Skeleton


@dataclass(frozen=True)
class Take:
    source: Skeleton
    seconds: np.ndarray
    hips: np.ndarray
    world_delta: np.ndarray
    contacts: np.ndarray | None = None

    def channels(self, target: Skeleton, roles: dict[str, str], *, basis=None):
        """Return keyword arguments for Asset.clip, mapping target name to source name.

        Target and source share a T stance. Basis rotates source into target axes.
        Horizontal travel starts at the target pelvis. Ground passes through zero.
        """
        axes = np.eye(3) if basis is None else np.asarray(basis, float)
        if (axes.shape != (3, 3) or not np.allclose(axes.T @ axes, np.eye(3))
                or not np.isclose(np.linalg.det(axes), 1)):
            raise ValueError("basis must be a proper rotation")
        if set(roles) - set(target.names) or len(set(roles.values())) != len(roles):
            raise ValueError("Use distinct source joints and existing target names")
        if "Hips" not in roles.values():
            raise ValueError("Map the target pelvis to Hips")
        pelvis = next(k for k, v in roles.items() if v == "Hips")
        if target.parents[target.names.index(pelvis)] is not None:
            raise ValueError("Use a pelvis-rooted target skeleton")
        height = target.pivots[target.names.index(pelvis)] @ axes[:, 1]
        if height <= 0:
            raise ValueError("Target pelvis must be above ground")
        offset = self.hips - np.array([self.hips[0, 0], self.source.pivots[0, 1], self.hips[0, 2]])
        shifts = (offset * (height / self.source.pivots[0, 1])) @ axes.T
        turns, world = {}, {None: np.eye(3)}
        for name, parent in zip(target.names, target.parents):
            if name not in roles:
                world[name] = world[parent]
                continue
            source = roles[name]
            if source not in self.source.names:
                raise ValueError(f"Missing source joint {source!r} for {name!r}")
            world[name] = axes @ self.world_delta[:, self.source.names.index(source)] @ axes.T
            local = world[parent].swapaxes(-2, -1) @ world[name]
            q = Rotation.from_matrix(local).as_quat()
            flip = np.sum(q[1:] * q[:-1], axis=1) < 0
            q[1:] *= np.cumprod(np.where(flip, -1, 1))[:, None]
            turns[name] = q.tolist()
        return dict(times=self.seconds.tolist(), rotations=turns, translations={pelvis: shifts.tolist()})


def _take(names, parents, pivots, hips, delta, dt, contacts=None):
    count = len(hips)
    if count < 2 or not np.isfinite(dt) or dt <= 0 or not np.isfinite(hips).all():
        raise ValueError("Supply at least two finite poses and a positive frame interval")
    if names[0] != "Hips" or pivots[0, 1] <= 0:
        raise ValueError("Expected a positive Hips height")
    source = Skeleton(tuple(names), (None,) + tuple(names[j] for j in parents[1:]), pivots)
    for side, sign in (("Left", 1), ("Right", -1)):
        for start, end, axis, direction in (("Arm", "ForeArm", 0, sign), ("Foot", "ToeBase", 2, 1)):
            if side + start not in names or side + end not in names:
                raise ValueError(f"Missing {side}{start} or {side}{end}")
            v = pivots[names.index(side + end)] - pivots[names.index(side + start)]
            if direction * v[axis] <= .7 * np.linalg.norm(v):
                raise ValueError(f"Check {side}{end} and standard T pose (+Y up, +Z forward)")
    if contacts is not None and (contacts.shape != (count, 4) or not np.isfinite(contacts).all()):
        raise ValueError("Expected four foot contacts per frame")
    return Take(source, np.arange(count) * dt, hips, delta, contacts)


def _rotation(q):
    if not np.isfinite(q).all() or np.any(np.abs(np.linalg.norm(q, axis=-1) - 1) > .005):
        raise ValueError("Expected finite unit xyzw rotations")
    return Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3)


def motionbricks(path):
    """Read valid (unpadded) frames and the matching MotionBricks SOMA reference."""
    with np.load(path, allow_pickle=False) as data:
        labels, parents = data["joint_names"], data["parent_indices"]
        if labels.ndim != 1 or labels.dtype.kind != "U" or not len(labels):
            raise ValueError("Expected Unicode joint names")
        names = labels.tolist()
        if (parents.shape != labels.shape or parents.dtype.kind != "i" or parents[0] != -1
                or any(not 0 <= p < i for i, p in enumerate(parents) if i)):
            raise ValueError("Parents must precede children under a single root")
        frames, ref, transform = (np.asarray(data[k], float) for k in
                                  ("poses", "reference_local_transforms", "model_to_runtime"))
        if (frames.ndim != 3 or frames.shape[1:] != (len(names), 7)
                or ref.shape != frames.shape[1:] or transform.shape != (7,)
                or not all(np.isfinite(v).all() for v in (frames, ref, transform))):
            raise ValueError("Expected finite xyz,xyzw transforms")
        rate = float(data["sample_rate"].item())
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("Expected a positive sample rate")
        contacts = data.get("foot_contacts")
    # Runtime basis applies only to the animated root. Reference stays in model axes.
    undo = _rotation(transform[3:]).T
    hips = (frames[:, 0, :3] - transform[:3]) @ undo.T
    motion = _rotation(frames[:, :, 3:])
    motion[:, 0] = undo @ motion[:, 0]
    bind = _rotation(ref[:, 3:])
    pivots = ref[:, :3].copy()
    for child, parent in enumerate(parents[1:], 1):
        motion[:, child] = motion[:, parent] @ motion[:, child]
        pivots[child] = pivots[parent] + bind[parent] @ pivots[child]
        bind[child] = bind[parent] @ bind[child]
    return _take(names, parents, pivots, hips, motion @ bind.swapaxes(-2, -1), 1 / rate, contacts)


def kimodo(path):
    """Read Kimodo standard T-pose BVH in centimetres with absolute Hips channels."""
    tree, marker, body = Path(path).read_text(encoding="utf-8-sig").partition("MOTION")
    header = re.match(r"\s*Frames\s*:\s*(\d+)\s+Frame\s+Time\s*:\s*(\S+)", body)
    if not marker or not header:
        raise ValueError("Missing BVH motion header")
    tokens = iter(re.findall(r"[^\s{}]+|[{}]", tree))
    names, parents, offsets, channels = [], [], [], []

    def read(expected=None):
        token = next(tokens, None)
        if token is None or (expected and token != expected):
            raise ValueError(f"Expected {expected or 'token'} in BVH hierarchy, got {token}")
        return token

    def point():
        read("OFFSET")
        return np.array([float(read()) for _ in range(3)]) * .01

    read("HIERARCHY")
    read("ROOT")
    stack = []
    while True:
        names.append(read())
        parents.append(stack[-1] if stack else -1)
        stack.append(len(names) - 1)
        read("{")
        offsets.append(point())
        read("CHANNELS")
        n = int(read())
        if n not in (0, 3, 6):
            raise ValueError("Unsupported BVH channel count")
        cols = [read() for _ in range(n)]
        order = "".join(c[0] for c in cols if c.endswith("rotation"))
        if (n and sorted(order) != list("XYZ")) or (n == 6 and names[-1] not in ("Root", "Hips")):
            raise ValueError(f"Unsupported channels on {names[-1]}")
        if cols != ([a + "position" for a in "XYZ"] if n == 6 else []) + [a + "rotation" for a in order]:
            raise ValueError("Expected XYZ translation followed by declared BVH rotations")
        channels.append((n, order))
        while stack:
            token = read()
            if token == "JOINT":
                break
            if token == "End":
                read("Site")
                read("{")
                point()
                read("}")
            elif token == "}":
                stack.pop()
            else:
                raise ValueError(f"Unexpected BVH token {token}")
        if not stack:
            break
    if next(tokens, None) or len(set(names)) != len(names) or "Hips" not in names:
        raise ValueError("Expected one hierarchy with unique names and Hips")
    h = names.index("Hips")
    if (h and (h != 1 or names[0] != "Root" or 0 in parents[2:])) or channels[h][0] != 6:
        raise ValueError("Expected keyed Hips with optional Root wrapper")
    frames = int(header[1])
    values = np.asarray(body[header.end():].split(), float)
    width = sum(n for n, _ in channels)
    if frames < 2 or values.size != width * frames or not np.isfinite(values).all():
        raise ValueError("Invalid BVH motion data")
    values = values.reshape(frames, width)
    world = np.empty((frames, len(names), 3, 3))
    pivots = np.array(offsets)
    origin = np.zeros((frames, 3))
    col = 0
    for i, (n, order) in enumerate(channels):
        parent = parents[i]
        local = Rotation.from_euler(order, values[:, col+n-3:col+n], degrees=True).as_matrix() if order else np.eye(3)
        world[:, i] = local if i == 0 else world[:, parent] @ local
        if i < h:
            origin += offsets[i]
            if n == 6:
                origin += .01 * values[:, col:col+3]
        elif i == h:
            hips = .01 * values[:, col:col+3]
            if h:
                hips = origin + np.einsum("fij,fj->fi", world[:, 0], hips)
        else:
            pivots[i] += pivots[parent]
        col += n
    return _take(names[h:], np.array(parents[h:]) - h, pivots[h:], hips, world[:, h:], float(header[2]))
