"""Triangle meshes and placement. Positions are float64 while drawing; the GLB writes float32."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def foot_corners(uv: np.ndarray) -> np.ndarray:
    """Corners at the growing end's base in the shape's own parameterization.
    A cap can have one corner at V=0, so use whole side edges if present."""
    basal = uv[:, :, 1] == 0.0
    edges = basal & np.roll(basal, -1, axis=1)
    mask = edges | np.roll(edges, 1, axis=1) if edges.any() else basal
    return np.flatnonzero(mask)


@dataclass
class Mesh:
    positions: np.ndarray  # (n, 3)
    normals: np.ndarray  # (n, 3)
    uv0: np.ndarray  # (n, 2): U across, V from foot to tip
    indices: np.ndarray  # (m, 3), counter-clockwise seen from outside
    values: dict[str, np.ndarray] = field(default_factory=dict)  # name -> (n,)
    joints: np.ndarray | None = None  # (n, 4) uint8: each vertex's bones, by index (M0-20)
    weights: np.ndarray | None = None  # (n, 4) float32: their weights, whole 255ths
    colors: np.ndarray | None = None  # (n, 4) float32: optional per-vertex RGBA (COLOR_0)
    next_positions: np.ndarray | None = None  # (n, 3) float64: target position at next far level (blend=True)
    next_normals: np.ndarray | None = None  # (n, 3) float64: target unit normal at next far level (blend=True)
    next_uv0: np.ndarray | None = None  # (n, 2) float64: target texture coordinate at next far level (blend=True)

    @property
    def triangles(self) -> int:
        return int(len(self.indices))

    def transformed(self, m: np.ndarray) -> "Mesh":
        axes = m[:3, :3].T
        p = self.positions @ axes
        n = self.normals @ axes
        if np.count_nonzero(axes) > 3:
            # At 45 degrees equal terms cancel. Trig and fused multiply-add can
            # leave different last bits on different hosts. Use each dot product's
            # own scale, before translation, so tiny authored offsets survive.
            scale = np.abs(axes) * (8 * np.finfo(np.float64).eps)
            p[np.abs(p) <= np.abs(self.positions) @ scale] = 0.0
            n[np.abs(n) <= np.abs(self.normals) @ scale] = 0.0
        p = p + m[:3, 3]
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        np_pos = None
        if self.next_positions is not None:
            np_pos = self.next_positions @ axes + m[:3, 3]
        np_nrm = None
        if self.next_normals is not None:
            np_nrm = self.next_normals @ axes
            np_nrm /= np.linalg.norm(np_nrm, axis=1, keepdims=True)
        return Mesh(p, n, self.uv0.copy(), self.indices.copy(), {k: v.copy() for k, v in self.values.items()},
                    None if self.joints is None else self.joints.copy(),
                    None if self.weights is None else self.weights.copy(),
                    None if self.colors is None else self.colors.copy(),
                    np_pos, np_nrm, None if self.next_uv0 is None else self.next_uv0.copy())


def rotation(turn) -> np.ndarray:
    """Degrees about X, then Y, then Z, in the parent's frame: R = Rz @ Ry @ Rx."""
    ax, ay, az = np.radians(turn if turn is not None else (0.0, 0.0, 0.0))
    cx, sx, cy, sy, cz, sz = np.cos(ax), np.sin(ax), np.cos(ay), np.sin(ay), np.cos(az), np.sin(az)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def place(at=None, turn=None) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation(turn)
    if at is not None:
        m[:3, 3] = at
    return m
