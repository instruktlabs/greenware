"""Two instances share geometry. Animate the hinged panel on just one of them."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from greenware.bundle.glb import _Bin
from greenware.bundle.runtime import pack_glb
from greenware.motion.morphs import add_morphs


def panel():
    """Make a tiny self-contained test asset using Greenware's binary writer."""
    b = _Bin()
    xyz = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype="<f4")
    normal = np.tile([0, 0, 1], (4, 1)).astype("<f4")
    uv = xyz[:, :2]
    indices = b.add(np.array([0, 1, 2, 1, 3, 2], dtype="<u2"), "SCALAR", 5123, 34963)
    attrs = dict(NORMAL=b.add(normal, "VEC3", 5126, 34962),
                 TANGENT=b.add(np.tile([1, 0, 0, 1], (4, 1)).astype("<f4"), "VEC4", 5126, 34962),
                 TEXCOORD_0=b.add(uv, "VEC2", 5126, 34962))
    parts = [dict(attributes=dict(attrs, POSITION=b.add(points.astype("<f4"), "VEC3", 5126, 34962, minmax=True)),
                  indices=indices, material=i) for i, points in enumerate((xyz, xyz * [1, .1, 1] - [0, .12, 0]))]
    colors = [[.25, .65, .95, 1], [.045, .055, .075, 1]]
    doc = dict(asset=dict(version="2.0"), scene=0, scenes=[dict(nodes=[0, 1])],
               nodes=[dict(name="Active", mesh=0), dict(name="Fixed", mesh=0, translation=[1.2, 0, 0])],
               meshes=[dict(primitives=parts, extras=dict(role="signal"))],
               materials=[dict(doubleSided=True, pbrMetallicRoughness=dict(baseColorFactor=c)) for c in colors],
               buffers=[dict(byteLength=len(b.data))], bufferViews=b.views, accessors=b.accessors)
    return pack_glb(doc, bytes(b.data)), xyz


def action(xyz):
    # Relative XYZ deltas at the endpoint. Tangent handedness stays on the base.
    c, s = np.cos(np.pi / 6), np.sin(np.pi / 6)
    swing = np.array([c - 1, 0, -s])
    hinge = dict(POSITION=xyz[:, :1] * swing, NORMAL=np.tile([s, 0, c - 1], (4, 1)),
                 TANGENT=np.tile(swing, (4, 1)))
    lift = dict(POSITION=np.tile([0, .1, 0], (4, 1)))
    return dict(node="Active", targets={"hinge": [hinge, None], "lift": [lift, None]},
                clip="Signal", times=[0, 1, 2, 3], tracks={"lift": [0, 0, 1, 0], "hinge": [0, 1, 0, 0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    root = parser.parse_args().folder
    root.mkdir(parents=True, exist_ok=True)
    base = root / "base.glb"
    raw, positions = panel()
    with base.open("xb") as stream:
        stream.write(raw)
    receipt = add_morphs(base, root / "signal.glb", **action(positions), source_sha256=sha256(raw).hexdigest())
    print(json.dumps(receipt, indent=2))
