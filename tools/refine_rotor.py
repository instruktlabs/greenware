"""Recover a replacement rotor blade from matching, independently lit turn sequences."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from greenware import build, qa_run, readback
from greenware.measure.picking import pick_surface
from greenware.motion import deform
from greenware.measure.refine import Control, Frame, View, refine


GROUPS = {"stand": 1, "hub": 2, "fixed": 3, "replacement": 4}
PALETTE = {"copper": [250, 131, 62], "steel": [81, 137, 150], "cream": [255, 239, 181]}


def unit(vector):
    return np.asarray(vector)/np.linalg.norm(vector)


def basis(view):
    eye = unit([.08, -1, .08] if view.camera == "front" else [-.8, -1, .38])
    right = unit(np.cross([0, 0, 1], eye))
    return np.stack([right, np.cross(right, eye), eye])


def project(part, pose, matrix, size):
    xyz = deform(part.positions, part.joints, part.weights, pose)
    projected = (xyz - [0, -.06, .39]) @ matrix.T
    projected[:, :2] = size*(projected[:, :2]/.79+.5)
    return xyz, projected


def draw(model, view, size=320):
    """Flat diagnostic lighting with a depth buffer. No dependency on a graphics device."""
    matrix = basis(view)
    eye = matrix[2]
    key = unit([-.6, -1, .58] if view.light == "left" else [1., -.6, .2])
    pose = model.pose(view.sequence, view.frame/view.fps)
    depth = np.full((size, size), -np.inf)
    ids = np.zeros((size, size), dtype=np.uint16)
    rgb = np.full((size, size, 3), [24, 35, 45], dtype=np.uint8)
    for part in model.parts:
        xyz, projected = project(part, pose, matrix, size)
        for vertices in part.indices:
            p, q, r = projected[vertices]
            u, v = q-p, r-p
            det = u[0]*v[1]-u[1]*v[0]
            if det > -1.e-6:
                continue
            x0, y0 = np.maximum(np.floor(np.minimum(np.minimum(p,q),r)[:2]), 0).astype(int)
            x1, y1 = np.minimum(np.ceil(np.maximum(np.maximum(p,q),r)[:2]), size).astype(int)
            if x1 <= x0 or y1 <= y0:
                continue
            sy, sx = np.ogrid[y0:y1, x0:x1]
            x, y = sx+.5-p[0], sy+.5-p[1]
            a = (x*v[1]-y*v[0])/det
            b = (y*u[0]-x*u[1])/det
            z = p[2]+a*u[2]+b*v[2]
            box = np.s_[y0:y1, x0:x1]
            hit = (a >= 0) & (b >= 0) & (a+b <= 1) & (z > depth[box])
            if not hit.any():
                continue
            origin, left, top = xyz[vertices]
            normal = unit(np.cross(left-origin, top-origin))
            lambert = .45+.65*max(0, normal@key)
            specular = 45*max(0, normal@unit(eye+key))**24
            rgb[box][hit] = np.clip(np.asarray(PALETTE[part.material])*lambert+specular, 0, 255)
            ids[box][hit] = GROUPS[part.group]
            depth[box][hit] = z[hit]
    center = ([0, -.112, .45]-np.array([0, -.06, .39])) @ matrix.T
    return Frame(rgb, ids, {"cap": tuple(size*(center[:2]/.79+.5))})


def render(params, views, folder):
    result = build(program=str(Path(__file__).with_name("rotor.gw.py")),
                   out=str(folder/"export"), params=params, pictures=False)
    model = readback.read(result.bundle)
    for part in model.parts:
        joint = 0 if part.group == "stand" else 1
        if not np.all(np.sum(part.weights*(part.joints == joint), axis=1) > .99999):
            raise ValueError(f"Unexpected nonrigid weights on {part.group}")
    return [draw(model, v) for v in views]


def reference(views, folder):
    # A known-good engineering specification stands in for a signed-off model.
    return render({"blade": .256}, views, folder)


def run(out):
    return refine(asset="rotor", out=out, labels={v: k for k, v in GROUPS.items()},
                  controls={"blade": Control(.176, .12, .32, .064, (4,)),
                            "stand": Control(.022, .012, .05, .01, (1,))},
                  train=[View("front", "left", f"turn {i}", "turn", i) for i in (0, 2, 4, 6)],
                  holdout=[View("oblique", "right", f"return {i}", "return", i)
                           for i in (9, 12, 15, 18, 21)],
                  reference=reference, render=render, budget=6)


def trace(folder, view, pixel, owner):
    """Recover one pixel in the same pose and verify the recorded ID."""
    if not owner:
        return {"status": "background"}
    model = readback.read(str(folder/"export/rotor"))
    pose = model.pose(view.sequence, view.frame/view.fps)
    best = None
    for part in model.parts:
        xyz, screen = project(part, pose, basis(view), 320)
        corners = screen[part.indices, :2]
        u, v = corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]
        visible = np.flatnonzero(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0] <= -1.e-6)
        if not len(visible):
            continue
        screen[:, 2] = 2.-screen[:, 2]  # orthographic eye depth
        hit = pick_surface(screen, part.indices[visible], [np.array(pixel)+.5], perspective=False)
        if not hit.covered[0] or (best and hit.depth[0] >= best["depth_m"]):
            continue
        best = dict(status="candidate", part=int(part.id), group=part.group, material=part.material,
                    part_triangle=int(visible[hit.triangle[0]]), barycentric=hit.weights[0].tolist(),
                    uv=hit.interpolate(part.uv0)[0].tolist(), rest_m=hit.interpolate(part.positions)[0].tolist(),
                    posed_m=hit.interpolate(xyz)[0].tolist(), depth_m=float(hit.depth[0]))
    if not best or GROUPS[best["group"]] != owner:
        raise ValueError("Traced surface disagrees with the recorded owner")
    return best


def handoff(out, record, *, studio=False):
    """Keep the incumbent on veto. Identify the exact bundle that earned review."""
    import cv2
    from PIL import Image

    winner = record["training_choice"] if record["decision"] == "await human review" else "base"
    train = out/"train"
    path = Path("export/rotor/rotor.glb")
    glb = train/winner/path
    digest = sha256(glb.read_bytes()).hexdigest()
    if "holdout" in record["captures"]:
        if digest != sha256((out/"holdout"/winner/path).read_bytes()).hexdigest():
            raise ValueError("The reviewed GLB changed between calibration and validation")
    payload = dict(decision=record["decision"], approved=False, selected=winner,
                   glb=glb.relative_to(out).as_posix(), sha256=digest,
                   params=json.loads((train/winner/"params.json").read_text(encoding="utf8")),
                   frozen_sha256=sha256((out/"frozen.json").read_bytes()).hexdigest())
    if payload["params"] != (record["proposal"] if winner != "base" else record["incumbent"]):
        raise ValueError("Exported settings do not match the decision")
    # Locate a missing/replaced region in a moving training pose. A missing tip
    # has no surface on the incumbent, so inspect the reference and winner too.
    index = 1
    view = View(**record["plan"]["train"][index])
    names = {"target": "reference", "incumbent": "base", "selected": winner}
    ids = {}
    for role, name in names.items():
        with Image.open(train/name/f"{index}-ids.png") as image:
            ids[role] = np.array(image)
    changed = ids["target"] != ids["incumbent"]
    if changed.any():
        distance = cv2.distanceTransform(changed.astype(np.uint8), cv2.DIST_L2, 5)
        y, x = map(int, np.unravel_index(distance.argmax(), changed.shape))
        pixel = [x, y]
        evidence = {role: trace(train/name, view, pixel, int(ids[role][y, x]))
                    for role, name in names.items()}
        payload["trace"] = dict(pixel=pixel, camera=view.camera, sequence=view.sequence,
                                frame=view.frame, fps=view.fps, **evidence)
    if studio:
        qa_run(asset=str(glb), reference=str(train/"base"/path), scene="product",
               studio={"bind": True, "peaks": 3}, out=str(out/"studio"))
    (out/"candidate.json").write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--studio", action="store_true", help="Add neutral WebGPU geometry picks")
    options = parser.parse_args()
    output = options.out
    record = run(output)
    kept = handoff(output, record, studio=options.studio)
    print(kept["decision"], kept["params"], output/kept["glb"])
    print(output/"candidate.json", output/"comparison.png")
