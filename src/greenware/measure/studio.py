"""Compare two GLB files from the same cameras, whoever made them, and find what is behind a pixel.

Experimental: names and results may change between releases.

    python -m greenware.measure.studio new.glb --reference old.glb --out out/study

Greenware's own renderer draws both files under one light, so only the files differ. It draws them still: a rig stands
as its file leaves it, and no clip or shape key plays.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import rmtree
from typing import Any

import numpy as np

from greenware.bundle.read import parse_glb
from greenware.bundle.still import Placed, read_still
from greenware.errors import Fault, inside

__all__ = ["pick", "study"]

SIDES = ("front", "front_right", "front_left", "back_right")
MANIFEST = "captures.json"


def study(asset, out, *, reference=None, views=None, held_back=None, hide=(), turn: float = 0, size: int = 512,
          device: str = "auto"):
    """Draw `asset` and `reference` from the same cameras and review what changed. Returns qa_run's answer.

    Without a `reference` the asset is compared with itself in plain clay, which tells its shape from its paint.

    `views` are as picture takes them, up to nine. `at` can name a node of either file, and `fit` frames it as it is in
    both. The front, two front corners and one back corner are drawn unless given. `held_back` are more views, which the
    review counts apart: look at those once, when the work is done. `hide` names materials to leave out of both files.

    The sun stands to the front left. `turn` turns both files under it by that many degrees, and the cameras with them:
    180 lights their backs.

    `out` is a new folder. Its `capture` folder holds the pictures, the owner maps and the manifest, and its `review`
    folder what qa_run writes.
    """
    from greenware.ops.qa_run import qa_run
    from greenware.view.asks import Places, _number, resolve
    from greenware.view.camera import in_gltf
    from greenware.view.pictures import draw_views
    from greenware.view.scene import clay_view

    out, turn = Path(out), _number(turn, "study", "turn")
    if out.exists():
        raise Fault(f"{out.name} exists", "Give a new folder, so no earlier study is replaced.")
    files = {"after": _open(asset), "before": _open(asset if reference is None else reference)}
    names = {side: _materials(raw, path) for side, (path, raw) in files.items()}
    if missing := [name for name in hide if not any(name in known for known in names.values())]:
        raise Fault(f"no material is named {missing[0]!r}", f"There are: {', '.join(sorted(set().union(*names.values())))}.")
    hidden = {side: [name for name in hide if name in names[side]] for side in files}
    sides = {side: _still(*files[side], hidden[side]) for side in files}
    if reference is None:
        sides["before"] = (clay_view(sides["after"][0]), *sides["after"][1:])
    groups = _boxes(*(side[:2] for side in sides.values()))
    bounds = [side[0].bounds() for side in sides.values()]
    whole = np.min([low for low, _ in bounds], axis=0), np.max([high for _, high in bounds], axis=0)
    places = Places(groups=groups, bounds=whole)
    asks = views if views is not None else [{"at": "asset:all", "fit": True, "from": side} for side in SIDES]
    cameras = [("train", view) for view in resolve(asks, places, [size, size])]
    if held_back:
        cameras += [("holdout", view) for view in resolve(held_back, places, [size, size], source="held_back")]

    # Kept in the files' own frame, which is where pick looks. The renderer gets both files and cameras turned.
    wanted = [{**{key: view[key] for key in ("fov_deg", "ortho_height", "size") if key in view}, **in_gltf(view)}
              for _, view in cameras]
    turned = {side: _turned(read[0], turn) for side, read in sides.items()}
    corners = np.concatenate([p.positions for bundle in turned.values() for p in bundle.levels[0][1]])
    look = {"box": [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()], "ground": False, "modern": True,
            "clay": True, "owners": True}
    asked = [{**view, **{key: (_turn(turn) @ view[key]).tolist() for key in ("eye", "target", "up")}, **look}
             for view in wanted]
    drawn = {side: draw_views(bundle, views=asked, device=device)["views"] for side, bundle in turned.items()}
    for (_, view), *entries in zip(cameras, *drawn.values(), strict=True):
        for side, entry in zip(drawn, entries):
            if not any(entry["owners"]):
                raise Fault(f"the view {view['label']!r} shows nothing of the file {side}",
                            "Aim it at something both files have.")
    try:  # a study that cannot be finished leaves no folder behind
        capture = out / "capture"
        rows = [_save(capture, i, split, view, {side: drawn[side][i] for side in drawn})
                for i, (split, view) in enumerate(cameras)]
        manifest = {
            "schema": "greenware.capture/1", "asset": Path(asset).stem,
            "scene": "clay and materials" if reference is None else "reference and candidate",
            "labels": {str(i): " / ".join(filter(None, (p.name, p.material_name)))
                       for i, p in enumerate(sides["after"][1], start=1)},
            "metadata": {"turn": turn, "cameras": wanted,
                         **{side: {"sha256": sha256(files[side][1]).hexdigest(), "hide": hidden[side], "left_out": notes}
                            for side, (_, _, notes) in sides.items()}},
            "views": rows}
        path = capture / MANIFEST
        path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
        return qa_run(str(path), str(out / "review"))
    except BaseException:
        rmtree(out, ignore_errors=True)
        raise


def _open(path) -> tuple[Path, bytes]:
    path = Path(path)
    if not path.is_file():
        raise Fault(f"there is no file {path.name}", "Give the path of a .glb file.")
    return path, path.read_bytes()


def _materials(raw: bytes, path: Path) -> set[str]:
    with inside(path.name):
        return {material.get("name", "") for material in parse_glb(raw)[0].get("materials", [])} - {""}


def _still(path: Path, raw: bytes, hide) -> tuple[Any, list[Placed], list[str]]:
    with inside(path.name):
        return read_still(raw, hide=hide)


def _turn(degrees: float) -> np.ndarray:
    """A turn about the GLB's upright axis, anticlockwise from above."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _turned(bundle, degrees: float):
    if not degrees:
        return bundle
    way, (doc, primitives) = _turn(degrees).T, bundle.levels[0]
    moved = [replace(p, positions=p.positions @ way, normals=p.normals @ way,
                     tangents=None if p.tangents is None else np.column_stack([p.tangents[:, :3] @ way, p.tangents[:, 3:]]))
             for p in primitives]
    return replace(bundle, levels=[(doc, moved)])


def _boxes(*sides) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The box around each named node, over every file that has it, in the program's axes."""
    from greenware.bundle.frame import from_gltf

    found: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for bundle, placed in sides:
        for made, primitive in zip(placed, bundle.levels[0][1], strict=True):
            points = from_gltf(primitive.positions)
            low, high = found.get(made.name, (points[0], points[0]))
            found[made.name] = np.minimum(low, points.min(axis=0)), np.maximum(high, points.max(axis=0))
    return found


def _save(folder: Path, number: int, split: str, view: dict, drawn: dict[str, dict]) -> dict:
    """Write one view's pictures, and return its row of the manifest."""
    from PIL import Image

    width, height = view["size"]
    name = f"{number + 1:02}"
    for side, entry in drawn.items():
        (folder / side).mkdir(parents=True, exist_ok=True)
        owners = np.frombuffer(entry["owners"], "<u2").reshape(height, width)
        Image.frombytes("RGB", (width, height), entry["rgb"]).save(folder / side / f"{name}.png")
        Image.fromarray(owners).save(folder / side / f"{name}-owners.png")
        Image.fromarray(np.uint8(owners > 0) * 255).save(folder / side / f"{name}-mask.png")
    return {"name": f"{name} {view['label']}"[:64], "camera": f"camera {name}", "split": split,
            "before": f"before/{name}.png", "after": f"after/{name}.png",
            "masks": [f"{side}/{name}-mask.png" for side in ("before", "after")], "ids": f"after/{name}-owners.png"}


def pick(glb, folder, view, pixels) -> list[dict[str, Any]]:
    """What a study's picture shows at each [column, row]: the node, material and triangle of `glb` behind that pixel.

    `folder` is the study's, `glb` either of its two files and `view` the number of the view, from 1. The answers use
    the file's own numbers. `triangle` counts within its primitive, `corners` are the shares of the triangle's three
    corners in the file's order, `gltf_m` is the place in the scene and `uv0` the place on the first UV set. A pixel of
    the background has only its `pixel`. So has a pixel on an edge if no triangle covers its middle.
    """
    from PIL import Image

    capture = Path(folder) / "capture"
    if not (capture / MANIFEST).is_file():
        raise Fault(f"{Path(folder).name} holds no study", "Give the folder that study wrote.")
    manifest = json.loads((capture / MANIFEST).read_text(encoding="utf-8"))
    about = manifest["metadata"]
    path, raw = _open(glb)
    side = next((s for s in ("after", "before") if about[s]["sha256"] == sha256(raw).hexdigest()), None)
    if side is None:
        raise Fault(f"{path.name} is not a file of this study, or has changed since", "Run the study again.")
    bundle, placed, _ = _still(path, raw, about[side]["hide"])
    if isinstance(view, bool) or not isinstance(view, int) or not 1 <= view <= len(manifest["views"]):
        raise Fault(f"the study has no view {view!r}", f"Give a number from 1 to {len(manifest['views'])}.")
    with Image.open(capture / side / f"{view:02}-owners.png") as image:
        owners = np.asarray(image)
    pixels = np.asarray(pixels)
    if (pixels.dtype.kind not in "iu" or pixels.ndim != 2 or pixels.shape[1] != 2 or (pixels < 0).any()
            or (pixels >= owners.shape[::-1]).any()):
        raise Fault("pixels must be whole [column, row] pairs inside the picture",
                    f"It is {owners.shape[1]} by {owners.shape[0]}, counted from 0 at the top left.")
    camera = about["cameras"][view - 1]
    found: list[dict[str, Any]] = [{"pixel": [int(x), int(y)]} for x, y in pixels]
    seen = owners[pixels[:, 1], pixels[:, 0]]
    for owner in np.unique(seen[seen > 0]):
        rows = np.flatnonzero(seen == owner)
        made, primitive = placed[owner - 1], bundle.levels[0][1][owner - 1]
        two_sided = bundle.levels[0][0]["materials"][owner - 1].get("doubleSided", False)
        for row, hit in zip(rows, _behind(primitive, made, two_sided, camera, pixels[rows] + .5)):
            if hit:
                found[row] |= {"node": made.node, "name": made.name, "mesh": made.mesh, "primitive": made.primitive,
                               "material": made.material, "material_name": made.material_name, **hit}
    return found


def _behind(primitive, made: Placed, two_sided: bool, camera: dict, points) -> list[dict[str, Any] | None]:
    from greenware.measure.picking import pick_surface
    from greenware.view.camera import axes

    eye = np.asarray(camera["eye"], dtype=float)
    right, up, back = axes(eye, np.asarray(camera["target"], dtype=float), np.asarray(camera["up"], dtype=float))
    away = primitive.positions - eye
    depth, flat = away @ -back, "ortho_height" in camera
    width, height = camera["size"]
    corners = primitive.positions[primitive.indices]
    keep = (depth[primitive.indices] > 0).all(axis=1)
    if not two_sided:  # the picture leaves out the backs of one-sided triangles
        across = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        keep &= (across * (back if flat else eye - corners[:, 0])).sum(axis=1) > 0
    rows = np.flatnonzero(keep)
    if not len(rows):
        return [None] * len(points)
    used, faces = np.unique(primitive.indices[rows], return_inverse=True)
    away, depth = away[used], depth[used]
    scale = height / camera["ortho_height"] if flat else height / (2 * np.tan(np.radians(camera["fov_deg"] / 2)) * depth)
    picture = np.column_stack([width / 2 + away @ right * scale, height / 2 - away @ up * scale, depth])
    hits = pick_surface(picture, faces.reshape(-1, 3), points, perspective=not flat)
    places, uv = hits.interpolate(primitive.positions[used]), hits.interpolate(primitive.uv0[used])
    return [{"triangle": int(rows[hits.triangle[i]]),
             "corners": [float(w) for w in (hits.weights[i][::-1] if made.mirrored else hits.weights[i])],
             "gltf_m": places[i].tolist(), "uv0": uv[i].tolist() if made.has_uv0 else None} if hits.covered[i] else None
            for i in range(len(points))]


def main(argv=None) -> None:
    import argparse
    import sys

    from greenware.errors import GreenwareError

    ap = argparse.ArgumentParser(prog="python -m greenware.measure.studio",
                                 description="Experimental: compare two GLB files from the same cameras.")
    ap.add_argument("asset", help="the GLB to look at")
    ap.add_argument("--reference", help="the GLB to compare it with. Without one, its own shape in clay")
    ap.add_argument("--out", required=True, help="a new folder")
    ap.add_argument("--hide", nargs="+", default=(), metavar="MATERIAL", help="materials to leave out of both files")
    ap.add_argument("--turn", type=float, default=0, metavar="DEGREES", help="turn both files under the sun")
    ap.add_argument("--size", type=int, default=512, help="pixels on each side, 512 unless given")
    given = ap.parse_args(argv)
    try:
        print(study(given.asset, given.out, reference=given.reference, hide=given.hide, turn=given.turn,
                    size=given.size).text())
    except (Fault, GreenwareError) as fault:
        print(f"{fault}\nnext: {fault.next}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
