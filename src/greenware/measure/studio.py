"""Static GLB studies with fixed cameras and Greenware's isolated look-1 renderer."""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
from PIL import Image

from greenware.bundle.standalone import read_static
from greenware.view.camera import box_corners, direction, fit_distance, fit_height, in_gltf
from greenware.view.pictures import draw_views
from greenware.view.scene import clay_view

# The same vertical size fits the union of the pair. No per-asset recentering.
_PRESETS = {
    "product": (("front", "front_right", "front_left"), "back_right", (512, 512), 38),
    "architecture": (("front", "front_left", "top"), "back_left", (640, 480), None),
    "portrait": (("front", "front_left", "front_right"), "right", (448, 576), 24),
}


def _preset(scene, bounds, holdout, focus=None, height_m=None):
    if scene not in _PRESETS:
        raise ValueError("Choose product, architecture or portrait for a static studio scene")
    names, reserved, size, fov = _PRESETS[scene]
    low, high = bounds
    center = (low + high) * .5 if focus is None else np.asarray(focus)
    corners = box_corners(low, high)
    views = []
    for i, name in enumerate(names + ((reserved,) if holdout else ())):
        toward = direction(name)
        up = [0, 1, 0] if name == "top" else [0, 0, 1]
        shape = size[0] / size[1]
        if fov is not None:
            distance = fit_distance(corners, center, toward, up, fov, shape)
            height = None
        else:
            distance = np.linalg.norm(high - low) * 2
            height = fit_height(corners, center, toward, up, shape)
        if height_m is not None:
            if fov is not None:
                distance = height_m / (2 * np.tan(np.radians(fov / 2)))
            else:
                height = height_m
        if distance < .0001 or (height is not None and height < .0001):
            raise ValueError("Degenerate camera framing")
        view = dict(eye=(center + toward * distance).tolist(), target=center.tolist(), up=up,
                    fov_deg=fov, ortho_height=height, size=list(size))
        views.append((name, "holdout" if name == reserved else "train", (0, 0, 90, -90)[i], view))
    return views


def _replay(path):
    from greenware.ops.picture import CAMERAS, _checked_view

    if not path.is_file() or path.stat().st_size > 256*1024:
        raise ValueError("Expected a local cameras file up to 256 KiB")
    raw = path.read_bytes()
    saved = json.loads(raw.decode("utf-8-sig"))
    if (not isinstance(saved, dict) or saved.get("greenware") != CAMERAS
            or not isinstance(saved.get("views"), list) or not 1 <= len(saved["views"]) <= 8):
        raise ValueError("Supply 1 to 8 resolved views from picture")
    views = []
    for i, item in enumerate(saved["views"]):
        _checked_view(item, f"camera {i}")
        if max(item["size"]) > 2048:
            raise ValueError("Use saved cameras up to 2048 pixels per side")
        view = {k: item[k] for k in ("eye", "target", "up", "fov_deg", "ortho_height", "size") if k in item}
        eye, target, up = np.asarray([item[k] for k in ("eye", "target", "up")], dtype=float)
        if (np.abs([eye, target, up]).max() > 1.e6 or np.linalg.norm(eye-target) < .0001
                or np.linalg.norm(np.cross(eye-target, up)) < 1.e-9
                or not 1 <= item.get("fov_deg", 45) <= 175 or not .0001 <= item.get("ortho_height", 1) <= 1.e6):
            raise ValueError("Degenerate camera frame or lens")
        views.append((f"saved-{i+1}", "train", 0, view))
    return views, sha256(raw).hexdigest()


def _turn(bundle, matrix):
    if np.array_equal(matrix, np.eye(3)):
        return bundle
    doc, prims = bundle.levels[0]
    copies = []
    for p in prims:
        tangent = None
        if p.tangents is not None:
            tangent = p.tangents.copy()
            tangent[:, :3] = tangent[:, :3] @ matrix.T
        copies.append(replace(p, positions=p.positions @ matrix.T, normals=p.normals @ matrix.T, tangents=tangent))
    return replace(bundle, levels=[(doc, copies)])


def _render(bundle, bounds, views, folder):
    folder.mkdir()
    rendered = {}
    for angle in dict.fromkeys(v[2] for v in views):
        # Rotate camera, asset and bounds together around glTF +Y. The sky and sun stay put.
        c, s = round(np.cos(np.radians(angle))), round(np.sin(np.radians(angle)))
        matrix = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)
        corners = box_corners(*bounds) @ matrix.T
        box = [corners.min(axis=0).tolist(), corners.max(axis=0).tolist()]
        cameras, names = [], []
        for name, _, turn, view in views:
            if turn != angle:
                continue
            camera = {k: (matrix @ a).tolist() for k, a in in_gltf(view).items()}
            cameras.append(dict(view, **camera, capture_bounds=box, ground=False, modern=True,
                                primitive_ids=True, clay=True))  # identical studio clear colour on both passes
            names.append(name)
        frames = draw_views(_turn(bundle, matrix), views=cameras)["views"]
        for name, entry, camera in zip(names, frames, cameras, strict=True):
            size = tuple(entry["size"])
            image = Image.frombytes("RGB", size, entry["rgb"])
            owners = np.frombuffer(entry["owners"], "<u2").reshape(size[::-1])
            if not owners.any():
                raise ValueError(f"No visible triangles at {name}. Check normals, camera, scale and scene preset")
            image.save(folder / f"{name}.png")
            Image.fromarray(owners).save(folder / f"{name}-ids.png")
            Image.fromarray(np.uint8(owners > 0) * 255).save(folder / f"{name}-mask.png")
            rendered[name] = dict(camera=camera, near=entry["near"], far=entry["far"],
                                  device=entry["device"], visible=int(np.count_nonzero(owners)))
    return rendered


def capture_static(asset, root, *, reference=None, scene=None, cameras=None, holdout=False, studio=None):
    """Write a portable paired capture set under a new private staging folder."""
    if cameras and (scene or holdout):
        raise ValueError("Choose a studio preset or fixed picture cameras")
    studio = studio or {}
    if not isinstance(studio, dict) or set(studio) - {"focus", "height", "omit_materials", "bind", "picks", "peaks"}:
        raise ValueError("Studio options are focus, height, omit_materials, bind, picks and peaks")
    focus = studio.get("focus")
    height = studio.get("height")
    bind = studio.get("bind", scene == "portrait")
    omit = studio.get("omit_materials", [])
    if ((focus is not None and (not isinstance(focus, str) or not focus.strip() or len(focus) > 128))
            or type(bind) is not bool or not isinstance(omit, list) or len(omit) > 32
            or any(not isinstance(v, str) or not v.strip() or len(v) > 128 for v in omit)):
        raise ValueError("Choose a unique focus node, a boolean bind mode and up to 32 omitted material names")
    if (focus is not None) != (height is not None) or (
            height is not None and (type(height) not in (int, float) or not .001 <= height <= 10000 or cameras)):
        raise ValueError("Choose focus and a height in metres together with a preset")
    after, info = read_static(asset, bind=bind, omit=omit, focus=focus)
    if reference is None:
        before, prior = clay_view(after), info
        pairing = "clay versus authored materials"
    else:
        before, prior = read_static(reference, bind=bind, omit=omit, focus=focus)
        if bool(info["skins"]) != bool(prior["skins"]):
            raise ValueError("Avoid mixing rigged and unrigged files in a neutral bind study")
        pairing = "reference versus candidate"
    low = np.minimum(prior["bounds"][0], info["bounds"][0])
    high = np.maximum(prior["bounds"][1], info["bounds"][1])
    if np.linalg.norm(high - low) < .0001:
        raise ValueError("Mesh too small for studio review")
    # Camera tools use Greenware Z up. The renderer expects the same box in glTF Y up.
    bounds = np.array([low, high])
    corners = box_corners(*bounds)[:, [0, 2, 1]] * [1, 1, -1]
    envelope = np.array([corners.min(axis=0), corners.max(axis=0)])
    if cameras:
        views, camera_hash = _replay(cameras)
        scene = "saved cameras"
    else:
        scene = scene or "product"
        views, camera_hash = _preset(scene, bounds, holdout, prior["target"], height), None
    from greenware.measure.studio_hits import camera_receipt, paired_picks, validate_picks
    validate_picks(studio, views)
    pose = "neutral bind" if info["skins"] else "static"
    root.mkdir()
    first = _render(before, envelope, views, root / "before")
    second = _render(after, envelope, views, root / "after")
    rows = []
    for name, split, angle, view in views:
        a, b = first[name], second[name]
        for key in ("camera", "near", "far"):
            if a[key] != b[key]:
                raise ValueError(f"Unmatched {key} on {name}")
        if any(a["device"].get(k) != b["device"].get(k) for k in ("backend", "name")):
            raise ValueError("Device changed during paired capture")
        fingerprints = {side: sha256((root/side/f"{name}-ids.png").read_bytes()).hexdigest()
                        for side in ("before", "after")}
        meta = dict(author_camera=view, turn_deg=angle, renderer=b, visible_before=a["visible"],
                    ids_sha256=fingerprints)
        meta["camera_sha256"] = camera_receipt(meta)
        samples = paired_picks(root, name, meta, studio, (before, prior), (after, info))
        if samples:
            meta["surface_hits"] = samples
        rows.append(dict(name=name, split=split, camera=name, pose=pose, light=f"studio-turn-{angle}",
                         before=f"before/{name}.png", after=f"after/{name}.png",
                         masks=[f"{side}/{name}-mask.png" for side in ("before", "after")],
                         ids=f"after/{name}-ids.png",
                         metadata=meta))
    metadata = dict(renderer="look-1", comparison=pairing, before=prior, after=info,
                    camera_file_sha256=camera_hash, studio=studio, pose=pose, playback=False)
    data = dict(schema="greenware.capture/1", scene=scene+" / "+pose+" / "+pairing, asset=asset.stem,
                labels=info["labels"], views=rows, metadata=metadata)
    path = root / "captures.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return path
