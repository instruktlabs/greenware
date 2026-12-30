"""Resolve studio differences against the original GLB triangle order."""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

from greenware.bundle.standalone import read_static
from greenware.measure.picking import pick_surface
from greenware.view.camera import axes, in_gltf


def _coordinates(points, size):
    if not isinstance(points, list) or not 1 <= len(points) <= 24:
        raise ValueError("Choose 1 to 24 studio pixel locations")
    if any(not isinstance(p, list) or len(p) != 2 or
           any(type(c) is not int or not 0 <= c < n for c, n in zip(p, size)) for p in points):
        raise ValueError("Choose integer [column, row] pixels inside the camera frame")
    return points


def validate_picks(studio, views):
    picks, peaks = studio.get("picks", {}), studio.get("peaks", 0)
    if type(peaks) is not int or not 0 <= peaks <= 8:
        raise ValueError("Choose a studio peak count from 0 to 8")
    sizes = {name: view["size"] for name, _, _, view in views}
    if not isinstance(picks, dict) or set(picks) - set(sizes):
        raise ValueError("Studio picks must map active view names to [column, row] lists")
    for name, points in picks.items():
        if len(_coordinates(points, sizes[name])) + peaks > 24:
            raise ValueError("Choose at most 24 manual plus automatic picks per view")


def _resolve(primitive, source, two_sided, camera, near, far, pixels):
    # The studio turns camera and asset together. In the original glTF frame
    # the author camera converted to Y up has exactly the same projection.
    frame = in_gltf(camera)
    eye = np.asarray(frame["eye"])
    right, up, back = axes(**frame)
    vertices = primitive.positions
    xyz = vertices-eye
    depth = xyz @ -back
    if np.min(depth) <= 0:
        return [dict(status="eye plane crosses primitive") for _ in pixels]
    perspective = camera.get("ortho_height") is None
    width, height = camera["size"]
    scale = (height*.5/np.tan(np.radians(camera["fov_deg"]*.5))/depth if perspective
             else height/camera["ortho_height"])
    projected = np.column_stack([width*.5+(xyz@right)*scale, height*.5-(xyz@up)*scale, depth])
    queries = np.asarray(pixels)+.5
    indices = primitive.indices
    # Only build the spatial tree for faces in the requested footprint.
    # Work in bounded chunks even when a single primitive has a million faces.
    possible = []
    for start in range(0, len(indices), 32768):
        faces = indices[start:start+32768]
        tri = projected[faces, :2]
        low, high = tri.min(axis=1)-1.e-8, tri.max(axis=1)+1.e-8
        keep = np.zeros(len(faces), bool)
        for x, y in queries:
            keep |= (low[:, 0] <= x) & (high[:, 0] >= x) & (low[:, 1] <= y) & (high[:, 1] >= y)
        ids = np.flatnonzero(keep)
        if not len(ids):
            continue
        a, b, c = (vertices[faces[ids, i]] for i in range(3))
        if not two_sided:
            towards = eye-a if perspective else back
            ids = ids[np.sum(np.cross(b-a, c-a)*towards, axis=1) > 0]
        valid = (np.diff(np.sort(faces[ids], axis=1), axis=1) != 0).all(axis=1)
        possible.append(start+ids[valid])
    subset = np.concatenate(possible) if possible else []
    results = [dict(status="unresolved raster edge") for _ in pixels]
    if not len(subset):
        return results
    if len(subset) > 65536:
        return [dict(status="too many overlapping triangles") for _ in pixels]
    hit = pick_surface(projected, indices[subset], queries, perspective=perspective)
    positions = hit.interpolate(vertices)
    uv = hit.interpolate(primitive.uv0) if source["uv0"] else None
    for i in np.flatnonzero(hit.covered):
        if not near <= hit.depth[i] <= far:
            results[i] = dict(status="outside camera clip range")
            continue
        bary = hit.weights[i]
        if source["reversed_winding"]:
            bary = bary[::-1]
        results[i] = dict(status="candidate", triangle=int(subset[hit.triangle[i]]),
                          barycentric=bary.tolist(), depth_m=float(hit.depth[i]),
                          gltf_m=positions[i].tolist(), uv0=None if uv is None else uv[i].tolist())
    return results


def _sample(bundle, info, metadata, owners, points):
    camera = metadata["author_camera"]
    near, far = (metadata["renderer"][k] for k in ("near", "far"))
    doc, prims = bundle.levels[0]
    results = [dict(owner=int(owners[y, x]), status="background") for x, y in points]
    for value in sorted({v["owner"] for v in results} - {0}):
        if not 1 <= value <= len(prims):
            raise ValueError("Unknown primitive in studio owner map")
        source = info["owners"][str(value)]
        ids = [i for i, row in enumerate(results) if row["owner"] == value]
        hits = _resolve(prims[value-1], source, doc["materials"][value-1].get("doubleSided", False),
                        camera, near, far, [points[i] for i in ids])
        for i, hit in zip(ids, hits, strict=True):
            results[i] = dict(hit, owner=value, label=info["labels"][str(value)],
                              **{k: source[k] for k in ("node", "mesh", "primitive", "material", "material_name")})
    return results


def camera_receipt(meta):
    """Catch stale camera edits in a trusted capture."""
    renderer = meta["renderer"]
    calibration = [meta["author_camera"], meta["turn_deg"], renderer["near"], renderer["far"]]
    return sha256(json.dumps(calibration, sort_keys=True, allow_nan=False).encode("utf8")).hexdigest()


def _ids(root, side, name, meta):
    path = (root/side/(name+"-ids.png")).resolve()
    if not path.is_relative_to(root.resolve()) or path.stat().st_size > 16*1024*1024:
        raise ValueError("Expected a local studio ID image")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != meta.get("ids_sha256", {}).get(side):
        raise ValueError("Missing or changed studio ID receipt. Recapture the asset")
    with Image.open(BytesIO(raw), formats=("PNG",)) as image:
        if (list(image.size) != meta["author_camera"]["size"] or max(image.size) > 2048
                or image.mode not in ("I;16", "I", "L")):
            raise ValueError("Studio camera and owner map mismatch")
        return np.array(image)


def paired_picks(root, name, metadata, studio, before, after):
    points = list(studio.get("picks", {}).get(name, []))
    manual = len(points)
    peaks = studio.get("peaks", 0)
    if not manual and not peaks:
        return []
    maps = [_ids(root, side, name, metadata) for side in ("before", "after")]
    images = []
    for side in ("before", "after"):
        with Image.open(root/side/(name+".png")) as image:
            images.append(np.array(image, dtype=np.int16))
    delta = np.max(np.abs(images[1]-images[0]), axis=-1)
    score = delta.copy()
    score[(maps[0] == 0) & (maps[1] == 0)] = 0
    radius = max(4, min(score.shape)//24)

    def suppress(x, y):
        score[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1] = 0

    for x, y in points:
        suppress(x, y)
    for _ in range(peaks):
        y, x = map(int, np.unravel_index(np.argmax(score), score.shape))
        if not score[y, x]:
            break
        points.append([x, y])
        suppress(x, y)
    if not points:
        return []
    hits = [_sample(*item, metadata, ids, points) for item, ids in zip((before, after), maps)]
    return [dict(pixel=[x, y], choice="manual" if i < manual else "peak", delta=int(delta[y, x]),
                 before=hits[0][i], after=hits[1][i]) for i, (x, y) in enumerate(points)]


def pick_studio(asset, manifest, view, pixels, *, side="after"):
    """Reopen one original GLB and its studio receipt for additional pixel queries.

    Pass a trusted studio-generated capture/captures.json and an explicit GLB.
    No paths or executable code embedded in the document are followed. A GPU ID
    scopes the triangle search. It does not independently verify depth or UV.
    """
    path = Path(manifest)
    if (side not in ("before", "after") or not isinstance(view, str)
            or not re.fullmatch("[A-Za-z0-9_-]{1,64}", view)
            or path.stat().st_size > 4*1024*1024):
        raise ValueError("Choose a studio capture, camera name and before or after")
    data = json.loads(path.read_text(encoding="utf-8"))
    try:
        meta = data["metadata"]
        if data["schema"] != "greenware.capture/1" or meta["renderer"] != "look-1":
            raise ValueError("Expected a standalone studio capture")
        row, = [r for r in data["views"] if r["name"] == view]
        m = row["metadata"]
        camera = m["author_camera"]
        if m.get("camera_sha256") != camera_receipt(m):
            raise ValueError("Missing or changed studio camera receipt. Recapture the asset")
        vectors = np.asarray([camera[k] for k in ("eye", "target", "up")], dtype=float)
        fov, ortho = camera.get("fov_deg"), camera.get("ortho_height")
        if (vectors.shape != (3, 3) or not np.isfinite(vectors).all()
                or np.max(np.abs(vectors)) > 1.e7
                or np.linalg.norm(np.cross(vectors[0]-vectors[1], vectors[2])) < 1.e-12
                or (ortho is None and not 1 <= fov <= 175)
                or (ortho is not None and not 1.e-4 <= ortho <= 1.e7)):
            raise ValueError("Invalid studio camera")
        ids = _ids(path.parent, side, view, m)
        points = _coordinates(pixels, camera["size"])
        opts = meta["studio"]
        bundle, info = read_static(Path(asset), bind=opts.get("bind", meta["pose"] == "neutral bind"),
                                   omit=opts.get("omit_materials", []))
        if (info["sha256"] != meta[side]["sha256"] or info["owners"] != meta[side]["owners"]):
            raise ValueError("Studio GLB or owner order changed. Use the recorded source")
        return _sample(bundle, info, m, ids, points)
    except (KeyError, AttributeError, TypeError, IndexError, ZeroDivisionError) as exc:
        raise ValueError("Malformed studio receipt") from exc
