"""Inspect two static self-contained GLBs on a shared camera rig with Mitsuba."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from greenware import qa_run


def load_mesh(path):
    import trimesh

    with path.open("rb") as f:
        header = f.read(20)
        if header[:4] != b"glTF" or header[16:] != b"JSON":
            raise ValueError("Expected a binary glTF with embedded resources")
        doc = json.loads(f.read(int.from_bytes(header[12:16], "little")))
    if any("uri" in row for key in ("buffers", "images") for row in doc.get(key, [])):
        raise ValueError("Use self-contained GLBs")
    if doc.get("skins") or doc.get("animations"):
        raise ValueError("Freeze a static pose before geometry capture")
    scene = trimesh.load_scene(path, process=False)
    pieces = scene.dump()
    if not len(pieces) or not all(isinstance(p, trimesh.Trimesh) for p in pieces):
        raise ValueError("Expected a triangle scene")
    mesh = trimesh.util.concatenate(pieces)
    if len(mesh.faces) >= 2**24 or not np.isfinite(mesh.vertices).all():
        raise ValueError("Provide finite geometry under the 24-bit face limit")
    owner_start, statistics = 0, []
    atlas = {}
    for part in pieces:
        uv = getattr(part.visual, "uv", None)
        count = len(part.faces)
        start = owner_start
        owner_start += count
        piece = dict(first=start+1, last=start+count, name=str(part.metadata.get("name", "part")),
                     node=part.metadata.get("node"), material=getattr(getattr(part.visual, "material", None), "name", None),
                     zero_area=int(np.count_nonzero(part.area_faces <= 1.e-14)))
        if uv is not None:
            atlas[start+1] = (uv, part.faces)
            a, b, c = uv[part.faces].transpose(1, 0, 2)
            ab, ac = b-a, c-a
            area = .5*np.abs(ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0])
            valid = (part.area_faces > 1.e-14) & (area > 1.e-14)
            piece["uv_collapsed"] = int(np.count_nonzero(area <= 1.e-14))
            if valid.any():
                density = np.sqrt(area[valid]/part.area_faces[valid])
                piece["uv_per_m_p05_p50_p95"] = np.percentile(density, [5, 50, 95]).tolist()
        statistics.append(piece)
    return mesh, statistics, atlas


def render(mi, mesh, folder, name, eye, center, size, depth_scale, seed):
    # Construct one mesh in the exact order described by the companion triangle table.
    shape = mi.Mesh("inspection", np.asarray(mesh.faces, np.uint32), np.asarray(mesh.vertices, np.float32),
                    np.empty((0, 3), np.float32), np.empty((0, 2), np.float32), face_normals=True)
    scene = mi.load_dict({
        "type": "scene", "geometry": shape,
        "integrator": {"type": "aov", "aovs": "depth:depth,normal:geo_normal,id:prim_index",
                       "clay": {"type": "direct"}},
        "camera": {"type": "perspective", "fov": 42, "near_clip": .001,
                   "to_world": mi.ScalarTransform4f().look_at(origin=eye, target=center, up=[0, 1, 0]),
                   "film": {"type": "hdrfilm", "width": size, "height": size, "rfilter": {"type": "box"}}},
        "key": {"type": "directional", "direction": [-.5, -1., -.55],
                "irradiance": {"type": "rgb", "value": [4., 4., 4.]}},
    })
    # Exactly one ray per pixel. Filtering or averaging samples corrupts triangle IDs.
    aov = np.asarray(mi.render(scene, spp=1, seed=seed))
    depth = aov[:, :, 3]
    valid = depth > 0
    if not valid.any() or depth.max()/depth_scale > 65535:
        raise ValueError("Empty view or depth outside quantization range")
    ids = np.where(valid, aov[:, :, 7].astype(np.int32)+1, 0)
    if ids.max() > len(mesh.faces):
        raise ValueError("Unexpected triangle numbering")
    normal = np.clip(np.rint(127.5*(aov[:, :, 4:7]+1)), 0, 255).astype(np.uint8)
    pixels = np.rint(np.clip(aov[:, :, :3]+.045, 0, 1)**(1/2.2)*255).astype(np.uint8)
    pixels[~valid] = [27, 33, 40]
    layers = dict(color=pixels, mask=valid.astype(np.uint8)*255,
                  depth=np.rint(depth/depth_scale).astype(np.uint16), normals=normal,
                  ids=((ids[:, :, None] >> np.array([0, 8, 16])) & 255).astype(np.uint8))
    for key, layer in layers.items():
        Image.fromarray(layer).save(folder/f"{name}-{key}.png")


def capture(before, after, out, *, size=384, flip_ppd=None):
    import mitsuba as mi

    mi.set_variant("scalar_rgb")
    if not 64 <= size <= 2048:
        raise ValueError("Choose 64 to 2048 pixels")
    meshes, tables, atlases = zip(*(load_mesh(p) for p in (before, after)))
    low, high = np.array([m.bounds for m in meshes]).transpose(1, 0, 2)
    low, high = low.min(axis=0), high.max(axis=0)
    center = .5*(low+high)
    extent = float(np.linalg.norm(high-low))
    if not np.isfinite(extent) or extent < .001:
        raise ValueError("Geometry is too small or invalid")
    scale = extent*3/65535
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    views = []
    for i, direction in enumerate(([0., .16, 1.], [.8, .46, 1.])):
        eye = center + 1.6*extent*np.array(direction)/np.linalg.norm(direction)
        for j, mesh in enumerate(meshes):
            render(mi, mesh, out, f"{i}-{j}", eye, center, size, scale, 120+i)

        def pair(layer):
            return [f"{i}-{j}-{layer}.png" for j in range(2)]

        views.append(dict(name=f"camera-{i}", camera=f"camera-{i}", split="holdout" if i else "train",
                          light="directional with floor", pose="static", before=pair("color")[0], after=pair("color")[1],
                          depth=pair("depth"), depth_scale=scale, depth_threshold=scale*2,
                          normals=pair("normals"), masks=pair("mask"), ids=pair("ids")[1],
                          metadata=dict(eye=eye.tolist(), target=center.tolist(), seed=120+i)))
    data = dict(schema="greenware.capture/1", asset=after.stem, scene="static geometry", views=views,
                metadata=dict(renderer="Mitsuba "+mi.__version__, frame="glTF, metres, Y up", depth_unit="m",
                              tables=tables), flip_ppd=flip_ppd)
    manifest = out/"geometry.json"
    manifest.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
    review = qa_run(manifest, out/"inspection")
    report = json.loads(Path(review.report).read_text())
    # IDs are one-based in the pass. Return candidate geometry and its original
    # per-face UVs rather than inferring a texture coordinate from a screen crop.
    links = {}
    for name, item in report["views"].items():
        links[name] = []
        for owner in item["geometry"]["owners"]:
            idx = owner["id"]
            part = next(t for t in tables[1] if t["first"] <= idx <= t["last"])
            triangle = meshes[1].triangles[idx-1]
            entry = dict(**owner, node=part["node"], material=part["material"],
                         part_face=idx-part["first"], xyz_gltf=triangle.tolist())
            if part["first"] in atlases[1]:
                uv, faces = atlases[1][part["first"]]
                corners = uv[faces[entry["part_face"]]].copy()
                corners[:, 1] = 1-corners[:, 1]  # Trimesh internal UVs back to glTF
                entry["uv0_gltf"] = corners.tolist()
            links[name].append(entry)
    (out/"owners.json").write_text(json.dumps(links, indent=2, allow_nan=False), encoding="utf8")
    return review


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--size", type=int, default=384)
    parser.add_argument("--flip-ppd", type=float)
    print(capture(**vars(parser.parse_args())).text())
