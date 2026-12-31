"""Draw a bundle from cameras of the caller's own, at any width and height: the renderer's side of `picture`.

The caller resolves every view first and sends it here in the GLB's frame (Y up, front +Z). Each view is a dict:
`eye`, `target`, `up`, then `fov_deg` or `ortho_height`, and `size` as [width, height]. More keys are read when
present: `parts` (part numbers to draw alone; all parts without it), `ground` (False leaves the ground out), `hold`
(points the near and far planes must keep in, the thing the view aims at), `probe` (part numbers: the answer then
says in `covered` how many pixels those parts cover, hidden parts and parts outside the frame covering none), `box`
(two corners that the sun's shadows and the planes are fitted to in place of the asset's own, so that two assets can
be drawn alike) and `owners` (True, for a view of every part: the answer then holds in `owners` one little-endian
uint16 for each pixel, the number of the primitive it shows counted from 1, or 0 for none. A cut-out texture counts
as solid there).
Every view comes back with its own pixels and the device that drew it, and the caller composes the sheet. It also
says how it was drawn: `near` and `far`; `nearest`, the depth of the nearest surface in the frame when that is
nearer than the near plane would otherwise be; and for a perspective view `depth_step`, [depth, step], how far
apart two surfaces at the asset's far side must be for the depth buffer to tell them apart. A list of
one view is drawn exactly as that view is in a longer list.
"""
from __future__ import annotations

import os

import numpy as np


def draw_views(bundle, *, level=0, device="auto", views):
    """Draw each view in the isolated WebGPU worker, or in this process when GREENWARE_VIEW_IN_PROCESS=1."""
    if os.environ.get("GREENWARE_VIEW_IN_PROCESS") == "1":
        return _draw_views_in_process(bundle, level=level, device=device, views=views)
    from greenware.view.worker import draw_views_in_worker

    return draw_views_in_worker(bundle, level=level, device=device, views=views)


def _joined(meshes):
    """The triangles of these meshes as one list of vertices and one of triangles."""
    parts_v, parts_f, count = [], [], 0
    for mesh in meshes:
        parts_v.append(mesh.vertices[:, :3].astype(float))
        parts_f.append(np.asarray(mesh.indices, dtype=np.int64).reshape(-1, 3) + count)
        count += len(mesh.vertices)
    if not parts_v:
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(parts_v), np.concatenate(parts_f)


def _owners(gpu, meshes, view, lens, size) -> bytes:
    """Which primitive each pixel shows, with no blended edges."""
    from greenware.view.scene import batch

    eye, target = np.asarray(view["eye"], dtype=float), np.asarray(view["target"], dtype=float)
    solid = []
    for number, mesh in enumerate(meshes, start=1):
        points, faces = mesh.vertices[:, :3], mesh.indices.reshape(-1, 3)
        if not mesh.vertices[0, 15]:  # one-sided: the picture leaves its backs out, and this pass draws both sides
            a, b, c = points[faces].astype(float).transpose(1, 0, 2)
            toward = eye - (a if view.get("ortho_height") is None else target)
            faces = faces[(np.cross(b - a, c - a) * toward).sum(axis=1) > 0]
        if len(faces):
            solid.append(gpu.upload(batch(points, mesh.vertices[:, 3:6], faces,
                                          colour=(number % 256 / 255, number // 256 / 255, 0, 1))))
    return (gpu.ids(solid, lens, size) + 1).astype("<u2").tobytes()


def _draw_views_in_process(bundle, *, level=0, device="auto", views, cell=None):
    from greenware.errors import GreenwareError
    from greenware.view.camera import axes, box_corners, clip_matrix, depth_step, nearest_depth, planes
    from greenware.view.device import SUN, camera, drawing
    from greenware.view.scene import CLAY_BACKGROUND, bounds, floor_mesh, level_mesh, wind_roots

    if type(level) is not int or not 0 <= level < len(bundle.levels):
        raise GreenwareError("BAD_ARGUMENT", f"the bundle has no level {level!r}",
                             f"give a level from 0 to {len(bundle.levels) - 1}")
    with drawing(device) as gpu:
        roots = wind_roots(bundle)
        whole = level_mesh(bundle, 0, None, roots)

        def fitted(low, high):
            """The box, its middle and size, and the sun's shadow camera for it."""
            centre = (high + low) * 0.5
            radius = max(float(np.linalg.norm(high - low) * 0.57), 0.0001)
            return low, high, centre, radius, camera(centre, SUN, radius * 4.0, radius * 1.5)[0]

        # The sun's shadow camera is fitted to the whole asset at level 0, whatever the view looks at: a close view
        # of one part keeps the shadows the other parts cast into it.
        asset = fitted(*bounds(whole))
        ground = float(bundle.bounds()[0][2]) - asset[3] * 0.0002
        uploaded = {}

        def batches(parts):
            key = None if parts is None else tuple(parts)
            if key not in uploaded:
                meshes = whole if level == 0 and key is None else level_mesh(bundle, level, parts, roots)
                uploaded[key] = [gpu.upload(mesh) for mesh in meshes]
            return uploaded[key]

        surfaces = {}

        def triangles(parts):
            """Every triangle a view of these parts draws, as (vertices, triangles), for the near plane."""
            key = None if parts is None else tuple(parts)
            if key not in surfaces:
                meshes = whole if level == 0 and key is None else level_mesh(bundle, level, parts, roots)
                surfaces[key] = _joined(meshes)
            return surfaces[key]

        drawn = []
        for number, view in enumerate(views, start=1):
            if cell is not None:
                cell(number)
            eye = np.asarray(view["eye"], dtype=float)
            low, high, centre, radius, light = fitted(*np.asarray(view["box"], dtype=float)) if "box" in view else asset
            scene, corners = list(batches(view.get("parts"))), box_corners(low, high)
            surfaces_drawn = [triangles(view.get("parts"))]
            floors = []
            if view.get("ground", True):
                # The ground reaches past the eye, so a far view does not show its edge.
                reach = max(radius, float(np.linalg.norm(eye - centre)))
                floor = floor_mesh(centre, reach, ground, clay=view.get("clay", False))
                floors.append(gpu.upload(floor))
                corners = np.concatenate([corners, floor.vertices[:, :3].astype(float)])
                surfaces_drawn.append(_joined([floor]))
            near, far = planes(view, corners, view.get("hold"))
            # The nearest surface in the frame, when it is nearer than that: near comes in so it is drawn.
            found = [d for d in (nearest_depth(view, v, f, near) for v, f in surfaces_drawn) if d is not None]
            nearest = min(found) if found else None
            near, far = planes(view, corners, view.get("hold"), nearest)
            width, height = (int(n) for n in view["size"])
            lens = clip_matrix(view, near, far)
            options = {"casters": scene} if view.get("modern") else {}
            if view.get("clay"):
                options["clear"] = CLAY_BACKGROUND
            picture = gpu.view(scene + floors, lens, eye, light, (width, height), **options)
            if view.get("clay"):
                picture = picture.convert("RGB")  # a custom clear colour includes an alpha channel
            entry = {"size": [width, height], "rgb": picture.tobytes(), "device": dict(gpu.info), "near": near,
                     "far": far, "nearest": nearest}
            if view.get("owners"):
                entry["owners"] = _owners(gpu, level_mesh(bundle, level, None, roots), view, lens, (width, height))
            if view.get("ortho_height") is None:
                # How finely the depth buffer tells surfaces apart at the far side of the asset.
                deepest = min(far, max(float(-(np.asarray(c) - eye) @ axes(eye, view["target"], view["up"])[2])
                                       for c in box_corners(low, high)))
                if deepest > near:
                    entry["depth_step"] = [deepest, depth_step(near, far, deepest)]
            if view.get("probe") is not None:
                # The same view with and without the probed parts, both without shadows: the pixels that differ are
                # the ones those parts cover. A part hidden behind others, or outside the frame, covers none.
                probed = set(view["probe"])
                chosen = view.get("parts")
                others = [i for i in (range(len(bundle.sidecar["parts"])) if chosen is None else chosen)
                          if i not in probed]
                with_them = gpu.view(scene + floors, lens, eye, light, (width, height), shadows=False)
                without = gpu.view(list(batches(others)) + floors, lens, eye, light, (width, height), shadows=False)
                differ = np.asarray(with_them, dtype=np.int16) != np.asarray(without, dtype=np.int16)
                entry["covered"] = int(np.count_nonzero(differ.any(axis=2)))
            drawn.append(entry)
    return {"views": drawn}
