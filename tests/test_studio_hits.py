"""Opaque studio surface candidates and camera checks without a GPU."""
from types import SimpleNamespace

import numpy as np
import pytest

from greenware.measure.capture import _surface_table
from greenware.measure.studio_hits import _resolve, validate_picks
from greenware.view.camera import in_gltf, project


@pytest.mark.parametrize("ortho", [False, True])
@pytest.mark.parametrize("mirrored", [False, True])
def test_pixel_to_source_triangle(ortho, mirrored):
    # Far sheet shares a placed primitive with the near triangular label.
    xy = np.array([[-1., -1.], [1., -1.], [0., 1.]])
    v = np.vstack([np.column_stack((xy, [-1., -1., -1.])), np.column_stack((xy, [0., .3, .1]))])
    f = np.arange(6).reshape(-1, 3)
    if mirrored:
        v[:, 0] *= -1
        f = f[:, ::-1]
    m = SimpleNamespace(positions=v, indices=f, uv0=np.vstack([xy, xy]))
    cam = dict(eye=[0., -3., 0.], target=[0., 0., 0.], up=[0., 0., 1.], size=[320, 240],
               ortho_height=4. if ortho else None, fov_deg=None if ortho else 45.)
    out, miss = _resolve(m, {"reversed_winding": mirrored, "uv0": True}, False, cam,
                         .05, 7., [[166, 125], [0, 0]])
    assert out["status"] == "candidate" and out["triangle"] == 1
    assert miss["status"] == "unresolved raster edge"
    assert out["uv0"] == pytest.approx(np.array(out["barycentric"])@xy)
    assert out["gltf_m"] == pytest.approx(np.array(out["barycentric"])@v[3:])
    xyz = project(dict(cam, **in_gltf(cam)), out["gltf_m"])
    assert xyz == pytest.approx([166.5, 125.5, out["depth_m"]])


def test_no_uv_eye_plane_and_back_faces():
    camera = dict(eye=[0, -2, 0], target=[0, 0, 0], up=[0, 0, 1],
                  size=[16, 16], fov_deg=28)
    points = np.array([[-1., -1., 0], [0., 1., 0], [1., -1., 0]])
    m = SimpleNamespace(positions=points, indices=np.array([[0, 1, 2]]))

    def run(two=True):
        return _resolve(m, {"reversed_winding": False, "uv0": False}, two, camera, .01, 30., [[8, 8]])[0]

    assert run(False)["status"] == "unresolved raster edge"
    assert run()["uv0"] is None
    points[0, 2] = 3
    assert run()["status"] == "eye plane crosses primitive"


@pytest.mark.parametrize("bad", [
    {"picks": ["front"]}, {"picks": {"side": [[0, 0]]}}, {"picks": {"front": [[0, 128]]}},
    {"picks": {"front": [[-1, 2]]}}, {"picks": {"front": [[.3, .3]]}}, {"picks": {"front": []}},
    {"picks": {"front": [[0, 0]]*19}, "peaks": 6}, {"peaks": 9}, {"peaks": True}, {"peaks": -1},
])
def test_pick_limits(bad):
    with pytest.raises(ValueError):
        validate_picks(bad, [("front", "train", 0, {"size": [128, 128]})])


def test_html_escapes_user_metadata():
    source = {"label": "<script>alert(2)</script>", "status": "candidate",
              "material_name": "<img>", "uv0": [10**400, 0]}
    panel = _surface_table([{"before": source, "after": "<script>", "pixel": "<script>"}])
    assert "<script>" not in panel and "<img>" not in panel and "&lt;script&gt;" in panel
