"""Optional CPU capture of static geometry independent of Greenware's renderer."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("mitsuba")
trimesh = pytest.importorskip("trimesh")


def test_projection_ignores_paint_but_localizes_wider_mesh(tmp_path):
    tools = Path(__file__).resolve().parents[1]/"tools"
    capture = runpy.run_path(str(tools/"geometry_capture.py"))["capture"]
    base = trimesh.creation.box([1., 1., 1.])
    base.export(tmp_path/"base.glb")
    base.visual.vertex_colors = [200, 20, 80, 255]
    base.export(tmp_path/"paint.glb")
    base.apply_scale([1.4, 1., 1.])
    base.export(tmp_path/"wide.glb")
    for name in ("paint", "wide"):
        folder = tmp_path/name
        review = capture(tmp_path/"base.glb", tmp_path/(name+".glb"), folder, size=96)
        data = json.loads(Path(review.report).read_text())
        owners = json.loads((folder/"owners.json").read_text())
        for key, item in data["views"].items():
            if name == "paint":
                assert item["changed_px"] == 0
                assert item["geometry"]["depth"]["maximum"] == 0.
                assert not owners[key]
            else:
                assert item["silhouette_iou"] < .95
                assert owners[key]
                for row in owners[key]:
                    np.testing.assert_allclose(row["xyz_gltf"], base.triangles[row["id"]-1], atol=1.e-6)
