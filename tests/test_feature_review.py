"""Capture support, direction, ownership and independence for tracked image paths."""
import json

import numpy as np
import pytest
from PIL import Image

from greenware import qa_run
from greenware.errors import GreenwareError
from greenware.measure.capture import manifest_schema
from greenware.ops.discover import discover

pytest.importorskip("cv2")


def view(name, features, **settings):
    return dict(dict(name=name, camera=name, light="left", pose=name, split="train",
                     before="a.png", after="b.png", features=features), **settings)


def capture(root, views):
    path = root/"input.json"
    path.write_text(json.dumps(dict(schema="greenware.capture/1", asset="panel", scene="edit",
                                    views=views, labels={"197121": "trim<red>"})), encoding="utf8")
    qa_run(path, root/"review")
    return json.loads((root/"review/qa.json").read_bytes())


def profile(path, y, mode="ridge"):
    grid = np.arange(64)[:, None] - np.broadcast_to(y, (96,))
    data = np.exp(-grid**2 / 1.6) if mode in ("ridge", "valley") else .5+.5*np.tanh(grid)
    if mode in ("valley", "fall"):
        data = 1.-data
    Image.fromarray((data*220+15).astype("uint8")).save(path)


def spec(**options):
    return dict(dict(guide=[[x, 25] for x in range(8, 89, 2)], feature="ridge"), **options)


@pytest.mark.parametrize("mode", ["ridge", "valley", "rise", "fall"])
def test_signed_path_shift_and_shape(tmp_path, mode):
    profile(tmp_path/"a.png", 24, mode)
    profile(tmp_path/"b.png", 27, mode)
    features = {"forward": spec(feature=mode)}
    if mode in ("ridge", "valley"):
        features["reverse"] = spec(feature=mode, direction=[[0, -1]]*41)
    data = capture(tmp_path, [view("one", features)])
    lines = data["views"]["one"]["features"]
    f = lines["forward"]
    assert f["supported"] == f["sites"] == 41
    assert f["shift_median_px"] == pytest.approx(3, abs=.12)
    assert f["shape_mae_px"] < .03
    if "reverse" in lines:
        assert lines["reverse"]["shift_median_px"] == pytest.approx(-3, abs=.12)
    with Image.open(tmp_path/"review/view-000"/f["crop"]["file"]) as crop:
        assert crop.size[0] <= 900 and crop.size[1] <= 580


def test_owned_peak_and_local_exclusions(tmp_path):
    profile(tmp_path/"a.png", 25)
    profile(tmp_path/"b.png", 27+4*np.exp(-((np.arange(96)-64)/6.)**2))
    Image.new("RGB", (96,64), (1,2,3)).save(tmp_path/"id.png")
    mask = Image.new("L", (96,64), 255)
    mask.save(tmp_path/"all.png")
    mask.paste(0, (0,0,20,64))
    mask.save(tmp_path/"part.png")
    picks = [{"pixel":[64,31],"after":{"status":"candidate","triangle":7}}]
    metadata = dict(surface_hits=picks)
    data = capture(tmp_path, [view("one", {"A<1>": spec(direction=[0,1])}, metadata=metadata,
                                   ids="id.png", masks=["all.png","part.png"])])
    f = data["views"]["one"]["features"]["A<1>"]
    assert f["masked"] == 6 and f["shift_px"][:6] == [None]*6
    peak = f["peak_shape"]
    assert peak["id"] == 197121 and peak["label"] == "trim<red>"
    assert peak["signed_px"] == pytest.approx(4, abs=.15)
    assert peak["surface_hit_index"] == 0
    html = (tmp_path/"review/index.html").read_text(encoding="utf8")
    assert "A&lt;1&gt;" in html and "trim&lt;red&gt;" in html
    assert "A<1>" not in html and "trim<red>" not in html


def test_lost_path_abstains_and_replay_keeps_splits_separate(tmp_path):
    profile(tmp_path/"a.png", 25)
    profile(tmp_path/"b.png", 27)
    profile(tmp_path/"limit.png", 33)
    Image.new("L", (96,64), 127).save(tmp_path/"flat.png")
    views = [view("t", {"trim": spec()})]
    for i, name in enumerate(("flat", "limit")):
        views.append(view(name, {"trim": spec()}, after=name+".png", split="holdout",
                          sequence="pan", light="right", camera="side", frame=5+i*2, fps=30))
    data = capture(tmp_path, views)
    assert data["splits"]["train"]["features"]["supported"] == 41
    assert data["splits"]["holdout"]["features"]["insufficient"] == 2
    assert data["splits"]["holdout"]["features"]["largest_median_shift"] is None
    assert data["views"]["flat"]["features"]["trim"]["weak"] == 41
    assert data["views"]["limit"]["features"]["trim"]["clipped"] == 41
    track = data["sequences"][0]["features"]["trim"]
    assert [row["frame"] for row in track] == [5,7]
    assert all(row["shift_median_px"] is row["shape_mae_px"] is None for row in track)
    assert "data-crops=" in (tmp_path/"review/index.html").read_text(encoding="utf8")


@pytest.mark.parametrize("invalid", [
    dict(guide=[[2,2]]), dict(guide=[[5,0],[5,666]]), dict(direction=[0,0]),
    dict(direction=[[0,1],[0,1]]), dict(feature="blur"), dict(width=False),
    dict(min_fraction=1.1), dict(min_contrast=-.2), dict(radius=0), dict(radius=True),
    dict(guide=[[1,25],[2,25]]*500, radius=128, direction=[0,1]),
])
def test_reject_invalid_or_excessive_features(tmp_path, invalid):
    profile(tmp_path/"a.png", 25)
    profile(tmp_path/"b.png", 27)
    with pytest.raises(GreenwareError, match="inspect captures"):
        capture(tmp_path, [view("one", {"trim": spec(**invalid)})])
    assert not (tmp_path/"review").exists()


def test_capture_schema_and_discovery():
    assert "features" in manifest_schema()["$defs"]["_View"]["properties"]
    for term in ("trace_feature", "trace seam", "edge displacement"):
        assert discover(query=term).matches[0]["id"] == "api:qa_run"
