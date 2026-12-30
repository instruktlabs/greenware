from pathlib import Path
import json

import numpy as np
import pytest
from PIL import Image

from greenware.measure.vision import compare, review

pytest.importorskip("cv2")


def fixture(path, x=4, colour=180):
    data = np.zeros((28, 32, 4), dtype="uint8")
    data[8:18, x:x+10] = [colour, 100, 120, 255]
    Image.fromarray(data).save(path)
    return path


def test_same_and_translation(tmp_path):
    a = fixture(tmp_path/"a.png")
    b = fixture(tmp_path/"b.png", 6)
    same = compare(a, a, tmp_path/"same")
    assert same["silhouette_iou"] == 1 and same["edge_p95_px"] == 0
    assert same["clusters"] == [] and same["changed_px"] == 0
    moved = compare(a, b, tmp_path/"move")
    assert moved["changed_px"] == 40 and moved["shared_px"] == 80
    assert moved["edge_p95_px"] == 2
    assert moved["mean_rgb_max_delta"] == 0
    assert moved["silhouette_iou"] == pytest.approx(2/3, abs=1e-6)


def test_material_and_crop(tmp_path):
    a = fixture(tmp_path/"a.png")
    b = fixture(tmp_path/"b.png", colour=220)
    out = tmp_path/"report"
    data = compare(a, b, out, regions={"band": [4, 8, 10, 5]})
    assert data["silhouette_iou"] == 1 and data["mean_rgb_max_delta"] == 40
    assert data["regions"]["band"]["changed_px"] == 50
    with Image.open(out/data["regions"]["band"]["crop"]) as image:
        assert image.size == (30, 5)
    with pytest.raises(ValueError, match="outside"):
        compare(a, b, out, regions={"bad": [1, 1, 32, 26]})


def test_no_invented_mask_or_resize(tmp_path):
    a = fixture(tmp_path/"a.png")
    b = tmp_path/"b.png"
    Image.new("RGB", (12, 12)).save(b)
    with pytest.raises(ValueError, match="alpha"):
        compare(b, b, tmp_path/"bad")
    with pytest.raises(ValueError, match="dimensions"):
        compare(a, b, tmp_path/"bad", background=[255]*3)
    with pytest.raises(ValueError, match="Mask dimensions"):
        compare(a, a, tmp_path/"bad", masks=[b, b])


def test_key_and_manifest(tmp_path):
    a = fixture(tmp_path/"a.png")
    b = fixture(tmp_path/"b.png", 7)
    with Image.open(a) as im:
        rgb = im.convert("RGB")
    rgb.putpixel((6, 12), (0, 0, 0))
    rgb.save(a)
    pair = dict(before=a.name, after=b.name)
    spec = dict(defaults=dict(background=[0, 0, 0], speckle=1), views={"front": pair, "left": pair})
    manifest = tmp_path/"input.json"
    manifest.write_text(json.dumps(spec))
    result = review(manifest, tmp_path/"out")
    assert result["front"]["shared_px"] == 70
    assert (tmp_path/"out"/"view-01"/"after-mask.png").is_file()
    assert (tmp_path/"out"/"overview.png").is_file()
    assert json.loads((tmp_path/"out"/"views.json").read_text()) == result


def test_mask_precedence(tmp_path):
    a = fixture(tmp_path/"a.png")
    with Image.open(a) as im:
        im.getchannel("A").save(tmp_path/"mask.png")
    data = compare(a, a, tmp_path/"explicit", masks=[tmp_path/"mask.png"]*2)
    assert data["segmentation"] == "mask" and data["union_px"] == 100


def test_opaque_scene_and_masked_prop(tmp_path, monkeypatch):
    import greenware
    monkeypatch.chdir(tmp_path)
    a = fixture(Path("a.png"))
    b = fixture(Path("b.png"), 7)
    result = greenware.compare_views("comparison", pairs={
        "courtyard": {"before": str(a), "after": str(b)},
        "barrel": {"before": str(a), "after": str(b), "frame": False},
    })
    assert result.views["courtyard"]["silhouette_iou"] is None
    assert result.views["courtyard"]["changed_px"] == 60
    assert result.views["barrel"]["edge_p95_px"] == 3
    assert result._image_bytes == (Path(result.pictures[0]).read_bytes(),)
    with pytest.raises(greenware.GreenwareError, match="DESTINATION_EXISTS"):
        greenware.compare_views("comparison", before=a, after=b)


def test_failed_comparison_publishes_nothing(tmp_path, monkeypatch):
    import greenware
    monkeypatch.chdir(tmp_path)
    fixture(Path("a.png"))
    for bad in ({"regions": {"too large": [0, 0, 70, 3]}}, {"mode": "guess"}, {"masks": ["one"]}):
        with pytest.raises(greenware.GreenwareError, match="BAD_ARGUMENT"):
            greenware.compare_views("comparison", before="a.png", after="a.png", options=bad)
        assert not Path("comparison").exists()
