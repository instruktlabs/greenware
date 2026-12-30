"""Independent rendered evidence, replay timing and ownership of changed pixels."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import greenware
from greenware.errors import GreenwareError
from greenware.ops.cli import main

pytest.importorskip("cv2")


def view(name="front", **options):
    return dict(dict(name=name, camera=name, light="sky", pose="closed", split="train",
                     before="a.png", after="b.png"), **options)


def manifest(tmp_path, views, **options):
    data = dict(dict(schema="greenware.capture/1", asset="tile", scene="study", views=views), **options)
    file = tmp_path/"capture.json"
    file.write_text(json.dumps(data))
    return file


@pytest.fixture
def captures(tmp_path):
    y, x = np.indices((40, 48))
    detail = ((x+y) % 2 * 255).astype(np.uint8)
    for name, data in [("a", detail), ("b", detail*0+127), ("c", 255-detail), ("d", detail//2)]:
        Image.fromarray(data).save(tmp_path/f"{name}.png")
    return tmp_path


def run(root, views, **options):
    result = greenware.qa_run(manifest(root, views, **options), root/"inspection")
    assert Path(result.pictures[0]).is_file()
    return json.loads(Path(result.report).read_text())


def test_matte_matches_display_across_crops_hashes_and_replay(tmp_path):
    # A transparent PNG over a solid backdrop and an equivalent opaque screenshot.
    source = Image.new("RGBA", (48, 40), (255, 20, 0, 128))
    source.save(tmp_path/"a.png")
    Image.new("RGB", source.size, (135, 10, 30)).save(tmp_path/"b.png")
    common = dict(matte=[15, 0, 60], threshold=1, regions={"label": [3, 5, 12, 9]})
    rows = [view(str(i), camera="fixed", sequence="flyby", frame=i, fps=30,
                 before=path, **common) for i, path in enumerate(("a.png", "b.png"))]
    data = run(tmp_path, rows)
    assert data["splits"]["train"]["changed_px"] == 0
    assert data["sequences"][0]["before"]["regions"]["full"]["duplicates"] == [1]
    pair = data["views"]["0"]
    assert pair["pixels_sha256"]["before"] == pair["pixels_sha256"]["after"]
    for path in ("before.png", "crop-00.png"):
        with Image.open(tmp_path/"inspection"/pair["folder"]/path) as stored:
            assert stored.getpixel((1,1)) == (135,10,30)
    result = greenware.compare_views(tmp_path/"flat", before=tmp_path/"a.png",
                                     after=tmp_path/"b.png", options=common)
    assert result.views["pair"]["changed_px"] == 0
    with pytest.raises(GreenwareError):
        greenware.compare_views(tmp_path/"bad", before=tmp_path/"a.png",
                                after=tmp_path/"b.png", options={"matte": [0, 0, 270]})
    assert not (tmp_path/"bad").exists()


def test_composited_rgb_preserves_original_silhouette(tmp_path):
    image = Image.new("RGBA", (64,64), (255,255,255,0))
    image.paste((255, 0, 0, 150), (10,10,17,23))
    image.save(tmp_path/"tile.png")
    p = str(tmp_path/"tile.png")
    result = greenware.compare_views(tmp_path/"diff", before=p, after=p,
                                     options=dict(frame=False, matte=[240,240,240]))
    assert result.views["pair"]["union_px"] == 7*13
    assert result.views["pair"]["silhouette_iou"] == 1


def test_holdout_reuse_and_detail_loss(captures):
    report = run(captures, [view(), view("copy", split="holdout", camera="front"),
                            view("left", split="holdout", before="c.png", after="d.png", light="night")],
                 metadata={"source": "synthetic"}, telemetry={"draws": 2})
    holdout = report["splits"]["holdout"]
    assert holdout["reused_pixels"] == ["copy"]
    assert holdout["new_cameras"] == ["left"] and holdout["new_lights"] == ["night"]
    assert holdout["detail_drop_count"] == 2
    assert report["views"]["front"]["detail"]["full"]["ratio"] == 0
    assert report["telemetry"] == {"draws": 2} and report["metadata"]["source"] == "synthetic"
    assert report["inspection_seconds"] >= 0


def test_geometry_only_events_and_reference_anchors(captures):
    root = captures
    ids = np.zeros((40, 48, 3), np.uint8)
    region = np.s_[10:15, 7:12]
    ids[region] = [10, 3, 1]
    number = 10+3*256+65536
    Image.fromarray(ids).save(root/"ids.png")
    for i in range(2):
        depth = np.full((40, 48), 1800, np.uint16)
        depth[region] += i*100
        Image.fromarray(depth).save(root/f"z{i}.png")
        normal = np.full_like(ids, [128, 128, 255])
        if i:
            normal[region] = [128, 255, 128]
        Image.fromarray(normal).save(root/f"n{i}.png")
    sample = view(after="a.png", ids="ids.png", depth=["z0.png", "z1.png"], depth_scale=.001,
                  normals=["n0.png", "n1.png"], anchors={"corner": [[10, 12], [13, 16], [10, 12]]})
    report = run(root, [sample], labels={str(number): "front <script>unsafe()</script>"})
    row = report["views"]["front"]
    g = row["geometry"]
    assert row["changed_px"] == 0
    assert g["depth"]["maximum"] == pytest.approx(.1)
    # Encoded 128 is slightly above zero after mapping [0, 255] to [-1, 1].
    expected = np.degrees(np.arccos((1+2*255)/(2+255**2)))
    assert g["normal_degrees"]["maximum"] == pytest.approx(expected, abs=1.e-4)
    assert g["owners"][0]["id"] == number and g["owners"][0]["box"] == [7, 10, 5, 5]
    assert g["owners"][0]["events"] == {"normal": 25, "depth": 25, "rgb_or_coverage": 0}
    assert row["anchors_px"]["per_anchor"]["corner"] == [5., 0.]
    for name in ("normals", "depth", "owners", "anchors"):
        assert (root/"inspection"/row["folder"]/(name+".png")).is_file()
    html = (root/"inspection"/"index.html").read_text(encoding="utf8")
    assert "&lt;script&gt;" in html and "<script>unsafe()" not in html


def test_replay_steps_preserve_absolute_frames(captures):
    def clip(split, sequence, start):
        return [view(f"{split}-{i}", split=split, camera="mounted", sequence=sequence, frame=start+i*3,
                     before=before+".png", after=after+".png", regions={"patch": [1, 2, 12, 12]})
                for i, (before, after) in enumerate([("a", "a"), ("c", "a"), ("b", "b")])]

    report = run(captures, clip("train", "run", 0)+clip("holdout", "stop", 30), fps=60)
    assert report["splits"]["holdout"]["new_sequences"] == ["stop"]
    assert any("independent camera" in item for item in report["warnings"])
    seq = report["sequences"][1]
    assert seq["new_duplicates"] == [33]
    assert seq["stride"] == 3 and seq["frames"] == [30, 33, 36]
    assert seq["after"]["regions"]["full"]["duplicates"] == [33]
    assert seq["before"]["regions"]["patch"]["steps"][0]["seconds"] == .55
    assert seq["before"]["regions"]["patch"]["duplicates"] == []


@pytest.mark.parametrize("views", [
    [], [view(), view()], [view(before="../a.png")], [view(before="https://example.invalid/a.png")],
    [view(split="unknown")], [view(sequence="idle", frame=2)], [view(frame=2)],
    [view(ids="bad.png")], [view(anchors={"tip": [[1, 2]]})], [view(anchors={"tip": [[-1, 2]]*3})],
    [view(regions={"full": [0, 0, 3, 3]})], [view(normals=["a.png", "b.png"])],
    [view("a", frame=0, fps=60, camera="cam", sequence="spin"),
     view("b", frame=0, fps=60, camera="cam", sequence="spin")],
])
def test_refuse_invalid_capture_without_publishing(captures, views):
    with pytest.raises(GreenwareError):
        run(captures, views)
    assert not (captures/"inspection").exists()


def test_schema_and_cli_alias(captures):
    with pytest.raises(GreenwareError):
        run(captures, [view()], schema="greenware.capture/2")
    path = manifest(captures, [view()])
    assert main(["qa", "run", "--manifest", str(path), "--out", str(captures/"inspection")]) == 0
    with pytest.raises(GreenwareError):
        run(captures, [view()])


def test_manifest_contract_is_distributable():
    from greenware.measure.capture import manifest_schema

    schema = manifest_schema()
    assert schema["properties"]["schema"]["const"] == "greenware.capture/1"
    assert set(schema["required"]) == {"schema", "asset", "scene", "views"}
    json.dumps(schema, allow_nan=False)
