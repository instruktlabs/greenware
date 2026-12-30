"""No subject-specific detector. Use a known texture, a defect and stable paint."""
import json
from pathlib import Path
import runpy

import numpy as np
import pytest
from PIL import Image

import greenware
from greenware.errors import GreenwareError
from greenware.measure.sparkles import detect_sparkles

pytest.importorskip("cv2")
demo = runpy.run_path(str(Path(__file__).parents[1]/"tools/qa_sparkles.py"))


def test_pin_near_a_steep_gradient_and_a_natural_control():
    p = np.zeros((48, 40, 3), np.uint8)
    p[:24] = 140
    p[24] = 89
    p[25:] = 45
    p[12, 12] = 216
    a = p.copy()
    a[24, 17] = 151
    events = detect_sparkles(a, control=p)["events"]
    assert len(events) == 2 and events[0]["pixel"] == [17, 24]
    assert events[0]["delta"] == 62 and events[0]["control"] == "unmatched"
    assert events[1]["control"] == "matched"
    mask = np.ones(a.shape[:2], bool)
    mask[24, 16] = False
    assert detect_sparkles(a, mask=mask)["candidates"] == 1
    assert detect_sparkles(a, control=p, control_mask=mask)["events"][0]["control"] == "unsupported"


def test_subpixel_motion_false_positives_and_roundtrip():
    (prior, _), (clean, frame), (nxt, _) = demo["frames"]()
    items = detect_sparkles(frame, previous=prior, following=nxt, control=clean)["events"]
    assert len(items) == 4
    assert sorted(e["kind"] for e in items if e["motion"] == "single-frame") == ["point", "streak"]
    for e in items:
        assert np.allclose(np.subtract(e["following"]["pixel"], e["pixel"]), [4, 2], atol=.15)
        assert e["previous"]["round_trip_px"] < .1
        assert e["motion"] == ("repeated" if e["control"] == "matched" else "single-frame")
    hidden = np.zeros(prior.shape[:2], bool)
    lost = detect_sparkles(frame, previous=prior, following=nxt, previous_mask=hidden)
    assert all(e["motion"] != "single-frame" for e in lost["events"])


def test_flat_fields_cannot_establish_motion():
    base = np.full((100, 100, 3), 100, np.uint8)
    raised = base.copy()
    raised[50, 50] = 254
    event, = detect_sparkles(raised, previous=base, following=base)["events"]
    assert event["motion"] == "uncertain"


def test_density_limit_and_selection_limit_are_explicit():
    a = np.zeros((900, 900, 3), np.uint8)
    a[2::3, 2::3] = 255
    report = detect_sparkles(a)
    assert report["density_limited"] and report["cutoff"] == 256 and report["retained"] == 0
    report = detect_sparkles(a[:100, :100])
    assert report["candidates"] > report["retained"] == 64


def test_capture_timeline_cli_mcp_sdk(tmp_path, monkeypatch):
    from helpers.three_ways import cli, mcp_with_images, sdk

    monkeypatch.chdir(tmp_path)
    params = dict(manifest=str(demo["example"](Path("panel"))), sparkles=40)
    sdk("qa_run", out="sdk", **params)
    cli("qa_run", out="cli", **params)
    mcp_with_images("qa_run", out="mcp", **params)
    for name in ("sdk", "cli", "mcp"):
        report = json.loads(Path(name, "qa.json").read_text())
        row = report["views"]["panel-1"]
        assert (Path(name)/row["folder"]/row["sparkles"]["crop"]).is_file()
        assert any("2 unmatched single-frame" in w for w in report["warnings"])
        seq, = report["sequences"]
        assert seq["after"]["sparkles"] == [dict(frame=1, view="panel-1", single_frame=2, unmatched=2)]
        assert seq["before"]["sparkles"][0]["single_frame"] == 0
        assert "single-frame" in Path(name, "index.html").read_text(encoding="utf8")


def test_manifest_opt_in_excludes_translucent_boundaries(tmp_path):
    path = demo["example"](tmp_path/"shot")
    doc = json.loads(path.read_text())
    view = doc["views"][1]
    target = path.parent/view["after"]
    with Image.open(target) as image:
        pixels = np.array(image.convert("RGBA"))
    pixels[105, 117, 3] = 210
    Image.fromarray(pixels).save(target)
    default = greenware.qa_run(manifest=path, out=tmp_path/"no")
    assert "sparkles" not in json.loads(Path(default.report).read_text())["views"]["panel-1"]
    path.write_text(json.dumps(dict(doc, sparkles=40)))
    enabled = greenware.qa_run(manifest=path, out=tmp_path/"yes")
    events = json.loads(Path(enabled.report).read_text())["views"]["panel-1"]["sparkles"]["after"]["events"]
    assert all(e["pixel"] != [117, 105] for e in events)
    with pytest.raises(GreenwareError):
        greenware.qa_run(manifest=path, out=tmp_path/"bad", sparkles=0)
    assert not (tmp_path/"bad").exists()


@pytest.mark.parametrize("options", [{"threshold": True}, {"threshold": 0}, {"threshold": 256},
                                    {"control_mask": np.ones((9, 9))}, {"previous": np.ones(3)},
                                    {"mask": np.zeros((5, 5))}, {"control": np.zeros((5, 5, 3), np.uint8)}])
def test_reject_invalid_inputs(options):
    with pytest.raises(ValueError):
        detect_sparkles(np.zeros((10, 10, 3), np.uint8), **options)
