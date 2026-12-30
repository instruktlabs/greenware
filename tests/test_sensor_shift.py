"""Controlled sensor offsets compare the same surface without image registration."""
from pathlib import Path
import json

import numpy as np
from PIL import Image
import pytest

import greenware

pytest.importorskip("cv2")


def panel(path, dx=0, dy=0, *, screen_pattern=False):
    # The panel shading tracks the surface. The modulated red grain can
    # instead track the display, a deliberate defect with an analytic result.
    row, col = np.mgrid[:30, :36]
    x, y = col + dx, row + dy
    grain = (col if screen_pattern else x) % 2 * 8
    rgb = np.stack([70 + grain, 35 + 4*x, 50 + 5*y], axis=-1)
    Image.fromarray(rgb.astype(np.uint8)).save(path)


@pytest.mark.parametrize("offset", [[0, 0], [1, 0], [0, 1], [-2, 2], [3, -1]])
def test_exact_alignment_on_surface(tmp_path, monkeypatch, offset):
    monkeypatch.chdir(tmp_path)
    panel("ref.png")
    panel("shift.png", *offset)
    result = greenware.compare_views("proof", before="ref.png", after="shift.png",
                                     options={"sensor_shift": offset, "regions": {"pin": [6, 8, 8, 9]}})
    row = result.views["pair"]
    dx, dy = offset
    assert row["box"] == [max(dx, 0), max(dy, 0), 36-abs(dx), 30-abs(dy)]
    assert row["changed_px"] == 0
    assert row["union_px"] == (36-abs(dx))*(30-abs(dy))
    assert row["residual"]["rms"] == row["residual"]["max"] == 0
    assert row["regions"]["pin"]["residual"]["channels"] == 8*9*3
    assert not np.asarray(Image.open("proof/view-00/heat.png")).any()
    crop = np.asarray(Image.open("proof/view-00/crop-00.png"))
    np.testing.assert_array_equal(crop[:, :8], crop[:, 8:16])


def test_shift_sdk_cli_and_mcp_agree(tmp_path, monkeypatch):
    from helpers.three_ways import cli, mcp_with_images, sdk

    monkeypatch.chdir(tmp_path)
    panel("ref.png")
    panel("new.png", 1, -1, screen_pattern=True)
    args = dict(before="ref.png", after="new.png",
                options={"threshold": 3, "sensor_shift": [1, -1], "regions": {"pin": [3, 4, 8, 9]}})
    expected = sdk("compare_views", out="sdk", **args)
    terminal = cli("compare_views", out="cli", **args)
    tool, images = mcp_with_images("compare_views", out="tool", **args)
    assert len(images) == 1
    assert expected["views"] == terminal["views"] == tool["views"]
    assert expected["views"]["pair"]["regions"]["pin"]["residual"]["changed_channels"] == 72


def test_screen_pattern_detected(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    panel("ref.png")
    panel("ok.png", 1, -1)
    panel("bad.png", 1, -1, screen_pattern=True)
    result = greenware.compare_views("proof",
        pairs={name: dict(before="ref.png", after=name+".png", sensor_shift=[1, -1])
               for name in ("ok", "bad")}, options={"threshold": 3, "regions": {"bar": [1, 1, 8, 9]}})
    row = result.views["bad"]
    assert result.views["ok"]["residual"]["max"] == 0
    assert row["changed_px"] == 35*29
    assert row["residual"]["sum_squared"] == 35*29*64
    region = row["regions"]["bar"]["residual"]
    assert region == dict(max=8, rms=round(8/np.sqrt(3), 6), channels=216,
                          changed_channels=72, sum_squared=72*64)
    full = json.loads(Path(result.report).read_text(encoding="utf8"))["bad"]
    assert full["clusters"][0]["box"] == row["box"]
    assert full["residual"] == row["residual"]


@pytest.mark.parametrize("options", [
    {"sensor_shift": [0, .5]}, {"sensor_shift": [1, True]}, {"sensor_shift": [1]},
    {"sensor_shift": [36, 0]}, {"sensor_shift": [0, -31]},
    {"sensor_shift": [2, 1], "regions": {"bad": [1, 1, 3, 5]}},
    {"sensor_shift": [0, 1], "background": [0, 0, 0]},
])
def test_no_fractional_offsets_or_invalid_overlap(tmp_path, monkeypatch, options):
    monkeypatch.chdir(tmp_path)
    panel("ref.png")
    with pytest.raises(greenware.GreenwareError, match="BAD_ARGUMENT"):
        greenware.compare_views("proof", before="ref.png", after="ref.png", options=options)
    assert not Path("proof").exists()
