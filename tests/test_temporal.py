import numpy as np
import pytest
from PIL import Image

from greenware.measure.temporal import analyse, timeline

pytest.importorskip("cv2")


def carriage(x):
    rgb = np.zeros((80, 180, 3), dtype=np.uint8)
    rgb[16:52, x:x+42] = [110, 120, 145]
    rgb[24:42, x+7:x+33] = [240, 240, 215]
    rgb[52:60, x+4:x+12] = rgb[52:60, x+30:x+38] = 210
    return rgb


def test_known_travel_pause_and_resume(tmp_path):
    frames = (carriage(x) for x in (14, 17, 20, 20, 22))
    report = analyse(frames, fps=20, regions={"trolley": [0, 0, 90, 80], "wall": [96, 0, 80, 80]}, first=11)
    row = report["regions"]["trolley"]
    assert row["steps"][0]["median_px"] == pytest.approx(3., abs=.15)
    assert row["steps"][0]["seconds"] == .6
    assert row["duplicates"] == [14]
    assert row["steps"][-1]["median_px"] == pytest.approx(2., abs=.15)
    wall = report["regions"]["wall"]
    assert wall["untracked"] == 4
    assert wall["steps"][0]["median_px"] is None
    timeline(report, tmp_path/"t.png")
    with Image.open(tmp_path/"t.png") as image:
        assert image.width == 1080


def test_colour_only_change():
    a = carriage(20)
    report = analyse([a, np.clip(a.astype(int)+10, 0, 255).astype(np.uint8)], fps=30)
    row = report["regions"]["frame"]
    assert row["steps"][0]["mean_delta"] == 10
    assert row["duplicates"] == []


def test_reject_mismatches():
    a = carriage(20)
    with pytest.raises(ValueError, match="Resolution"):
        analyse([a, a[:42]], fps=30)
    with pytest.raises(ValueError, match="positive frame rate"):
        analyse([a, a], fps=0)
    with pytest.raises(ValueError, match="at least two"):
        analyse([a], fps=24)
    with pytest.raises(ValueError, match="region"):
        analyse([a, a], fps=24, regions={"door": [0, 0, 160, 83]})
