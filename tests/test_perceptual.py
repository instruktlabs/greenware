"""Optional quality tests on synthetic, redistributable signals only."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from greenware import qa_run
from greenware.measure.flow import motion_residual
from greenware.measure.perceptual import flip_error


def test_dense_dis_motion_and_exposure():
    pytest.importorskip("cv2")
    src = np.random.default_rng(19).integers(10, 220, (112, 128, 3), dtype=np.uint8)
    moved = np.roll(src, 3, axis=1)
    clean, residual = motion_residual(src, moved)
    flash, _ = motion_residual(src, moved+15)
    assert clean["fraction"] > .75
    assert clean["median_motion_px"] == pytest.approx(3., abs=.2)
    assert clean["aligned_mean"] < clean["raw_mean"]*.25
    assert flash["aligned_mean"] > clean["aligned_mean"]+6
    assert np.isfinite(residual).sum() == clean["supported_px"]
    blank = np.zeros_like(src)
    assert motion_residual(blank, blank)[0]["aligned_mean"] is None
    with pytest.raises(ValueError):
        motion_residual(src[:20], src[:20])


def test_flip_clamped_to_srgb_and_calibration():
    rgb = np.zeros((80, 96, 3), np.uint8)
    with pytest.raises(ValueError):
        flip_error(rgb, rgb, ppd=0)
    with pytest.raises(ValueError):
        flip_error(rgb, rgb.astype(float), ppd=60)
    pytest.importorskip("flip_evaluator")
    same = flip_error(rgb, rgb, ppd=60)
    assert same.max() < .0001
    changed = rgb.copy()
    changed[34:50, 40:56] = [190, 100, 155]
    error = flip_error(rgb, changed, ppd=60)
    assert error[42, 48] > .1 and error[0, 0] < .01


def test_record_local_review(tmp_path):
    pytest.importorskip("cv2")
    pytest.importorskip("flip_evaluator")
    pytest.importorskip("rerun")
    src = np.random.default_rng(119).integers(10, 200, (64, 96, 3), dtype=np.uint8)
    views = []
    for tick in [1, 2]:
        base = np.roll(src, 2*tick, axis=1)
        Image.fromarray(base).save(tmp_path/f"a{tick}.png")
        Image.fromarray(base+10*tick).save(tmp_path/f"b{tick}.png")
        views.append(dict(name=f"tick-{tick}", camera="front", light="noon", pose="open", split="train",
                          before=f"a{tick}.png", after=f"b{tick}.png", sequence="test", frame=tick,
                          world_points={"pivot": [0, 1, tick]}, regions={"pin": [8, 8, 40, 40]}))
    source = tmp_path/"captures.json"
    source.write_text(json.dumps(dict(schema="greenware.capture/1", asset="hinge", scene="door",
                                      fps=60, views=views, flip_ppd=60, recording=True, dense_flow=True)))
    output = tmp_path/"review"
    result = qa_run(source, output)
    data = json.loads(Path(result.report).read_text())
    assert (output/data["recording"]).stat().st_size > 1000
    assert (output/"sequence-000/after-residual.png").is_file()
    assert data["views"]["tick-1"]["flip"]["regions"]["pin"]["mean"] > 0
    assert data["sequences"][0]["after"]["largest_residual"] == 2
