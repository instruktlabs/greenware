"""Known-light observations of a painted surface, no model or renderer."""
import numpy as np
import pytest

from greenware.measure.delight import fuse_diffuse


def observations():
    rand = np.random.default_rng(19)
    paint = rand.uniform(.07, .6, (4, 8, 3))
    gain = rand.uniform(.25, 1., (7, 4, 8, 3))
    spec = rand.uniform(.01, .13, gain.shape)
    return paint, gain, spec, paint*gain+spec


def test_colored_calibration_cast_shadows_specular_and_masks():
    paint, gain, spec, rgb = observations()
    rgb[0] = spec[0] + .05*paint*gain[0]
    rgb[1, ..., 2] += .19
    weight = np.ones(rgb.shape[:-1])
    weight[2] = 0.
    weight[:, 0, 0] = 0.
    before = rgb.copy()
    out = fuse_diffuse(rgb, gain, specular=spec, confidence=weight, chunk=3)
    np.testing.assert_allclose(out.albedo[1:], paint[1:], atol=1.e-7)
    np.testing.assert_array_equal(out.inliers[1:], 4)
    assert np.all((out.confidence[1:] > 0) & (out.confidence[1:] < 1))
    assert np.max(out.residual) < 1.e-7
    assert not out.confidence[0, 0] and not out.albedo[0, 0].any()
    d = out.diagnostics
    assert d["supported"] == 31
    assert sum(d[k] for k in ("hidden", "dim", "saturated", "implausible",
                               "discordant", "inliers")) == np.prod(weight.shape)
    np.testing.assert_array_equal(rgb, before)


def test_exact_scalar_gain_hdr_clipping_and_weak_evidence():
    rgb = np.full((4, 3, 2, 3), 1.5)
    gain = np.full(rgb.shape[:-1], 3.)
    assert not fuse_diffuse(rgb, gain).confidence.any()
    gain[:2, 0] = 0.
    weight = np.full(gain.shape, .125)
    result = fuse_diffuse(rgb, gain, clip=None, confidence=weight)
    assert result.diagnostics["dim"] == 4
    assert not result.confidence[0].any()
    assert np.all((result.confidence[1:] > 0) & (result.confidence[1:] < .2))
    np.testing.assert_array_equal(result.albedo[1:], .5)


def test_equal_weight_split_is_ambiguous_and_weak_outliers_do_not_vote():
    rgb = np.full((6, 1, 2, 3), .55)
    rgb[:3] = .23
    w = np.ones(rgb.shape[:-1])
    w[:4, 0, 1] = .01
    result = fuse_diffuse(rgb, np.ones_like(w), confidence=w, min_views=2)
    assert not result.confidence[0, 0]
    np.testing.assert_allclose(result.albedo[0, 1], .55)
    assert result.confidence[0, 1] > .9


def test_strided_input_rgb_gain_weighted_consensus_independent_of_blocks():
    paint, gain, spec, rgb = observations()
    rgb = rgb + np.random.default_rng(8).normal(0., .001, rgb.shape)
    reference = fuse_diffuse(rgb, gain, specular=spec)
    sample = fuse_diffuse(rgb[:, ::-1], gain[:, ::-1], specular=spec[:, ::-1], chunk=1)
    assert np.max(np.abs(reference.albedo-paint)) < .005
    for key in ("confidence", "residual", "albedo", "inliers"):
        np.testing.assert_allclose(getattr(reference, key), getattr(sample, key)[::-1])
    assert reference.diagnostics == sample.diagnostics


@pytest.mark.parametrize("bad", [
    {"chunk": True}, {"chunk": 1.1}, {"floor": 0}, {"clip": np.nan},
    {"tolerance": np.inf}, {"min_views": 1}, {"min_views": 8},
    {"confidence": np.ones((7, 4, 8))*1.01}, {"confidence": np.ones((4, 8))},
    {"confidence": np.ones((7, 4, 8), np.uint8)}, {"specular": np.ones((7, 4, 8))},
    {"specular": np.full((7, 4, 8, 3), -.01)},
])
def test_bad_options(bad):
    _, gain, _, rgb = observations()
    with pytest.raises(ValueError):
        fuse_diffuse(rgb, gain, **bad)


def test_capture_study(tmp_path):
    from pathlib import Path
    import runpy

    pytest.importorskip("cv2")
    demo = runpy.run_path(str(Path(__file__).parents[1]/"tools"/"delight_tin.py"))
    a = demo["run"](tmp_path/"baseline")
    b = demo["run"](tmp_path/"dense", 3)
    assert a["calibration"] == b["calibration"] and a["heldout"] == b["heldout"]
    assert not {tuple(k) for k in a["calibration"]}.intersection(tuple(k) for k in a["heldout"])
    assert b["shared_coverage"] > .99
    assert (tmp_path/"dense"/"review.png").is_file()
    assert b["metrics"]["calibrated"]["edge_ratio"] > .88
    for r in (a, b):
        m = r["metrics"]
        for i in range(2):
            errors = [m[k]["heldout"][i]["rmse"]
                      for k in ("calibrated", "robust", "least_squares", "raw")]
            assert all(x < y for x, y in zip(errors, errors[1:]))


@pytest.mark.parametrize("query", ["fuse_diffuse", "de-lighting", "diffuse albedo"])
def test_discovery(query):
    from greenware.ops.discover import discover
    assert discover(query=query).model_dump()["matches"][0]["id"] == "technique:texture-transfer"


def test_bad_samples():
    _, gain, _, rgb = observations()
    for image, field in [(rgb[0], gain), (rgb, gain[:-1]), (rgb.astype(int), gain),
                         (rgb, gain.astype(int)), (rgb, -gain), (rgb*np.nan, gain)]:
        with pytest.raises(ValueError):
            fuse_diffuse(image, field)
