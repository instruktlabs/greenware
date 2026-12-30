"""Directional calibration, held-out gain, robustness and UV fusion."""
import json

import numpy as np
import pytest

from greenware.measure.delight import fuse_diffuse
from greenware.measure.irradiance import fit_irradiance


def patches(seed=77, count=1200):
    rng = np.random.default_rng(seed)
    n = rng.normal(size=(count, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    x, y, z = n.T
    # An independent quadratic lighting function with all cross terms.
    gain = .59+.18*n+np.stack([x*y-y*z, y*z+x*z, z*z-x*x], axis=-1)*.11
    reflectance = rng.uniform(.12, .85, gain.shape)
    return n, reflectance, gain


def test_exact_fit_and_unseen_directions():
    n, rho, gain = patches()
    unseen, _, target = patches(88)
    fit = fit_irradiance(n*3.9, rho*gain, rho, regularization=0.)
    assert fit.degree == 2 and fit.coefficients.shape == (9, 3)
    assert fit.diagnostics["rank"] == 9 and not fit.diagnostics["weak_coverage"]
    np.testing.assert_allclose(fit.predict(unseen), target, atol=2.e-12)
    np.testing.assert_allclose(fit.residuals, 0., atol=1.e-12)
    assert .8 < np.median(fit.leverage(unseen)) < 1.3
    json.dumps(fit.diagnostics, allow_nan=False)


def test_reject_shadow_glare_clipping_and_unknown_samples():
    n, rho, gain = patches()
    unseen, _, target = patches(88)
    color = rho*gain
    color[:90] *= .03
    color[90:180] = .93
    color[180:185, 0] = 1.
    rho[185:200, 2] = 0.
    weights = np.ones(len(n))
    weights[200:215] = 0.
    original = [a.copy() for a in (n, color, rho, weights)]
    robust = fit_irradiance(n, color, rho, confidence=weights)
    least = fit_irradiance(n, color, rho, confidence=weights, iterations=1)
    assert robust.diagnostics["clipped"] == 5
    assert robust.diagnostics["dark"] == robust.diagnostics["masked"] == 15
    assert robust.diagnostics["rejected"] == 180
    assert not robust.weights[:215].any()
    assert robust.diagnostics["eligible_p95"] > robust.diagnostics["rmse"]
    assert np.max(np.abs(robust.predict(unseen)-target)) < .003
    assert np.mean(np.abs(least.predict(unseen)-target)) > .02
    np.testing.assert_allclose(robust.residuals, robust.predict(n)*rho-color)
    for a, b in zip(original, (n, color, rho, weights)):
        np.testing.assert_equal(a, b)


def test_repeating_partial_samples_and_changing_exposure():
    n, rho, gain = patches()
    sel = n[:, 2] > .3
    n, rho, gain = n[sel], rho[sel], gain[sel]
    weights = np.linspace(.15, .93, len(n))
    a = fit_irradiance(n, rho*gain, rho, confidence=weights)
    b = fit_irradiance(np.tile(n, (3, 1)), np.tile(rho*gain*3., (3, 1)), np.tile(rho, (3, 1)),
                       confidence=np.tile(weights*.1, 3), clip=None)
    c = fit_irradiance(n, rho*gain*.35, rho*.35, confidence=weights)
    np.testing.assert_allclose(b.coefficients, 3*a.coefficients, atol=1.e-10)
    np.testing.assert_allclose(c.coefficients, a.coefficients, atol=1.e-10)
    assert a.leverage([[0, 0, -1]])[0] > 25*np.median(a.leverage(n))
    assert a.diagnostics["weak_coverage"]


def test_rank_deficiency_is_explicit_and_prior_does_not_change_flat_color():
    n = np.tile([0, 0, 1.], (20, 1))
    rgb = np.tile([.4, .2, .15], (20, 1))
    rho = [.8, .4, .3]
    fit = fit_irradiance(n, rgb, rho)
    assert fit.diagnostics["weak_coverage"] and fit.diagnostics["rank"] == 1
    assert fit.diagnostics["condition_by_channel"] == [None]*3
    assert fit.leverage([[0, 1, 0]])[0] > 100
    np.testing.assert_allclose(fit.predict(patches()[0]), .5, atol=1.e-10)
    with pytest.raises(ValueError, match="Rank deficient"):
        fit_irradiance(n, rgb, rho, regularization=0.)
    constant = fit_irradiance(n, rgb, rho, degree=0, regularization=0.)
    assert not constant.diagnostics["weak_coverage"]
    assert constant.coefficients.shape == (1, 3)
    json.dumps(fit.diagnostics, allow_nan=False)


def test_hdr_and_unobserved_directions_are_bounded_below():
    n, _, _ = patches()
    bright = np.full((len(n), 3), 1.15)
    with pytest.raises(ValueError, match="eligible"):
        fit_irradiance(n, bright, [.5]*3)
    hdr = fit_irradiance(n, bright, [.5]*3, degree=1, clip=None)
    np.testing.assert_allclose(hdr.predict(n), 2.3)
    sel = n[:, 2] > .3
    tilted = fit_irradiance(n[sel], .8*n[sel, 2:3]*np.ones(3), [.8]*3, degree=1)
    assert not tilted.predict([[0, 0, -1]]).any()


def test_feed_independent_chart_to_diffuse_fusion():
    n, rho, light = patches()
    unseen, pattern, target = patches(35, 128)
    texture = pattern.reshape(8, 16, 3)
    shots, gains = [], []
    for level in (.67, .8, .91, 1., 1.17):
        fit = fit_irradiance(n, rho*light*level, rho)
        gains.append(fit.predict(unseen).reshape(texture.shape))
        shots.append(texture*target.reshape(texture.shape)*level)
    shots[2][::2] *= .1
    result = fuse_diffuse(np.stack(shots), np.stack(gains))
    assert result.confidence.min() > .7
    np.testing.assert_allclose(result.albedo, texture, atol=.003)


@pytest.mark.parametrize("kwargs", [
    {"degree": 3}, {"degree": True}, {"iterations": 0}, {"iterations": 33},
    {"regularization": -1}, {"regularization": np.nan}, {"regularization": True},
    {"clip": 0}, {"clip": np.inf}, {"floor": 0}, {"floor": 2}, {"confidence": 1},
    {"confidence": np.zeros(1200)}, {"confidence": np.full(1200, 1.1)},
])
def test_bad_options(kwargs):
    n, rho, gain = patches()
    with pytest.raises(ValueError):
        fit_irradiance(n, rho*gain, rho, **kwargs)


def test_large_strided_query_matches_single_block():
    n, rho, gain = patches()
    model = fit_irradiance(n, rho*gain, rho)
    large = np.tile(n, (30, 1))[::-1]
    for call in (model.predict, model.leverage):
        np.testing.assert_allclose(call(large), np.concatenate([call(n)[::-1]]*30))


def test_bad_calibration_inputs_and_predictions():
    n, rho, gain = patches()
    rgb = rho*gain
    for a, b, c in [(n[:-1], rgb, rho), (n, -rgb, rho), (n, rgb[:, :2], rho),
                    (n, rgb, rho[:-1]), (n, rgb, rho*2), (n, rgb, [.2, np.nan, .3]),
                    (n*0, rgb, rho), (n+np.inf, rgb, rho)]:
        with pytest.raises(ValueError):
            fit_irradiance(a, b, c)
    f = fit_irradiance(n, rgb, rho)
    for bad in (np.empty((0, 3)), np.zeros((3, 3)), n[:, 1:], [[1, 2, np.nan]]):
        with pytest.raises(ValueError):
            f.predict(bad)
