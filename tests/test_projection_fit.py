"""Joint perspective adjustment with fixed cameras and independent validation."""

import numpy as np
import pytest

from greenware.measure.projection_fit import fit_projections

pytest.importorskip("scipy")


def fixture():
    rng = np.random.default_rng(72103)
    x = rng.normal(size=(60, 3)) * [0.68, 0.7, 0.54]
    b = rng.normal(size=(4, len(x), 3)) * 0.156
    matrices = []
    for angle in [0.0, 1.23, -0.75]:
        a, c = np.sin(angle), np.cos(angle)
        intrinsics = np.array([[1600, 0, 450], [0, 1470, 250], [0, 0, 1]])
        camera = intrinsics @ np.array(
            [[c, 0, a, 0.33], [0, -1, 0, -0.2], [a, 0, -c, 7.0]]
        )
        matrices.extend([camera] * len(x))
    x, b, M = np.tile(x, (3, 1)), np.tile(b, (1, 3, 1)), np.stack(matrices)
    u = np.array([0.55, -0.21, -0.34, 0.33])
    live = x + np.tensordot(u, b, axes=1)
    p = (M[:, :, :3] @ live[:, :, None])[:, :, 0] + M[:, :, 3]
    return x, b, M, p[:, :2] / p[:, 2:], u


def test_recover_from_two_views_predict_third():
    p, b, M, img, want = fixture()
    score = np.ones(len(p))
    score[-60:] = 0.0
    result = fit_projections(
        p, b, M, img, limits=1.0, confidence=score, regularization=0.0001
    )
    assert result.converged
    np.testing.assert_allclose(result.coefficients, want, atol=1e-6)
    assert np.max(np.abs(result.residuals[-60:])) < 0.0001
    assert np.linalg.norm(result.initial) > 100.0
    img[-60:] += 100.0
    other = fit_projections(
        p, b, M, img, limits=np.ones(len(b)), confidence=score, regularization=0.0001
    )
    np.testing.assert_allclose(result.coefficients, other.coefficients, atol=1e-9)
    np.testing.assert_allclose(other.residuals[-60:], -100.0, atol=0.0001)
    for x in (result.coefficients, result.initial, result.residuals):
        assert not x.flags.writeable


def test_adjusting_bounds_and_contamination():
    p, b, M, img, want = fixture()
    a = fit_projections(p, b, M, img, limits=[0.1, 1.0, 1.0, 1.0])
    assert abs(a.coefficients[0] - 0.1) < 1e-8
    assert np.linalg.norm(a.initial) > np.linalg.norm(a.residuals)
    img[0::8] += 100.0
    robust = fit_projections(p, b, M, img, limits=1, soft_px=1.0)
    linear = fit_projections(p, b, M, img, limits=1, soft_px=1e6)
    assert np.linalg.norm(robust.coefficients - want) < 0.005
    assert np.linalg.norm(linear.coefficients - want) > 0.04
    assert not fit_projections(p, b, M, img, limits=1.0, iterations=1).converged


def test_invalid():
    p, b, M, img, _ = fixture()
    for opts in (
        {"limits": True},
        {"limits": np.zeros(4)},
        {"limits": [1, 2]},
        {"iterations": 0},
        {"soft_px": np.nan},
        {"regularization": 0.0},
        {"confidence": np.zeros(len(p))},
        {"confidence": np.ones(2)},
        {"confidence": -np.ones(len(p))},
        {"confidence": np.full(len(p), np.inf)},
        {"points": p.T},
        {"image": img[::2]},
        {"basis": b[:, :, 1:]},
        {"cameras": M[0]},
        {"limits": 1e5},
        {"cameras": M * -1},
    ):
        args = {"points": p, "basis": b, "cameras": M, "image": img, "limits": 1.0}
        with pytest.raises(ValueError):
            fit_projections(**{**args, **opts})
