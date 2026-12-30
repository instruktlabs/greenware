"""A product silhouette can constrain reusable controls without a shared topology."""

from dataclasses import replace

import numpy as np
import pytest

from greenware.measure.silhouette import SilhouetteView, fit_silhouette

pytest.importorskip("scipy")


def fixture():
    # Asymmetric, mitred control panel. Screen coordinates use y-up here.
    points = np.array(
        [
            [-2, -1, 0],
            [2, -1, 0.1],
            [2, 0.4, 0.2],
            [1.52, 0.87, 0],
            [-2, 1.51, 0],
            [0, 0.14, -0.3],
        ]
    )
    modes = np.zeros((3, *points.shape))
    modes[0, 1:3, 0] = 0.52
    modes[1, 3:5, 1] = [0.32, 0.41]
    modes[2, 2:4, 2] = [0.37, 0.27]
    a = np.linspace(0, 2 * np.pi, 37, endpoint=False)
    d = np.column_stack((np.cos(a), np.sin(a)))
    goal = np.array([0.82, -0.66, 0.371])
    target = points + np.einsum("i,ijk->jk", goal, modes)
    views = []
    for angle in [0, 1.06, -0.8]:
        u, v = np.cos(angle), np.sin(angle)
        camera = np.array(
            [[103 * u, 0.0, 103 * v, 0], [0, 107.0, 0.0, 7.0], [-v, 0, u, 4.5]]
        )
        x = target @ camera[:, :3].T + camera[:, 3]
        xy = x[:, :2] / x[:, 2, None]
        # Target sample order and count need not match the edited mesh.
        views.append(SilhouetteView(camera, xy[[0, 4, 3, 2, 1]], d))
    return points, modes, goal, target, views


def test_recovers_unknown_panel_controls_and_checks_an_unseen_direction():
    p, b, w, t, views = fixture()
    original = p.copy()
    result = fit_silhouette(p, b, views[:2])
    assert result.converged
    np.testing.assert_allclose(result.weights, w, atol=1e-6)
    np.testing.assert_allclose(result.points, t, atol=1e-6)
    assert np.abs(result.before).max() > 5.0
    assert np.abs(result.after).max() < 1e-6
    assert len(result.indices) == 2
    np.testing.assert_array_equal(original, p)
    cam = views[2].camera
    view = result.points @ cam[:, :3].T + cam[:, 3]
    xy = view[:, :2] / view[:, 2, None]
    axis = views[2].directions.T
    np.testing.assert_allclose(
        (xy @ axis).max(0), (views[2].outline @ axis).max(0), atol=1e-6
    )


def test_orthographic_patch_locked_edit_and_sparse_confidence():
    p, b, w, t, _views = fixture()
    camera = np.eye(3, 4)
    camera[2] = [0, 0, 0, 1]
    view = SilhouetteView(
        camera,
        t[[2, 1, 3], :2],
        np.array([[6.0, 0.0], [0, -2]]),
        vertices=np.array([1, 2, 3]),
        confidence=np.array([1.0, 0.0]),
    )
    fit = fit_silhouette(p, b, [view], lower=0, upper=[0.42, 1, 1])
    np.testing.assert_allclose(fit.weights, [0.42, 0, 0])
    assert fit.indices[0].tolist() == [1, 1]
    assert fit.after[0][0] == pytest.approx(0.52 * (0.42 - w[0]))
    assert fit.after[0][1] == 0
    regular = fit_silhouette(p, b, [view], regularization=4.0)
    assert 0 < regular.weights[0] < fit.weights[0]
    np.testing.assert_allclose(regular.weights[1:], 0)


def test_adversarial_unused_vertex_cannot_flip_active_patch():
    p, b, _, _, views = fixture()
    b[2, 5, 2] = 100
    with pytest.raises(ValueError, match="depth"):
        fit_silhouette(p, b, [views[0]])
    view = replace(views[0], vertices=[0, 1, 2, 3, 4])
    fit = fit_silhouette(p, b, [view], max_evaluations=1)
    assert 5 not in fit.indices[0]
    assert fit.evaluations == 1 and not fit.converged


@pytest.mark.parametrize(
    "change",
    [
        {"camera": np.eye(3)},
        {"camera": np.full((3, 4), np.nan)},
        {"outline": []},
        {"directions": np.zeros((5, 2))},
        {"directions": [[False, True]]},
        {"vertices": [2, -1]},
        {"vertices": [6]},
        {"vertices": [2.3]},
        {"vertices": []},
        {"confidence": [0.0] * 37},
        {"confidence": [-1.0] * 37},
        {"confidence": [0.2] * 36},
    ],
)
def test_invalid_view(change):
    p, b, _, _, views = fixture()
    with pytest.raises(ValueError):
        fit_silhouette(p, b, [replace(views[0], **change)])


@pytest.mark.parametrize(
    "args",
    [
        {"max_evaluations": True},
        {"max_evaluations": 0},
        {"regularization": -0.1},
        {"regularization": np.inf},
        {"lower": 1},
        {"upper": -1},
        {"upper": -2, "lower": -2},
        {"lower": [-2, -1]},
        {"upper": [2, np.nan, 2]},
        {"regularization": "1"},
    ],
)
def test_rejects_invalid_limits(args):
    p, b, _, _, views = fixture()
    with pytest.raises(ValueError):
        fit_silhouette(p, b, views, **args)


@pytest.mark.parametrize(
    "value",
    [
        np.zeros((0, 6, 3)),
        np.zeros((1, 6, 2)),
        np.full((1, 6, 3), np.nan),
        np.zeros((2, 3)),
    ],
)
def test_bad_basis(value):
    p, b, _, _, views = fixture()
    with pytest.raises(ValueError):
        fit_silhouette(p, value, views)
    with pytest.raises(ValueError, match="At least"):
        fit_silhouette(p, b, [])
