"""The experimental camera and picture fits, held to cameras and moves that are known.

The pictures of points here are made with NumPy alone, or with the module that Greenware's own pictures are checked by."""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
import pytest

from greenware.errors import Fault
from greenware.measure.landmarks import similarity
from greenware.measure.resection import fit_pinhole
from greenware.view import camera as views

ROOT = Path(__file__).resolve().parents[1]
LENS = {"focal": (1220.0, 1130.0), "principal": (490.0, 300.0)}


def looking(eye, target) -> tuple[np.ndarray, np.ndarray]:
    """The rotation and place of a camera at `eye`, Z up: its rows are right, down and forward."""
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(forward, right), forward]), np.asarray(eye, float)


def photographed(points, turn, eye, focal=LENS["focal"], principal=LENS["principal"]) -> np.ndarray:
    across, down, deep = turn @ (np.asarray(points) - eye).T
    return np.column_stack([focal[0] * across / deep + principal[0], focal[1] * down / deep + principal[1]])


def cloud(count: int, seed: int = 4) -> np.ndarray:
    return np.random.default_rng(seed).uniform(-1, 1, (count, 3))


def turned_by(a, b) -> float:
    """The angle between two rotations, in degrees."""
    return math.degrees(math.acos(min(1.0, (np.trace(a @ b.T) - 1) / 2)))


EYE = [2.6, -5.1, 1.9]


@pytest.mark.parametrize("unit", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize("away", [0.0, 4e3])
def test_a_known_camera_is_recovered_in_any_unit_and_place(unit, away):
    turn, eye = looking(EYE, [0.1, 0, 0.2])
    points = cloud(12)
    seen = photographed(points, turn, eye)
    fit = fit_pinhole((points + away) * unit, seen, **LENS)
    assert turned_by(fit.rotation, turn) < 1e-4 and np.linalg.det(fit.rotation) == pytest.approx(1)
    np.testing.assert_allclose(fit.center / unit - away, eye, atol=1e-5)
    np.testing.assert_allclose(fit.project((points + away) * unit)[:, :2], seen, atol=1e-4)
    depth = (points - eye) @ turn[2]
    np.testing.assert_allclose(fit.project((points + away) * unit)[:, 2] / unit, depth, atol=1e-5)


def test_noise_in_the_marks_moves_the_camera_as_little_as_it_should():
    """Many noisy fits: right on average, and as scattered as the marks allow, by the slopes of a hand-made camera."""
    turn, eye = looking(EYE, [0, 0, 0])
    points, noise = cloud(30), np.random.default_rng(8)
    exact = photographed(points, turn, eye)
    # How the marks move when the camera moves by 1e-6 in each direction, or turns by that about each axis.
    slopes = []
    for i in range(6):
        nudge = np.eye(6)[i] * 1e-6
        x, y, z = nudge[3:]
        small = np.eye(3) + np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        slopes.append((photographed(points, small @ turn, eye + nudge[:3]) - exact).ravel() / 1e-6)
    slopes = np.array(slopes).T
    expected = np.sqrt(np.diag(np.linalg.inv(slopes.T @ slopes)))[:3] * 0.8
    centres = [fit_pinhole(points, exact + noise.normal(0, 0.8, exact.shape), **LENS, soft_px=50).center for _ in range(200)]
    assert np.all(np.abs(np.mean(centres, axis=0) - eye) < 4 * expected / 200 ** 0.5)
    np.testing.assert_allclose(np.std(centres, axis=0), expected, rtol=0.2)


def test_wrong_marks_lose_their_say_and_held_back_ones_have_none():
    turn, eye = looking(EYE, [0, 0, 0])
    points = cloud(40)
    exact = photographed(points, turn, eye)
    marked = exact.copy()
    marked[::10] += [140, -90]
    kept = np.ones(40)
    kept[1] = 0
    marked[1] += 500
    fit = fit_pinhole(points, marked, **LENS, confidence=kept, soft_px=1)
    np.testing.assert_allclose(fit.center, eye, atol=0.01)
    assert fit.weights[::10].max() < 0.02 and fit.weights[1] == 0 and np.delete(fit.weights, [0, 1, 10, 20, 30]).min() > 0.5
    np.testing.assert_allclose(fit.residuals[1], -500, atol=2)
    plain = fit_pinhole(points, marked, **LENS, confidence=kept, soft_px=1e6)
    assert np.linalg.norm(plain.center - eye) > 10 * np.linalg.norm(fit.center - eye)


def test_a_wrong_focal_length_moves_the_camera_and_can_still_fit():
    """What the guide warns of."""
    turn, eye = looking([0.4, -30, 1], [0, 0, 0])
    points = cloud(20)
    seen = photographed(points, turn, eye, (3000, 3000))
    fit = fit_pinhole(points, seen, focal=2400, principal=LENS["principal"])
    assert np.linalg.norm(fit.residuals, axis=1).max() < 1.5
    assert np.linalg.norm(fit.center) == pytest.approx(30 * 0.8, rel=0.02)


@pytest.mark.parametrize("given, cause", [
    ({"points": cloud(5), "image": np.zeros((5, 2))}, "5 points count, and the fit needs at least 6"),
    ({"image": np.zeros((7, 2))}, "8 points are paired with 7"),
    ({"points": cloud(8)[:, :2]}, "points has the shape (8, 2)"),
    ({"points": cloud(8) * [1, 1, 0]}, "lie in one plane"),
    ({"points": np.ones((8, 3))}, "at one place"),
    ({"image": np.arange(16.0).reshape(8, 2)}, "fall on one line in the picture"),
    ({"image": np.full((8, 2), np.nan)}, "image holds something other than finite numbers"),
    ({"points": [[0, 0, 0], [1, 1]]}, "points holds something other than finite numbers"),
    ({"focal": 0}, "focal is not a focal length"),
    ({"focal": [1, 2, 3]}, "focal is not a focal length"),
    ({"principal": 5}, "principal is not a point"),
    ({"soft_px": True}, "soft_px is not a positive number"),
    ({"confidence": np.ones(3)}, "confidence does not give each point one weight"),
    ({"confidence": -np.ones(8)}, "confidence does not give each point one weight"),
    ({"confidence": [1, 1, 1, 0, 0, 0, 0, 0]}, "3 points count"),
])
def test_what_cannot_fix_a_camera_is_refused(given, cause):
    turn, eye = looking(EYE, [0, 0, 0])
    good = {"points": cloud(8), "image": photographed(cloud(8), turn, eye), **LENS}
    with pytest.raises(Fault, match=re.escape(cause)) as caught:
        fit_pinhole(**{**good, **given})
    assert caught.value.next.strip()


def test_a_point_behind_the_fitted_camera_is_named():
    turn, eye = looking(EYE, [0, 0, 0])
    fit = fit_pinhole(cloud(8), photographed(cloud(8), turn, eye), **LENS)
    with pytest.raises(Fault, match="point 1 is not in front"):
        fit.project([[0, 0, 0], np.multiply(EYE, 2)])


def scaled_turn(scale: float, degrees: float) -> np.ndarray:
    a = math.radians(degrees)
    return scale * np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def test_a_known_move_turn_and_scale_is_recovered_past_wrong_marks():
    rng = np.random.default_rng(6)
    source, turn, move = rng.uniform(0, 400, (30, 2)), scaled_turn(1.7, 25), np.array([31.0, -12.0])
    exact = source @ turn.T + move
    target = exact + rng.normal(0, 0.2, exact.shape)
    target[:4] += [90, 60]
    kept = np.ones(30)
    kept[29] = 0
    target[29] += 1000
    fit = similarity(source, target, confidence=kept, soft_px=0.5)
    np.testing.assert_allclose(fit.project(source), exact, atol=0.5)
    assert fit.scale == pytest.approx(1.7, abs=2e-3)
    assert fit.weights[:4].max() < 0.02 and fit.weights[29] == 0 and np.abs(fit.residuals[29] + 1000).max() < 2


def test_no_nearby_move_has_a_lower_cost():
    """The answer is a lowest point of the cost it claims to lower, which has only one."""
    rng = np.random.default_rng(9)
    source, target = rng.uniform(0, 100, (12, 2)), rng.uniform(0, 100, (12, 2))
    say = rng.uniform(0.2, 1, 12)
    fit = similarity(source, target, confidence=say, soft_px=2)

    def cost(cos, sin, x, y):
        off = source @ np.array([[cos, sin], [-sin, cos]]) + [x, y] - target
        return say @ (np.sqrt(4 + (off ** 2).sum(axis=1)) - 2)

    best = np.array([fit.matrix[0, 0], fit.matrix[1, 0], *fit.matrix[:, 2]])
    for direction in np.vstack([np.eye(4), -np.eye(4), rng.normal(size=(20, 4))]):
        assert cost(*(best + direction * [1e-4, 1e-4, 1e-2, 1e-2])) > cost(*best)


def test_a_warp_lands_pixels_where_whole_pixel_moves_put_them():
    picture = np.random.default_rng(2).integers(1, 255, (20, 30, 3), dtype=np.uint8)
    square = np.array([[0, 0], [30, 0], [30, 20], [0, 20]], float)
    moved = similarity(square, square + [5, 3]).warp(picture, (40, 26))
    assert np.array_equal(moved[3:23, 5:35], picture) and moved.sum() == picture.sum()
    double = similarity(square, square * 2).warp(picture, (60, 40), nearest=True)
    assert np.array_equal(double, np.kron(picture, np.ones((2, 2, 1), np.uint8)))
    quarter = similarity(square, np.column_stack([20 - square[:, 1], square[:, 0]])).warp(picture, (20, 30), nearest=True)
    assert np.array_equal(quarter, np.rot90(picture, -1))


SQUARE = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)


@pytest.mark.parametrize("call, cause", [
    (lambda: similarity(SQUARE, SQUARE[:, ::-1]), "no turn and scale lays these points over the others"),
    (lambda: similarity(SQUARE * 0 + .1, SQUARE), "at one place"),
    (lambda: similarity(SQUARE, SQUARE * 0 + .1), "at one place"),
    (lambda: similarity(SQUARE[:1], SQUARE[:1]), "needs at least 2"),
    (lambda: similarity(SQUARE, SQUARE, soft_px=0), "soft_px"),
    (lambda: similarity(SQUARE, SQUARE).warp(np.zeros((4, 4, 4), np.uint8), (4, 4)), "not a grey or RGB picture"),
    (lambda: similarity(SQUARE, SQUARE).warp(np.zeros((4, 4)), (4, 4)), "not a grey or RGB picture"),
    (lambda: similarity(SQUARE, SQUARE).warp(np.zeros((4, 4), np.uint8), 4), "size is not"),
    (lambda: similarity(SQUARE, SQUARE).warp(np.zeros((4, 4), np.uint8), (4, 40000)), "1 to 32,766 pixels"),
])
def test_what_cannot_line_up_is_refused(call, cause):
    with pytest.raises(Fault, match=re.escape(cause)) as caught:
        call()
    assert caught.value.next.strip()


def test_the_guides_examples_run_and_its_view_sees_the_marks(capsys):
    """The view the guide makes is checked against the camera module that Greenware draws and measures with."""
    text = (ROOT / "docs/landmarks.md").read_text(encoding="utf-8")
    names: dict = {}
    for block in re.findall(r"```python\n(.*?)```", text, re.S):
        exec(block, names)
    view = names["view"]
    for corner, mark in zip(names["corners"], names["marks"]):
        x, y, _ = views.project(view, corner)
        assert math.dist((2 * x, 2 * y), mark) < 1.5
        clip = views.clip_matrix(view, 0.1, 100) @ [*corner, 1.0]
        assert (clip[0] / clip[3] + 1) / 2 * 800 == pytest.approx(x) and (1 - clip[1] / clip[3]) / 2 * 600 == pytest.approx(y)
    np.testing.assert_allclose(names["camera"].center, [1.1, -1.9, 1.0], atol=0.03)
    assert names["fit"].scale == pytest.approx(2) and np.allclose(names["fit"].matrix[:, 2], [15, 0])
    assert (names["moved"][21:119, 36:234] == [200, 60, 40]).all()
    assert capsys.readouterr().out
