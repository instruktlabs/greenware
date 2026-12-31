"""Opening a fold that is too sharp, within a distance, and leaving the rest of the patch alone."""
import numpy as np
import pytest

from greenware.measure.patch import soften_folds


def spiked():
    points = np.array([[x, y, 0.] for y in range(9) for x in range(9)])
    points[40, 2] = 2.5
    faces = [row for k in range(72) if k % 9 < 8 for row in ([k, k + 1, k + 10], [k, k + 10, k + 9])]
    return points, np.array(faces), np.ones(len(points), bool)


def normals(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    cross = np.cross(b - a, c - a)
    return cross / np.linalg.norm(cross, axis=1, keepdims=True)


def test_the_reported_angle_is_the_angle_the_sheet_was_folded_to():
    for bend in (10, 60, 120):
        turn = np.radians(bend)
        points = np.array([[0, 0, 0], [0, 1, 0], [-1, .5, 0], [np.cos(turn), .5, np.sin(turn)]])
        got = soften_folds(points, [[0, 1, 2], [1, 0, 3]], np.ones(4, bool), angle_deg=90, distance=1)
        assert got.peak_before == pytest.approx(bend) and got.steps == 0  # every vertex is on the outer edge


def test_a_spike_comes_down_and_only_near_itself():
    points, faces, free = spiked()
    kept = points.copy()
    got = soften_folds(points, faces, free, angle_deg=50, distance=.6)
    assert np.array_equal(points, kept) and free.all()  # the arrays given are not written to
    assert got.steps and got.peak_after < got.peak_before
    move = np.linalg.norm(got.positions - points, axis=1)
    assert got.max_move == move.max() and 0 < got.max_move <= .6 + 1e-10
    far = np.abs(points[:, :2] - 4).sum(axis=1) >= 6
    assert np.array_equal(points[far], got.positions[far])
    assert ((normals(got.positions, faces) * normals(points, faces)).sum(axis=1) > 0).all()  # none turned over


def test_what_needs_nothing_or_may_not_move_stays_as_it_is():
    points, faces, free = spiked()
    held = soften_folds(points, faces, ~free, angle_deg=5, distance=1)
    assert np.array_equal(held.positions, points) and not held.steps
    points[40, 2] = 0
    flat = soften_folds(points, faces, free, angle_deg=2, distance=1)
    assert np.array_equal(flat.positions, points) and not flat.steps
    single = soften_folds([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], [True] * 3, angle_deg=5, distance=.1)
    assert single.peak_after == 0


@pytest.mark.parametrize("change", [{"angle_deg": 0}, {"angle_deg": 180}, {"distance": 0}, {"distance": np.nan},
                                    {"distance": False}, {"iterations": 0}, {"iterations": 1.5}, {"iterations": 1001}])
def test_a_control_out_of_range_is_named(change):
    with pytest.raises(ValueError, match=next(iter(change))):
        soften_folds(*spiked(), **({"angle_deg": 42, "distance": .6} | change))


def test_a_mask_of_numbers_and_a_triangle_without_area_are_refused():
    points, faces, free = spiked()
    with pytest.raises(ValueError, match="movable needs True or False"):
        soften_folds(points, faces, free.astype(int), angle_deg=50, distance=.3)
    points[0] = points[1]
    with pytest.raises(ValueError, match="has no area"):
        soften_folds(points, faces, free, angle_deg=50, distance=.3)
