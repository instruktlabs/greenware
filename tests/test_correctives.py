"""What a pose does to a surface, checked against deformations whose answer is known by hand."""
import numpy as np
import pytest

from greenware.motion.correctives import area_change, deformation_error, principal_stretches, regional_residuals

BIND = np.array([[0., 0, 0], [2, 1, 0], [1, 3, 0], [-1, 2, 0]])
FACES = np.array([[0, 1, 2], [2, 3, 0], [1, 2, 0]])


def turn(angle, axis):
    a, b, c = np.roll(np.eye(3), axis, axis=0)
    return np.outer(a, a) + np.cos(angle) * (np.outer(b, b) + np.outer(c, c)) + np.sin(angle) * (
        np.outer(c, b) - np.outer(b, c))


def test_moving_and_turning_is_no_stretch():
    posed = BIND @ turn(.7, 0) @ turn(-2.1, 1) + [8, 9, 10]
    np.testing.assert_allclose(principal_stretches(BIND, posed, FACES), 1)
    np.testing.assert_allclose(area_change(BIND, posed, FACES), 1)


@pytest.mark.parametrize("scale", [.3, 1., 4.])
def test_scaling_by_s_stretches_by_s_and_multiplies_area_by_its_square(scale):
    posed = BIND * scale @ turn(1.2, 2)
    np.testing.assert_allclose(principal_stretches(BIND, posed, FACES), scale)
    np.testing.assert_allclose(area_change(BIND, posed, FACES), scale ** 2)


@pytest.mark.parametrize("shear", [.1, 1., 3.])
def test_a_shear_keeps_the_area_and_stretches_by_the_textbook_amounts(shear):
    """x + k y stretches by sqrt(1 + k²/4) + k/2 one way and by one over that the other."""
    posed = BIND + BIND[:, 1:2] * [shear, 0, 0]
    largest = np.sqrt(1 + shear ** 2 / 4) + shear / 2
    np.testing.assert_allclose(principal_stretches(BIND, posed @ turn(.4, 0), FACES), [[1 / largest, largest]] * 3)
    np.testing.assert_allclose(area_change(BIND, posed, FACES), 1)


def test_a_collapse_in_the_pose_shows_and_a_flat_triangle_at_rest_has_no_answer():
    rest = [[0., 0, 0], [1, 0, 0], [0, 1, 0]]
    posed = [[2., 1, 0], [3, 1, 0], [2, 1, 0]]
    faces = [[0, 1, 2], [1, 1, 0]]
    ratios = principal_stretches(rest, posed, faces)
    np.testing.assert_allclose(ratios[0], [0, 1], atol=1e-15)
    assert np.isnan(ratios[1]).all()
    assert area_change(rest, posed, faces)[0] == 0 and np.isnan(area_change(rest, posed, faces)[1])
    assert np.isnan(principal_stretches(rest, posed, faces[:1], minimum_area=.5)).all()  # its area is just that
    assert principal_stretches(rest, posed, np.zeros((0, 3), int)).shape == (0, 2)


def test_the_error_names_its_worst_frame_and_vertex():
    reference = np.zeros((4, 5, 3))
    candidate = reference.copy()
    candidate[2, 3] = [3, 0, 4]
    candidate[0, 1] = [0, 1, 0]
    got = deformation_error(reference, candidate)
    assert (got["maximum"], got["frame"], got["vertex"]) == (5, 2, 3)
    assert got["rms"] == pytest.approx(np.sqrt(26 / 20)) and got["p95"] == pytest.approx(1.2)
    assert deformation_error(reference, reference)["maximum"] == 0


def test_a_region_keeps_its_vertices_as_they_move_and_one_stray_does_not_sway_it():
    rest = np.array([[.1, 0, 0], [0, .1, 0], [0, 0, .1], [9, 0, 0]])
    posed = rest + [10, 0, 2]
    corrected = posed + [[1, 2, 0], [1, 2, 0], [60, -10, 75], [-2, 0, 0]]
    moves, counts = regional_residuals(rest, posed, corrected, [[0, 0, 0], [9, 0, 0], [10, 0, 2]], radius=.1)
    np.testing.assert_allclose(moves[:2], [[1, 2, 0], [-2, 0, 0]])
    assert counts.tolist() == [3, 1, 0] and np.isnan(moves[2]).all()
    moves, counts = regional_residuals(rest, posed, corrected, np.zeros((0, 3)), radius=.1)
    assert moves.shape == (0, 3) and counts.shape == (0,)


@pytest.mark.parametrize("call, words", [
    (lambda: area_change(BIND, BIND[:-1], FACES), r"posed needs an array of shape \(4, 3\)"),
    (lambda: area_change(BIND, BIND, [[-1, 1, 2]]), "triangles row 0 uses vertex -1, and there are 4 vertices"),
    (lambda: principal_stretches(BIND, BIND, FACES, minimum_area=-1),
     "minimum_area must be a finite number, 0 or more"),
    (lambda: principal_stretches(BIND * np.nan, BIND, FACES), "bind must be finite"),
    (lambda: deformation_error(BIND, BIND), r"reference needs an array of shape \(n, n, 3\)"),
    (lambda: deformation_error(BIND[None], BIND[None, :2]), r"candidate needs an array of shape \(1, 4, 3\)"),
    (lambda: regional_residuals(BIND, BIND, BIND, [[0, 0, 0]], radius=0), "radius must be a finite number, above 0"),
    (lambda: regional_residuals(BIND, BIND, BIND, [0, 0, 0], radius=1), r"centres needs an array of shape \(n, 3\)"),
])
def test_a_refusal_names_the_value(call, words):
    with pytest.raises(ValueError, match=words):
        call()
