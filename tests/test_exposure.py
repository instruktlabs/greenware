"""How open a place is, checked against ceilings and walls whose share of the sky is known."""
import numpy as np
import pytest

pytest.importorskip("igl")
from greenware.measure.exposure import exposure


def panel(height=0.):
    return (np.array([[-10., -10, height], [10, -10, height], [10, 10, height], [-10, 10, height]]),
            np.array([[0, 1, 2], [0, 2, 3]]))


UP = {"sites": [[0, 0, 0]], "normals": [[0, 0, 4]]}


@pytest.mark.parametrize("half_angle", [20, 45, 70])
def test_a_round_ceiling_hides_the_square_of_the_sine_of_its_half_angle(half_angle):
    turn = np.arange(96) * 2 * np.pi / 96
    reach = np.tan(np.radians(half_angle))
    points = np.vstack(([[0, 0, 1]], np.column_stack((reach * np.cos(turn), reach * np.sin(turn), np.ones(96)))))
    faces = np.column_stack((np.zeros(96, int), np.arange(96) + 1, (np.arange(96) + 1) % 96 + 1))
    got = exposure(points, faces, **UP, radius=100, bias=1e-6, samples=20000)
    assert got.visibility[0] == pytest.approx(np.cos(np.radians(half_angle)) ** 2, abs=.004)
    np.testing.assert_allclose(got.bent, [[0, 0, 1]], atol=.01)
    assert got.clearance[0] == pytest.approx(1, abs=.001)


def test_an_open_place_sees_everything_and_keeps_its_normal():
    got = exposure(*panel(), **UP, radius=2., bias=.005)
    assert got.visibility.tolist() == [1] and got.bent.tolist() == [[0, 0, 1]] and np.isinf(got.clearance[0])
    assert not any(a.flags.writeable for a in (got.visibility, got.bent, got.clearance))


def test_half_a_ceiling_hides_half_and_turns_the_open_direction_away():
    points, faces = panel(.011)
    points[points[:, 0] < 0, 0] = 0
    got = exposure(points, faces, [[0, 0, 0], [0, 0, .02]], [[0, 0, 1], [0, 0, 1]], radius=1, bias=.01, samples=2048)
    np.testing.assert_allclose(got.visibility, [.5, 1], atol=.005)
    assert got.bent[0, 0] < -.4 and abs(got.bent[0, 1]) < .005
    large = exposure(points * 1000, faces, **UP, radius=1000, bias=10., samples=2048)
    np.testing.assert_allclose(large.visibility, got.visibility[:1])
    np.testing.assert_allclose(large.clearance, got.clearance[:1] * 1000)


def test_a_place_with_no_opening_falls_back_to_its_normal():
    box = np.array([[x, y, z] for x in (-1., 1) for y in (-1, 1) for z in (-1, 1)])
    faces = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6],
             [0, 6, 4], [1, 5, 7], [1, 7, 3]]
    got = exposure(box, faces, **UP, radius=100, bias=.001)
    assert got.visibility.tolist() == [0] and got.bent.tolist() == [[0, 0, 1]]


def test_what_is_far_away_counts_less_and_past_the_radius_nothing():
    points, faces = panel(.8)
    sites, normals = np.zeros((301, 3)), np.tile([0., 0, 1], (301, 1))
    near = exposure(points, faces, sites, normals, radius=1, bias=.01, samples=1024)
    assert .7 < near.visibility[0] < 1
    np.testing.assert_allclose(near.visibility, near.visibility[0])  # in a full batch or a short one
    past = exposure(points, faces, sites, normals, radius=.75, bias=.01)
    assert np.isinf(past.clearance).all() and (past.visibility == 1).all()


def test_a_triangle_without_area_blocks_nothing():
    points, faces = panel(.4)
    line = np.vstack((points, [[0, 0, .1], [1, 0, .1], [2, 0, .1]]))
    with_line = exposure(line, np.vstack((faces, [[4, 5, 6]])), **UP, radius=2, bias=.005)
    assert with_line.visibility[0] == pytest.approx(exposure(points, faces, **UP, radius=2, bias=.005).visibility[0])


@pytest.mark.parametrize("change, words", [
    ({"samples": 16}, "samples must be a whole number, from 32 to 65536"), ({"samples": True}, "samples"),
    ({"radius": 0.}, "radius must be a finite number, above 0"), ({"radius": np.inf}, "radius"),
    ({"bias": 0.}, "bias must be a finite number, above 0 and below 1"), ({"bias": 1.}, "bias"),
    ({"sites": [[0, 1, 2], [1, 1, 0]]}, r"normals needs an array of shape \(2, 3\)"),
    ({"normals": [[0, 0, 0]]}, "normals row 0 has no direction"),
    ({"vertices": panel()[0] * np.nan}, "vertices must be finite"), ({"triangles": [[0, 1, 4]]}, "uses vertex 4"),
])
def test_a_refusal_names_the_value(change, words):
    points, faces = panel(.8)
    with pytest.raises(ValueError, match=words):
        exposure(**{"vertices": points, "triangles": faces, **UP, "bias": .01, "radius": 1., **change})
