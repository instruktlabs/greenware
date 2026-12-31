"""Strips along open paths: even stations, winding, facing, UVs and the shapes that are refused."""
import runpy
from pathlib import Path

import numpy as np
import pytest

from greenware import build, geom, mesh, read
from greenware.errors import Fault

PLANT = Path(__file__).resolve().parents[1] / "tools/guide_plant.gw.py"


def test_stations_are_even_by_distance_and_skip_repeated_points():
    path = [[0, 0, 0], [0, 0, 0], [1, 0, 0], [1, 0, 0], [1, 0, 3], [1, 0, 3]]
    even = [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 0, 3]]
    np.testing.assert_allclose(geom.resample_guide(path, 5), even)
    np.testing.assert_allclose(geom.resample_guide(even[::-1], np.int64(5)), even[::-1])


def test_a_strip_faces_its_normal_with_its_width_centred_on_the_path():
    path = [[0, 0, 0], [0, 0, 1], [0, 0, 4]]
    p, faces, uv = geom.ribbon_guide(path, [0, -4, 2], half_width=[.1, .2, .01])  # the lean along the path is ignored
    np.testing.assert_allclose(p[1::2], [[.1, 0, 0], [.2, 0, 1], [.01, 0, 4]], atol=1e-12)
    np.testing.assert_allclose((p[1::2] + p[::2]) / 2, path, atol=1e-12)
    np.testing.assert_allclose(uv, [[0, 0], [1, 0], [0, .25], [1, .25], [0, 1], [1, 1]])
    a, b, c = p[faces].transpose(1, 0, 2)
    assert faces.shape == (4, 3) and (np.cross(b - a, c - a)[:, 1] < 0).all()
    assert mesh(p, faces, uv0=uv, two_sided=True).kind == "mesh"


def test_a_strip_keeps_facing_the_axis_around_an_arc():
    """On an arc in one plane the frame has a known answer: facing the center at the root, it faces it all the way."""
    t = np.linspace(0, 1.5 * np.pi, 60)
    ring = np.column_stack((np.cos(t), 0 * t, np.sin(t)))
    p, faces, _ = geom.ribbon_guide(ring, [-1, 0, 0], half_width=.1)
    a, b, c = p[faces].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    middle = p[faces].mean(axis=1) * [1, 0, 1]
    inward = -middle / np.linalg.norm(middle, axis=1)[:, None]
    np.testing.assert_allclose((normals * inward).sum(axis=1), 1, atol=1e-3)
    np.testing.assert_allclose(np.abs(p[:, 1]), .1, atol=1e-9)


def test_twist_turns_right_handed_about_the_path():
    p, _, _ = geom.ribbon_guide([[0, 0, 0], [0, 0, 1], [0, 0, 2]], [0, -1, 0], half_width=1, twist=[0, .3, .6])
    turned = [[np.cos(.3), np.sin(.3), 1], [np.cos(.6), np.sin(.6), 2]]
    np.testing.assert_allclose(p[1::2], [[1, 0, 0], *turned], atol=1e-12)


def test_a_strip_wider_than_its_bend_is_refused_where_it_folds():
    """In the plane of an arc of radius 1, the inner edge of a strip of half width w keeps going until w reaches 1."""
    t = np.linspace(0, np.pi, 40)
    ring = np.column_stack((np.cos(t), 0 * t, np.sin(t)))
    assert len(geom.ribbon_guide(ring, [0, -1, 0], half_width=.95)[1]) == 78
    # Not points 0 and 1: the strip leaves the root square to the first segment, so it bends half as much there.
    with pytest.raises(Fault, match="folds over itself between points 1 and 2") as refused:
        geom.ribbon_guide(ring, [0, -1, 0], half_width=1.05)
    assert "half_width smaller" in refused.value.next
    assert len(geom.ribbon_guide(ring, [-1, 0, 0], half_width=1.05)[1]) == 78  # across the bend any width fits


@pytest.mark.parametrize("change, words", [
    ({"normal": [0, 0, 1]}, "normal runs along the path's first step"), ({"normal": [0, 0, 0]}, "no side to face"),
    ({"normal": [0, 1]}, r"normal needs an array of shape \(3,\)"), ({"twist": np.nan}, "twist must be finite"),
    ({"half_width": 0}, "above 0, got 0.0 at point 0"),
    ({"half_width": [1, 2, 3]}, "one number or one for each of the 2 points"),
    ({"points": [[0, 0, 0], [0, 0, 1], [0, 0, 0]]}, "turns straight back at point 1"),
    ({"points": [[0, 0, 0], [0, 0, 1], [0, 0, 1]]}, "points 1 and 2 are the same place"),
    ({"points": [[1, 1, 1]] * 2}, "two places apart"), ({"points": [[0, 0, 0]]}, "two places apart"),
    ({"points": [[1j, 0, 0], [0, 1, 0]]}, "points needs real numbers"),
])
def test_a_strip_that_cannot_be_drawn_says_why(change, words):
    with pytest.raises(ValueError, match=words):
        geom.ribbon_guide(**{"points": [[0, 0, 0], [0, 0, 1]], "normal": [0, -1, 0], "half_width": .1, **change})


@pytest.mark.parametrize("count", [0, True, 1, 2.5])
def test_a_path_needs_two_stations_or_more(count):
    with pytest.raises(ValueError, match="count must be a whole number, 2 or more"):
        geom.resample_guide([[0, 0, 0], [0, 0, 1]], count)


def test_the_potted_plant_builds(workspace):
    assert set(runpy.run_path(str(PLANT))) >= {"PARAMS", "build"}
    model = read(build(program=str(PLANT), pictures=False).bundle)
    leaves = sum(len(part.indices) for part in model.group("leaves"))
    assert leaves == 31 * 2 * 31  # 31 leaves of 32 stations
    assert min(part.positions[:, 2].min() for part in model.group("leaves")) > .1
