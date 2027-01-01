"""A normal map is read through the UVs, as glTF reads it, and compared with the surface it stands for."""
from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from greenware.measure import normal_maps
from greenware.measure.normal_maps import normal_map_agreement
from greenware.motion import rotate

pytest.importorskip("igl")

CORNERS = np.array([(-.5, 0, -.5), (.5, 0, -.5), (.5, 0, .5), (-.5, 0, .5)])
PLATE = [(0, 1, 2), (0, 2, 3)]
FRONT = np.tile([0., -1, 0], (4, 1))
# The UV at the plate's bottom left, bottom right, top right and top left corner.
UPRIGHT = [(0, 1), (1, 1), (1, 0), (0, 0)]
LAYOUTS = {"upright": UPRIGHT, "upside_down": [(0, 0), (1, 0), (1, 1), (0, 1)],
           "mirrored": [(1, 1), (0, 1), (0, 0), (1, 0)], "quarter_turn": [(1, 1), (1, 0), (0, 0), (0, 1)]}


def dome(x, z, tall=.05):
    """Height of a round dome in the middle of the plate, and its slope to the right and upwards."""
    d = np.maximum(np.hypot(x, z), 1e-9)
    fall = -tall * np.pi / .35 * np.sin(np.pi * d / .35) * (d < .35)
    return tall * (1 + np.cos(np.pi * d / .35)) * (d < .35), fall * x / d, fall * z / d


def ridges(x, z):
    """Upright ridges, which lean to the sides and never up."""
    return .01 * np.sin(20 * x), .2 * np.cos(20 * x), np.zeros_like(x)


def picture(shape=dome, n=256):
    """The shape as a map: red above 128 where it faces right, green above 128 where it faces the first row."""
    x, down = np.meshgrid((np.arange(n) + .5) / n - .5, (np.arange(n) + .5) / n - .5)
    _, right, up = shape(x, -down)
    v = np.stack([-right, -up, np.ones_like(x)], -1)
    return np.rint(127.5 + 127.5 * v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.uint8)


def solid(shape=dome, n=96):
    """The shape as real triangles, standing out towards the front."""
    x, z = [k.ravel() for k in np.meshgrid(np.linspace(-.5, .5, n + 1), np.linspace(-.5, .5, n + 1))]
    a = (np.arange(n)[:, None] * (n + 1) + np.arange(n)).ravel()
    return np.c_[x, -shape(x, z)[0], z], np.concatenate([np.c_[a, a + 1, a + n + 2], np.c_[a, a + n + 2, a + n + 1]])


def flipped(image, *channels):
    image = image.copy()
    for k in channels:
        image[..., k] = 255 - image[..., k]
    return image


def compared(image, shape=dome, uv=UPRIGHT, **options):
    return normal_map_agreement(CORNERS, PLATE, FRONT, uv, image, *solid(shape), **{"max_distance": .15, **options})


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_right_map_agrees_however_its_uvs_are_turned(layout):
    got = compared(picture(), uv=LAYOUTS[layout])
    assert min(got.agree, got.red, got.green) > .99
    assert got.strength == pytest.approx(1, abs=.02)
    assert got.missed == 0 and got.compared + got.flat == 20_000
    # The dome leans 4 degrees or more over a ring. Its area, out of the whole plate's:
    steepest, tan4 = .05 * np.pi / .35, math.tan(math.radians(4))
    inner = .35 / np.pi * math.asin(tan4 / steepest)
    assert got.compared / 20_000 == pytest.approx(np.pi * ((.35 - inner) ** 2 - inner ** 2), abs=.005)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_flipped_green_channel_is_told_from_a_right_one(layout):
    got = compared(flipped(picture(), 1), uv=LAYOUTS[layout])
    assert got.red > .99 and got.green < .01
    assert got.agree == pytest.approx(.25, abs=.02)  # only where the dome leans almost straight to one side


def test_a_flipped_red_channel_and_a_dent_are_told_too():
    got = compared(flipped(picture(), 0))
    assert got.red < .01 and got.green > .99
    got = compared(flipped(picture(), 0, 1))
    assert max(got.agree, got.red, got.green) < .01


def test_ridges_that_run_one_way_cannot_tell_green():
    for image in (picture(ridges), flipped(picture(ridges), 1)):
        got = compared(image, ridges)
        assert got.red > .99 and math.isnan(got.green)


def test_a_level_map_leans_nowhere():
    for image in (np.full((8, 8, 3), (128, 128, 255), np.uint8), np.full((8, 8, 3), (.5, .5, 1.))):
        got = compared(image)
        assert (got.agree, got.red, got.green, got.strength) == (0, .5, .5, 0)


def test_a_map_of_another_place_is_right_about_as_often_as_not():
    got = compared(np.roll(picture(), 128, axis=(0, 1)))
    assert got.agree < .6 and .3 < got.red < .7 and .3 < got.green < .7


def test_strength_is_the_depth_of_the_relief():
    half = picture(lambda x, z: dome(x, z, .025))
    got = compared(half)
    assert got.agree > .99 and got.strength == pytest.approx(.5, abs=.02)
    assert compared(half, normal_scale=2).strength == pytest.approx(1, abs=.02)


def test_the_answer_moves_with_the_meshes_and_takes_fractions_and_alpha():
    turn, points = rotate([1, 2, 3], 70), solid()
    image = np.dstack((picture() / 255, np.ones((256, 256))))
    got = normal_map_agreement(CORNERS @ turn.T + 4, PLATE, FRONT @ turn.T, UPRIGHT, image, points[0] @ turn.T + 4,
                               points[1], max_distance=.15)
    assert min(got.agree, got.red, got.green) > .99 and got.strength == pytest.approx(1, abs=.02)


def test_a_coarse_column_with_bumps_round_it():
    """12 flat sides with smooth normals, seen against a round column with bumps, so the plain mesh itself bends."""
    def turned(radius, sides, rows):
        a, z = [k.ravel() for k in np.meshgrid(np.arange(sides + 1) / sides, np.linspace(0, 1, rows + 1))]
        angle = 2 * np.pi * a
        round_ = np.c_[np.cos(angle), np.sin(angle), 0 * a]
        k = (np.arange(rows)[:, None] * (sides + 1) + np.arange(sides)).ravel()
        faces = np.concatenate([np.c_[k, k + 1, k + sides + 2], np.c_[k, k + sides + 2, k + sides + 1]])
        return round_ * radius(a, z)[:, None] + np.c_[0 * z, 0 * z, z], faces, round_, np.c_[a, 1 - z]

    def bumps(a, z):
        return .2 + .004 * np.sin(2 * np.pi * 9 * a) * np.sin(2 * np.pi * 6 * z)

    plain, faces, normals, uv = turned(lambda a, z: np.full(a.shape, .2), 12, 1)
    n = 256
    a, down = np.meshgrid((np.arange(n) + .5) / n, (np.arange(n) + .5) / n)
    around = .004 * 2 * np.pi * 9 * np.cos(2 * np.pi * 9 * a) * np.sin(2 * np.pi * 6 * (1 - down)) / (2 * np.pi * .2)
    up = .004 * 2 * np.pi * 6 * np.sin(2 * np.pi * 9 * a) * np.cos(2 * np.pi * 6 * (1 - down))
    v = np.stack([-around, -up, np.ones_like(a)], -1)
    image = np.rint(127.5 + 127.5 * v / np.linalg.norm(v, axis=-1, keepdims=True)).astype(np.uint8)
    detail = turned(bumps, 288, 192)[:2]
    right = normal_map_agreement(plain, faces, normals, uv, image, *detail, max_distance=.03)
    wrong = normal_map_agreement(plain, faces, normals, uv, flipped(image, 1), *detail, max_distance=.03)
    assert min(right.agree, right.red, right.green) > .93
    assert wrong.red > .93 and wrong.green < .07


def test_places_without_an_answer_are_counted():
    points, faces = solid()
    left = faces[points[faces][:, :, 0].mean(axis=1) < 0]
    got = normal_map_agreement(CORNERS, PLATE, FRONT, UPRIGHT, picture(), points, left, max_distance=.15)
    assert got.missed == pytest.approx(10_000, abs=200) and got.green > .99


@pytest.mark.parametrize("change, said", [
    ({"image": np.zeros((8, 8), np.uint8)}, "height map has to be turned"),
    ({"image": np.zeros((8, 8, 3), np.int64)}, "uint8 values or fractions"),
    ({"image": np.full((8, 8, 3), -1.)}, "as 0 to 1"),
    ({"uv": UPRIGHT[:3]}, "uv needs an array"),
    ({"uv": [(0, 0)] * 4}, "UVs have area"),
    ({"normals": np.zeros((4, 3))}, "triangle 0 has normals"),
    ({"normals": -FRONT}, "facing the same way"),
    ({"positions": CORNERS * 0}, "no area"),
    ({"positions": CORNERS + [0, 9, 0]}, "nowhere within max_distance=0.15"),
    ({"detail_positions": solid(lambda x, z: (x * 0, x, z))[0]}, "check that this is the detailed mesh"),
    ({"max_distance": 0}, "max_distance must be"),
    ({"normal_scale": 0}, "normal_scale must be"),
    ({"least_deg": 90}, "least_deg must be"),
    ({"samples": 5}, "samples must be"),
])
def test_a_refusal_says_what_to_change(change, said):
    points, faces = solid()
    given = dict(positions=CORNERS, triangles=PLATE, normals=FRONT, uv=UPRIGHT, image=picture(n=64),
                 detail_positions=points, detail_triangles=faces, max_distance=.15)
    with pytest.raises(ValueError, match=said):
        normal_map_agreement(**{**given, **change})


def test_the_module_says_it_is_experimental():
    text = ast.get_docstring(ast.parse(Path(normal_maps.__file__).read_text(encoding="utf-8")))
    assert "Experimental: names and results may change between releases." in text
