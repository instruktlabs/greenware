"""Lashes and stitches that follow the triangle under their root."""
from pathlib import Path
import re

import numpy as np
import pytest

from greenware.motion import rotate
from greenware.motion.attach import attach_to_surface

PAGE = Path(__file__).resolve().parents[1] / "docs/lashes-and-hair.md"
ONE = np.array([[0., 0, 0], [1, 0, 0], [0, 1, 0]])
TRI = np.array([[0, 1, 2]])


def sheet(at=0., n=5, size=.02):
    """A flat square of n by n vertices at the height `at`, facing +Z."""
    y, x = np.mgrid[0:size:n * 1j, 0:size:n * 1j]
    k = np.arange(n * n).reshape(n, n)[:-1, :-1].ravel()
    return (np.column_stack((x.ravel(), y.ravel(), np.full(n * n, at))),
            np.vstack((np.column_stack((k, k + 1, k + n + 1)), np.column_stack((k, k + n + 1, k + n)))))


def bumpy(seed=5):
    points, faces = sheet()
    points[:, 2] = .004 * np.random.default_rng(seed).uniform(size=len(points))
    return points, faces


def test_a_rigid_move_carries_root_direction_and_roll_exactly():
    points, faces = bumpy()
    rng = np.random.default_rng(11)
    roots = rng.uniform(.001, .019, (40, 3)) * [1, 1, .3]
    strands = roots[:, None] + rng.normal(size=(40, 4, 3)) * .003
    held = attach_to_surface(points, faces, roots, max_distance=.01)
    turn, move = rotate([1, 2, -.4], 73) @ rotate([0, 1, 0], 140), np.array([.3, -2, .07])
    moved, turns = held.pose(points @ turn.T + move)
    np.testing.assert_allclose(moved, roots @ turn.T + move, atol=1e-13)
    np.testing.assert_allclose(turns, np.broadcast_to(turn, (40, 3, 3)), atol=1e-9)
    got = held.carry(points @ turn.T + move, strands.reshape(-1, 3), np.arange(40).repeat(4))
    np.testing.assert_allclose(got, strands.reshape(-1, 3) @ turn.T + move, atol=1e-12)
    np.testing.assert_allclose(held.carry(points, strands.reshape(-1, 3), np.arange(40).repeat(4)),
                               strands.reshape(-1, 3), atol=1e-15)


@pytest.mark.parametrize("angle", [15, 90, 170])
def test_a_lash_on_a_flap_swings_about_its_hinge(angle):
    """The flap turns about the X axis. The lash stands .1 off it, starts .5 from the hinge and ends 2 from it."""
    held = attach_to_surface(ONE, TRI, [[.2, .5, .1]], max_distance=.2)
    assert held.height == pytest.approx([.1]) and held.triangle.tolist() == [0]
    np.testing.assert_allclose(held.samples.weights, [[.3, .2, .5]])
    a = np.radians(angle)
    posed = ONE @ rotate([1, 0, 0], angle).T
    got = held.carry(posed, [[.2, .5, .1], [.2, 2, .1]], [0, 0])
    want = [[.2, y * np.cos(a) - .1 * np.sin(a), y * np.sin(a) + .1 * np.cos(a)] for y in (.5, 2)]
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_a_stretch_moves_the_root_and_leaves_the_hair_as_it_was():
    held = attach_to_surface(ONE, TRI, [[.25, .25, .1]], max_distance=.2)
    moved, turn = held.pose(ONE * [3, 2, 1])
    np.testing.assert_allclose(moved, [[.75, .5, .1]], atol=1e-15)
    np.testing.assert_allclose(turn[0], np.eye(3), atol=1e-15)


@pytest.mark.parametrize("first", [0, 1, 2])
def test_a_slide_turns_the_hair_by_half_of_it_whichever_corner_comes_first(first):
    """A shear by s leaves a turn of atan(s / 2) when the stretch is taken out."""
    held = attach_to_surface(ONE, np.roll(TRI, first, axis=1), [[.25, .25, 0]], max_distance=.1)
    _, turn = held.pose(ONE + ONE[:, 1:2] * [.6, 0, 0])
    np.testing.assert_allclose(turn[0], rotate([0, 0, 1], -np.degrees(np.arctan(.3))), atol=1e-12)


def two_lids():
    """An upper sheet .1 mm over a lower one, and a root that belongs to the upper but lies nearer to the lower."""
    (top, faces), (low, _) = sheet(.0001), sheet(0.)
    return np.vstack((top, low)), np.vstack((faces, faces + len(top))), [[.0071, .0113, .00003]]


def test_a_root_stays_on_its_own_lid_when_the_other_is_nearer():
    points, faces, root = two_lids()
    lid = np.repeat(["upper", "lower"], len(faces) // 2)
    shut = points.copy()
    shut[:25, 2] += .004  # only the upper sheet moves
    alone = attach_to_surface(points, faces, root, max_distance=.001)
    held = attach_to_surface(points, faces, root, max_distance=.001, triangle_region=lid, root_region=["upper"])
    assert alone.triangle[0] >= len(faces) // 2 and alone.height == pytest.approx([.00003])
    assert held.triangle[0] < len(faces) // 2 and held.height == pytest.approx([-.00007])
    np.testing.assert_allclose(alone.pose(shut)[0], root, atol=1e-15)
    np.testing.assert_allclose(held.pose(shut)[0], np.array(root) + [0, 0, .004], atol=1e-15)
    numbered = attach_to_surface(points, faces, root, max_distance=.001, triangle_region=np.arange(len(faces)) // 32,
                                 root_region=[0])
    assert numbered.triangle.tolist() == held.triangle.tolist()


def test_over_an_edge_the_first_triangle_is_taken_on_split_vertices_too():
    points, faces = sheet(n=3, size=2.)
    on = [[.5, .5, 0], [.5, .5, .1], [1, 1, .1], [1, .4, .1]]  # on a diagonal, over it, over a corner and over a side
    got = attach_to_surface(points, faces, on, max_distance=.2)
    touch = [[0, 4], [0, 4], [0, 2, 3, 4, 5, 7], [0, 5]]
    assert got.triangle.tolist() == [rows[0] for rows in touch]
    split = attach_to_surface(points[faces].reshape(-1, 3), np.arange(faces.size).reshape(-1, 3), on, max_distance=.2)
    assert split.triangle.tolist() == got.triangle.tolist()
    np.testing.assert_allclose(split.samples.weights, got.samples.weights)
    for made in (got, split):
        np.testing.assert_allclose(made.height, [0, .1, .1, .1])


def test_beside_a_sharp_ridge_the_root_is_still_in_front():
    """Two walls meet at a ridge of 30 degrees. A root out along one wall's normal is behind the plane of the other."""
    lean = np.radians(15)
    ridge = np.array([[-1, 0, 0], [1, 0, 0], [0, np.sin(lean), -np.cos(lean)], [0, -np.sin(lean), -np.cos(lean)]])
    faces = np.array([[0, 1, 2], [1, 0, 3]])
    normal = np.cross(ridge[faces[:, 1]] - ridge[faces[:, 0]], ridge[faces[:, 2]] - ridge[faces[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    assert (normal[:, 2] > 0).all() and normal[0] @ normal[1] < 0
    got = attach_to_surface(ridge, faces, .1 * normal, max_distance=.2)
    assert got.triangle.tolist() == [0, 1]
    np.testing.assert_allclose(got.height, [.1, .1])


def test_bone_weights_come_from_the_place_under_the_root():
    held = attach_to_surface(ONE, TRI, [[.2, .5, .1]], max_distance=.2)
    np.testing.assert_allclose(held.samples.interpolate(np.array([[1., 0], [.5, .5], [0, 1]])), [[.4, .6]])


def test_a_neighbour_that_rolls_over_the_root_shows_when_it_is_looked_for_again():
    """The height is kept by construction. Binding the posed roots again is what finds skin that came to cover them."""
    points, faces = sheet()
    root = [[.0071, .0113, .0002]]
    held = attach_to_surface(points, faces, root, max_distance=.001)
    lifted = points + [0, 0, .003]
    again = attach_to_surface(lifted, faces, held.pose(lifted)[0], max_distance=.001)
    np.testing.assert_allclose(again.height, held.height, atol=1e-15)
    fold = points.copy()
    far = ~np.isin(np.arange(25), held.samples.vertices[0]) & (points[:, 0] < .006)
    fold[far] = np.column_stack((.014 - points[far, 0], points[far, 1], np.full(far.sum(), .0003)))
    again = attach_to_surface(fold, faces, held.pose(fold)[0], max_distance=.001)
    assert abs(again.height - held.height)[0] > .00005


def test_it_is_refused_with_the_place_and_the_next_step():
    points, faces, root = two_lids()
    lid = np.repeat(["upper", "lower"], len(faces) // 2)

    def bind(vertices=points, triangles=faces, roots=root, max_distance=.001, **more):
        return attach_to_surface(vertices, triangles, roots, max_distance=max_distance, **more)

    with pytest.raises(ValueError, match=r"root 1 is 0\.0499 from the surface, more than max_distance=0\.001.*Move"):
        bind(roots=[*root, [.01, .01, .05]])
    with pytest.raises(ValueError, match="together, or neither"):
        bind(root_region=["upper"])
    with pytest.raises(ValueError, match="no triangle with area in region 'brow', which root 0 asks for"):
        bind(triangle_region=lid, root_region=["brow"])
    with pytest.raises(ValueError, match="both hold names"):
        bind(triangle_region=lid, root_region=[1])
    with pytest.raises(ValueError, match="triangle_region needs one name or whole number for each of the 64 triangles"):
        bind(triangle_region=lid[1:], root_region=["upper"])
    with pytest.raises(ValueError, match="no triangle with area"):
        bind(ONE * [1, 0, 1], TRI, [[.5, 0, 0]])
    with pytest.raises(ValueError, match="roots must be finite"):
        bind(roots=[[0, 0, np.nan]])
    with pytest.raises(ValueError, match="max_distance must be a finite number, above 0"):
        bind(max_distance=0)
    held = bind()
    with pytest.raises(ValueError, match="vertices has 49 rows and the mesh at rest had 50"):
        held.pose(points[1:])
    flat = points.copy()
    flat[:, 1] = 0
    with pytest.raises(ValueError, match=rf"triangle {held.triangle[0]} has no area in this pose, so root 0"):
        held.pose(flat)
    with pytest.raises(ValueError, match="point 1 belongs to root 1, and there are 1 roots"):
        held.carry(points, np.zeros((2, 3)), [0, 1])
    with pytest.raises(ValueError, match="one whole number for each of the 2 points"):
        held.carry(points, np.zeros((2, 3)), [0., 0.])


def test_a_triangle_with_no_area_is_passed_over():
    points = np.vstack((ONE, [.5, 0, 0]))
    got = attach_to_surface(points, [[0, 3, 1], [0, 1, 2]], [[.5, 0, .1]], max_distance=.2)
    assert got.triangle.tolist() == [1]


def test_the_answer_keeps_its_own_copy_of_the_rest_pose():
    points, root = ONE.copy(), np.array([[.2, .5, .1]])
    held = attach_to_surface(points, TRI, root, max_distance=.2)
    points[:], root[:] = 7, 7
    np.testing.assert_allclose(held.pose(ONE)[0], [[.2, .5, .1]], atol=1e-15)


def test_the_guide_runs_and_its_figures_hold(capsys):
    names: dict = {}
    for block in re.findall(r"```python\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S):
        exec(block, names)
    assert capsys.readouterr().out
    rest, change, middle, length = (names[n] for n in ("lashes", "change", "middle", "length"))
    weights = np.linspace(0, 1, 101)
    straight = [length(rest + w * change) / length(rest) for w in weights]
    curved = [length(rest + w * change + 4 * w * (1 - w) * middle) / length(rest) for w in weights]
    assert np.abs(np.array(straight) - 1).max() == pytest.approx(.02994, abs=1e-4)
    assert np.abs(np.array(curved) - 1).max() == pytest.approx(.000114, abs=2e-6)
    lids = names["lids"]
    lid_change, lid_middle = names["two_keys"](lids(0), lids(.5), lids(1))
    assert .0125 - np.linalg.norm(lids(0) + lid_change / 2, axis=1).min() == pytest.approx(.00043, abs=1e-5)
    blink = [lids(0) + w * lid_change + 4 * w * (1 - w) * lid_middle for w in weights]
    assert min(np.linalg.norm(lid, axis=1).min() for lid in blink) > .01249
    shares = names["root_weights"](np.random.default_rng(3).dirichlet(np.ones(7), 450))
    assert ((shares > 0).sum(axis=1) == 4).all() and np.allclose(shares.sum(axis=1), 1)
    assert np.ptp(shares.reshape(30, 5, 7), axis=1).max() == 0
    at_rest, stretched, kept = names["pieces"]
    assert stretched.sum() / at_rest.sum() == pytest.approx(1.104, abs=1e-3)
    assert (stretched / at_rest).max() == pytest.approx(1.189, abs=1e-3)
    np.testing.assert_allclose(kept, at_rest)


def test_the_bare_scalp_is_counted_on_the_scalp_alone():
    """Half a square of scalp under a strip reads a half, and hair beside the head or behind it covers nothing."""
    names: dict = {"np": np}
    blocks = re.findall(r"```python\n(.*?)```", PAGE.read_text(encoding="utf-8"), re.S)
    exec(next(block for block in blocks if "def bare" in block), names)
    head, faces = sheet(n=3, size=.1)
    grows = np.ones(len(faces), bool)
    half = np.array([[-.05, -.01, .01], [.049, -.01, .01], [.049, .11, .01], [-.05, .11, .01]])  # between two points
    pair = np.array([[0, 1, 2], [0, 2, 3]])

    def bare(hair, mark=grows):
        return names["bare"](head, faces, mark, hair, pair, (0, 0, 1))

    assert bare(half) == pytest.approx(.5, abs=.011)
    assert bare(half + [.2, 0, 0]) == bare(half - [0, 0, .02]) == 1
    left = head[faces].mean(axis=1)[:, 0] < .05
    assert bare(half, left) < .05 and bare(half, ~left) > .95
