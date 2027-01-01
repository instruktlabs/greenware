"""How much a closed body holds, and how far round it is at one place."""
import numpy as np
import pytest

from greenware.measure.proportions import enclosed_volume, girth


def tube(radius=.05, length=.4, at=(0, 0, 0), sides=64, rings=9, closed=True, dent=0.0):
    """An upright tube around `at`, its middle at half height. `dent` pulls one side in."""
    turn = np.arange(sides) * 2 * np.pi / sides
    r = radius - dent * np.exp(-((turn - np.pi) / .4) ** 2)
    z = np.linspace(-length / 2, length / 2, rings)
    points = np.array([(a, b, h) for h in z for a, b in zip(r * np.cos(turn), r * np.sin(turn))])
    k, n = np.meshgrid(np.arange(rings - 1) * sides, np.arange(sides), indexing="ij")
    a, b = (k + n).ravel(), (k + (n + 1) % sides).ravel()
    faces = np.vstack((np.column_stack((a, b, b + sides)), np.column_stack((a, b + sides, a + sides))))
    if closed:
        points = np.vstack((points, [[0, 0, z[0]], [0, 0, z[-1]]]))
        low, top = np.arange(sides), np.arange(sides) + (rings - 1) * sides
        faces = np.vstack((faces, np.column_stack((np.roll(low, -1), low, np.full(sides, len(points) - 2))),
                           np.column_stack((top, np.roll(top, -1), np.full(sides, len(points) - 1)))))
    return points + at, faces


def together(*bodies):
    points, faces, count = [], [], 0
    for p, f in bodies:
        points.append(p)
        faces.append(f + count)
        count += len(p)
    return np.vstack(points), np.vstack(faces)


def polygon(radius, sides=64):
    return 2 * sides * radius * np.sin(np.pi / sides)


@pytest.mark.parametrize("where", [(0, 0, 0), (40, -7, 3)])
def test_a_tube_holds_its_section_times_its_length_wherever_it_stands(where):
    points, faces = tube(at=where)
    assert enclosed_volume(points, faces) == pytest.approx(.4 * 32 * .05 ** 2 * np.sin(np.pi / 32), rel=1e-9)


def test_a_seam_is_closed_and_separate_pieces_add_up():
    one = tube()
    split = one[0][one[1]].reshape(-1, 3), np.arange(one[1].size).reshape(-1, 3)  # every corner its own vertex
    alone = enclosed_volume(*one)
    assert enclosed_volume(*split) == pytest.approx(alone)
    assert enclosed_volume(*together(one, tube(at=(1, 0, 0)))) == pytest.approx(2 * alone)


def test_an_open_surface_has_no_volume_and_says_where_it_is_open():
    with pytest.raises(ValueError, match=r"128 open edges, the first near \(-0\.0499, -0\.00245, -0\.2\)"):
        enclosed_volume(*tube(closed=False))
    points, faces = tube()
    with pytest.raises(ValueError, match="face inwards"):
        enclosed_volume(points, faces[:, ::-1])
    faces = faces.copy()
    faces[5] = faces[5, ::-1]  # one triangle turned over opens its three sides
    with pytest.raises(ValueError, match="3 open edges"):
        enclosed_volume(points, faces)


@pytest.mark.parametrize("height", [0, .013, .05])  # on a ring of vertices, between two, and on another ring
def test_a_tube_is_as_far_round_as_its_section(height):
    got = girth(*tube(), at=(.01, 0, height), along=(0, 0, 3))
    assert got.tape == pytest.approx(polygon(.05)) == got.outline
    assert got.area == pytest.approx(32 * .05 ** 2 * np.sin(np.pi / 32))
    np.testing.assert_allclose(got.centre, [0, 0, height], atol=1e-9)
    np.testing.assert_allclose(got.points[:, 2], height, atol=1e-12)


def test_it_measures_the_limb_the_point_is_in_and_not_the_one_beside_it():
    legs = together(tube(.05, at=(-.08, 0, 0)), tube(.07, at=(.08, 0, 0)))
    left, right = (girth(*legs, at=(x, 0, .01), along=(0, 0, 1)) for x in (-.08, .08))
    assert left.tape == pytest.approx(polygon(.05)) and right.tape == pytest.approx(polygon(.07))
    with pytest.raises(ValueError, match=r"no closed outline goes around \(0, 0, 0\.01\).*nearest is centred on \(0\.08"):
        girth(*legs, at=(0, 0, .01), along=(0, 0, 1))


def test_a_tape_bridges_a_hollow_that_the_outline_follows():
    got = girth(*tube(dent=.03, sides=256), at=(0, 0, .01), along=(0, 0, 1))
    assert got.tape < polygon(.05, 256) < got.outline


def test_a_sleeve_open_at_both_ends_still_has_a_girth_and_a_split_one_does_not():
    points, faces = tube(closed=False)
    assert girth(points, faces, at=(0, 0, .01), along=(0, 0, 1)).tape == pytest.approx(polygon(.05))
    split = faces[points[faces][:, :, 0].mean(axis=1) < .0498]
    with pytest.raises(ValueError, match="the surface is open"):
        girth(points, split, at=(0, 0, .01), along=(0, 0, 1))


def test_a_slanted_cut_is_square_to_the_direction_it_was_given():
    along = np.array([0, np.sin(.5), np.cos(.5)])
    got = girth(*tube(), at=(0, 0, 0), along=along)
    assert np.ptp(got.points @ along) < 1e-12
    assert got.area == pytest.approx(32 * .05 ** 2 * np.sin(np.pi / 32) / np.cos(.5), rel=1e-6)


def test_it_refuses_a_direction_with_no_length_and_a_height_with_nothing():
    with pytest.raises(ValueError, match="along"):
        girth(*tube(), at=(0, 0, 0), along=(0, 0, 0))
    with pytest.raises(ValueError, match="nothing crosses"):
        girth(*tube(), at=(0, 0, 9), along=(0, 0, 1))


def test_a_search_finds_each_measure_of_a_figure_with_its_arguments():
    from greenware.guide.catalog import entries_by_id
    from greenware.ops.discover import discover

    entry = entries_by_id()["technique:figure-families"]
    for made in ("bends.region_bends", "proportions.enclosed_volume", "proportions.girth"):
        assert discover(query=made.partition(".")[2]).matches[0]["id"] == "technique:figure-families", made
        assert f"{made}(" in str(entry["contract"]), made
