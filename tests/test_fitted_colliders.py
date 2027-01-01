"""A few capsules along a bent bar, a few boxes along a strap, and a few boxes in a flat plate."""
from itertools import combinations
import math

import numpy as np
import pytest
import shapely

import greenware
from greenware import Asset, loft, sweep
from greenware.draw.mesh import place
from greenware.geom import profile_circle
from greenware.measure import colliders
from greenware.measure.colliders import fill_outline, fit_boxes, fit_capsules
from greenware.measure.fit import collider_fit


def drawn(shape):
    made = greenware.draw(shape)
    return made.positions, made.indices


def arc(points, radius=.1, degrees=180.):
    turn = np.radians(np.linspace(0, degrees, points))
    return np.column_stack((radius * np.cos(turn), np.zeros(points), radius * np.sin(turn)))


def line(piece):
    """A capsule's own line, between the middles of its round ends, and its radius."""
    radius, length = piece["shape"].params["radius"], piece["shape"].params["length"]
    ends = np.array([[0, 0, radius, 1], [0, 0, length - radius, 1]]) @ place(piece["at"], piece["turn"]).T
    return ends[0, :3], ends[1, :3], radius


def strays(pieces, path, radii):
    """At each path point, the distance to the nearest line plus the difference between the two radii."""
    out = np.full(len(path), np.inf)
    for a, b, radius in map(line, pieces):
        way = b - a
        t = np.clip((path - a) @ way / (way @ way), 0, 1)
        out = np.minimum(out, np.linalg.norm(path - a - t[:, None] * way, axis=1) + np.abs(radii - radius))
    return out


@pytest.mark.parametrize("end", [(0, 0, .3), (0, 0, -.3), (.3, 0, 0), (.1, -.2, .2)])
def test_a_straight_bar_is_one_capsule_with_its_tips_on_the_ends(end):
    path = np.linspace((0, 0, 0), end, 4)
    (one,) = fit_capsules(path, .02, within=.002)
    assert one["shape"].params["length"] == pytest.approx(.3, abs=1e-5)
    points = drawn(one["shape"])[0] @ place(one["at"], one["turn"])[:3, :3].T + one["at"]
    for tip in path[[0, -1]]:
        assert np.linalg.norm(points - tip, axis=1).min() < 2e-6
    (past,) = fit_capsules(path, .02, within=.002, round_ends=True)
    assert past["shape"].params["length"] == pytest.approx(.34, abs=1e-5)


@pytest.mark.parametrize("within", [.001, .003, .006])
def test_a_half_ring_takes_as_few_pieces_as_its_bend_allows(within):
    path = arc(37)  # a point every 5 degrees
    steps = next(k for k in range(36, 0, -1) if .1 * (1 - math.cos(math.radians(2.5 * k))) <= within)
    got = fit_capsules(path, .01, within=within, round_ends=True)
    assert len(got) == math.ceil(36 / steps)
    assert strays(got, path, np.full(37, .01)).max() <= within + 2e-6
    straps = fit_boxes(path, (.03, .01), within=within)
    assert len(straps) == math.ceil(36 / steps)


def test_no_other_choice_of_points_gives_fewer_or_closer():
    for k in range(6):
        mixed = np.sin(np.arange(32.).reshape(8, 4) ** 2 + 7 * k)  # uneven bends, the same on every system
        path, radii = np.cumsum(.01 + .02 * mixed[:, :3], axis=0), .013 + .003 * mixed[:, 3]

        def worst(stops):
            far = 0
            for i, j in zip(stops, stops[1:]):
                way = path[j] - path[i]
                t = np.clip((path[i:j + 1] - path[i]) @ way / (way @ way), 0, 1)
                off = np.linalg.norm(path[i:j + 1] - path[i] - t[:, None] * way, axis=1)
                far = max(far, ((radii[i:j + 1] + off).max() - (radii[i:j + 1] - off).min()) / 2)
            return far

        every = [(0, *some, 7) for n in range(7) for some in combinations(range(1, 7), n)]
        fits = [(len(stops) - 1, worst(stops)) for stops in every if worst(stops) <= .006]
        got = fit_capsules(path, radii, within=.006, round_ends=True)
        assert len(got) == min(fits)[0]
        assert strays(got, path, radii).max() <= min(fits)[1] + 2e-6


def test_a_horn_gets_thinner_capsules_and_a_ring_closes():
    t = np.linspace(0, 1, 40)
    horn, radii = np.column_stack((.3 * t, 0 * t, .15 * t * t)), .04 - .03 * t
    got = fit_capsules(horn, radii, within=.005, round_ends=True)
    sizes = [line(p)[2] for p in got]
    assert sizes == sorted(sizes, reverse=True) and 2 <= len(got) <= 5
    assert strays(got, horn, radii).max() <= .005 + 2e-6
    ring = arc(49, degrees=360)
    closed = [fit_capsules(path, .01, within=.003, closed=True) for path in (ring[:-1], ring)]
    assert closed[0] == closed[1]
    ends = [line(p)[:2] for p in closed[0]]
    for (_, stop), (start, _) in zip(ends, ends[1:] + ends[:1]):
        np.testing.assert_allclose(stop, start, atol=3e-6)


def test_the_pieces_go_straight_into_an_asset_and_stand_for_the_drawn_part():
    path, asset = arc(37), Asset("hoop")
    hoop = asset.part(sweep(profile_circle(.01, sides=32), path), group="hoop", material="steel")
    pieces = fit_capsules(path, .01, within=.002)
    for k, piece in enumerate(pieces):
        asset.collider(**piece, name=f"hoop_{k}", on=hoop)
    got = collider_fit(pieces, *drawn(sweep(profile_circle(.01, sides=32), path)))
    assert max(s.out for s in got.shapes) < .0025 and got.off < .003
    assert got.worst < .002 + .01 * (math.sqrt(2) - 1) + .0005  # a round end leaves the rim of a flat one bare


def test_boxes_round_a_corner_meet_at_its_outer_edge():
    path = [(0, 0, 0), (.3, 0, 0), (.3, .2, 0)]
    got = collider_fit(fit_boxes(path, (.04, .02), within=.001), *drawn(sweep((.04, .02), path)))
    assert len(got.shapes) == 2 and max(s.out for s in got.shapes) == 0 == got.worst


@pytest.mark.parametrize("up", [None, (1, 0, 0)])
def test_boxes_turn_with_the_strap_that_sweep_draws(up):
    t = np.linspace(0, 1, 30)
    path = np.column_stack((.2 * np.sin(2 * t), .25 * (1 - np.cos(2 * t)), .5 * t))
    got = collider_fit(fit_boxes(path, (.05, .01), within=.004, up=up), *drawn(sweep((.05, .01), path, up=up)))
    assert max(s.out for s in got.shapes) < .008 and got.worst < .008 and len(got.shapes) < 12


def plate_boxes(pieces):
    out = []
    for p in pieces:
        x, y, _ = p["shape"].params["size"]
        corners = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]]) / 2
        out.append(shapely.Polygon((corners @ place(None, p["turn"])[:3, :3].T + p["at"])[:, :2]))
    return out


@pytest.mark.parametrize("turn", [0, 36.87, 90])
@pytest.mark.parametrize("outline, sizes", [
    ([(0, 0), (.4, 0), (.4, .2), (0, .2)], [(.2, .4)]),
    ([(0, 0), (.4, 0), (.4, .06), (.06, .06), (.06, .3), (0, .3)], [(.06, .3), (.06, .4)]),
    ([(0, 0), (.3, 0), (.3, .3), (.25, .3), (.25, .05), (.05, .05), (.05, .3), (0, .3)], [(.05, .3)] * 3),
])
def test_a_plate_with_square_corners_is_filled_exactly(outline, sizes, turn):
    outline = np.array(outline) @ place(None, (0, 0, turn))[:2, :2].T
    got = fill_outline(outline, .02, within=.005)
    assert len(got) == len(sizes)
    np.testing.assert_allclose(sorted(sorted(p["shape"].params["size"][:2]) for p in got), sizes, atol=3e-6)
    assert shapely.Polygon(outline).symmetric_difference(shapely.union_all(plate_boxes(got))).area < 1e-6


@pytest.mark.parametrize("within", [.03, .01])
def test_a_round_top_is_filled_within_the_distance_asked_for(within):
    turn = np.arange(48) * 2 * np.pi / 48
    top = np.column_stack((np.cos(turn), np.sin(turn))) * .3
    got = fill_outline(top, .03, within=within)
    boxes, plate = plate_boxes(got), shapely.Polygon(top)
    assert 2 <= len(got) <= 12
    assert max(shapely.distance(plate, shapely.points(c)) for b in boxes for c in b.exterior.coords) <= within + 3e-6
    assert plate.difference(shapely.union_all([b.buffer(within + 3e-6, quad_segs=64) for b in boxes])).area < 1e-9


@pytest.mark.parametrize("axis", ["+z", "-y", "+x"])
def test_a_plate_stands_where_loft_draws_it(axis):
    ell = [(0, 0), (.4, 0), (.4, .06), (.06, .06), (.06, .3), (0, .3)]
    got = collider_fit(fill_outline(ell, .02, within=.005, axis=axis), *drawn(loft([ell], .02, axis=axis)))
    assert max(s.out for s in got.shapes) < 2e-5 and got.worst < 2e-5


def test_what_cannot_be_fitted_says_where_and_what_to_change(monkeypatch):
    bar = [(0, 0, 0), (0, 0, .1), (0, 0, .3)]
    with pytest.raises(ValueError, match="radius changes by 0.02 between path points 1 and 2.*Add points"):
        fit_capsules(bar, [.01, .01, .03], within=.005)
    with pytest.raises(ValueError, match="too short.*round_ends=True"):
        fit_capsules(bar[:2], .06, within=.005)
    with pytest.raises(ValueError, match="path points 1 and 2 are in the same place"):
        fit_capsules([(0, 0, 0), (1, 0, 0), (1, 0, 0)], .01, within=.005)
    with pytest.raises(ValueError, match="radius needs one size, or one for each of the 3"):
        fit_capsules(bar, [.01, .01], within=.005)
    with pytest.raises(ValueError, match="radius must be 0.0005 or more"):
        fit_capsules(bar, .0001, within=.005)
    with pytest.raises(ValueError, match="no box follows the bar from path point 1 to 2 within 0.005"):
        fit_boxes(bar, [(.02, .02), (.02, .02), (.06, .02)], within=.005)
    with pytest.raises(ValueError, match="without crossing themselves"):
        fill_outline([(0, 0), (1, 1), (1, 0), (0, 1)], .02, within=.01)
    monkeypatch.setattr(colliders, "PIECES", 3)  # 64, which takes some seconds to reach
    with pytest.raises(ValueError, match="more than 3 boxes"):
        turn = np.arange(64) * 2 * np.pi / 64
        fill_outline(np.column_stack((np.cos(turn), np.sin(turn))), .02, within=.02)
