"""Charts of a patch, and values carried from one mesh to another through them."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from greenware.measure.patch import disk_chart, extract_patch, sample_chart


def cone(n, height=1.):
    turn = np.arange(n) * (2 * np.pi / n)
    ring = np.stack([np.cos(turn), np.sin(turn), np.zeros(n)], 1)
    return np.vstack([ring, [0, 0, height]]), np.stack([np.arange(n), (np.arange(n) + 1) % n, np.full(n, n)], 1)


def disk(turns, rings):
    """A flat unit disk whose spokes stand at `turns`."""
    n = len(turns)
    spoke = np.column_stack((np.cos(turns), np.sin(turns)))
    points = np.vstack([[[0, 0]], *(spoke * r for r in np.linspace(0, 1, rings + 1)[1:])])
    a, b = np.arange(n) + 1, (np.arange(n) + 1) % n + 1
    faces = [np.column_stack((np.zeros(n, int), a, b))]
    for k in range(rings - 1):
        faces += [np.column_stack((a, a + n, b + n)) + k * n, np.column_stack((a, b + n, b)) + k * n]
    return np.column_stack((points, np.zeros(len(points)))), np.vstack(faces)


def torus(n=6, m=5):
    i, j = np.divmod(np.arange(n * m), m)
    a, b = i * 2 * np.pi / n, j * 2 * np.pi / m
    points = np.column_stack(((3 + np.cos(b)) * np.cos(a), (3 + np.cos(b)) * np.sin(a), np.sin(b)))
    right, up = (i + 1) % n * m + j, i * m + (j + 1) % m
    both = (i + 1) % n * m + (j + 1) % m
    here = np.arange(n * m)
    return points, np.vstack((np.column_stack((here, right, both)), np.column_stack((here, both, up))))


UNEVEN = np.array([0, .3, .5, 1.6, 1.7, 2.9, 3.05, 4.4, 5.6])


def test_a_round_flat_patch_keeps_its_own_coordinates_however_its_edge_is_divided():
    points, faces = disk(UNEVEN, 3)
    np.testing.assert_allclose(disk_chart(points, faces, points[:, :2]), points[:, :2], atol=1e-12)


def test_two_meshes_of_one_surface_agree_on_a_value_and_its_place():
    donor, donor_faces = disk(np.arange(24) * np.pi / 12, 6)
    target, target_faces = disk(UNEVEN, 4)
    slope = donor @ [.3, -.8, 0] + 2
    found = sample_chart(disk_chart(donor, donor_faces, donor[:, :2]), donor_faces,
                         disk_chart(target, target_faces, target[:, :2]) * .99)
    assert found.covered.all()
    np.testing.assert_allclose(found.interpolate(donor), target * .99, atol=1e-12)
    np.testing.assert_allclose(found.interpolate(slope), target * .99 @ [.3, -.8, 0] + 2, atol=1e-12)


def test_an_edge_that_steps_back_is_evened_out_and_nothing_turns_over():
    points, faces = disk(np.arange(24) * np.pi / 12, 4)
    plane = points[:, :2].copy()
    edge = np.arange(len(points) - 24, len(points))
    turn = np.arange(24) * np.pi / 12
    turn[5] = turn[4] - .02  # one vertex runs back past the one before it
    plane[edge] = np.column_stack((np.cos(turn), np.sin(turn)))
    corners = disk_chart(points, faces, plane)[faces]
    a, b = corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
    assert (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] > 0).all()
    turn[4:16] = turn[15:3:-1]
    plane[edge] = np.column_stack((np.cos(turn), np.sin(turn)))
    with pytest.raises(ValueError, match="doubles back"):
        disk_chart(points, faces, plane)


def test_a_point_outside_the_donor_is_a_miss_and_never_a_value():
    points, faces = cone(32, 2.)
    chart = disk_chart(points, faces, points[:, :2])
    found = sample_chart(chart, faces, [[0, 0], [1.7, 0], [.4, -.3], [np.cos(np.pi / 32), np.sin(np.pi / 32)]])
    assert found.covered.tolist() == [True, False, True, False]  # the last lies between the circle and its polygon
    height = found.interpolate(points[:, 2], outside=-5)
    np.testing.assert_allclose(height[[0, 1, 3]], [2, -5, -5])
    assert np.isnan(found.interpolate(points)[1]).all()
    with pytest.raises(ValueError, match="values needs one number or one row for each vertex"):
        found.interpolate(np.ones(2))


def test_long_triangles_are_found_though_their_centres_are_far_away():
    """A fan of short triangles crowds one corner, so the long triangle's centre is never among the nearest."""
    turn = np.linspace(0, .5, 60)
    points = np.vstack(([[0, 0]], np.column_stack((np.cos(turn), np.sin(turn))) * .1, [[0, 50.]]))
    faces = np.vstack((np.column_stack((np.zeros(59, int), np.arange(1, 60), np.arange(2, 61))), [[0, 60, 61]]))
    query = np.random.default_rng(3).dirichlet(np.ones(3), 40) @ points[[0, 60, 61]]
    found = sample_chart(points, faces, query)
    assert found.covered.all()
    np.testing.assert_allclose(found.interpolate(points), query, atol=1e-9)


def test_the_answer_does_not_depend_on_the_order_of_vertices_and_triangles():
    points, faces = disk(UNEVEN, 3)
    points[:, 2] = np.cos(points[:, 0] * 2)
    query = points[::2, :2] * .8
    want = sample_chart(disk_chart(points, faces, points[:, :2]), faces, query).interpolate(points)
    order = np.random.default_rng(8).permutation(len(points))
    turned = np.argsort(order)[faces[::-1, ::-1]]
    moved = points[order]
    chart = disk_chart((moved[:, [2, 0, 1]] + 3) * .009, turned, moved[:, :2])
    np.testing.assert_allclose(sample_chart(chart, turned, query).interpolate(moved), want, atol=1e-11)


def test_the_largest_piece_is_taken_with_its_own_vertex_numbers():
    points, faces = cone(24)
    rivet, rivet_faces = cone(5)
    both, rows = np.vstack([points, rivet + 3]), np.vstack([rivet_faces + len(points), faces])
    p, f, ids = extract_patch(both, rows, np.ones(len(both), bool))
    np.testing.assert_array_equal(p, points)
    np.testing.assert_array_equal(ids[f], faces)
    same, twins = np.vstack([points, points]), np.vstack([faces + len(points), faces])
    assert extract_patch(same, twins, np.ones(len(same), bool))[2].max() < len(points)  # of two equals, the first
    with pytest.raises(ValueError, match="no whole triangle"):
        extract_patch(both, rows, np.arange(len(both)) % 2 == 0)


POINTS, FACES = cone(7)


@pytest.mark.parametrize("points, faces, words", [
    (np.vstack((POINTS, POINTS + 5)), np.vstack((FACES, FACES + 8)), "separate pieces"),
    (np.vstack((POINTS, [[0, 0, 9]])), FACES, "vertex 8 is in no triangle"),
    (POINTS, np.vstack((FACES, [[7, 0, 4]])), "more than two triangles meet at the edge 0 to 7"),
    (POINTS, np.vstack((FACES[:2], FACES[2:3, ::-1], FACES[3:])), "face opposite ways at the edge"),
    (POINTS, np.vstack((FACES, [[0, k + 1, k] for k in range(1, 6)])), "closed and has no outer edge"),
    (np.vstack((POINTS, POINTS[1:] + 2)), np.vstack((FACES, np.where(FACES == 0, 0, FACES + 7))), "itself at vertex 0"),
    (disk(UNEVEN, 3)[0][1:] * 1, disk(UNEVEN, 3)[1][9:] - 1, "has 2 open edges and needs one"),
])
def test_what_is_not_one_disk_is_refused_with_the_reason(points, faces, words):
    with pytest.raises(ValueError, match=words):
        disk_chart(points, faces, points[:, :2] + .01)


def test_a_closed_ring_beside_a_disk_does_not_pass_for_one_disk():
    """Vertices, less edges, plus triangles add up to 1 for a disk, and for a disk and a torus together."""
    ring, ring_faces = torus()
    points, faces = np.vstack((POINTS, ring + 20)), np.vstack((FACES, ring_faces + len(POINTS)))
    with pytest.raises(ValueError, match="separate pieces"):
        disk_chart(points, faces, points[:, :2])


@pytest.mark.parametrize("plane, words", [
    (POINTS[:, :2] + 2, "does not go round the projection's origin once"),
    (POINTS[:, :2] - POINTS[0, :2], "origin on the patch's outer edge"),
    (POINTS[:3, :2], "one place for each of the 8 positions, got 3"),
])
def test_a_plane_that_cannot_line_a_chart_up_is_refused(plane, words):
    with pytest.raises(ValueError, match=words):
        disk_chart(POINTS, FACES, plane)


def test_a_flat_triangle_is_named_in_the_mesh_and_in_the_chart():
    points = POINTS.copy()
    points[2] = points[1]
    with pytest.raises(ValueError, match="triangle 1 has no area"):
        disk_chart(points, FACES, POINTS[:, :2])
    chart = np.array([[0, 0], [1, 0], [0, 1], [2, 2.]])
    with pytest.raises(ValueError, match="triangle 2 of the chart is flat or turned over"):
        sample_chart(chart, [[0, 1, 2], [1, 3, 2], [0, 2, 1]], [[.2, .2]])


def test_one_triangle_is_a_disk():
    points = np.array([[1, 0, .2], [0, 1, .4], [-1, -1, .7]])
    chart = disk_chart(points, [[0, 1, 2]], points[:, :2])
    found = sample_chart(chart, [[0, 1, 2]], np.vstack([chart, chart.mean(0)]))
    np.testing.assert_allclose(found.interpolate(points), np.vstack([points, points.mean(0)]), atol=1e-10)
