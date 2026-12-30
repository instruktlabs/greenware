"""Open paths, root frames, sheet winding and arc-length UVs."""
import numpy as np
import pytest

from greenware import geom, mesh
from greenware.geom.guides import read_guides


def test_duplicate_knots_and_equal_station_spacing(tmp_path):
    file = tmp_path / "leaf.json"
    file.write_text('{"leaf":[[0,0,0],[0,0,0],[1,0,0],[1,0,0],[1,0,3],[1,0,3]]}', encoding="utf-8-sig")
    points = read_guides(file, samples=5)["leaf"]
    np.testing.assert_equal(points, [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 0, 2], [1, 0, 3]])
    np.testing.assert_equal(geom.resample_guide(points[::-1], np.int64(5)), points[::-1])


@pytest.mark.parametrize("content", [
    '[]', '{}', '{"x": 3}', '{" ": []}', '{"x":[[0,0,0],[1,0,0]],"x":[[0,0,0],[1,0,0]]}',
    '{"x":[[0,1],[2,3]]}', '{"x":[[0,1,2]]}', '{"x":[[1,2,3],[1,2,3]]}',
    '{"x":[[0,0,0],[0,NaN,0]]}', '{"x":[[0,0,0],["1",0,0]]}',
])
def test_invalid_guide_files(tmp_path, content):
    file = tmp_path / "bad.json"
    file.write_text(content)
    with pytest.raises(ValueError):
        read_guides(file)


def test_winding_width_taper_and_uv():
    points = [[0, 0, 0], [0, 0, 1], [0, 0, 4]]
    p, faces, uv = geom.ribbon_guide(points, [0, -4, 2], half_width=[.1, .2, .01])
    np.testing.assert_allclose(p[1::2], [[.1, 0, 0], [.2, 0, 1], [.01, 0, 4]], atol=1.e-12)
    np.testing.assert_allclose(.5*(p[1::2]+p[::2]), points)
    np.testing.assert_allclose(uv, [[0, 0], [1, 0], [0, .25], [1, .25], [0, 1], [1, 1]])
    a, b, c = p[faces].transpose(1, 0, 2)
    cross = np.cross(b-a, c-a)
    assert (cross[:, 1] < 0).all()
    assert mesh(p, faces, uv0=uv, two_sided=True) is not None


def test_parallel_transport_across_vertical_and_roll():
    t = np.linspace(-1, 1, 41)
    points = np.column_stack([t**2, t*0, t])
    p, _, _ = geom.ribbon_guide(points, [0, -1, 0], half_width=.1)
    edges = p[1::2]-p[::2]
    assert np.all((edges[1:]*edges[:-1]).sum(axis=1) > 0)
    np.testing.assert_allclose(np.linalg.norm(edges, axis=1), .2)
    p, _, _ = geom.ribbon_guide([[0, 0, 0], [0, 0, 1]], [0, -1, 0],
                                half_width=1, twist=[0, np.pi/2])
    np.testing.assert_allclose(p[1::2], [[1, 0, 0], [0, 1, 1]], atol=1.e-12)


def test_ribbon_refusals():
    points = [[0, 0, 0], [0, 0, 1]]
    for count in [0, True, 1, 2.5]:
        with pytest.raises(ValueError):
            geom.resample_guide(points, count)
    args = dict(points=points, normal=[0, -1, 0], half_width=.1)
    for bad in (dict(normal=[0, 0, 1]), dict(normal=[0, 1]), dict(half_width=[1, 2, 3]),
                dict(half_width=0), dict(twist=np.nan), dict(points=points+[points[0]]),
                dict(points=points+[points[1]]), dict(points=[[1j, 0, 0], [0, 1, 0]])):
        with pytest.raises(ValueError):
            geom.ribbon_guide(**{**args, **bad})
