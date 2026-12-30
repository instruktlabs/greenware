import numpy as np
import pytest

from greenware.measure.exposure import exposure

pytest.importorskip("igl")


def panel(height=0.0):
    p = np.array(
        [
            [-10.0, -10.0, height],
            [10.0, -10.0, height],
            [10.0, 10.0, height],
            [-10.0, 10.0, height],
        ]
    )
    return p, np.array([[0, 1, 2], [0, 2, 3]])


def test_open_and_capped_planes():
    points, faces = panel()
    settings = {
        "sites": [[0, 0, 0]],
        "normals": [[0, 0, 4]],
        "radius": 2.0,
        "bias": 0.005,
    }
    a = exposure(points, faces, **settings)
    np.testing.assert_allclose(a.visibility, [1])
    np.testing.assert_array_equal(a.bent, [[0.0, 0.0, 1.0]])
    assert np.isinf(a.clearance[0])
    a = exposure(*panel(0.4), **settings)
    # Cosine-integrated rays within 1 unit are all blocked.
    assert a.visibility[0] < 0.16
    assert 0.395 < a.clearance[0] < 0.399
    assert a.bent[0, 2] > 0.999
    for arr in (a.bent, a.visibility, a.clearance):
        assert not arr.flags.writeable


def test_analytic_occluding_hemisphere():
    # A half-plane close to the sites blocks half of Lambertian flux.
    p, f = panel(0.011)
    p[p[:, 0] < 0, 0] = 0.0
    settings = {"radius": 1.0, "bias": 0.01, "samples": 2048}
    a = exposure(p, f, [[0, 0, 0], [0, 0, 0.02]], [[0, 0, 1], [0, 0, 1]], **settings)
    np.testing.assert_allclose(a.visibility, [0.5, 1.0], atol=0.005)
    assert a.bent[0, 0] < -0.4 and abs(a.bent[0, 1]) < 0.005
    b = exposure(
        p * 1000, f, [[0, 0, 0]], [[0, 0, 1]], radius=1000, bias=10.0, samples=2048
    )
    np.testing.assert_allclose(b.visibility, a.visibility[:1])
    np.testing.assert_allclose(b.clearance, a.clearance[:1] * 1000)


def test_finite_falloff_and_batch():
    p, f = panel(0.8)
    sites = np.zeros((301, 3))
    n = np.tile([0.0, 0.0, 1.0], (301, 1))
    a = exposure(p, f, sites, n, radius=1, bias=0.01, samples=1024)
    assert 0.7 < a.visibility[0] < 1.0
    np.testing.assert_allclose(a.visibility, a.visibility[0])
    b = exposure(p, f, sites, n, radius=0.75, bias=0.01)
    assert np.isinf(b.clearance).all()
    np.testing.assert_allclose(b.visibility, 1.0)
    np.testing.assert_allclose(b.bent, n)


def test_rejects_bad_data():
    p, f = panel(0.8)
    for key, val in [
        ("samples", 0),
        ("samples", True),
        ("samples", 16),
        ("samples", 65537),
        ("radius", 0.0),
        ("radius", np.inf),
        ("bias", 0.0),
        ("bias", 1.0),
        ("sites", [[0, 1, 2], [1, 1, 0]]),
        ("normals", [[1, 2]]),
        ("normals", [[0, 0, 0]]),
        ("vertices", p * np.nan),
        ("triangles", [[0, 1, 4]]),
    ]:
        kwargs = {
            "vertices": p,
            "triangles": f,
            "sites": [[0.0, 0.0, 0.0]],
            "normals": [[0, 0, 1]],
            "bias": 0.01,
            "radius": 1.0,
        }
        kwargs[key] = val
        with pytest.raises(ValueError):
            exposure(**kwargs)
