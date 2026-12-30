"""Independent cut connectivity, coverage and field transfer tests."""
import numpy as np
import pytest

pytest.importorskip("scipy")
from greenware.measure.patch import disk_chart, extract_patch, sample_chart


def pin(n, height=1.):
    a = np.arange(n)*(2.*np.pi/n)
    ring = np.stack([np.cos(a), np.sin(a), np.zeros(n)], 1)
    v = np.vstack([ring, [0., 0., height]])
    f = np.stack([np.arange(n), (np.arange(n)+1) % n, np.full(n, n)], 1)
    return v, f


def test_disk_fields_and_holdout():
    donor, faces = pin(32, 2.)
    receiver, receiver_faces = pin(11, .25)
    uv = disk_chart(donor, faces, donor[:, :2])
    query = disk_chart(receiver, receiver_faces, receiver[:, :2])
    np.testing.assert_allclose(query[-1], 0., atol=1.e-12)
    # Map just inside the coarser polygon. Vertices beyond the actual
    # donor perimeter have no value even if they lie on the unit circle.
    coords = np.vstack([query*.94, [1.7, 0.], [.4, -.3]])
    samples = sample_chart(uv, faces, coords)
    assert samples.covered.sum() == len(coords)-1
    mapped = samples.interpolate(donor)
    np.testing.assert_allclose(mapped[-1, :2], [.4, -.3], atol=1.e-8)
    assert np.isnan(mapped[-2]).all()
    assert mapped[-3, 2] == pytest.approx(2.)
    scalar = samples.interpolate(donor[:, 2], outside=-5.)
    assert scalar[-2] == -5.
    np.testing.assert_allclose(mapped[:-2, 2], scalar[:-2])
    np.testing.assert_allclose(samples.weights.sum(1), 1.)
    assert (samples.weights >= 0.).all()


def test_rigid_pose_and_reindexing():
    v, f = pin(19, 1.7)
    u = disk_chart(v, f, v[:, :2])
    points = v[::2, :2]*.82
    expected = sample_chart(u, f, points).interpolate(v)
    p = np.random.default_rng(8).permutation(len(v))
    q = np.argsort(p)[f[::-1, ::-1]]
    w = v[p]
    transformed = disk_chart((w[:, [2, 0, 1]]+3.)*.009, q, w[:, :2])
    got = sample_chart(transformed, q, points).interpolate(w)
    np.testing.assert_allclose(got, expected, atol=1.e-11)


def test_largest_island_has_original_ids():
    v, f = pin(24)
    extra, small = pin(5)
    pts = np.vstack([v, extra+3.])
    faces = np.vstack([small+len(v), f])
    selected = np.ones(len(pts), bool)
    out, idx, ids = extract_patch(pts, faces, selected)
    np.testing.assert_array_equal(out, v)
    np.testing.assert_array_equal(ids[idx], f)
    with pytest.raises(ValueError):
        extract_patch(pts, faces, ~selected)
    with pytest.raises(ValueError):
        disk_chart(pts, faces, pts[:, :2])


def test_input_validation():
    v, f = pin(7)
    with pytest.raises(ValueError):
        disk_chart(v, f, v[:, :2]+2.)
    with pytest.raises(ValueError):
        disk_chart(v, f, v[:3, :2])
    with pytest.raises(ValueError):
        disk_chart(v, np.vstack((f, f[:1])), v[:, :2])
    with pytest.raises(ValueError):
        disk_chart(v, f-1, v[:, :2])
    with pytest.raises(ValueError):
        sample_chart(v[:, :2], f, [[np.nan, 1.]])
    f[2] = f[2, ::-1]
    with pytest.raises(ValueError):
        sample_chart(v[:, :2], f, [[0., .33]])
    with pytest.raises(ValueError):
        disk_chart(v, f, v[:, :2])


def test_single_triangle_and_boundary():
    v = np.array([[1., 0., .2], [0., 1., .4], [-1., -1., .7]])
    f = np.array([[0, 1, 2]])
    chart = disk_chart(v, f, v[:, :2])
    result = sample_chart(chart, f, np.vstack([chart, chart.mean(0)]))
    np.testing.assert_allclose(result.interpolate(v), np.vstack([v, v.mean(0)]), atol=1.e-10)
    with pytest.raises(ValueError):
        result.interpolate(np.ones(2))
