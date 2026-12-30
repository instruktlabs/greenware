import numpy as np
import pytest
from greenware.motion.correctives import (
    area_change, corrective_weights, principal_stretches, regional_residuals, signed_volume,
    deformation_error, reduce_corrective, sample_corrective,
)


def _tube():
    yz = np.array([[-2., -1], [2., -1], [2., 1], [-2., 1]])
    points = np.array([[x, y + .3, z - .2] for x in (-2, 2) for y, z in yz])
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, i+4], [i+4, j, j+4]])
    return points, np.array(faces)


def test_cross_sections_follow_the_central_loop_without_closing_open_meshes():
    from greenware.motion.correctives import cross_sections

    p, t = _tube()
    q = np.vstack((p, p*[1, 3, 3] + [0, 14, 0], p*.5))
    # Select the larger central outline over both a nested core and an arm to one side.
    joints = np.vstack((t[:, ::-1], t + len(p), t + 2*len(p)))
    result = cross_sections(q, joints, [1.1, 3, -.35])
    expected = [8., 12., 4*np.pi*8/12**2, 4., 2., .3, -.2]
    np.testing.assert_allclose(result[[0, 2]], [expected, expected])
    assert np.isnan(result[1]).all()
    for bad in (t[:-1], np.vstack([t, t[0]])):
        assert np.isnan(cross_sections(p, bad, [0])).all()
    assert np.isnan(cross_sections(p, t, [0], minimum_edges=9)).all()
    assert np.isnan(cross_sections(p + [0, 0, 2], t, [0])).all()
    assert cross_sections(p, t, []).shape == (0, 7)


def test_cross_sections_require_finite_axis_stations_and_topology():
    from greenware.motion.correctives import cross_sections

    p, t = _tube()
    for levels in ([np.inf], 3, [[2]]):
        with pytest.raises(ValueError):
            cross_sections(p, t, levels)
    for edges in (2, 3.5):
        with pytest.raises(ValueError):
            cross_sections(p, t, [0], minimum_edges=edges)
    with pytest.raises(ValueError):
        cross_sections(p, [[0, 0, 1]], [0])
    with pytest.raises(ValueError):
        cross_sections(p, t+1, [0])


def test_area_and_zero_area():
    bind = np.array([[0.,0,0], [1,0,0], [0,1,0]])
    posed = bind * [1, .3, 1] + [2,1,3]
    ratio = area_change(bind, posed, [[0,1,2], [1,2,2]])
    assert np.isnan(ratio[1])
    assert ratio[0] == pytest.approx(.3)
    with pytest.raises(ValueError):
        area_change(bind, posed, [[-1,1,2]])


def test_sparse_reach():
    keys = np.eye(3)
    displacement = np.array([[0,0,0], [2,0,1], [0,3,0]])
    for i, x in enumerate(keys):
        np.testing.assert_allclose(corrective_weights(x, keys, radius=2) @ displacement, displacement[i])
    for f in np.linspace(0,1,51):
        w = corrective_weights([f, 1-f, 0], keys, radius=1.2)
        assert np.min(w) >= 0 and w.sum() <= 1
    assert not corrective_weights([-1,0,0], keys, radius=1).any()
    with pytest.raises(ValueError):
        corrective_weights([0,1], [[1,1], [1,1]], radius=1)


def test_principal_stretches_preserve_area_product_and_ignore_world_frame():
    bind = np.array([[0., 0, 0], [2, 1, 0], [1, 3, 0]])
    faces = [[0, 1, 2], [1, 0, 2], [2, 1, 0]]
    turn = np.array([[0., 0, 1], [1, 0, 0], [0, 1, 0]])
    posed = (bind * [.25, 4, 1]) @ turn + [8, 9, 10]
    np.testing.assert_allclose(principal_stretches(bind, bind @ turn, faces), 1)
    ratios = principal_stretches(bind, posed, faces)
    np.testing.assert_allclose(ratios, [[.25, 4]] * 3)
    np.testing.assert_allclose(ratios.prod(axis=1), area_change(bind, posed, faces))
    np.testing.assert_allclose(ratios.prod(axis=1), 1)


def test_principal_stretches_ignore_degenerate_rest_but_report_posed_collapse():
    bind = [[0., 0, 0], [1, 0, 0], [0, 1, 0]]
    posed = [[2., 1, 0], [3, 1, 0], [2, 1, 0]]
    ratios = principal_stretches(bind, posed, [[0, 1, 2], [1, 1, 0]])
    np.testing.assert_allclose(ratios[0], [0, 1])
    assert np.isnan(ratios[1]).all()
    assert np.isnan(principal_stretches(bind, posed, [[0, 1, 2]], minimum_area=.5)).all()
    with pytest.raises(ValueError):
        principal_stretches(bind, posed, [[0, 1, 3]])


def test_regional_residuals_follow_bind_regions_and_reject_outlier():
    bind = np.array([[.1, 0, 0], [0, .1, 0], [0, 0, .1], [9, 0, 0]])
    posed = bind + [10, 0, 2]
    fitted = posed + [[1, 2, 0], [1, 2, 0], [60, -10, 75], [-2, 0, 0]]
    centres = [[0, 0, 0], [9, 0, 0], [10, 0, 2]]
    offsets, counts = regional_residuals(bind, posed, fitted, centres, radius=.1)
    np.testing.assert_allclose(offsets[:2], [[1, 2, 0], [-2, 0, 0]])
    np.testing.assert_array_equal(counts, [3, 1, 0])
    assert np.isnan(offsets[2]).all()
    with pytest.raises(ValueError):
        regional_residuals(bind, posed, fitted[:-1], centres, radius=.1)
    with pytest.raises(ValueError):
        regional_residuals(bind, posed, fitted, centres, radius=0)


def test_volume_of_translated_tetrahedron_and_local_squash():
    vertices = np.vstack([np.zeros(3), np.eye(3)])
    faces = np.array([[0, 2, 1], [1, 2, 3], [0, 3, 2], [0, 1, 3]])
    frames = np.stack([vertices, vertices + 1e6, vertices * [1, .94, 1]])
    np.testing.assert_allclose(6*signed_volume(frames, faces), [1, 1, .94])
    assert signed_volume(vertices, faces[:, ::-1]) == pytest.approx(-1/6)
    for bad in (faces[:-1], np.vstack([faces, faces[0]]),
                np.vstack([faces[:-1], faces[-1, ::-1]])):
        with pytest.raises(ValueError, match='closed shell'):
            signed_volume(vertices, bad)


def test_reduce_and_sample_hinge_with_uneven_intervals_and_a_sharp_fold():
    driver = np.array([0, .2, .8, 1., 1.5, 2.])
    offsets = np.zeros((len(driver), 3, 3))
    offsets[:, 1, 1] = np.minimum(driver, 2-driver)
    offsets[1, 2, 2] = .003
    keep = reduce_corrective(driver, offsets, tolerance=.0031)
    np.testing.assert_array_equal(keep, [0, 3, 5])
    sample = sample_corrective(driver, driver[keep], offsets[keep])
    result = deformation_error(offsets, sample)
    assert result['maximum'] == pytest.approx(.003)
    assert (result['frame'], result['vertex']) == (1, 2)
    assert result['rms'] == pytest.approx(.003/np.sqrt(18))
    assert 0 <= result['p95'] <= result['maximum']
    np.testing.assert_array_equal(sample_corrective(2, driver, offsets), offsets[-1])
    np.testing.assert_array_equal(sample_corrective(0, driver, offsets), offsets[0])
    np.testing.assert_allclose(sample_corrective(1.6, driver, offsets)[1], [0, .4, 0])


def test_corrective_reduction_checks_error_between_calibration_keys():
    phase = np.linspace(0, 1, 65)
    delta = (phase**2)[:, None, None]*np.eye(3)[None]
    ids = reduce_corrective(phase, delta, tolerance=.002)
    held_out = (phase[:-1] + phase[1:])*.5
    predicted = sample_corrective(held_out, phase[ids], delta[ids])
    target = (held_out**2)[:, None, None]*np.eye(3)[None]
    assert len(ids) < len(phase)
    assert deformation_error(target, predicted)['maximum'] < .002


@pytest.mark.parametrize('driver', [[1], [1, 1], [3, 2], [0, np.nan], [[1], [2]]])
def test_bad_correction_keys(driver):
    with pytest.raises(ValueError):
        reduce_corrective(driver, np.zeros((len(driver), 2, 3)), tolerance=.01)


def test_bad_corrective_values_and_uncovered_driver():
    samples = np.zeros((2, 2, 3))
    with pytest.raises(ValueError):
        reduce_corrective([1, 2], samples, tolerance=-1)
    with pytest.raises(ValueError):
        sample_corrective([1., 2., 3.], [1, 2], samples)
    with pytest.raises(ValueError):
        sample_corrective(1., [1, 2], samples[0])
    with pytest.raises(ValueError):
        deformation_error(samples[0], samples[1])
    samples[0, 0, 0] = np.inf
    with pytest.raises(ValueError):
        sample_corrective(1, [1, 2], samples)
    with pytest.raises(ValueError):
        deformation_error(samples, samples)

def test_fit_envelope_pins_endpoints_and_reduces_spike():
    from greenware.motion.correctives import fit_envelope
    rest = np.zeros((9, 2, 3))
    rest[3, 0, 0] = 2
    rest[6, 1, 2] = 1
    candidate = np.zeros_like(rest)
    pins = np.zeros(9, bool)
    pins[6] = True
    gains = fit_envelope(rest, candidate, pinned=pins, smoothness=.25)
    assert gains.shape == (9,)
    assert np.all((gains >= 0) & (gains <= 1))
    assert gains[3] > .8
    np.testing.assert_array_equal(gains[[0, 6, -1]], 0)
    np.testing.assert_array_equal(np.flatnonzero(pins), [6])
    final = rest + gains[:, None, None]*(candidate-rest)
    assert np.linalg.norm(np.diff(final, n=2, axis=0)) < np.linalg.norm(np.diff(rest, n=2, axis=0))
    other = fit_envelope(rest*1000, candidate, pinned=pins, smoothness=250)
    np.testing.assert_allclose(other, gains, atol=1.e-8)


def test_fit_envelope_matches_independent_dense_solution():
    from greenware.motion.correctives import fit_envelope
    rng = np.random.default_rng(11)
    for n in (3, 4, 15):
        a = np.zeros((n, 4, 3))
        b = rng.normal(size=a.shape)
        w = np.array([0., .6, 1., .3])
        d = (b*w[:, None]).reshape(n, -1)
        accel = np.einsum('ij,jk->ikj', np.diff(np.eye(n), n=2, axis=0), d).reshape(-1, n)
        keep = np.diag(.64*np.linalg.norm(d, axis=1))
        slope = .1*np.diff(np.eye(n), axis=0)
        matrix = np.vstack([accel, keep, slope])[:, 1:-1]
        target = np.r_[np.zeros(len(accel)), np.diag(keep), np.zeros(len(slope))]
        expected = np.linalg.lstsq(matrix, target, rcond=None)[0]
        assert np.all((expected > 0) & (expected < 1))
        gain = fit_envelope(a, b, weights=w, fidelity=.64, smoothness=.1)
        np.testing.assert_allclose(gain[1:-1], expected, atol=1.e-8)
        np.testing.assert_array_equal(fit_envelope(b, b), np.zeros(n))


def test_fit_envelope_validates_observations():
    from greenware.motion.correctives import fit_envelope
    a = np.zeros((8, 2, 3))
    for kw in (dict(weights=[0, 0]), dict(weights=[1, -1]), dict(weights=[np.nan, 1]),
               dict(pinned=[False]), dict(pinned=np.zeros(8)), dict(smoothness=-1),
               dict(fidelity=np.inf)):
        with pytest.raises(ValueError):
            fit_envelope(a, a, **kw)
    with pytest.raises(ValueError):
        fit_envelope(a, a[1:])
    with pytest.raises(ValueError):
        fit_envelope(a[:2], a[:2])
