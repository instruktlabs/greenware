"""Known camera poses and a small parametric mesh, with hidden landmarks."""
import numpy as np
import pytest

from greenware.measure.multiview import Landmarks, fit_archive, register

Rotation = pytest.importorskip("scipy.spatial.transform").Rotation


def fixture(units=1.):
    rng = np.random.default_rng(144)
    template = rng.normal(size=(64, 3))
    basis = rng.normal(size=(3, 64, 3))*.085
    coefficients = np.array([.2, -.75, .56])
    vertices = template + np.einsum("i,ijk->jk", coefficients, basis)
    r = Rotation.from_euler("yzx", [[0, 138, 8], [-49, 2, -7], [73, -18, -6]], degrees=True).as_matrix()
    visible = rng.random((3, 64)) > .18
    observations = []
    for rot, seen in zip(r, visible):
        points = vertices @ rot[:2].T * [107, -107] + [760, 342]
        points[~seen] += [650, -517]
        observations.append(Landmarks(points, np.ones(len(points)), np.arange(len(points))))
    return template*units, basis*units, observations, visible, coefficients, r


@pytest.mark.parametrize("units", [1., .0001, 1.e4])
def test_recovery_at_varied_scale_with_roll_and_occlusion(units):
    template, basis, obs, mask, truth, rotations = fixture(units)
    result = register(template, basis, obs, yaw=[0, 42, -70], visible=mask, regularization=.001)
    np.testing.assert_allclose(result.coefficients, truth, atol=1e-5)
    np.testing.assert_allclose(result.rotations, rotations, atol=1e-5)
    np.testing.assert_allclose(result.scales*units, 107, atol=1.e-4)
    np.testing.assert_allclose(result.translations, [[760, 342]]*3, atol=1.e-4)
    assert np.max(np.abs(result.residuals[mask])) < .0001
    assert np.min(np.abs(result.residuals[~mask])) > 500
    for i, points in enumerate(obs):
        np.testing.assert_allclose(result.project(result.vertices, i)-points.xy, result.residuals[i], atol=1e-9)


def test_rigid_fit_and_archive(tmp_path):
    v, _, _, _, _, _ = fixture()
    xy = v[:, :2]*[3, -3] + [12, 19]
    source, out = tmp_path/"source.npz", tmp_path/"fit.npz"
    np.savez(source, template=v, xy=xy[None], vertex=np.arange(len(v)), sigma=np.zeros((1, len(v))), yaw=[12])
    report = fit_archive(source, out)
    assert report[0]["used"] == len(v) and report[0]["p90_px"] < 1e-9
    with np.load(out, allow_pickle=False) as data:
        np.testing.assert_equal(data["vertices"], v)
        assert data["coefficients"].shape == (0,)
    with pytest.raises(FileExistsError):
        fit_archive(source, out)


def test_refusals():
    template, basis, obs, visible, _, _ = fixture()
    request = dict(template=template, basis=basis, views=obs, visible=visible, yaw=[0, 42, -70])
    for bad in (dict(yaw=[0]), dict(visible=visible.astype(float)), dict(basis=basis[:, :-2]),
                dict(template=template*float("nan")), dict(visible=visible & False),
                dict(iterations=True), dict(regularization="a"), dict(sigma_floor=0),
                dict(template=template*0), dict(views=[]), dict(views=[None])):
        with pytest.raises(ValueError):
            register(**{**request, **bad})
    with pytest.raises(ValueError):
        register(template[:-1], None, obs, yaw=request["yaw"])
