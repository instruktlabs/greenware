"""Synthetic, model-independent reference registration checks."""
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from greenware.measure.landmarks import Landmarks, local_glr, similarity


def sample(xy, sigma=None):
    return Landmarks(xy, np.zeros(len(xy)) if sigma is None else sigma, np.arange(len(xy)))


def test_anchor_alignment_and_immutability():
    points = np.array([[1., 2.], [1., 6.], [5., 2.]])
    a = sample(points, np.ones(3))
    points[0] = 16
    b = a.aligned(*a.xy[:2])
    np.testing.assert_allclose(b.xy, [[-.5, 0], [.5, 0], [-.5, -1]])
    np.testing.assert_allclose(b.sigma, .25)
    with pytest.raises(ValueError):
        b.xy[0, 0] = 1
    with pytest.raises(ValueError):
        a.aligned([0, 0], [0, 0])


@pytest.mark.parametrize("bad", [
    ([[1, 2]], [-1], [0]), ([[1, np.inf]], [1], [0]), ([[1, 2]], [1], [1.]),
    ([[1, 2]], [np.nan], [0]), ([[1, 2], [3, 4]], [1, 2], [0, 0]),
    ([[1+1j, 0]], [1], [0]), ([[1, 2]], [1], [-1]), ([], [], []),
])
def test_invalid_observations(bad):
    with pytest.raises(ValueError):
        Landmarks(*bad)


def test_similarity_masks_uncertainty_and_scale():
    rng = np.random.default_rng(17)
    x = rng.uniform(0, 64, (24, 2))
    linear = np.array([[1.5, -.5], [.5, 1.5]])
    y = x @ linear.T + [20, 37]
    y[0] += 600
    y[1] -= 100
    y[2] += 44
    sigma = np.zeros(len(x))
    sigma[1] = 500
    visible = np.arange(len(x)) > 0
    fit = similarity(sample(x, sigma), sample(y), visible=visible, sigma_floor=.25)
    np.testing.assert_allclose(fit.matrix[:, :2], linear, atol=.001)
    np.testing.assert_allclose(fit.matrix[:, 2], [20, 37], atol=.01)
    assert fit.scale == pytest.approx(np.sqrt(2.5), abs=.001)
    assert np.mean(np.abs(fit.residuals[3:])) < .01
    assert np.linalg.norm(fit.residuals[0]) > 500
    np.testing.assert_allclose(fit.project(x)-y, fit.residuals)


def test_similarity_resamples_mask_forward():
    pytest.importorskip("cv2")
    image = np.zeros((10, 12), np.uint8)
    image[3, 7] = 240
    fit = similarity(sample([[0, 0], [1, 0]]), sample([[2, 5], [3, 5]]))
    warped = fit.warp(image, (14, 16), nearest=True)
    assert warped.shape == (16, 14) and warped[8, 9] == warped.sum() == 240


def test_similarity_refusals():
    a = sample([[2, 3], [4, 5]])
    with pytest.raises(ValueError):
        similarity(a, Landmarks(a.xy, a.sigma, a.vertex[::-1]))
    with pytest.raises(ValueError):
        similarity(a, sample([[0, 0], [0, 0]]))
    for options in (dict(visible=[1, 1]), dict(visible=[True, False]), dict(iterations=True),
                    dict(sigma_floor=np.nan), dict(iterations=0)):
        with pytest.raises(ValueError):
            similarity(a, a, **options)


def test_optional_glr_signature_crop_and_uncertainty(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    path = tmp_path/"spec.json"
    task = dict(image_key="rgb", coordinates_key="xy", variances_key="var", landmark_indices=[8, 2])
    header = dict(default_signature="run", signatures=[dict(signature_name="run", tasks=[dict(landmarks=task)])])
    path.write_text(json.dumps(header))
    predictions = dict(xy=np.array([[[0., 0.], [3., 2.]]]), var=np.array([[4., 9.]]))

    class Interpreter:
        def __init__(self, model_path, num_threads):
            assert model_path == "local.tflite" and num_threads == 2

        def get_input_details(self):
            return [dict(shape=[1, 4, 4, 3], dtype=np.uint8)]

        def get_signature_list(self):
            return dict(run=dict(inputs=["rgb"], outputs=["xy", "var"]))

        def get_signature_runner(self, name):
            def infer(rgb):
                assert rgb.shape == (1, 4, 4, 3)
                np.testing.assert_equal(rgb[0, 0, 0], [3, 5, 7])
                return predictions
            return infer

    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", SimpleNamespace(Interpreter=Interpreter))
    run = local_glr("local.tflite", path)
    image = np.zeros((16, 20, 3), np.uint8)
    image[1, 2] = [3, 5, 7]
    for var in (np.array([[4., 9.]]), np.array([[[4.], [9.]]])):
        predictions["var"] = var
        output = run(image, [6, 5, 8])
        np.testing.assert_equal(output.xy, [[2, 1], [8, 5]])
        np.testing.assert_equal(output.sigma, [4, 6])
        np.testing.assert_equal(output.vertex, [8, 2])
    for crop in ((100, 100, 10), (2, 3, -1), (5, np.inf, 3)):
        with pytest.raises(ValueError):
            run(image, crop)
    predictions["var"] = np.array([[-2, 3]])
    with pytest.raises(ValueError):
        run(image, [6, 5, 8])
    task["image_key"] = "absent"
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError):
        local_glr("local.tflite", path)
