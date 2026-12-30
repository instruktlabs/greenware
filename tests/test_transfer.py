"""Synthetic textile and label registration, no detector or client needed."""
import numpy as np
import pytest

from greenware.measure.transfer import fit_tps, transfer_texture


def grid(size):
    return np.stack(np.meshgrid(*[np.linspace(0., 1., size)]*2), axis=-1).reshape(-1, 2)


def atlas(width, height):
    pixels = grid(3)*[width-1, height-1]
    uv = (pixels+.5)/[width, height]
    return fit_tps(uv, pixels), fit_tps(pixels, pixels)


def test_tps_recovers_curved_registration_and_ignores_bad_pairs():
    points = grid(7)
    target = points*[112, 83]+[10, 8]
    target[:, 0] += 6*np.sin(points[:, 1]*np.pi)
    dirty = target.copy()
    dirty[24] += [22, 65]
    dirty[37] += [-400, -35]
    confidence = np.ones(len(points))
    confidence[37] = 0
    fitted = fit_tps(points, dirty, confidence=confidence)
    assert fitted.weights[24] < .0001 and fitted.weights[37] == 0
    assert np.median(fitted.weights) > .9
    assert np.max(np.abs(fitted.project(points, chunk=3)-target)) < .2
    np.testing.assert_allclose(fitted.residuals, fitted.project(points)-dirty, atol=1.e-9)
    assert fitted.summary()["used"] == 48 and fitted.summary()["max_px"] > 60


def test_scale_translation_and_smoothing():
    anchors = grid(6)
    mapped = anchors.copy()
    mapped[:, 0] += .07*np.sin(mapped[:, 1]*np.pi)
    fit = fit_tps(anchors, mapped)
    large = fit_tps(anchors*125+[17, 45], mapped*1.e4+[1001, 4096])
    x = grid(9)
    np.testing.assert_allclose(large.project(x*125+[17, 45]), fit.project(x)*1.e4+[1001, 4096], atol=1.e-8)
    assert np.linalg.norm(fit.residuals) < np.linalg.norm(fit_tps(anchors, mapped, smoothing=1.).residuals)


@pytest.mark.parametrize("dtype, channels", [(np.uint8, 3), (np.uint16, 4), (np.float32, 1), (np.float64, 3)])
def test_pixel_centers_and_chunk_invariance(dtype, channels):
    pytest.importorskip("cv2")
    a, b = atlas(13, 8)
    image = np.arange(8*13*channels).astype(dtype).reshape(8, 13, channels).squeeze()
    first = transfer_texture(image, (13, 8), a, b, chunk=7)
    second = transfer_texture(image, (13, 8), a, b, chunk=1000)
    np.testing.assert_equal(first.image, image)
    np.testing.assert_equal(second.image, image)
    np.testing.assert_allclose(first.confidence, second.confidence)
    assert (first.confidence > 0).all() and (first.confidence <= 1).all()
    assert first.diagnostics == second.diagnostics
    assert first.diagnostics["painted"] == image.shape[0]*image.shape[1]
    flipped = transfer_texture(image, (13, 8), a, b, v_flip=True)
    np.testing.assert_equal(flipped.image, image[::-1])


def test_bind_island_mask_and_premultiplied_source_edge():
    pytest.importorskip("cv2")
    a, _ = atlas(9, 9)
    xy = grid(3)*8
    b = fit_tps(xy, xy+[.5, 0])
    image = np.full((9, 9, 3), [250, 0, 0], np.uint8)
    image[:, 5:] = [0, 0, 250]
    source = np.zeros((9, 9), np.uint8)
    source[:, :5] = 255
    island = np.zeros((9, 9), np.float32)
    island[4, :] = .6
    result = transfer_texture(image, (9, 9), a, b, uv_mask=island, source_mask=source)
    assert result.confidence[4, 4] == pytest.approx(.3)
    np.testing.assert_equal(result.image[4, 4], [250, 0, 0])
    assert not result.confidence[4, 5:].any() and not result.image[4, 5:].any()
    assert result.diagnostics["evaluated"] == 9
    assert result.diagnostics["masked_source"] == 3
    assert result.diagnostics["out_of_frame"] == 1
    assert result.diagnostics["painted"] == 5


def test_local_support_hull_radius_and_confidence():
    pytest.importorskip("cv2")
    uv = grid(3)*.5+.25
    pixels = grid(3)*20
    a = fit_tps(uv, pixels, confidence=np.full(9, .75))
    b = fit_tps(pixels, pixels, confidence=np.full(9, .8))
    src = np.ones((21, 21), np.uint8)
    out = transfer_texture(src, (21, 21), a, b, uv_radius=.12)
    assert out.confidence[10, 10] == pytest.approx(.6)
    assert out.confidence[10, 10] > out.confidence[10, 11] > out.confidence[10, 12] > 0
    assert out.confidence[12, 12] == 0
    assert not out.confidence[:, :5].any()
    assert out.diagnostics["unsupported"] > 0


def test_expected_orientation_and_local_foldovers():
    pytest.importorskip("cv2")
    a, _ = atlas(21, 21)
    points = grid(5)*20
    reversed_x = points*[ -1, 1] + [20, 0]
    src = np.arange(21*21).astype(np.uint16).reshape(21, 21)
    mirrored = fit_tps(points, reversed_x)
    wrong = transfer_texture(src, (21, 21), a, mirrored)
    assert wrong.diagnostics["screen_foldovers"] == 441 and not wrong.confidence.any()
    right = transfer_texture(src, (21, 21), a, mirrored, orientation=(1, -1))
    np.testing.assert_equal(right.image, src[:, ::-1])
    folded = points.copy()
    folded[12] += [9, -2]
    local = fit_tps(points, folded, iterations=1)
    result = transfer_texture(src, (21, 21), a, local)
    assert result.diagnostics["screen_foldovers"] > 0
    assert 0 < result.diagnostics["painted"] < 441


def test_refusals():
    x = grid(3)
    for kwargs in (dict(confidence=[0]*8), dict(confidence=[0]*9), dict(confidence=[1.001]*9),
                   dict(iterations=False), dict(smoothing=0), dict(smoothing=np.nan)):
        with pytest.raises(ValueError):
            fit_tps(x, x, **kwargs)
    for bad in [x[:2], x*0, x[:3], x[:6], x*np.nan, np.ones((9, 3))]:
        with pytest.raises(ValueError):
            fit_tps(x, bad)
    with pytest.raises(ValueError):
        fit_tps(x[:3], x[:3])
    with pytest.raises(ValueError):
        fit_tps(grid(46), grid(46))
    pytest.importorskip("cv2")
    a, b = atlas(9, 9)
    for kwargs in (dict(uv_mask=x), dict(source_mask=np.full((9, 9), 1.1)), dict(chunk=0),
                   dict(orientation=(0, 1)), dict(uv_radius=-2), dict(screen_radius=np.inf)):
        with pytest.raises(ValueError):
            transfer_texture(np.ones((9, 9)), (9, 9), a, b, **kwargs)
