"""A paint seam, an occlusion and the finite probe boundary."""

import numpy as np
import pytest

from greenware.measure.trace import trace_feature

pytest.importorskip("cv2")


def test_arc_gap():
    y, x = np.mgrid[:70, :120]
    centre = 34.18 + 4.47 * np.sin(x * 0.07 + 0.3)
    image = (1 - 0.8 * np.exp(-(((y - centre) / 1.4) ** 2))).astype(np.float32)
    image[:, 48:54] = 0.7
    guide = np.column_stack([x[0, 6:-6], np.full(108, 34.0)])
    path = trace_feature(image, guide, width=2.6, smoothness=0.04, anchor=0.009)
    assert np.max(np.abs(path.xy[:, 1] - centre[0, 6:-6])) < 0.74
    assert not path.clipped.any()
    assert np.allclose(path.xy[:, 0], guide[:, 0])
    assert np.min(path.contrast) == 0 and np.median(path.contrast) > 0.6
    high = trace_feature(
        1.0 - image, guide, width=2.6, smoothness=0.04, anchor=0.009, feature="ridge"
    )
    assert np.max(abs(high.xy - path.xy)) < 1e-4


@pytest.mark.parametrize("orient", [1, -1])
@pytest.mark.parametrize("channel", ["rise", "fall"])
def test_signed_edge(orient, channel):
    _, x = np.mgrid[:20, :24]
    im = np.where(x < 14, 0, 255).astype(np.uint8)
    g = np.array([[10, y] for y in range(20)])
    d = np.tile([orient * 4.0, 0.0], (len(g), 1))
    if (channel == "rise") != (orient == 1):
        im = 255 - im
    p = trace_feature(
        im, g, direction=d, feature=channel, width=1.0, smoothness=0.0, anchor=0.002
    )
    assert np.allclose(p.offset, orient * 3.5, atol=0.01)
    assert np.min(p.contrast) > 0.95 and not p.clipped.any()
    assert np.allclose(p.xy[:, 1], g[:, 1])


def test_near_boundary_and_clipping():
    a = np.ones((18, 30), np.uint8) * 255
    a[2, :] = a[10, :] = 0
    p = trace_feature(a, [[0, 6], [29, 6]], width=2.0, radius=4)
    assert np.all(p.clipped)
    assert np.all(abs(p.offset) == 4.0)
    # The flanks must stay inside the image.
    p = trace_feature(a, [[0, 0], [29, 0]], width=2.0, radius=5)
    assert np.all(p.clipped) and np.all(p.xy[:, 1] == 2.0)
    with pytest.raises(ValueError):
        trace_feature(a, [[0, 0], [29, 0]], width=5.0, radius=4)


def test_bounded_and_reversed():
    a = np.zeros((18, 40), np.float64)
    a[10, :] = 1.0
    g = np.column_stack([np.arange(40), np.full(40, 7.25)])
    p = trace_feature(a, g, feature="ridge", radius=3)
    q = trace_feature(a, g[::-1], feature="ridge", radius=3)
    assert np.all(p.clipped)
    assert np.allclose(p.xy, q.xy[::-1])
    assert np.all(p.offset == -q.offset[::-1])
    r = trace_feature(a, g, direction=[0, 1], feature="ridge", radius=2)
    assert np.max(r.offset) <= 2


def test_flat_does_not_walk():
    a = np.ones((17, 24), float)
    g = np.array([[3, 8], [11, 8], [14, 8]])
    p = trace_feature(a, g, smoothness=0.0, anchor=0.0)
    assert not p.clipped.any()
    for v in (p.offset, p.contrast):
        assert not v.any()
    assert np.array_equal(p.xy, g)


@pytest.mark.parametrize(
    "kw",
    [
        {"radius": 1.5},
        {"radius": True},
        {"radius": 0},
        {"radius": 129},
        {"anchor": np.nan},
        {"smoothness": -0.1},
        {"smoothness": 1e9},
        {"width": 0.0},
        {"width": 0.03},
        {"width": [2.0]},
        {"feature": "upper"},
        {"direction": [0, 0]},
        {"direction": [np.inf, 0]},
        {"direction": [[1, 1]]},
    ],
)
def test_params(kw):
    with pytest.raises(ValueError):
        trace_feature(np.ones((8, 8)), [[1, 2], [3, 2]], **kw)


@pytest.mark.parametrize(
    "g",
    [
        [[0, 1]],
        [[0, 1], [0, 1]],
        [[1, 2], [3, 4], [1, 2]],
        [[0, 2], [2, 9]],
        [[np.nan, 1], [3, 2]],
        [[1], [2]],
        [[0, -0.1], [2, 3]],
    ],
)
def test_bad_guide(g):
    with pytest.raises(ValueError):
        trace_feature(np.ones((8, 8)), g)


@pytest.mark.parametrize(
    "image",
    [
        np.ones((5, 8, 3)),
        np.zeros((0, 9)),
        np.ones((3, 4), int),
        np.full((8, 8), np.nan),
        np.full((8, 8), -1.0),
        np.full((8, 8), 1.01),
        np.full((8, 8), True),
    ],
)
def test_bad_samples(image):
    with pytest.raises(ValueError):
        trace_feature(image, [[1, 2], [3, 2]])
