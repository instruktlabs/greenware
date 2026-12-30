import numpy as np
import pytest

from greenware.motion.stability import stabilize_offsets

P = np.array([[0.0, 0, 0], [1.0, 0, 0], [0.5, 0.001, 0], [0.5, 2.0, 0]])
F = np.array([[0, 1, 2], [3, 1, 0]])
D = np.zeros_like(P)
D[2, 2] = 0.01


def test_transverse_spike_is_projected_and_zero_deltas_stay_zero():
    src = D.copy()
    result = stabilize_offsets(P, src, F)
    assert result.selected == 1 and result.passes == 1
    assert result.remaining == 0 and result.degenerate == 0
    assert result.peak_before == pytest.approx(10)
    assert result.peak_after == pytest.approx(0.14)
    assert result.max_edit == pytest.approx(0.01 - 0.00014)
    assert result.offsets[2, 2] == pytest.approx(0.00014)
    assert not np.any(result.offsets[[0, 1, 3]])
    np.testing.assert_array_equal(src, D)


def test_shared_edges_indices_and_winding_are_order_independent():
    q = np.vstack([P, [0.25, 0.0011, 0], [0.75, 0.0012, 0]])
    f = np.array([[0, 1, 2], [0, 2, 4], [1, 5, 2], [3, 1, 0]])
    src = np.arange(q.size, dtype=float).reshape(-1, 3) / 20
    fixed = src.copy()
    a = stabilize_offsets(q, src, f, passes=200)
    b = stabilize_offsets(q, src, f[::-1, ::-1], passes=200)
    np.testing.assert_array_equal(a.offsets, b.offsets)
    np.testing.assert_array_equal(src, fixed)
    assert a.selected == 3 and a.remaining == 0 and a.passes > 1
    assert stabilize_offsets(q, src, f, passes=1).remaining > 0


def test_minimum_change_and_pin_conflict():
    mask = np.ones(len(P), bool)
    free = stabilize_offsets(P, D, F, movable=mask)
    np.testing.assert_allclose(free.offsets.sum(0), D.sum(0))
    np.testing.assert_allclose(free.offsets[0], free.offsets[1])
    frozen = stabilize_offsets(P, D, F, movable=~mask)
    np.testing.assert_array_equal(frozen.offsets, D)
    assert frozen.remaining == 1 and not frozen.passes and frozen.max_edit == 0


def test_scale_translation_and_local_frame_equivariance():
    a = stabilize_offsets(P, D, F)
    Q = np.linalg.qr(np.random.default_rng(0).normal(size=(3, 3)))[0]
    b = stabilize_offsets((P @ Q + 4) * 0.45, (D @ Q) * 0.45, F)
    np.testing.assert_allclose(a.offsets @ Q * 0.45, b.offsets, atol=1e-13)
    assert b.max_edit == pytest.approx(a.max_edit * 0.45)
    assert b.peak_before == pytest.approx(a.peak_before)
    # Tangential affine map remains unchanged even on the thinnest face.
    src = P[:, [0, 2, 0]] * -0.4 + 0.3
    result = stabilize_offsets(P, src, F)
    np.testing.assert_array_equal(result.offsets, src)


def test_degenerate_and_empty_faces():
    a = stabilize_offsets(P, D, np.array([[0, 0, 0], [0, 0, 2], [1, 2, 1]]))
    assert a.degenerate == 3 and a.selected == a.remaining == 0
    assert not np.shares_memory(a.offsets, D)
    b = stabilize_offsets(P, D, F[:0])
    assert b.peak_after == b.max_edit == 0


@pytest.mark.parametrize(
    "kw",
    [
        {"movable": [0, 0, 0, 1]},
        {"movable": [False]},
        {"limit": -1},
        {"limit": 1},
        {"limit": np.nan},
        {"tolerance": -1},
        {"tolerance": np.inf},
        {"passes": False},
        {"passes": 1.1},
        {"passes": 0},
        {"aspect": 0},
        {"aspect": 2},
        {"aspect": float("nan")},
        {"aspect": True},
    ],
)
def test_invalid_options(kw):
    with pytest.raises(ValueError):
        stabilize_offsets(P, D, F, **kw)


def test_malformed_samples():
    for bad in [P[:1], np.zeros((4, 4)), np.full_like(P, np.nan)]:
        with pytest.raises(ValueError):
            stabilize_offsets(P, bad, F)
    for tri in [F - 2, F + 4, F[:, 1:], F * 1.0]:
        with pytest.raises(ValueError):
            stabilize_offsets(P, D, tri)
