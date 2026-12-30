"""A rescue step after a vertex on a smooth surface gained a sharp kink."""

import numpy as np
import pytest

from greenware.measure.patch import soften_folds


def patch():
    v = np.array([[x,y,0.] for y in range(9) for x in range(9)])
    v[40,2] = 2.5
    f = []
    for k in range(72):
        if k%9 < 8:
            f.extend([[k, k+1, k+10], [k, k+10, k+9]])
    return v, np.asarray(f), np.ones(len(v), bool)


def test_reduces_actual_peak_without_changing_boundary_or_distant_points():
    v, f, select = patch()
    src = v.copy()
    result = soften_folds(v, f, select, angle_deg=50., distance=.6)
    assert result.steps and result.peak_after < result.peak_before
    assert 0 < result.max_move <= .6+1.e-10
    assert np.array_equal(v,src)
    assert select.all()
    ids = np.abs(v[:,0]-4)+np.abs(v[:,1]-4)>=6
    assert np.array_equal(v[ids],result.positions[ids])
    assert np.array_equal(result.positions, soften_folds(v, f, select, angle_deg=50., distance=.6).positions)
    normal = lambda x: np.cross(x[f[:,1]]-x[f[:,0]], x[f[:,2]]-x[f[:,0]])
    assert (np.sum(normal(result.positions)*normal(v), axis=1)>0).all()


def test_flat_and_pinned():
    v, f, select = patch()
    pinned = soften_folds(v,f,~select,angle_deg=5,distance=1.)
    assert np.array_equal(pinned.positions, v) and not pinned.steps
    v[40,2] = 0.
    flat = soften_folds(v,f,select,angle_deg=2,distance=1.)
    assert np.array_equal(v,flat.positions) and flat.steps == 0
    single = soften_folds(v[:1].tolist()+[[1.,0,0],[0,1.,0]], [[0,1,2]], [True]*3, angle_deg=5,distance=.1)
    assert single.peak_after == 0.


@pytest.mark.parametrize("kwargs",[dict(angle_deg=0),dict(angle_deg=180),dict(distance=0),
                                   dict(distance=np.nan),dict(distance=False),dict(iterations=0),
                                   dict(iterations=1.5),dict(iterations=1001)])
def test_inputs(kwargs):
    with pytest.raises(ValueError):
        soften_folds(*patch(), **({"angle_deg":42,"distance":.6}|kwargs))


def test_bad_mesh_and_mask():
    v, f, select = patch()
    with pytest.raises(ValueError):
        soften_folds(v, f, select.astype(int), angle_deg=50.,distance=.3)
    v[0]=v[1]
    with pytest.raises(ValueError):
        soften_folds(v, f, select, angle_deg=50.,distance=.3)
