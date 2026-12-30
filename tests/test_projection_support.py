"""Paired projection support and robust multiview weights."""
import numpy as np
import pytest
from greenware.measure.projection_support import camera_support, projection_weights

pytest.importorskip("scipy")


def sample(**kwargs):
    args=dict(uv=[[.125,.5],[.375,.5],[.625,.5],[.875,.5]],
              screen=[[10,10,1.],[11,10,1.01],[10,10,1.12],[20,10,2.]],
              facing=[1.,.6,1.,-.1], size=(4,1), radius_px=1.5,
              depth_slack=.02, uv_radius=.08)
    return camera_support(**(args|kwargs))


def test_near_layer_beats_rear_and_backfaces():
    q=sample()
    assert q.shape == (1,4)
    assert q[0,0] == 1. and 0 < q[0,1] < 1.
    np.testing.assert_array_equal(q[0,2:],0.)
    assert sample(screen=[[10,10,10.],[11,10,10.1],[10,10,11.2],[20,10,20.]],
                  depth_slack=.2).tolist()==q.tolist()


def test_duplicate_projections_sparse_support():
    uv=[[.875,.5]]*90+[[.125,.5]]
    result=sample(uv=uv,screen=[[20,10,2.]]*90+[[20,10,1.35]],facing=[1.]*len(uv))
    np.testing.assert_array_equal(result,[[1.,0.,0.,0.]])
    single=sample(uv=[[.125,.5]],screen=[[20,10,2.]],facing=[1.])
    np.testing.assert_array_equal(single,result)


def test_multiband_and_holes():
    a=np.stack([sample(),np.array([[.75,.3,0,0.]])])
    wide=projection_weights(a)
    sharp=projection_weights(a,sharpness=4.)
    front=projection_weights(a,prior=[1.,.1])
    np.testing.assert_allclose(wide.sum(axis=0),[[1.,1.,0.,0.]])
    assert sharp[0,0,0] > wide[0,0,0]
    assert front[0,0,0] > wide[0,0,0]
    assert (projection_weights(a,prior=[0.,1.])[0]==0.).all()
    assert (projection_weights(np.zeros_like(a))==0.).all()


@pytest.mark.parametrize("args",[
    dict(radius_px=0), dict(depth_slack=-1.), dict(uv_radius=np.nan),
    dict(min_cosine=1.), dict(min_cosine=-.01), dict(full_cosine=1.1),
    dict(screen=[[0,0,0]]*4),dict(screen=[[0,0,1.]]),dict(uv=[[0.,np.inf]]*4),
    dict(facing=[1.,1.,2.,1.]),dict(size=(2,False)),dict(size=(2,-1)),dict(size=4)
])
def test_invalid_cloud(args):
    with pytest.raises(ValueError):
        sample(**args)


@pytest.mark.parametrize("kwargs",[
    dict(sharpness=False),dict(sharpness=0.),dict(prior=[1.]),
    dict(prior=[0.,0.]),dict(prior=[1.,-2.]),dict(prior=[1.,np.nan])
])
def test_invalid_weight(kwargs):
    with pytest.raises(ValueError):
        projection_weights(np.ones((2,3,4)),**kwargs)
